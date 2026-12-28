// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Whether a text is JSON, as `json.loads` decides it for a `str`.
//!
//! The IFEval check only asks yes or no, so this is a validator and builds no value. It follows the
//! C scanner that CPython uses by default: whitespace is space, tab, newline and return only; a byte
//! order mark at the start is refused; `NaN`, `Infinity` and `-Infinity` are accepted; control
//! characters inside a string are refused; `\u` escapes are four hex digits, and a lone surrogate
//! escape is accepted; numbers use ASCII digits only.
//!
//! Nesting is the one place where Python can fail another way. Past its recursion limit it raises
//! `RecursionError`, which the Python check does not catch. This validator stops at `MAX_DEPTH` and
//! says so, and the caller then leaves the item to the Python scorer, which raises as it always did.

/// The deepest nesting this validator reads. Well below the depth at which CPython's recursion
/// limit would intervene, so an answer inside the limit is decided here and the rest goes to Python.
pub const MAX_DEPTH: usize = 200;

/// The outcome of validating a text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The text is one JSON value with only whitespace around it.
    Valid,
    /// The text is not JSON.
    Invalid,
    /// The nesting is deeper than this validator reads, so the answer is left to Python.
    TooDeep,
}

/// What a failed step reports: an invalid text, or nesting too deep to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fail {
    Invalid,
    TooDeep,
}

type Step = Result<usize, Fail>;

struct Reader<'a> {
    bytes: &'a [u8],
}

impl Reader<'_> {
    fn at(&self, i: usize) -> Option<u8> {
        self.bytes.get(i).copied()
    }

    fn skip_ws(&self, mut i: usize) -> usize {
        while matches!(self.at(i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            i += 1;
        }
        i
    }

    fn literal(&self, i: usize, word: &[u8]) -> Step {
        if self.bytes.get(i..i + word.len()) == Some(word) {
            Ok(i + word.len())
        } else {
            Err(Fail::Invalid)
        }
    }

    fn digits(&self, mut i: usize) -> (usize, bool) {
        let start = i;
        while matches!(self.at(i), Some(b'0'..=b'9')) {
            i += 1;
        }
        (i, i > start)
    }

    fn number(&self, mut i: usize) -> Step {
        if self.at(i) == Some(b'-') {
            i += 1;
        }
        match self.at(i) {
            Some(b'0') => i += 1,
            Some(b'1'..=b'9') => i = self.digits(i).0,
            _ => return Err(Fail::Invalid),
        }
        if self.at(i) == Some(b'.') {
            let (end, any) = self.digits(i + 1);
            if !any {
                return Err(Fail::Invalid);
            }
            i = end;
        }
        if matches!(self.at(i), Some(b'e' | b'E')) {
            let mut j = i + 1;
            if matches!(self.at(j), Some(b'+' | b'-')) {
                j += 1;
            }
            let (end, any) = self.digits(j);
            if !any {
                return Err(Fail::Invalid);
            }
            i = end;
        }
        Ok(i)
    }

    fn string(&self, mut i: usize) -> Step {
        i += 1;
        loop {
            match self.at(i) {
                None => return Err(Fail::Invalid),
                Some(b'"') => return Ok(i + 1),
                Some(b'\\') => match self.at(i + 1) {
                    Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => i += 2,
                    Some(b'u') => {
                        let hex = self.bytes.get(i + 2..i + 6).ok_or(Fail::Invalid)?;
                        if !hex.iter().all(u8::is_ascii_hexdigit) {
                            return Err(Fail::Invalid);
                        }
                        i += 6;
                    }
                    _ => return Err(Fail::Invalid),
                },
                Some(b) if b < 0x20 => return Err(Fail::Invalid),
                Some(_) => i += 1,
            }
        }
    }

    fn value(&self, i: usize, depth: usize) -> Step {
        match self.at(i) {
            Some(b'"') => self.string(i),
            Some(b'{') => self.container(i, depth, b'}'),
            Some(b'[') => self.container(i, depth, b']'),
            Some(b'n') => self.literal(i, b"null"),
            Some(b't') => self.literal(i, b"true"),
            Some(b'f') => self.literal(i, b"false"),
            Some(b'N') => self.literal(i, b"NaN"),
            Some(b'I') => self.literal(i, b"Infinity"),
            Some(b'-') if self.bytes.get(i..i + 9) == Some(b"-Infinity") => Ok(i + 9),
            Some(b'-' | b'0'..=b'9') => self.number(i),
            _ => Err(Fail::Invalid),
        }
    }

    /// An object or an array. `close` is the byte that ends it; an object holds `"key": value` pairs.
    fn container(&self, start: usize, depth: usize, close: u8) -> Step {
        if depth >= MAX_DEPTH {
            return Err(Fail::TooDeep);
        }
        let object = close == b'}';
        let mut i = self.skip_ws(start + 1);
        if self.at(i) == Some(close) {
            return Ok(i + 1);
        }
        loop {
            if object {
                if self.at(i) != Some(b'"') {
                    return Err(Fail::Invalid);
                }
                i = self.string(i)?;
                i = self.skip_ws(i);
                if self.at(i) != Some(b':') {
                    return Err(Fail::Invalid);
                }
                i = self.skip_ws(i + 1);
            }
            i = self.value(i, depth + 1)?;
            i = self.skip_ws(i);
            match self.at(i) {
                Some(b',') => i = self.skip_ws(i + 1),
                Some(c) if c == close => return Ok(i + 1),
                _ => return Err(Fail::Invalid),
            }
        }
    }
}

/// Validates `text` as `json.loads` would for a `str`.
pub fn check(text: &str) -> Verdict {
    if text.starts_with('\u{feff}') {
        return Verdict::Invalid;
    }
    let reader = Reader {
        bytes: text.as_bytes(),
    };
    let start = reader.skip_ws(0);
    match reader.value(start, 0) {
        Ok(end) => {
            if reader.skip_ws(end) == text.len() {
                Verdict::Valid
            } else {
                Verdict::Invalid
            }
        }
        Err(Fail::Invalid) => Verdict::Invalid,
        Err(Fail::TooDeep) => Verdict::TooDeep,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid(text: &str) -> bool {
        check(text) == Verdict::Valid
    }

    #[test]
    fn ordinary_documents_are_valid() {
        assert!(valid(
            r#"{"a": [1, -2.5e+3, true, false, null, "x\u00e9\n"]}"#
        ));
        assert!(valid("  42  \n"));
        assert!(valid("[]"));
        assert!(valid("{}"));
        assert!(valid("\"just a string\""));
    }

    #[test]
    fn the_python_extras_are_valid() {
        assert!(valid("NaN"));
        assert!(valid("Infinity"));
        assert!(valid("-Infinity"));
        assert!(valid("[NaN, -Infinity]"));
    }

    #[test]
    fn malformed_documents_are_invalid() {
        for bad in [
            "",
            "{",
            "[1,]",
            "{\"a\" 1}",
            "{\"a\": 1,}",
            "01",
            "1.",
            "1e",
            "+1",
            "tru",
            "\"a\tb\"",
            "\"\\x\"",
            "\"\\u12\"",
            "\"\\u12G4\"",
            "[1] 2",
            "\u{feff}{}",
            "{1: 2}",
            "'single'",
            "\"unterminated",
            "[1 2]",
            "nul",
        ] {
            assert!(!valid(bad), "{bad:?} should be invalid");
        }
    }

    #[test]
    fn a_lone_surrogate_escape_is_accepted_as_python_accepts_it() {
        assert!(valid("\"\\ud800\""));
    }

    #[test]
    fn deep_nesting_is_left_to_python() {
        let deep = "[".repeat(MAX_DEPTH + 1) + &"]".repeat(MAX_DEPTH + 1);
        assert_eq!(check(&deep), Verdict::TooDeep);
        let shallow = "[".repeat(10) + &"]".repeat(10);
        assert_eq!(check(&shallow), Verdict::Valid);
    }

    #[test]
    fn a_number_is_checked_digit_by_digit() {
        assert!(valid("0"));
        assert!(valid("-0.5e-7"));
        assert!(!valid("-"));
        assert!(!valid("1e+"));
    }
}
