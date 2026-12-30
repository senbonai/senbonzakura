// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The frame reader for the sandboxed host's protocol: a port of `decode` and `_check_shape` in the
//! workbench's `sandbox/ipc.py`, so the Rust cage refuses exactly the bodies the Python reader refuses.
//!
//! The host is untrusted, so everything it sends is checked before the app reads it. A body is one JSON
//! object. Each refusal is a sentence that says what is wrong and where, and nothing here runs code or
//! follows a path named in the body.
//!
//! WHY A SCANNER AND NOT `cage::json`. The cage spec reader refuses floats and allows a few kilobytes, while a
//! logits frame carries real numbers and megabytes. This scanner accepts any finite number, keeps integers as
//! their text (Python integers have no width), and applies the frame caps below.
//!
//! CAPS (the same figures as `ipc.py`):
//!   - one frame body: 64 MiB
//!   - nesting: 64 levels (a value at depth 65 is refused, scalars included)
//!   - one string or field name: 4096 characters, except the object's own `text` field, which carries
//!     chat and may hold 400,000
//!   - one list or object: 2,000,000 entries (an object counts its distinct field names)
//!   - one integer literal: 4300 digits, the limit CPython puts on integer conversion
//!
//! DELIBERATE DIFFERENCE. `ipc.py` accepts a lone surrogate escape such as `\ud800`, because Python strings
//! can hold one. A Rust string cannot, so this reader refuses it, as it refuses every other text it cannot
//! hold without loss.

use std::collections::HashSet;

/// The most bytes one frame may carry (`FRAME_MAX_BYTES` in `ipc.py`).
pub const FRAME_MAX_BYTES: usize = 64 * 1024 * 1024;
/// The most deeply a value may nest (`MAX_JSON_DEPTH`).
pub const MAX_JSON_DEPTH: usize = 64;
/// The most characters one string or field name may hold (`MAX_TEXT_CHARS`).
pub const MAX_TEXT_CHARS: usize = 4096;
/// The most characters the object's own `text` field may hold: a chat message or a model's reply.
pub const MAX_LONG_TEXT_CHARS: usize = 400_000;
/// The field of a frame's own object that may hold up to `MAX_LONG_TEXT_CHARS`.
pub const LONG_TEXT_FIELD: &str = "text";
/// The most entries one list or object may hold (`MAX_LIST_ITEMS`).
pub const MAX_LIST_ITEMS: usize = 2_000_000;
/// The most digits one integer literal may carry, the CPython default for converting text to an integer.
pub const MAX_INT_DIGITS: usize = 4300;

/// A value as the scanner read it. Numbers are classed, not valued: the frame gate needs only that a
/// number is finite, and the egress gate needs only whether an integer is a whole number of at least 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node {
    Null,
    Bool(bool),
    /// An integer literal as written, without a fraction or exponent.
    Int(String),
    /// A number with a fraction or an exponent, already checked to be finite.
    Float,
    Str(String),
    Arr(Vec<Node>),
    /// The fields in the order written. A name may repeat; the last one written wins, as in Python.
    Obj(Vec<(String, Node)>),
}

/// Checks one frame body and returns it as text. The body must be UTF-8 and one JSON object within every
/// cap. The returned text parses to the same object Python's `ipc.decode` returns.
pub fn decode_frame(body: &[u8]) -> Result<String, String> {
    if body.len() > FRAME_MAX_BYTES {
        return Err(format!(
            "a frame body is {} bytes, past the {FRAME_MAX_BYTES} byte cap",
            body.len()
        ));
    }
    let text = std::str::from_utf8(body).map_err(|err| {
        format!(
            "a frame body is not readable UTF-8 (at byte {})",
            err.valid_up_to()
        )
    })?;
    match scan(text)? {
        Node::Obj(_) => Ok(text.to_string()),
        _ => Err("a frame body is not a JSON object".to_string()),
    }
}

/// Reads one JSON document into a `Node`, enforcing the caps as it goes. Used by `decode_frame` and
/// by the egress validator.
pub fn scan(text: &str) -> Result<Node, String> {
    let mut scanner = Scanner { text, pos: 0 };
    let node = scanner.value(0)?;
    scanner.skip_space();
    if scanner.pos != text.len() {
        return scanner.fail("unexpected text after the JSON value");
    }
    Ok(node)
}

struct Scanner<'a> {
    text: &'a str,
    pos: usize,
}

impl Scanner<'_> {
    fn bytes(&self) -> &[u8] {
        self.text.as_bytes()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes().get(self.pos).copied()
    }

    fn fail<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("{what} at byte {}", self.pos))
    }

    fn skip_space(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.peek() {
            self.pos += 1;
        }
    }

    fn value(&mut self, depth: usize) -> Result<Node, String> {
        if depth > MAX_JSON_DEPTH {
            return self.fail("a frame body nests deeper than 64 levels");
        }
        self.skip_space();
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Node::Str(self.text_value(MAX_TEXT_CHARS)?)),
            Some(b't') => self.word("true", Node::Bool(true)),
            Some(b'f') => self.word("false", Node::Bool(false)),
            Some(b'n') => self.word("null", Node::Null),
            Some(b'N' | b'I') => self.fail("a frame body carries a number that is not finite"),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => self.fail("an unexpected character"),
            None => self.fail("the JSON ends too early"),
        }
    }

    fn word(&mut self, text: &str, node: Node) -> Result<Node, String> {
        if self.bytes()[self.pos..].starts_with(text.as_bytes()) {
            self.pos += text.len();
            Ok(node)
        } else {
            self.fail("an unknown word")
        }
    }

    fn number(&mut self) -> Result<Node, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => self.skip_digits(),
            _ => return self.fail("a number has no digits"),
        }
        let digit_count = self.pos - digits_start;
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !self.at_digit() {
                return self.fail("a number has no digits after the point");
            }
            self.skip_digits();
            is_float = true;
        }
        if let Some(b'e' | b'E') = self.peek() {
            self.pos += 1;
            if let Some(b'+' | b'-') = self.peek() {
                self.pos += 1;
            }
            if !self.at_digit() {
                return self.fail("an exponent has no digits");
            }
            self.skip_digits();
            is_float = true;
        }
        let token = &self.text[start..self.pos];
        if is_float {
            let value: f64 = token
                .parse()
                .map_err(|_| format!("a number could not be read at byte {start}"))?;
            if !value.is_finite() {
                return Err(format!(
                    "a frame body carries a number that is not finite at byte {start}"
                ));
            }
            return Ok(Node::Float);
        }
        if digit_count > MAX_INT_DIGITS {
            return Err(format!(
                "an integer at byte {start} has {digit_count} digits, past the {MAX_INT_DIGITS} digit limit"
            ));
        }
        Ok(Node::Int(token.to_string()))
    }

    fn at_digit(&self) -> bool {
        matches!(self.peek(), Some(b'0'..=b'9'))
    }

    fn skip_digits(&mut self) {
        while self.at_digit() {
            self.pos += 1;
        }
    }

    /// A string value or field name, refused past `cap` characters.
    fn text_value(&mut self, cap: usize) -> Result<String, String> {
        let start = self.pos;
        let text = self.string()?;
        if text.chars().count() > cap {
            return Err(format!(
                "a frame body holds a string that is too long at byte {start}"
            ));
        }
        Ok(text)
    }

    fn string(&mut self) -> Result<String, String> {
        self.pos += 1;
        let mut out = String::new();
        loop {
            let run_start = self.pos;
            while let Some(byte) = self.peek() {
                if byte == b'"' || byte == b'\\' || byte < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            // The run stops at an ASCII byte, so both ends sit on character boundaries of the source text.
            out.push_str(&self.text[run_start..self.pos]);
            match self.peek() {
                None => return self.fail("a string never ends"),
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.pos += 1;
                    let ch = self.escape()?;
                    out.push(ch);
                }
                Some(_) => return self.fail("a control character inside a string"),
            }
        }
    }

    fn escape(&mut self) -> Result<char, String> {
        let Some(byte) = self.peek() else {
            return self.fail("a string ends in the middle of an escape");
        };
        self.pos += 1;
        let plain = match byte {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => return self.unicode_escape(),
            _ => return self.fail("an unknown escape in a string"),
        };
        Ok(plain)
    }

    fn unicode_escape(&mut self) -> Result<char, String> {
        let first = self.hex4()?;
        if (0xDC00..=0xDFFF).contains(&first) {
            return self.fail("a lone low surrogate escape, which cannot be held as text");
        }
        if !(0xD800..=0xDBFF).contains(&first) {
            return char::from_u32(first)
                .ok_or_else(|| "an invalid escape in a string".to_string());
        }
        if self.bytes().get(self.pos..self.pos + 2) != Some(&b"\\u"[..]) {
            return self.fail("a lone high surrogate escape, which cannot be held as text");
        }
        self.pos += 2;
        let second = self.hex4()?;
        if !(0xDC00..=0xDFFF).contains(&second) {
            return self.fail("a high surrogate escape not followed by a low one");
        }
        let code = 0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00);
        char::from_u32(code).ok_or_else(|| "an invalid escape in a string".to_string())
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let digits = self
            .text
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| format!("a unicode escape is cut short at byte {}", self.pos))?;
        if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return self.fail("a unicode escape has a character that is not hex");
        }
        let value = u32::from_str_radix(digits, 16)
            .map_err(|_| format!("a unicode escape could not be read at byte {}", self.pos))?;
        self.pos += 4;
        Ok(value)
    }

    fn array(&mut self, depth: usize) -> Result<Node, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_space();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Node::Arr(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            if items.len() > MAX_LIST_ITEMS {
                return self.fail("a frame body holds a list past the entry limit");
            }
            self.skip_space();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Node::Arr(items));
                }
                _ => return self.fail("expected a comma or the end of a list"),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Node, String> {
        self.pos += 1;
        let mut fields = Vec::new();
        let mut distinct: Option<HashSet<String>> = None;
        self.skip_space();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Node::Obj(fields));
        }
        loop {
            self.skip_space();
            if self.peek() != Some(b'"') {
                return self.fail("an object field name must be a string");
            }
            let name = self.text_value(MAX_TEXT_CHARS)?;
            self.skip_space();
            if self.peek() != Some(b':') {
                return self.fail("expected a colon after a field name");
            }
            self.pos += 1;
            self.skip_space();
            let value = if depth == 0 && name == LONG_TEXT_FIELD && self.peek() == Some(b'"') {
                Node::Str(self.text_value(MAX_LONG_TEXT_CHARS)?)
            } else {
                self.value(depth + 1)?
            };
            if fields.len() >= MAX_LIST_ITEMS {
                // Past the cap only distinct names count, as they do in the Python dict. The set is built once
                // and then grown one name at a time, so a body of repeated names cannot make this quadratic.
                let names = distinct.get_or_insert_with(|| {
                    fields
                        .iter()
                        .map(|(seen, _)| seen.clone())
                        .collect::<HashSet<String>>()
                });
                names.insert(name.clone());
                if names.len() > MAX_LIST_ITEMS {
                    return self.fail("a frame body holds an object past the field limit");
                }
            }
            fields.push((name, value));
            self.skip_space();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Node::Obj(fields));
                }
                _ => return self.fail("expected a comma or the end of an object"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accepts(text: &str) -> bool {
        decode_frame(text.as_bytes()).is_ok()
    }

    fn refusal(text: &str) -> String {
        match decode_frame(text.as_bytes()) {
            Ok(_) => panic!("the body was accepted, but should be refused: {text}"),
            Err(reason) => reason,
        }
    }

    #[test]
    fn a_plain_object_is_accepted_and_returned_as_written() {
        let body = r#"{"type":"token","ids":[1,2,3],"ok":true,"none":null,"x":-0.5e3}"#;
        assert_eq!(decode_frame(body.as_bytes()), Ok(body.to_string()));
    }

    #[test]
    fn surrounding_whitespace_is_allowed_and_a_second_document_is_not() {
        assert!(accepts(" \t\r\n{\"a\":1} \n"));
        assert!(refusal("{\"a\":1} {\"b\":2}").contains("unexpected text"));
    }

    #[test]
    fn an_empty_body_is_refused() {
        assert!(refusal("").contains("ends too early"));
    }

    #[test]
    fn a_body_that_is_not_an_object_is_refused() {
        assert!(refusal("[1]").contains("not a JSON object"));
        assert!(refusal("\"text\"").contains("not a JSON object"));
        assert!(refusal("3").contains("not a JSON object"));
    }

    #[test]
    fn a_body_that_is_not_utf8_is_refused_with_the_byte() {
        let body = [b'{', b'"', 0xff, b'"', b':', b'1', b'}'];
        let reason = decode_frame(&body).err().unwrap_or_default();
        assert!(
            reason.contains("not readable UTF-8 (at byte 2)"),
            "{reason}"
        );
    }

    #[test]
    fn a_body_over_the_byte_cap_is_refused_before_it_is_read() {
        let body = vec![b' '; FRAME_MAX_BYTES + 1];
        assert!(decode_frame(&body)
            .err()
            .unwrap_or_default()
            .contains("byte cap"));
    }

    #[test]
    fn a_body_exactly_at_the_byte_cap_is_read_not_refused_for_size() {
        let mut body = b"{\"a\":1}".to_vec();
        body.resize(FRAME_MAX_BYTES, b' ');
        assert_eq!(body.len(), FRAME_MAX_BYTES);
        assert!(decode_frame(&body).is_ok());
    }

    #[test]
    fn a_byte_order_mark_is_refused() {
        assert!(refusal("\u{feff}{}").contains("unexpected character"));
    }

    #[test]
    fn truncated_bodies_are_refused_at_every_cut_point() {
        let full = r#"{"a":[1,"two",{"b":null}],"c":-3.25}"#;
        for cut in 0..full.len() {
            assert!(!accepts(&full[..cut]), "a cut at {cut} was accepted");
        }
        assert!(accepts(full));
    }

    #[test]
    fn non_finite_constants_are_refused_by_name() {
        for body in [r#"{"a":NaN}"#, r#"{"a":Infinity}"#, r#"{"a":-Infinity}"#] {
            assert!(!accepts(body), "{body} was accepted");
        }
        assert!(refusal(r#"{"a":NaN}"#).contains("not finite"));
    }

    #[test]
    fn a_float_that_overflows_to_infinity_is_refused() {
        assert!(refusal(r#"{"a":1e400}"#).contains("not finite"));
        assert!(refusal(r#"{"a":1.5e}"#).contains("exponent has no digits"));
        assert!(accepts(r#"{"a":1.7976931348623157e308}"#));
    }

    #[test]
    fn integers_at_the_digit_limit_are_read_and_one_more_is_refused() {
        let at_limit = format!("{{\"n\":{}}}", "9".repeat(MAX_INT_DIGITS));
        assert!(accepts(&at_limit));
        let over = format!("{{\"n\":{}}}", "9".repeat(MAX_INT_DIGITS + 1));
        assert!(refusal(&over).contains("digit limit"));
    }

    #[test]
    fn number_grammar_matches_json_and_refuses_leading_zeros_and_bare_signs() {
        assert!(accepts(r#"{"a":0}"#));
        assert!(accepts(r#"{"a":-0}"#));
        assert!(accepts(r#"{"a":0.0}"#));
        assert!(accepts(r#"{"a":10E+2}"#));
        assert!(!accepts(r#"{"a":01}"#));
        assert!(!accepts(r#"{"a":-}"#));
        assert!(!accepts(r#"{"a":1.}"#));
        assert!(!accepts(r#"{"a":.5}"#));
        assert!(!accepts(r#"{"a":1e}"#));
        assert!(!accepts(r#"{"a":1e+}"#));
    }

    #[test]
    fn control_characters_inside_a_string_are_refused() {
        assert!(refusal("{\"a\":\"line\nbreak\"}").contains("control character"));
        assert!(refusal("{\"a\":\"tab\there\"}").contains("control character"));
    }

    #[test]
    fn every_standard_escape_is_read() {
        let body = r#"{"a":"\" \\ \/ \b \f \n \r \t é 😀"}"#;
        assert!(accepts(body));
        let parsed = scan(body);
        assert!(parsed.is_ok());
    }

    #[test]
    fn unknown_escapes_and_short_or_non_hex_unicode_escapes_are_refused() {
        assert!(refusal(r#"{"a":"\x41"}"#).contains("unknown escape"));
        assert!(refusal(r#"{"a":"\u12"}"#).contains("not hex"));
        assert!(refusal(r#"{"a":"\u1"#).contains("cut short"));
        assert!(refusal(r#"{"a":"\u12zz"}"#).contains("not hex"));
        assert!(refusal(r#"{"a":"\"#).contains("ends in the middle of an escape"));
    }

    #[test]
    fn a_lone_surrogate_escape_is_refused_because_text_cannot_hold_it() {
        assert!(refusal(r#"{"a":"\ud800"}"#).contains("lone high surrogate"));
        assert!(refusal(r#"{"a":"\udc00"}"#).contains("lone low surrogate"));
        assert!(refusal(r#"{"a":"\ud800A"}"#).contains("lone high surrogate"));
        assert!(refusal(r#"{"a":"\ud800\u0041"}"#).contains("not followed by a low one"));
        assert!(refusal(r#"{"a":"\ud800x"}"#).contains("lone high surrogate"));
    }

    #[test]
    fn a_string_that_never_ends_is_refused() {
        assert!(refusal(r#"{"a":"open"#).contains("never ends"));
    }

    #[test]
    fn a_string_of_exactly_the_character_cap_is_read_and_one_more_is_refused() {
        let at_cap = format!("{{\"a\":\"{}\"}}", "x".repeat(MAX_TEXT_CHARS));
        assert!(accepts(&at_cap));
        let over = format!("{{\"a\":\"{}\"}}", "x".repeat(MAX_TEXT_CHARS + 1));
        assert!(refusal(&over).contains("string that is too long"));
    }

    #[test]
    fn the_character_cap_counts_characters_not_bytes() {
        let at_cap = format!("{{\"a\":\"{}\"}}", "é".repeat(MAX_TEXT_CHARS));
        assert!(accepts(&at_cap));
    }

    #[test]
    fn the_objects_own_text_field_holds_a_long_reply_up_to_its_own_cap() {
        let body = |length: usize| format!("{{\"text\": \"{}\"}}", "é".repeat(length));
        assert!(accepts(&body(MAX_TEXT_CHARS + 1)));
        assert!(accepts(&body(MAX_LONG_TEXT_CHARS)));
        assert!(refusal(&body(MAX_LONG_TEXT_CHARS + 1)).contains("string that is too long"));
        assert!(accepts(r#"{"text":7}"#));
    }

    #[test]
    fn no_other_string_gets_the_long_cap() {
        let long = "x".repeat(MAX_TEXT_CHARS + 1);
        for body in [
            format!("{{\"reason\":\"{long}\"}}"),
            format!("{{\"a\":{{\"text\":\"{long}\"}}}}"),
            format!("{{\"a\":[{{\"text\":\"{long}\"}}]}}"),
            format!("{{\"text\":[\"{long}\"]}}"),
        ] {
            assert!(refusal(&body).contains("string that is too long"));
        }
    }

    #[test]
    fn a_field_name_past_the_character_cap_is_refused() {
        let over = format!("{{\"{}\":1}}", "k".repeat(MAX_TEXT_CHARS + 1));
        assert!(refusal(&over).contains("string that is too long"));
    }

    #[test]
    fn a_field_name_must_be_a_string_and_must_be_followed_by_a_colon() {
        assert!(refusal("{1:2}").contains("must be a string"));
        assert!(refusal("{\"a\" 1}").contains("expected a colon"));
    }

    #[test]
    fn an_object_or_list_missing_its_separator_or_closer_is_refused() {
        assert!(refusal(r#"{"a":1 "b":2}"#).contains("comma or the end of an object"));
        assert!(refusal(r#"{"a":[1 2]}"#).contains("comma or the end of a list"));
        assert!(refusal(r#"{"a":[1,]}"#).contains("unexpected character"));
        assert!(refusal(r#"{"a":{,}}"#).contains("must be a string"));
    }

    #[test]
    fn an_unknown_word_is_refused() {
        assert!(refusal(r#"{"a":tru}"#).contains("unknown word"));
        assert!(refusal(r#"{"a":nul}"#).contains("unknown word"));
        assert!(refusal(r#"{"a":falsy}"#).contains("unknown word"));
    }

    #[test]
    fn nesting_at_the_depth_cap_is_read_and_one_level_more_is_refused() {
        let nest =
            |levels: usize| format!("{{\"a\":{}0{}}}", "[".repeat(levels), "]".repeat(levels));
        // The root object is depth 0, so a scalar inside 63 arrays sits at depth 64, the last allowed level.
        assert!(accepts(&nest(63)));
        assert!(refusal(&nest(64)).contains("nests deeper than 64"));
    }

    #[test]
    fn deep_nesting_is_refused_without_recursing_past_the_cap() {
        let body = format!("{{\"a\":{}0{}}}", "[".repeat(100_000), "]".repeat(100_000));
        assert!(refusal(&body).contains("nests deeper than 64"));
    }

    #[test]
    fn a_list_at_the_entry_cap_is_read_and_one_more_is_refused() {
        let at_cap = format!("{{\"a\":[{}]}}", vec!["0"; MAX_LIST_ITEMS].join(","));
        assert!(accepts(&at_cap));
        let over = format!("{{\"a\":[{}]}}", vec!["0"; MAX_LIST_ITEMS + 1].join(","));
        assert!(refusal(&over).contains("list past the entry limit"));
    }

    #[test]
    fn an_object_counts_distinct_names_so_repeats_do_not_count_twice() {
        let repeated = format!(
            "{{{}}}",
            (0..=MAX_LIST_ITEMS)
                .map(|_| "\"k\":0")
                .collect::<Vec<_>>()
                .join(",")
        );
        assert!(accepts(&repeated));
        let distinct = format!(
            "{{{}}}",
            (0..=MAX_LIST_ITEMS)
                .map(|i| format!("\"k{i}\":0"))
                .collect::<Vec<_>>()
                .join(",")
        );
        assert!(refusal(&distinct).contains("field limit"));
    }

    #[test]
    fn the_reader_is_strict_about_the_scalars_inside_a_list() {
        assert!(refusal(r#"{"a":[NaN]}"#).contains("not finite"));
        assert!(refusal(r#"{"a":[@]}"#).contains("unexpected character"));
    }

    #[test]
    fn scan_reads_each_kind_of_node() {
        assert_eq!(scan("null"), Ok(Node::Null));
        assert_eq!(scan("true"), Ok(Node::Bool(true)));
        assert_eq!(scan("-7"), Ok(Node::Int("-7".to_string())));
        assert_eq!(scan("2.5"), Ok(Node::Float));
        assert_eq!(scan("\"s\""), Ok(Node::Str("s".to_string())));
        assert_eq!(scan("[]"), Ok(Node::Arr(Vec::new())));
        assert_eq!(scan("{}"), Ok(Node::Obj(Vec::new())));
    }

    #[test]
    fn a_surrogate_pair_is_joined_into_one_character() {
        assert_eq!(scan(r#""😀""#), Ok(Node::Str("\u{1f600}".to_string())));
    }
}
