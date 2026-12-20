// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! A small JSON reader with hard limits, for the package index responses and the holds file.
//!
//! The xtask crate has no dependencies by rule (see its Cargo.toml), so this is hand written. It is
//! deliberately strict: a duplicate key, a trailing byte, a lone surrogate or a control character
//! inside a string is an error, because a reader that guesses at those is a reader that can be
//! made to disagree with the index it is reading.
//!
//! Limits: the input is capped in bytes and the nesting is capped in depth. Both are enforced while
//! parsing, so a hostile or broken response cannot make the reader allocate without bound.

/// The largest input the reader will look at. The PyPI project page for a large package is a few
/// megabytes; this leaves room and still refuses an endless response.
pub const MAX_BYTES: usize = 32 * 1024 * 1024;

/// The deepest nesting the reader will follow. The real documents nest about six levels.
pub const MAX_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// The number as written. Kept as text because nothing here does arithmetic on it.
    Number(String),
    Str(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

impl Value {
    /// The value under `key`, if this is an object that has it.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Object(pairs) => Some(pairs),
            _ => None,
        }
    }
}

/// Parses a whole document with the default limits.
pub fn parse(text: &str) -> Result<Value, String> {
    parse_with_limits(text, MAX_BYTES, MAX_DEPTH)
}

/// Parses a whole document, refusing anything over `max_bytes` or nested deeper than `max_depth`.
pub fn parse_with_limits(text: &str, max_bytes: usize, max_depth: usize) -> Result<Value, String> {
    if text.len() > max_bytes {
        return Err(format!(
            "document is {} bytes, over the {max_bytes} byte limit",
            text.len()
        ));
    }
    let mut p = Parser {
        s: text.as_bytes(),
        pos: 0,
        max_depth,
    };
    p.skip_ws();
    let value = p.value(0)?;
    p.skip_ws();
    if p.pos != p.s.len() {
        return Err(p.err("unexpected text after the document"));
    }
    Ok(value)
}

struct Parser<'a> {
    s: &'a [u8],
    pos: usize,
    max_depth: usize,
}

impl Parser<'_> {
    fn err(&self, what: &str) -> String {
        format!("invalid JSON at byte {}: {what}", self.pos)
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err(&format!("expected '{}'", byte as char)))
        }
    }

    fn value(&mut self, depth: usize) -> Result<Value, String> {
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(Value::Str),
            Some(b't') => self.literal(b"true", Value::Bool(true)),
            Some(b'f') => self.literal(b"false", Value::Bool(false)),
            Some(b'n') => self.literal(b"null", Value::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => Err(self.err("unexpected character")),
            None => Err(self.err("document ends early")),
        }
    }

    fn enter(&self, depth: usize) -> Result<usize, String> {
        if depth + 1 > self.max_depth {
            return Err(self.err(&format!(
                "nesting is deeper than the {} level limit",
                self.max_depth
            )));
        }
        Ok(depth + 1)
    }

    fn literal(&mut self, word: &[u8], value: Value) -> Result<Value, String> {
        if self.s[self.pos..].starts_with(word) {
            self.pos += word.len();
            Ok(value)
        } else {
            Err(self.err("unknown literal"))
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value, String> {
        let depth = self.enter(depth)?;
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']'")),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, String> {
        let depth = self.enter(depth)?;
        self.expect(b'{')?;
        let mut pairs: Vec<(String, Value)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(pairs));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected a string key"));
            }
            let key = self.string()?;
            if pairs.iter().any(|(k, _)| *k == key) {
                return Err(self.err(&format!("duplicate key {key:?}")));
            }
            self.skip_ws();
            self.expect(b':')?;
            self.skip_ws();
            let value = self.value(depth)?;
            pairs.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Object(pairs));
                }
                _ => return Err(self.err("expected ',' or '}'")),
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(b) = self.peek() else {
                return Err(self.err("string is never closed"));
            };
            self.pos += 1;
            match b {
                b'"' => break,
                b'\\' => self.escape(&mut out)?,
                0..=0x1f => return Err(self.err("control character inside a string")),
                _ => out.push(b),
            }
        }
        // Only whole UTF-8 sequences were copied, and the input is valid UTF-8, so this holds.
        String::from_utf8(out).map_err(|_| self.err("string is not valid UTF-8"))
    }

    fn escape(&mut self, out: &mut Vec<u8>) -> Result<(), String> {
        let Some(b) = self.peek() else {
            return Err(self.err("escape at the end of the document"));
        };
        self.pos += 1;
        let plain = match b {
            b'"' => b'"',
            b'\\' => b'\\',
            b'/' => b'/',
            b'b' => 0x08,
            b'f' => 0x0c,
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'u' => {
                let code = self.hex4()?;
                let scalar = if (0xd800..0xdc00).contains(&code) {
                    if self.s[self.pos..].starts_with(b"\\u") {
                        self.pos += 2;
                        let low = self.hex4()?;
                        if !(0xdc00..0xe000).contains(&low) {
                            return Err(self.err("high surrogate not followed by a low one"));
                        }
                        0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00)
                    } else {
                        return Err(self.err("lone high surrogate"));
                    }
                } else if (0xdc00..0xe000).contains(&code) {
                    return Err(self.err("lone low surrogate"));
                } else {
                    code
                };
                let ch = char::from_u32(scalar).ok_or_else(|| self.err("invalid code point"))?;
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                return Ok(());
            }
            _ => return Err(self.err("unknown escape")),
        };
        out.push(plain);
        Ok(())
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let digits = self
            .s
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| self.err("\\u escape cut short"))?;
        let mut code = 0u32;
        for &d in digits {
            let v = match d {
                b'0'..=b'9' => d - b'0',
                b'a'..=b'f' => d - b'a' + 10,
                b'A'..=b'F' => d - b'A' + 10,
                _ => return Err(self.err("\\u escape is not four hex digits")),
            };
            code = code * 16 + u32::from(v);
        }
        self.pos += 4;
        Ok(code)
    }

    fn number(&mut self) -> Result<Value, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => self.digits(),
            _ => return Err(self.err("number has no digits")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("number has no digits after the point"));
            }
            self.digits();
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("exponent has no digits"));
            }
            self.digits();
        }
        // The bytes are ASCII digits, signs, a point and an exponent marker, so this is valid UTF-8.
        let text = String::from_utf8_lossy(&self.s[start..self.pos]).into_owned();
        Ok(Value::Number(text))
    }

    fn digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obj(pairs: Vec<(&str, Value)>) -> Value {
        Value::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    #[test]
    fn reads_every_kind_of_value() {
        let v = parse(r#" {"a": [1, -2.5e+3, true, false, null], "b": {"c": "d"}} "#).unwrap();
        assert_eq!(
            v.get("a"),
            Some(&Value::Array(vec![
                Value::Number("1".into()),
                Value::Number("-2.5e+3".into()),
                Value::Bool(true),
                Value::Bool(false),
                Value::Null,
            ]))
        );
        assert_eq!(
            v.get("b").and_then(|b| b.get("c")).and_then(Value::as_str),
            Some("d")
        );
    }

    #[test]
    fn empty_containers_parse() {
        assert_eq!(parse("[]").unwrap(), Value::Array(vec![]));
        assert_eq!(parse("{}").unwrap(), Value::Object(vec![]));
        assert_eq!(parse("[ ]").unwrap(), Value::Array(vec![]));
        assert_eq!(parse("{ }").unwrap(), Value::Object(vec![]));
    }

    #[test]
    fn string_escapes_decode() {
        let v = parse(r#""a\"b\\c\/d\n\t\r\b\f""#).unwrap();
        assert_eq!(v.as_str(), Some("a\"b\\c/d\n\t\r\u{8}\u{c}"));
    }

    #[test]
    fn unicode_escapes_and_surrogate_pairs_decode() {
        assert_eq!(parse(r#""é""#).unwrap().as_str(), Some("é"));
        assert_eq!(parse(r#""😀""#).unwrap().as_str(), Some("😀"));
        assert_eq!(parse("\"é direct\"").unwrap().as_str(), Some("é direct"));
    }

    #[test]
    fn broken_unicode_escapes_are_refused() {
        assert!(parse(r#""\ud83d""#).is_err(), "lone high surrogate");
        assert!(parse(r#""\ude00""#).is_err(), "lone low surrogate");
        assert!(
            parse(r#""\ud83dA""#).is_err(),
            "high surrogate then not a low one"
        );
        assert!(parse(r#""\u12""#).is_err(), "cut short");
        assert!(parse(r#""\u12zz""#).is_err(), "not hex");
        assert!(parse(r#""\ud83d\u""#).is_err(), "second escape cut short");
    }

    #[test]
    fn malformed_documents_are_refused_with_a_position() {
        for text in [
            "",
            "{",
            "[1,",
            "[1 2]",
            "{\"a\" 1}",
            "{\"a\":1,}",
            "{1:2}",
            "{\"a\":1 \"b\":2}",
            "tru",
            "nul",
            "\"unterminated",
            "\"bad \u{1} control\"",
            "\"bad \\q escape\"",
            "\"trailing \\",
            "-",
            "01",
            "1.",
            "1e",
            "1.5.5",
            "[1] x",
            "{\"a\":1} {}",
            "@",
        ] {
            let err = parse(text).unwrap_err();
            assert!(
                err.contains("byte"),
                "{text:?} error had no position: {err}"
            );
        }
    }

    #[test]
    fn duplicate_keys_are_refused() {
        let err = parse(r#"{"a":1,"a":2}"#).unwrap_err();
        assert!(err.contains("duplicate key"), "{err}");
    }

    #[test]
    fn oversized_input_is_refused_before_parsing() {
        let err = parse_with_limits("[1,2,3]", 4, MAX_DEPTH).unwrap_err();
        assert!(err.contains("byte limit"), "{err}");
        assert!(parse_with_limits("[1,2,3]", 7, MAX_DEPTH).is_ok());
    }

    #[test]
    fn nesting_is_capped_at_the_depth_limit() {
        let ok = format!("{}{}", "[".repeat(3), "]".repeat(3));
        assert!(parse_with_limits(&ok, MAX_BYTES, 3).is_ok());
        let deep = format!("{}{}", "[".repeat(4), "]".repeat(4));
        let err = parse_with_limits(&deep, MAX_BYTES, 3).unwrap_err();
        assert!(err.contains("nesting"), "{err}");
        let deep_obj = format!("{}1{}", "{\"k\":".repeat(4), "}".repeat(4));
        assert!(parse_with_limits(&deep_obj, MAX_BYTES, 3).is_err());
    }

    #[test]
    fn accessors_answer_none_for_the_wrong_kind() {
        let v = obj(vec![("k", Value::Bool(true))]);
        assert_eq!(v.as_str(), None);
        assert_eq!(v.as_array(), None);
        assert_eq!(Value::Null.get("k"), None);
        assert_eq!(v.get("k").and_then(Value::as_bool), Some(true));
        assert_eq!(v.get("missing"), None);
        assert_eq!(Value::Array(vec![]).as_array(), Some(&[][..]));
        assert_eq!(v.as_object().map(<[_]>::len), Some(1));
        assert_eq!(Value::Null.as_bool(), None);
        assert_eq!(Value::Null.as_object(), None);
    }
}
