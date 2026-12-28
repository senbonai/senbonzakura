// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! `json.dumps(value, indent=2)` as CPython writes it: two-space indentation, `", "`-free item separators
//! (`,` then a newline), `": "` after keys, every non-ASCII character escaped, and floats in Python's
//! `repr` form. The result file is compared byte for byte by the parity tests, so each rule is here on
//! purpose.

/// A JSON value, with numbers kept as the text Python printed for them, so an integer of any size is
/// written as Python writes it.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// An integer, already in Python's decimal text.
    Int(String),
    Float(f64),
    Str(String),
    Array(Vec<Value>),
    /// Keys in insertion order, as the Python dict held them.
    Object(Vec<(String, Value)>),
}

/// The result as text, the same as `json.dumps(value, indent=2)`.
pub fn dumps_indent2(value: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, value, 0);
    out
}

fn write_value(out: &mut String, value: &Value, level: usize) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(text) => out.push_str(text),
        Value::Float(x) => out.push_str(&float_json(*x)),
        Value::Str(s) => out.push_str(&string_json(s)),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                separator(out, i, level + 1);
                write_value(out, item, level + 1);
            }
            close(out, ']', level);
        }
        Value::Object(pairs) => {
            if pairs.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (key, item)) in pairs.iter().enumerate() {
                separator(out, i, level + 1);
                out.push_str(&string_json(key));
                out.push_str(": ");
                write_value(out, item, level + 1);
            }
            close(out, '}', level);
        }
    }
}

fn separator(out: &mut String, index: usize, level: usize) {
    if index > 0 {
        out.push(',');
    }
    out.push('\n');
    out.push_str(&"  ".repeat(level));
}

fn close(out: &mut String, bracket: char, level: usize) {
    out.push('\n');
    out.push_str(&"  ".repeat(level));
    out.push(bracket);
}

/// `json.dumps` of a float: `NaN` and the infinities as JSON's extension words, otherwise `repr`.
pub fn float_json(x: f64) -> String {
    if x.is_nan() {
        "NaN".to_string()
    } else if x == f64::INFINITY {
        "Infinity".to_string()
    } else if x == f64::NEG_INFINITY {
        "-Infinity".to_string()
    } else {
        float_repr(x)
    }
}

/// CPython's `repr(float)`: the shortest text that reads back as the same double. Fixed notation when the
/// decimal point falls between 10^-4 and 10^16, exponent notation (with at least two exponent digits)
/// otherwise, and a `.0` on integral fixed values.
pub fn float_repr(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let sign = if x < 0.0 { "-" } else { "" };
    // `{:e}` gives the shortest round-tripping digits, as `d.ddde<exp>`.
    let sci = format!("{:e}", x.abs());
    let (mantissa, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let exp: i32 = exp.parse().unwrap_or(0);
    let decpt = exp + 1;
    let n = digits.len() as i32;
    if decpt > -4 && decpt <= 16 {
        let body = if decpt <= 0 {
            format!("0.{}{digits}", "0".repeat((-decpt) as usize))
        } else if decpt >= n {
            format!("{digits}{}.0", "0".repeat((decpt - n) as usize))
        } else {
            format!(
                "{}.{}",
                &digits[..decpt as usize],
                &digits[decpt as usize..]
            )
        };
        format!("{sign}{body}")
    } else {
        let (first, rest) = digits.split_at(1);
        let frac = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let exp_sign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{first}{frac}e{exp_sign}{:02}", exp.abs())
    }
}

/// `json.dumps` of a string with `ensure_ascii` on: the JSON escapes, and every character outside printable
/// ASCII as `\uXXXX` (with a surrogate pair above U+FFFF).
pub fn string_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
    out
}
