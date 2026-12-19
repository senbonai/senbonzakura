// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Decoders that give the same answers as the Python functions the scanner depends on:
//! `codecs.escape_decode`, `int()`, `float()`, the `raw-unicode-escape` codec, and UTF-8 with
//! `surrogatepass`. A hostile byte string has to decode the same way on both sides, or the two
//! scanners disagree about which names a pickle imports.

/// The input is something the Python function would refuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Malformed;

const ASCII_SPACE: &[u8] = b" \t\n\r\x0b\x0c";

fn trim_ascii(raw: &[u8]) -> &[u8] {
    let start = raw
        .iter()
        .position(|b| !ASCII_SPACE.contains(b))
        .unwrap_or(raw.len());
    let end = raw
        .iter()
        .rposition(|b| !ASCII_SPACE.contains(b))
        .map_or(start, |last| last + 1);
    &raw[start..end]
}

fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// `codecs.escape_decode`: the backslash escapes of a repr-style byte string. An unknown escape
/// keeps its backslash, as Python does; a malformed `\x` or a trailing backslash is refused.
pub fn escape_decode(raw: &[u8]) -> Result<Vec<u8>, Malformed> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let b = raw[i];
        i += 1;
        if b != b'\\' {
            out.push(b);
            continue;
        }
        let &c = raw.get(i).ok_or(Malformed)?;
        i += 1;
        match c {
            b'\n' => {}
            b'\\' | b'\'' | b'"' => out.push(c),
            b'a' => out.push(0x07),
            b'b' => out.push(0x08),
            b'f' => out.push(0x0c),
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b't' => out.push(b'\t'),
            b'v' => out.push(0x0b),
            b'0'..=b'7' => {
                let mut value = u32::from(c - b'0');
                for _ in 0..2 {
                    match raw.get(i) {
                        Some(&d @ b'0'..=b'7') => {
                            value = value * 8 + u32::from(d - b'0');
                            i += 1;
                        }
                        _ => break,
                    }
                }
                out.push((value & 0xFF) as u8);
            }
            b'x' => {
                let high = raw.get(i).copied().and_then(hex_digit).ok_or(Malformed)?;
                let low = raw
                    .get(i + 1)
                    .copied()
                    .and_then(hex_digit)
                    .ok_or(Malformed)?;
                out.push(high * 16 + low);
                i += 2;
            }
            other => {
                out.push(b'\\');
                out.push(other);
            }
        }
    }
    Ok(out)
}

/// The canonical decimal text of `int(raw)`: no sign on zero, no leading zeros. Underscores are
/// accepted only singly and only between digits, as Python accepts them.
pub fn python_int(raw: &[u8]) -> Option<String> {
    let s = trim_ascii(raw);
    let (negative, body) = match s.first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let digits = strict_digits(body)?;
    let trimmed = digits.trim_start_matches('0');
    if trimmed.is_empty() {
        return Some("0".to_string());
    }
    Some(if negative {
        format!("-{trimmed}")
    } else {
        trimmed.to_string()
    })
}

fn strict_digits(body: &[u8]) -> Option<String> {
    if body.is_empty() || body[0] == b'_' || body[body.len() - 1] == b'_' {
        return None;
    }
    let mut out = String::with_capacity(body.len());
    let mut after_underscore = false;
    for &b in body {
        match b {
            b'0'..=b'9' => {
                out.push(char::from(b));
                after_underscore = false;
            }
            b'_' if !after_underscore => after_underscore = true,
            _ => return None,
        }
    }
    Some(out)
}

/// True when `float(raw)` accepts the byte string. The value itself is never needed, only the
/// verdict, because a float operand cannot name an import.
pub fn python_float_ok(raw: &[u8]) -> bool {
    let s = trim_ascii(raw);
    let body = match s.first() {
        Some(b'+') | Some(b'-') => &s[1..],
        _ => s,
    };
    let lower = body.to_ascii_lowercase();
    if matches!(lower.as_slice(), b"inf" | b"infinity" | b"nan") {
        return true;
    }
    let mut i = 0;
    let Some(int_digits) = float_digits(body, &mut i) else {
        return false;
    };
    let mut frac_digits = 0;
    if body.get(i) == Some(&b'.') {
        i += 1;
        let Some(n) = float_digits(body, &mut i) else {
            return false;
        };
        frac_digits = n;
    }
    if int_digits + frac_digits == 0 {
        return false;
    }
    if matches!(body.get(i), Some(b'e') | Some(b'E')) {
        i += 1;
        if matches!(body.get(i), Some(b'+') | Some(b'-')) {
            i += 1;
        }
        match float_digits(body, &mut i) {
            Some(n) if n > 0 => {}
            _ => return false,
        }
    }
    i == body.len()
}

/// Reads a run of digits with single underscores between them. `None` when an underscore sits
/// where Python would refuse it.
fn float_digits(body: &[u8], i: &mut usize) -> Option<usize> {
    let mut count = 0;
    while let Some(&b) = body.get(*i) {
        if b.is_ascii_digit() {
            count += 1;
            *i += 1;
        } else if b == b'_' && count > 0 && body.get(*i + 1).is_some_and(u8::is_ascii_digit) {
            *i += 1;
        } else {
            break;
        }
    }
    if body.get(*i) == Some(&b'_') {
        return None;
    }
    Some(count)
}

/// `bytes.decode('raw-unicode-escape')`: `\uXXXX` and `\UXXXXXXXX` escapes, every other byte read
/// as Latin-1. A lone surrogate is kept by Python; here it becomes U+FFFD.
pub fn raw_unicode_escape(raw: &[u8]) -> Result<String, Malformed> {
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'\\' {
            let width = match raw.get(i + 1) {
                Some(b'u') => 4,
                Some(b'U') => 8,
                _ => 0,
            };
            if width > 0 {
                let digits = raw.get(i + 2..i + 2 + width).ok_or(Malformed)?;
                let value = hex_value(digits)?;
                out.push(code_point(value)?);
                i += 2 + width;
                continue;
            }
        }
        out.push(char::from(raw[i]));
        i += 1;
    }
    Ok(out)
}

fn hex_value(digits: &[u8]) -> Result<u64, Malformed> {
    digits.iter().try_fold(0u64, |acc, &d| {
        let nibble = hex_digit(d).ok_or(Malformed)?;
        Ok(acc * 16 + u64::from(nibble))
    })
}

fn code_point(value: u64) -> Result<char, Malformed> {
    if value > 0x10_FFFF {
        return Err(Malformed);
    }
    if (0xD800..=0xDFFF).contains(&value) {
        return Ok('\u{FFFD}');
    }
    char::from_u32(value as u32).ok_or(Malformed)
}

/// UTF-8 with `surrogatepass`: the three-byte encoding of a surrogate is accepted (and kept as
/// U+FFFD here); every other malformed sequence is refused.
pub fn utf8_surrogatepass(raw: &[u8]) -> Result<String, Malformed> {
    let mut cleaned = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let is_surrogate = raw[i] == 0xED
            && raw.get(i + 1).is_some_and(|&b| (0xA0..=0xBF).contains(&b))
            && raw.get(i + 2).is_some_and(|&b| (0x80..=0xBF).contains(&b));
        if is_surrogate {
            cleaned.extend_from_slice("\u{FFFD}".as_bytes());
            i += 3;
        } else {
            cleaned.push(raw[i]);
            i += 1;
        }
    }
    String::from_utf8(cleaned).map_err(|_| Malformed)
}

/// Strict UTF-8, the `bytes.decode('utf-8')` of Python.
pub fn utf8_strict(raw: &[u8]) -> Result<String, Malformed> {
    std::str::from_utf8(raw)
        .map(str::to_owned)
        .map_err(|_| Malformed)
}

/// Latin-1 is a byte-for-byte map onto the first 256 code points, so it cannot fail.
pub fn latin1(raw: &[u8]) -> String {
    raw.iter().map(|&b| char::from(b)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_decode_reads_the_known_escapes() {
        assert_eq!(escape_decode(br"\x41\101\n\\").unwrap(), b"AA\n\\".to_vec());
    }

    #[test]
    fn escape_decode_keeps_an_unknown_escape_with_its_backslash() {
        assert_eq!(escape_decode(br"\q").unwrap(), br"\q".to_vec());
    }

    #[test]
    fn escape_decode_refuses_a_trailing_backslash_and_a_bad_hex_escape() {
        assert_eq!(escape_decode(br"abc\"), Err(Malformed));
        assert_eq!(escape_decode(br"\x4"), Err(Malformed));
        assert_eq!(escape_decode(br"\xzz"), Err(Malformed));
    }

    #[test]
    fn escape_decode_truncates_an_octal_value_to_a_byte() {
        assert_eq!(escape_decode(br"\777").unwrap(), vec![0xFF]);
    }

    #[test]
    fn python_int_matches_int_on_bytes() {
        assert_eq!(python_int(b" 12 ").as_deref(), Some("12"));
        assert_eq!(python_int(b"1_000").as_deref(), Some("1000"));
        assert_eq!(python_int(b"-0").as_deref(), Some("0"));
        assert_eq!(python_int(b"+5").as_deref(), Some("5"));
        assert_eq!(python_int(b"007").as_deref(), Some("7"));
        assert_eq!(python_int(b"1__0"), None);
        assert_eq!(python_int(b"_1"), None);
        assert_eq!(python_int(b"1_"), None);
        assert_eq!(python_int(b""), None);
        assert_eq!(python_int(b"1L"), None);
    }

    #[test]
    fn python_float_accepts_what_float_accepts() {
        for ok in [
            &b"1e5"[..],
            b"1_0.5",
            b"-.5",
            b"inf",
            b"NaN",
            b" 2. ",
            b"3E-2",
        ] {
            assert!(python_float_ok(ok), "{:?}", String::from_utf8_lossy(ok));
        }
        for bad in [&b"."[..], b"e5", b"1.5x", b"1e", b"1._5", b"1_.5", b""] {
            assert!(!python_float_ok(bad), "{:?}", String::from_utf8_lossy(bad));
        }
    }

    #[test]
    fn raw_unicode_escape_reads_u_escapes_and_latin1() {
        assert_eq!(raw_unicode_escape(b"A\xe9").unwrap(), "A\u{e9}");
        assert_eq!(raw_unicode_escape(br"\xe9").unwrap(), "\\xe9");
        assert_eq!(raw_unicode_escape(br"\u41"), Err(Malformed));
        assert_eq!(raw_unicode_escape(br"\U00110000"), Err(Malformed));
        assert_eq!(raw_unicode_escape(br"\d800").unwrap(), "\\d800");
    }

    #[test]
    fn utf8_surrogatepass_takes_a_surrogate_and_refuses_the_rest() {
        assert_eq!(utf8_surrogatepass(b"\xed\xa0\x80").unwrap(), "\u{FFFD}");
        assert_eq!(utf8_surrogatepass(b"ok").unwrap(), "ok");
        assert_eq!(utf8_surrogatepass(b"\xff"), Err(Malformed));
        assert_eq!(utf8_surrogatepass(b"\xc3\xed\xa0\x80"), Err(Malformed));
    }

    #[test]
    fn utf8_strict_refuses_a_surrogate() {
        assert_eq!(utf8_strict(b"\xed\xa0\x80"), Err(Malformed));
        assert_eq!(utf8_strict("é".as_bytes()).unwrap(), "é");
    }

    #[test]
    fn trim_handles_all_whitespace_and_empty_input() {
        assert_eq!(trim_ascii(b"  "), b"");
        assert_eq!(trim_ascii(b""), b"");
        assert_eq!(trim_ascii(b" a "), b"a");
    }
}
