// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! String helpers that behave as the Python `os.path` and `str` methods they replace.
//!
//! The link rule decides on path text the way the Python module did: `dirname`, `basename` and `join`
//! follow `posixpath` or `ntpath` depending on the platform, and the record check splits and strips a
//! line the way `str.splitlines` and `str.strip` do. A Rust `Path` would normalise some of these
//! differently (trailing separators, `.` components, what counts as a line break), and the parity
//! goldens pin the Python answers, so the helpers reproduce the Python rules rather than the Rust ones.

/// True for a character that separates path parts on this platform.
pub fn is_sep(c: char, windows: bool) -> bool {
    c == '/' || (windows && c == '\\')
}

/// The separator `os.sep` names on this platform.
pub fn sep(windows: bool) -> char {
    if windows {
        '\\'
    } else {
        '/'
    }
}

/// `os.path.basename`: the text after the last separator.
pub fn basename(path: &str, windows: bool) -> &str {
    match path.rfind(|c| is_sep(c, windows)) {
        Some(i) => &path[i + 1..],
        None => path,
    }
}

/// `os.path.dirname`: the text before the last separator, with trailing separators removed unless the
/// head is nothing but separators (the filesystem root).
pub fn dirname(path: &str, windows: bool) -> &str {
    let Some(i) = path.rfind(|c| is_sep(c, windows)) else {
        return "";
    };
    let head = &path[..=i];
    if head.chars().all(|c| is_sep(c, windows)) {
        head
    } else {
        head.trim_end_matches(|c| is_sep(c, windows))
    }
}

/// `os.path.join` for two parts. An absolute tail replaces the base.
pub fn join(base: &str, tail: &str, windows: bool) -> String {
    if tail.starts_with(|c| is_sep(c, windows)) || (windows && has_drive(tail)) {
        return tail.to_string();
    }
    if base.is_empty() || base.ends_with(|c| is_sep(c, windows)) {
        format!("{base}{tail}")
    } else {
        format!("{base}{}{tail}", sep(windows))
    }
}

fn has_drive(path: &str) -> bool {
    let mut chars = path.chars();
    matches!((chars.next(), chars.next()), (Some(d), Some(':')) if d.is_ascii_alphabetic())
}

/// `str.splitlines()` with no `keepends`. Line breaks are the ones Python recognises: LF, CR, CRLF,
/// VT, FF, the three information separators, NEL, LINE SEPARATOR and PARAGRAPH SEPARATOR. A trailing
/// break does not start an empty last line.
pub fn splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if !is_line_break(c) {
            continue;
        }
        lines.push(&text[start..i]);
        let mut next = i + c.len_utf8();
        if c == '\r' {
            if let Some(&(j, '\n')) = chars.peek() {
                chars.next();
                next = j + 1;
            }
        }
        start = next;
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\u{0b}'
            | '\u{0c}'
            | '\u{1c}'
            | '\u{1d}'
            | '\u{1e}'
            | '\u{85}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// `str.strip()` with no argument. Python's whitespace also takes the three information separators,
/// which Rust's `char::is_whitespace` does not.
pub fn strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirname_and_basename_follow_posixpath() {
        assert_eq!(basename("/a/b/c.bin", false), "c.bin");
        assert_eq!(basename("/a/b/", false), "");
        assert_eq!(dirname("/a/b/c.bin", false), "/a/b");
        assert_eq!(dirname("/c.bin", false), "/");
        assert_eq!(dirname("//", false), "//");
        assert_eq!(dirname("name", false), "");
        assert_eq!(dirname("/a//b", false), "/a");
    }

    #[test]
    fn windows_separators_are_both_recognised_on_windows_only() {
        assert_eq!(basename(r"C:\a\b.bin", true), "b.bin");
        assert_eq!(basename(r"C:\a\b.bin", false), r"C:\a\b.bin");
        assert_eq!(dirname(r"C:\a\b.bin", true), r"C:\a");
    }

    #[test]
    fn join_matches_posixpath_including_an_absolute_tail() {
        assert_eq!(join("/a", "b", false), "/a/b");
        assert_eq!(join("/a/", "b", false), "/a/b");
        assert_eq!(join("", "b", false), "b");
        assert_eq!(join("/a", "/b", false), "/b");
        assert_eq!(join(r"C:\a", r"D:\b", true), r"D:\b");
        assert_eq!(join(r"C:\a", "b", true), r"C:\a\b");
    }

    #[test]
    fn splitlines_breaks_where_python_does() {
        assert_eq!(splitlines(""), Vec::<&str>::new());
        assert_eq!(splitlines("a\nb\n"), vec!["a", "b"]);
        assert_eq!(splitlines("a\r\nb\rc"), vec!["a", "b", "c"]);
        assert_eq!(
            splitlines("a\u{1c}b\u{2028}c\u{85}d"),
            vec!["a", "b", "c", "d"]
        );
        assert_eq!(splitlines("\n\n"), vec!["", ""]);
    }

    #[test]
    fn strip_takes_the_information_separators_too() {
        assert_eq!(strip("  x \t"), "x");
        assert_eq!(strip("\u{1c}x\u{1f}"), "x");
        assert_eq!(strip("\u{feff}x"), "\u{feff}x");
    }
}
