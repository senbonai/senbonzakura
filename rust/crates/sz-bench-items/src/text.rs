// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Python's notion of text where the benchmark code relies on it: `str.strip()` and universal newlines.
//! Rust's `trim` uses a different whitespace set (it lacks the information separators U+001C to U+001F),
//! so the set is spelled out here as CPython's `str.isspace` defines it.

/// True for the characters CPython's `str.isspace` accepts: bidirectional whitespace or separator types,
/// and the Unicode space separators (category Zs).
pub fn is_py_space(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{0b}' | '\u{0c}' | '\r' | '\u{1c}'..='\u{1f}' | ' ' | '\u{85}' | '\u{a0}'
            | '\u{1680}' | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}'
            | '\u{3000}'
    )
}

/// `str.strip()` with no argument: whitespace removed from both ends, by CPython's definition.
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(is_py_space)
}

/// The lines of a text file as Python's text mode yields them: `\r\n` and lone `\r` become `\n`, and each
/// line keeps its `\n`. The line numbers are 1-based, and the last line may lack a newline.
pub fn universal_lines(text: &str) -> Vec<String> {
    let translated = text.replace("\r\n", "\n").replace('\r', "\n");
    translated
        .split_inclusive('\n')
        .map(str::to_string)
        .collect()
}
