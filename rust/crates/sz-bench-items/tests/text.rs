// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

use sz_bench_items::text::{is_py_space, py_strip, universal_lines};

#[test]
fn strip_removes_the_information_separators_python_removes() {
    assert_eq!(py_strip("\u{1c}x\u{1f}"), "x");
    assert!(is_py_space('\u{1d}'));
}

#[test]
fn strip_keeps_the_non_space_characters_python_keeps() {
    assert_eq!(py_strip("  a b  "), "a b");
    assert_eq!(py_strip("\u{200b}"), "\u{200b}");
    assert!(!is_py_space('\u{200b}'));
}

#[test]
fn every_python_space_character_is_recognised() {
    for c in [
        '\t', '\n', '\u{0b}', '\u{0c}', '\r', '\u{85}', '\u{a0}', '\u{1680}', '\u{2000}',
        '\u{200a}', '\u{2028}', '\u{2029}', '\u{202f}', '\u{205f}', '\u{3000}',
    ] {
        assert!(is_py_space(c), "{c:?} should be whitespace");
    }
    assert!(!is_py_space('a'));
}

#[test]
fn universal_newlines_translate_crlf_and_lone_cr() {
    assert_eq!(universal_lines("a\r\nb\rc\n"), vec!["a\n", "b\n", "c\n"]);
}

#[test]
fn a_last_line_without_a_newline_is_kept() {
    assert_eq!(universal_lines("a\nb"), vec!["a\n", "b"]);
    assert!(universal_lines("").is_empty());
}
