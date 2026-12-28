// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Python's `str` predicates, reproduced on code points.
//!
//! The IFEval rules ask Python questions: is this character a letter, is this text in capitals, what
//! does `split()` cut at. Rust's `char` methods answer close to the same questions but not the same
//! ones (`is_alphabetic` includes combining marks that `str.isalpha` refuses, and `is_whitespace`
//! omits the information separators that `str.isspace` takes). The answers here come from the tables
//! in `tables.rs`, which were read off CPython for every code point, so they agree with the Python
//! scorer by construction and `tests/test_bench_checks_parity.py` checks the whole range again.

use crate::tables::{FLAG_RUNS, IGNORECASE_CLASSES, LOWER_FULL, SIGMA_RUNS};

/// `str.isspace` on one character.
pub const SPACE: u8 = 1;
/// `str.isalpha` on one character.
pub const ALPHA: u8 = 2;
/// `str.isdecimal` on one character (what `\d` matches in a Python pattern).
pub const DECIMAL: u8 = 4;
/// `str.isalnum` on one character (with `_`, what `\w` matches).
pub const ALNUM: u8 = 8;
/// `c.isupper()` on one character.
pub const UPPER: u8 = 16;
/// `c.islower()` on one character.
pub const LOWER: u8 = 32;
/// Set when `(c + "A").isupper()` is false: the character is lower case or title case, so a string
/// holding it is never all capitals.
pub const BAD_UPPER: u8 = 64;
/// Set when `(c + "a").islower()` is false: the character is upper case or title case.
pub const BAD_LOWER: u8 = 128;

/// The flags of one character. A code point outside every run has none of them.
pub fn flags(c: char) -> u8 {
    let cp = c as u32;
    let found = FLAG_RUNS.binary_search_by(|&(start, end, _)| {
        if end < cp {
            std::cmp::Ordering::Less
        } else if start > cp {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    match found {
        Ok(i) => FLAG_RUNS[i].2,
        Err(_) => 0,
    }
}

/// `c.isspace()`.
pub fn is_space(c: char) -> bool {
    flags(c) & SPACE != 0
}

/// `c.isalpha()`.
pub fn is_alpha(c: char) -> bool {
    flags(c) & ALPHA != 0
}

/// `c.isdecimal()`, which is what `\d` matches in a Python pattern.
pub fn is_decimal(c: char) -> bool {
    flags(c) & DECIMAL != 0
}

/// True for the characters `\w` matches: `c.isalnum()` or an underscore.
pub fn is_word(c: char) -> bool {
    c == '_' || flags(c) & ALNUM != 0
}

/// `c.isupper()` on one character.
pub fn is_upper(c: char) -> bool {
    flags(c) & UPPER != 0
}

/// `c.islower()` on one character.
pub fn is_lower(c: char) -> bool {
    flags(c) & LOWER != 0
}

/// `s.isupper()`: at least one cased character, and none of them lower or title case.
pub fn str_isupper(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        let f = flags(c);
        if f & BAD_UPPER != 0 {
            return false;
        }
        if !cased && f & UPPER != 0 {
            cased = true;
        }
    }
    cased
}

/// `s.islower()`: at least one cased character, and none of them upper or title case.
pub fn str_islower(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        let f = flags(c);
        if f & BAD_LOWER != 0 {
            return false;
        }
        if !cased && f & LOWER != 0 {
            cased = true;
        }
    }
    cased
}

/// The lower case mapping of one character, from CPython's table in `tables.rs`. Rust's own
/// `to_lowercase` is not used: its Unicode version is newer than the one the Python scorer runs on,
/// and a character added in between would be lowered by one and not the other.
fn push_lower(out: &mut String, c: char) {
    let cp = c as u32;
    match LOWER_FULL.binary_search_by_key(&cp, |&(code, _)| code) {
        Ok(i) => out.extend(LOWER_FULL[i].1.iter().filter_map(|&m| char::from_u32(m))),
        Err(_) => out.push(c),
    }
}

/// Bit 1 of `SIGMA_RUNS`: the character is case ignorable.
const IGNORABLE: u8 = 1;
/// Bit 2 of `SIGMA_RUNS`: the character is cased and not case ignorable.
const CASED_NOT_IGNORABLE: u8 = 2;

fn sigma_flags(c: char) -> u8 {
    let cp = c as u32;
    match SIGMA_RUNS.binary_search_by(|&(start, end, _)| {
        if end < cp {
            std::cmp::Ordering::Less
        } else if start > cp {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(i) => SIGMA_RUNS[i].2,
        Err(_) => 0,
    }
}

/// CPython's `handle_capital_sigma`: a capital sigma at `i` lower cases to the final form when a cased
/// character comes before it (skipping case ignorable ones) and no cased character comes after it.
fn lower_sigma(chars: &[char], i: usize) -> char {
    let before = chars[..i]
        .iter()
        .rev()
        .find(|&&c| sigma_flags(c) & IGNORABLE == 0);
    let mut final_sigma = before.is_some_and(|&c| sigma_flags(c) & CASED_NOT_IGNORABLE != 0);
    if final_sigma {
        let after = chars[i + 1..]
            .iter()
            .find(|&&c| sigma_flags(c) & IGNORABLE == 0);
        final_sigma = match after {
            None => true,
            Some(&c) => sigma_flags(c) & CASED_NOT_IGNORABLE == 0,
        };
    }
    if final_sigma {
        '\u{3c2}'
    } else {
        '\u{3c3}'
    }
}

/// `s.lower()` as CPython does it: the full mapping of each character, with the context rule for
/// capital sigma.
pub fn str_lower(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == '\u{3a3}' {
            out.push(lower_sigma(&chars, i));
        } else {
            push_lower(&mut out, c);
        }
    }
    out
}

/// `c.lower()` on one character. The result can be more than one character (U+0130 gives two).
pub fn char_lower(c: char) -> String {
    str_lower(c.encode_utf8(&mut [0; 4]))
}

/// `s.split()` with no argument: the runs of non-space text, with no empty pieces.
pub fn split_whitespace(s: &str) -> Vec<&str> {
    s.split(is_space)
        .filter(|piece| !piece.is_empty())
        .collect()
}

/// `s.strip()` with no argument.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `s.strip(chars)`: removes the characters of `chars` from both ends.
pub fn strip_chars<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_matches(|c: char| chars.contains(c))
}

/// Whether a pattern character matches a text character under `re.IGNORECASE`. The pattern is
/// always a literal the caller has checked with `is_literal`, so an ASCII letter is the only case that
/// has other spellings (the Kelvin sign for `k`, the long s for `s`, and so on, from the table).
pub fn ignorecase_eq(pattern: char, c: char) -> bool {
    if pattern.is_ascii_alphabetic() {
        let index = (pattern.to_ascii_lowercase() as u8 - b'a') as usize;
        IGNORECASE_CLASSES[index].binary_search(&(c as u32)).is_ok()
    } else {
        pattern == c
    }
}

/// Whether `c` matches the class `[a-z]` under `re.IGNORECASE`.
pub fn in_ascii_letter_class(c: char) -> bool {
    (b'a'..=b'z').any(|b| ignorecase_eq(b as char, c))
}

/// Whether a pattern written as plain text means exactly that text in a Python regular expression.
/// Printable ASCII, minus the characters a pattern reads as syntax. Anything else is outside what
/// the Rust path reproduces, and the caller falls back to the Python scorer.
pub fn is_literal(s: &str) -> bool {
    s.chars()
        .all(|c| (' '..='~').contains(&c) && !".^$*+?{}[]\\|()".contains(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_are_zero_outside_every_run() {
        assert_eq!(flags('\u{0}'), 0);
        assert_eq!(flags('\u{10FFFF}'), 0);
        assert_eq!(flags('\u{D7FF}') & ALPHA, 0);
    }

    #[test]
    fn space_follows_str_isspace_including_the_information_separators() {
        for c in [
            '\t', '\n', '\u{0b}', '\u{0c}', '\r', '\u{1c}', '\u{1f}', ' ', '\u{85}', '\u{a0}',
            '\u{3000}',
        ] {
            assert!(is_space(c), "{c:?}");
        }
        for c in ['a', '\u{200b}', '\u{feff}', '\u{2011}'] {
            assert!(!is_space(c), "{c:?}");
        }
    }

    #[test]
    fn alpha_excludes_combining_marks_that_rust_calls_alphabetic() {
        assert!(is_alpha('é'));
        assert!(is_alpha('ß'));
        assert!(!is_alpha('\u{0301}'));
        assert!(!is_alpha('1'));
    }

    #[test]
    fn decimal_and_word_follow_python_regex_classes() {
        assert!(is_decimal('7'));
        assert!(is_decimal('\u{0663}'));
        assert!(!is_decimal('\u{00b2}'));
        assert!(is_word('_'));
        assert!(is_word('é'));
        assert!(!is_word('\u{0301}'));
        assert!(!is_word('-'));
    }

    #[test]
    fn single_character_case_predicates_match_python() {
        assert!(is_upper('A'));
        assert!(!is_upper('a'));
        assert!(is_lower('a'));
        assert!(!is_lower('A'));
        assert!(
            !is_upper('\u{01c5}'),
            "title case is neither upper nor lower on its own"
        );
        assert!(!is_lower('\u{01c5}'));
        assert!(!is_upper('1'));
    }

    #[test]
    fn string_case_predicates_need_a_cased_character() {
        assert!(str_isupper("HELLO, WORLD"));
        assert!(!str_isupper("Hello"));
        assert!(!str_isupper("123"));
        assert!(!str_isupper(""));
        assert!(str_islower("hello 42"));
        assert!(!str_islower("Hello"));
        assert!(!str_islower("42"));
        assert!(!str_islower("\u{01c5}"));
    }

    #[test]
    fn lower_maps_the_turkish_capital_dotted_i_as_python_does() {
        assert_eq!(str_lower("ÀB"), "àb");
        assert_eq!(char_lower('\u{0130}'), "i\u{0307}");
        assert_eq!(str_lower("\u{03a3}"), "\u{03c3}");
        assert_eq!(str_lower("A\u{03a3}"), "a\u{03c2}");
    }

    #[test]
    fn capital_sigma_takes_the_final_form_at_the_end_of_a_cased_word() {
        assert_eq!(str_lower("ΑΣ"), "ας");
        assert_eq!(str_lower("ΟΔΟΣ ΣΑΣ"), "οδος σας");
        assert_eq!(char_lower('Σ'), "σ");
        assert_eq!(str_lower("Σ Σ"), "σ σ");
    }

    #[test]
    fn lower_case_follows_the_python_unicode_version_not_the_rust_one() {
        assert_eq!(
            char_lower('\u{1c89}'),
            "\u{1c8a}",
            "Unicode 16 gave this character a lower case form, which the tables hold"
        );
        assert_eq!(char_lower('A'), "a");
        assert_eq!(char_lower('1'), "1");
    }

    #[test]
    fn split_and_strip_cut_where_python_does() {
        assert_eq!(
            split_whitespace("  a\u{1c}b\u{a0}c \t"),
            vec!["a", "b", "c"]
        );
        assert!(split_whitespace(" \u{3000} ").is_empty());
        assert_eq!(strip("\u{1f}x y\u{2028}"), "x y");
        assert_eq!(strip_chars("\"'hi'\"", "\"'"), "hi");
        assert_eq!(strip_chars("...", "."), "");
    }

    #[test]
    fn ignorecase_matches_the_spellings_python_matches() {
        assert!(ignorecase_eq('a', 'A'));
        assert!(ignorecase_eq('k', '\u{212a}'), "the Kelvin sign matches k");
        assert!(ignorecase_eq('s', '\u{017f}'), "the long s matches s");
        assert!(ignorecase_eq('i', '\u{0131}'), "the dotless i matches i");
        assert!(!ignorecase_eq('a', 'b'));
        assert!(ignorecase_eq('.', '.'));
        assert!(!ignorecase_eq('.', 'x'));
    }

    #[test]
    fn the_letter_class_is_the_union_of_the_letters() {
        assert!(in_ascii_letter_class('Q'));
        assert!(in_ascii_letter_class('\u{212a}'));
        assert!(!in_ascii_letter_class('1'));
    }

    #[test]
    fn literal_patterns_exclude_regex_syntax() {
        assert!(is_literal("plain words, and a - dash"));
        assert!(!is_literal("a.b"));
        assert!(!is_literal("(group)"));
        assert!(!is_literal("tab\there"));
        assert!(!is_literal("é"));
    }
}
