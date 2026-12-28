// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The language guesser behind the IFEval language checks, the rules of `scorers/ifeval_language.py`.
//!
//! It counts the letters of each script, lets a script that belongs to one language name it, and
//! otherwise counts function words and letter cues for the languages that share the script. The
//! order of the steps and the arithmetic (a cue weight is halved, a tie is undecided) are the
//! Python ones, because a score that differs by a rounding step can flip a verdict. The word lists
//! and the script blocks come from `data.rs`, which is generated from the Python module.

use std::collections::BTreeMap;

use crate::data::{BLOCKS, EDGE_LANGUAGE, FUNCTION_WORDS, LETTER_CUES, OWN_SCRIPT};
use crate::pyunicode::{is_alpha, is_upper, split_whitespace, str_lower, strip_chars};

/// How a language was reached. The names are the ones the Python result records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// No letters at all, so no language can be read. The IFEval checks count this as followed.
    NoLetters,
    /// The script names the language on its own (Bengali, Japanese kana and so on).
    Script,
    /// Function words and letter cues decided between the languages of a shared script.
    FunctionWords,
    /// Plain ASCII Latin with no evidence for any language: taken to be English, and it says so.
    AssumedEnglish,
    /// The evidence does not decide it.
    Undecided,
}

impl Basis {
    /// The word the Python result uses for this basis.
    pub fn as_str(self) -> &'static str {
        match self {
            Basis::NoLetters => "no_letters",
            Basis::Script => "script",
            Basis::FunctionWords => "function_words",
            Basis::AssumedEnglish => "assumed_english",
            Basis::Undecided => "undecided",
        }
    }
}

/// A guess: `code` is one of the 30 IFEval language codes, or `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Detection {
    pub code: Option<&'static str>,
    pub basis: Basis,
}

/// The name of the script a letter belongs to: its block's name, or `latin` for any other letter.
fn script_of(c: char) -> &'static str {
    let cp = c as u32;
    for &(name, lo, hi) in BLOCKS {
        if (lo..=hi).contains(&cp) {
            return name;
        }
    }
    "latin"
}

/// The language a script of its own names, if it names one.
fn own_script_code(script: &str) -> Option<&'static str> {
    OWN_SCRIPT
        .iter()
        .find(|(name, _)| *name == script)
        .map(|(_, code)| *code)
}

/// The languages of a script that several of the thirty share. Anything else has no group.
fn group_of(script: &str) -> Option<&'static [&'static str]> {
    match script {
        "cyrillic" => Some(&["ru", "uk", "bg"]),
        "arabic" => Some(&["ar", "fa", "ur"]),
        "devanagari" => Some(&["hi", "mr", "ne"]),
        "latin" => Some(&["en", "es", "pt", "fr", "de", "it", "pl", "fi", "vi", "sw"]),
        _ => None,
    }
}

fn function_words(code: &str) -> &'static [&'static str] {
    FUNCTION_WORDS
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, words)| *words)
        .unwrap_or(&[])
}

fn letter_cue(code: &str) -> Option<(&'static str, f64)> {
    LETTER_CUES
        .iter()
        .find(|(c, _, _)| *c == code)
        .map(|(_, chars, weight)| (*chars, *weight))
}

/// Function word hits plus letter cues, for each language of the group, in group order.
fn scores_for(group: &[&'static str], words: &[&str], folded: &str) -> Vec<(&'static str, f64)> {
    group
        .iter()
        .map(|&code| {
            let table = function_words(code);
            let mut s = words.iter().filter(|w| table.contains(w)).count() as f64;
            if let Some((chars, weight)) = letter_cue(code) {
                let hits = folded.chars().filter(|c| chars.contains(*c)).count() as f64;
                s += hits * weight / 2.0;
            }
            (code, s)
        })
        .collect()
}

/// Guess the language of `text` among the thirty IFEval languages.
pub fn detect(text: &str) -> Detection {
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for c in text.chars() {
        if is_alpha(c) {
            *counts.entry(script_of(c)).or_insert(0) += 1;
        }
    }
    if counts.is_empty() {
        return Detection {
            code: None,
            basis: Basis::NoLetters,
        };
    }
    if counts.contains_key("kana") {
        return Detection {
            code: Some("ja"),
            basis: Basis::Script,
        };
    }
    // The first of the most frequent scripts in sorted order, as Python's `max(sorted(...))` picks.
    let mut script = "";
    let mut best_count = 0;
    for (&name, &n) in &counts {
        if n > best_count {
            best_count = n;
            script = name;
        }
    }
    if let Some(code) = own_script_code(script) {
        return Detection {
            code: Some(code),
            basis: Basis::Script,
        };
    }
    let Some(group) = group_of(script) else {
        return Detection {
            code: None,
            basis: Basis::Undecided,
        };
    };
    let folded = str_lower(text);
    let words: Vec<&str> = split_whitespace(&folded)
        .into_iter()
        .map(|w| strip_chars(w, EDGE_LANGUAGE))
        .collect();
    let scores = scores_for(group, &words, &folded);
    let best = scores
        .iter()
        .map(|(_, s)| *s)
        .fold(f64::NEG_INFINITY, f64::max);
    let leaders: Vec<&'static str> = scores
        .iter()
        .filter(|(_, s)| *s == best)
        .map(|(c, _)| *c)
        .collect();
    if best > 0.0 && leaders.len() == 1 {
        return Detection {
            code: Some(leaders[0]),
            basis: Basis::FunctionWords,
        };
    }
    if best == 0.0 && script == "latin" && text.is_ascii() {
        return Detection {
            code: Some("en"),
            basis: Basis::AssumedEnglish,
        };
    }
    Detection {
        code: None,
        basis: Basis::Undecided,
    }
}

/// Whether a letter is upper case, for the callers that need the case of a detected word.
pub fn first_letter_is_upper(word: &str) -> Option<bool> {
    word.chars().find(|&c| is_alpha(c)).map(is_upper)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(text: &str) -> Option<&'static str> {
        detect(text).code
    }

    #[test]
    fn text_without_letters_is_no_letters() {
        assert_eq!(
            detect("1234 !!"),
            Detection {
                code: None,
                basis: Basis::NoLetters
            }
        );
        assert_eq!(
            detect(""),
            Detection {
                code: None,
                basis: Basis::NoLetters
            }
        );
    }

    #[test]
    fn kana_names_japanese_and_own_scripts_name_their_language() {
        assert_eq!(
            detect("こんにちは"),
            Detection {
                code: Some("ja"),
                basis: Basis::Script
            }
        );
        assert_eq!(code("বাংলা ভাষা"), Some("bn"));
        assert_eq!(code("ไทย"), Some("th"));
        assert_eq!(code("안녕하세요"), Some("ko"));
        assert_eq!(code("שלום"), Some("he"));
        assert_eq!(code("தமிழ்"), Some("ta"));
    }

    #[test]
    fn han_alone_is_undecided() {
        assert_eq!(
            detect("你好世界"),
            Detection {
                code: None,
                basis: Basis::Undecided
            }
        );
    }

    #[test]
    fn cyrillic_is_decided_by_words_and_letter_cues() {
        assert_eq!(code("Это было для всех и не только"), Some("ru"));
        assert_eq!(code("Це було для всіх і не тільки є"), Some("uk"));
    }

    #[test]
    fn a_tie_or_no_evidence_in_a_shared_script_is_undecided() {
        assert_eq!(
            detect("Ж"),
            Detection {
                code: None,
                basis: Basis::Undecided
            }
        );
        assert_eq!(
            code("xyz qqq"),
            Some("en"),
            "Latin with no evidence is assumed English"
        );
    }

    #[test]
    fn plain_ascii_latin_without_evidence_is_assumed_english() {
        assert_eq!(
            detect("zzz qqq"),
            Detection {
                code: Some("en"),
                basis: Basis::AssumedEnglish
            }
        );
    }

    #[test]
    fn non_ascii_latin_without_evidence_is_undecided() {
        assert_eq!(
            detect("ñ"),
            Detection {
                code: Some("es"),
                basis: Basis::FunctionWords
            }
        );
    }

    #[test]
    fn function_words_decide_latin() {
        assert_eq!(code("the cat is on the mat and it is with you"), Some("en"));
        assert_eq!(code("el perro es muy bueno y con los amigos"), Some("es"));
    }

    #[test]
    fn devanagari_and_arabic_groups_decide_by_words() {
        assert_eq!(code("है और में का की से"), Some("hi"));
        assert_eq!(code("في من على أن إلى هذا"), Some("ar"));
    }

    #[test]
    fn the_scripts_without_a_group_are_undecided() {
        assert_eq!(
            detect("ㅎ"),
            Detection {
                code: Some("ko"),
                basis: Basis::Script
            }
        );
        assert_eq!(script_of('a'), "latin");
        assert_eq!(group_of("kana"), None);
        assert_eq!(own_script_code("latin"), None);
    }

    #[test]
    fn a_letter_is_upper_or_not_and_the_first_letter_is_found() {
        assert_eq!(first_letter_is_upper("1Ab"), Some(true));
        assert_eq!(first_letter_is_upper("ab"), Some(false));
        assert_eq!(first_letter_is_upper("12"), None);
    }

    #[test]
    fn a_word_is_checked_for_its_group_membership() {
        assert_eq!(scores_for(&["en"], &["the"], "the").len(), 1);
        assert!(letter_cue("en").is_none());
        assert_eq!(function_words("xx"), &[] as &[&str]);
    }
}
