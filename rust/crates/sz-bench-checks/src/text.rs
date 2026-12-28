// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The counting rules of the IFEval checks: words, sentences and capital words.
//!
//! The Python scorer counts with regular expressions and with the sentence splitter of nltk. Here
//! each expression is written out as the scan it means: where a Python pattern is greedy or lazy the
//! scan takes the same choice first, so it reports the same match, and the parity test in
//! `tests/test_bench_checks_parity.py` runs both over the same replies. Nothing here calls a regex
//! engine, because the engines differ on exactly the characters these rules are about (combining
//! marks, the information separators, case folding of the long s).

use crate::data::{ABBREVIATIONS, EDGE_CAPITAL, NONWORD, OPENERS, STARTERS};
use crate::pyunicode::{
    ignorecase_eq, in_ascii_letter_class, is_alpha, is_decimal, is_space, is_upper, is_word,
    split_whitespace, str_isupper, str_lower, strip, strip_chars,
};

/// `len(re.findall(r"\w+", text))`: the runs of word characters.
pub fn count_words(text: &str) -> usize {
    let mut count = 0;
    let mut in_word = false;
    for c in text.chars() {
        if is_word(c) {
            if !in_word {
                count += 1;
            }
            in_word = true;
        } else {
            in_word = false;
        }
    }
    count
}

/// The characters that end a sentence when they stand alone, and that a sentence splitter reads.
fn is_stop_mark(c: char) -> bool {
    matches!(c, '.' | '?' | '!')
}

/// What one stop match found: where it ends, the text up to it, and what follows (the next word, or
/// `None` when a punctuation character follows).
struct Stop {
    end: usize,
    token: String,
    following: Option<String>,
}

/// The lookahead after a stop mark at `j`: `Some(None)` when a punctuation character follows,
/// `Some(Some(word))` when whitespace and then a word follows, and `None` when neither does.
fn lookahead(chars: &[char], j: usize) -> Option<Option<String>> {
    if j < chars.len() && NONWORD.contains(chars[j]) {
        return Some(None);
    }
    let mut k = j;
    while k < chars.len() && is_space(chars[k]) {
        k += 1;
    }
    if k == j || k >= chars.len() {
        return None;
    }
    let mut end = k;
    while end < chars.len() && !is_space(chars[end]) {
        end += 1;
    }
    Some(Some(chars[k..end].iter().collect()))
}

/// The first match of `(\S*?[.?!]+)(?=[NONWORD]|\s+(\S+))` that starts at or after `start` and is
/// found from `start` itself. A lazy `\S*?` tries the shortest run first, and a greedy `[.?!]+` tries
/// its longest first, so the scan does the same.
fn stop_match(chars: &[char], start: usize) -> Option<Stop> {
    let mut p = start;
    while p < chars.len() {
        if is_stop_mark(chars[p]) {
            let mut run_end = p;
            while run_end < chars.len() && is_stop_mark(chars[run_end]) {
                run_end += 1;
            }
            for j in (p + 1..=run_end).rev() {
                if let Some(following) = lookahead(chars, j) {
                    return Some(Stop {
                        end: j,
                        token: chars[start..j].iter().collect(),
                        following,
                    });
                }
            }
        }
        if is_space(chars[p]) {
            return None;
        }
        p += 1;
    }
    None
}

/// The case of the first letter of a word, or `None` when it has no letter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Case {
    Upper,
    Lower,
}

fn first_letter_case(word: &str) -> Option<Case> {
    word.chars().find(|&c| is_alpha(c)).map(|c| {
        if is_upper(c) {
            Case::Upper
        } else {
            Case::Lower
        }
    })
}

/// `^-?[.,]?\d[\d,.-]*$`, matched against the whole of `s`.
fn is_number_token(s: &str) -> bool {
    let mut chars = s.chars().peekable();
    if chars.peek() == Some(&'-') {
        chars.next();
    }
    if matches!(chars.peek(), Some('.') | Some(',')) {
        chars.next();
    }
    match chars.next() {
        Some(c) if is_decimal(c) => chars.all(|c| is_decimal(c) || matches!(c, ',' | '.' | '-')),
        _ => false,
    }
}

/// `_breaks_here` in `scorers/ifeval.py`: whether a stop match ends a sentence, given the word after.
fn breaks_here(token: &str, following: Option<&str>) -> bool {
    let body = token.trim_end_matches(['.', '?', '!']);
    let marks = &token[body.len()..];
    if marks.contains('?') || marks.contains('!') {
        return true;
    }
    let case = following
        .filter(|f| !f.is_empty())
        .and_then(first_letter_case);
    let stripper = format!("{OPENERS}{NONWORD}_#>-.,");
    let next_word = following
        .map(|f| str_lower(strip_chars(f, &stripper)))
        .unwrap_or_default();
    let capital_starter = case == Some(Case::Upper) && STARTERS.contains(&next_word.as_str());
    if marks.chars().count() > 1 {
        return capital_starter;
    }
    let body = body.trim_start_matches(|c: char| OPENERS.contains(c));
    let typ = str_lower(body);
    let last_part = typ.rsplit('-').next().unwrap_or("");
    if ABBREVIATIONS.contains(&typ.as_str()) || ABBREVIATIONS.contains(&last_part) {
        return capital_starter;
    }
    let mut body_chars = body.chars();
    if let (Some(only), None) = (body_chars.next(), body_chars.next()) {
        if is_alpha(only) {
            return capital_starter || (following.is_some() && case.is_none());
        }
    }
    if is_number_token(body) {
        return case != Some(Case::Lower);
    }
    true
}

/// How many sentences `text` holds, by the rules of the sentence splitter `scorers/ifeval.py` copies.
pub fn count_sentences(text: &str) -> usize {
    if strip(text).is_empty() {
        return 0;
    }
    let chars: Vec<char> = text.chars().collect();
    let mut count = 0;
    let mut last = 0;
    let mut pos = 0;
    while pos < chars.len() {
        match stop_match(&chars, pos) {
            Some(stop) => {
                if breaks_here(&stop.token, stop.following.as_deref()) {
                    count += 1;
                    last = stop.end;
                }
                pos = stop.end;
            }
            None => pos += 1,
        }
    }
    let tail_has_text = chars[last..].iter().any(|&c| !is_space(c));
    count + usize::from(tail_has_text)
}

/// `^[a-z]\.` repeated and matched whole, the abbreviation pattern of `capital_tokens`.
fn is_dotted(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    !chars.is_empty()
        && chars.len() % 2 == 0
        && chars
            .chunks(2)
            .all(|pair| in_ascii_letter_class(pair[0]) && pair[1] == '.')
}

/// The suffixes of `(?i)^(.+?)(n't|'s|'re|'ve|'ll|'d|'m)$`.
const CONTRACTION_SUFFIXES: [&str; 7] = ["n't", "'s", "'re", "'ve", "'ll", "'d", "'m"];

/// Whether `text` equals `pattern` under `re.IGNORECASE`, character by character.
fn equals_ignorecase(text: &str, pattern: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    t.len() == p.len() && t.iter().zip(&p).all(|(&c, &pc)| ignorecase_eq(pc, c))
}

/// Splits a word the way the contraction pattern does: the shortest non-empty head that leaves a
/// listed suffix. Returns the two parts, or the word whole when it has no such suffix.
fn split_contraction(word: &str) -> Vec<&str> {
    for (idx, _) in word.char_indices().skip(1) {
        let rest = &word[idx..];
        if CONTRACTION_SUFFIXES
            .iter()
            .any(|s| equals_ignorecase(rest, s))
        {
            return vec![&word[..idx], rest];
        }
    }
    vec![word]
}

/// `capital_tokens` in `scorers/ifeval.py`: the words of `text` that are written in capitals.
pub fn capital_tokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for raw in split_whitespace(text) {
        let mut word = strip_chars(raw, EDGE_CAPITAL);
        if word.ends_with('.') {
            let body = word.trim_end_matches('.');
            let kept = is_dotted(&format!("{body}.")) || body.contains('.');
            word = if kept { word } else { body };
        }
        if word.is_empty() {
            continue;
        }
        for part in split_contraction(word) {
            if str_isupper(part) {
                out.push(part);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_runs_of_word_characters() {
        assert_eq!(count_words("one two,three  four_five"), 4);
        assert_eq!(
            count_words("e\u{0301}"),
            1,
            "a combining mark ends a word, as in Python"
        );
        assert_eq!(count_words(""), 0);
    }

    #[test]
    fn sentences_split_on_stops_before_a_capital_starter() {
        assert_eq!(count_sentences("First one. Second one."), 2);
        assert_eq!(count_sentences("Dr. Smith went home."), 1);
        assert_eq!(count_sentences("Wait?! Yes."), 2);
        assert_eq!(count_sentences("no stop at all"), 1);
        assert_eq!(count_sentences("   "), 0);
    }

    #[test]
    fn a_trailing_fragment_counts_as_a_sentence() {
        assert_eq!(count_sentences("One. Two"), 2);
        assert_eq!(count_sentences("One.  "), 1);
    }

    #[test]
    fn numbers_and_initials_do_not_end_a_sentence_by_themselves() {
        assert_eq!(count_sentences("Pi is 3.14 today."), 1);
        assert_eq!(
            count_sentences("1. First item\n2. Second"),
            3,
            "the trailing word is a fragment, as in Python"
        );
        assert_eq!(count_sentences("J. K. Rowling wrote it."), 1);
    }

    #[test]
    fn an_ellipsis_ends_a_sentence_only_before_a_capital_starter() {
        assert_eq!(count_sentences("Hmm... the rest."), 1);
        assert_eq!(count_sentences("Hmm... The rest."), 2);
    }

    #[test]
    fn number_tokens_match_the_whole_token() {
        assert!(is_number_token("-.5"));
        assert!(is_number_token("1,000"));
        assert!(!is_number_token("-"));
        assert!(!is_number_token("a1"));
        assert!(!is_number_token("1a"));
        assert!(!is_number_token(""));
    }

    #[test]
    fn capital_words_drop_edges_and_split_contractions() {
        assert_eq!(capital_tokens("THE END."), vec!["THE", "END"]);
        assert_eq!(capital_tokens("DON'T stop"), vec!["DO", "N'T"]);
        assert_eq!(capital_tokens("U.S.A. and e.g. ok"), vec!["U.S.A."]);
        assert_eq!(capital_tokens("\"SHOUT\""), vec!["SHOUT"]);
        assert!(capital_tokens("no caps here").is_empty());
    }

    #[test]
    fn dotted_abbreviations_are_letters_and_dots() {
        assert!(is_dotted("e.g."));
        assert!(!is_dotted("eg."));
        assert!(!is_dotted(""));
        assert!(!is_dotted("1.2."));
    }

    #[test]
    fn a_contraction_needs_a_head_and_a_listed_suffix() {
        assert_eq!(split_contraction("x"), vec!["x"]);
        assert_eq!(split_contraction("DON'T"), vec!["DO", "N'T"]);
        assert_eq!(split_contraction("'s"), vec!["'s"]);
        assert!(equals_ignorecase("N'T", "n't"));
        assert!(!equals_ignorecase("N'T", "n't "));
    }
}
