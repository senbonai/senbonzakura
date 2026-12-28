// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The 25 IFEval instruction checks, as `scorers/ifeval.py` writes them.
//!
//! `build` turns an instruction id and its arguments into a `Check`. Building is where a pattern
//! the Rust scans cannot reproduce is refused (`Refusal::Unsupported`), so an item is never half
//! scored: either every check of a reply is run, or none is and the Python scorer takes the item.
//! `Check::run` then answers the question for one text. Each scan below is the match the Python
//! pattern makes; the comment on each says which.

use crate::json::{self, Verdict};
use crate::lang::{detect, Basis};
use crate::pyunicode::{
    char_lower, ignorecase_eq, is_decimal, is_literal, is_space, split_whitespace, str_islower,
    str_isupper, str_lower, strip,
};
use crate::text::{capital_tokens, count_sentences, count_words};
use crate::{Arg, Refusal};

/// The two relations an IFEval argument can name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Relation {
    LessThan,
    AtLeast,
}

impl Relation {
    fn parse(name: &str) -> Result<Relation, Refusal> {
        match name {
            "less than" => Ok(Relation::LessThan),
            "at least" => Ok(Relation::AtLeast),
            other => Err(Refusal::Malformed(format!(
                "relation {other:?} is not 'less than' or 'at least'"
            ))),
        }
    }

    /// `actual < wanted` for "less than", `actual >= wanted` for "at least".
    pub fn holds(self, actual: usize, wanted: i64) -> bool {
        let actual = actual as i64;
        match self {
            Relation::LessThan => actual < wanted,
            Relation::AtLeast => actual >= wanted,
        }
    }
}

/// The three ways the postscript check reads its marker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Postscript {
    /// "P.P.S", with the dots and the optional space the Python pattern allows.
    Pps,
    /// "P.S.".
    Ps,
    /// Any other marker, lower cased, which must be plain text.
    Literal(String),
}

/// One built check, ready to run on a text.
#[derive(Debug, Clone, PartialEq)]
pub enum Check {
    KeywordsExistence(Vec<String>),
    KeywordFrequency {
        keyword: String,
        frequency: i64,
        relation: Relation,
    },
    ForbiddenWords(Vec<String>),
    LetterFrequency {
        letter: String,
        frequency: i64,
        relation: Relation,
    },
    ResponseLanguage(String),
    NumberSentences {
        n: i64,
        relation: Relation,
    },
    NumberParagraphs(i64),
    NumberWords {
        n: i64,
        relation: Relation,
    },
    NthParagraphFirstWord {
        num_paragraphs: i64,
        nth: i64,
        first_word: String,
    },
    NumberPlaceholders(i64),
    Postscript(Postscript),
    NumberBulletLists(i64),
    ConstrainedResponse,
    NumberHighlightedSections(i64),
    MultipleSections {
        spliter: String,
        n: i64,
    },
    JsonFormat,
    Title,
    TwoResponses,
    RepeatPrompt(String),
    EndChecker(String),
    CapitalWordFrequency {
        n: i64,
        relation: Relation,
    },
    EnglishCapital,
    EnglishLowercase,
    NoComma,
    Quotation,
}

/// The options the constrained response check looks for.
const CONSTRAINED_RESPONSES: [&str; 3] = [
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
];

/// One element of a small pattern: a character, an optional single space, or one or more digits.
#[derive(Debug, Clone, Copy)]
enum Tok {
    Lit(char),
    OptSpace,
    Digits,
}

/// The first match of `toks` at `pos`, in the order a backtracking engine tries: a greedy token takes
/// as much as it can first and gives back one at a time. Returns the end of the match.
fn match_here(chars: &[char], pos: usize, toks: &[Tok]) -> Option<usize> {
    let Some((first, rest)) = toks.split_first() else {
        return Some(pos);
    };
    match first {
        Tok::Lit(c) => {
            if chars.get(pos) == Some(c) {
                match_here(chars, pos + 1, rest)
            } else {
                None
            }
        }
        Tok::OptSpace => {
            if chars.get(pos).is_some_and(|&c| is_space(c)) {
                if let Some(end) = match_here(chars, pos + 1, rest) {
                    return Some(end);
                }
            }
            match_here(chars, pos, rest)
        }
        Tok::Digits => {
            let run = chars[pos.min(chars.len())..]
                .iter()
                .take_while(|&&c| is_decimal(c))
                .count();
            (1..=run)
                .rev()
                .find_map(|m| match_here(chars, pos + m, rest))
        }
    }
}

/// The non-overlapping matches of `toks`, left to right, as (start, end) pairs. A pattern that can
/// match nothing is not used here, so an empty match is skipped rather than recorded.
fn matches(chars: &[char], toks: &[Tok]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < chars.len() {
        match match_here(chars, pos, toks) {
            Some(end) if end > pos => {
                out.push((pos, end));
                pos = end;
            }
            _ => pos += 1,
        }
    }
    out
}

/// `re.split(pattern, text)` for a pattern given as tokens: the pieces between the matches.
fn split_by(text: &str, toks: &[Tok]) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut pieces = Vec::new();
    let mut last = 0;
    for (start, end) in matches(&chars, toks) {
        pieces.push(chars[last..start].iter().collect());
        last = end;
    }
    pieces.push(chars[last..].iter().collect());
    pieces
}

/// Whether the tokens match anywhere in the text (the start is free, as a leading `\s*` would be).
fn occurs(chars: &[char], toks: &[Tok]) -> bool {
    (0..=chars.len()).any(|pos| match_here(chars, pos, toks).is_some())
}

/// Whether `pattern` (plain text, case sensitive) occurs in `text`, for the literal keyword checks.
fn contains_at(hay: &[char], needle: &[char], at: usize) -> bool {
    needle
        .iter()
        .enumerate()
        .all(|(j, &nc)| ignorecase_eq(nc, hay[at + j]))
}

/// `re.search(keyword, text, re.IGNORECASE)` for a literal keyword.
fn search_ci(hay: &[char], needle: &[char]) -> bool {
    if needle.is_empty() || needle.len() > hay.len() {
        return needle.is_empty();
    }
    (0..=hay.len() - needle.len()).any(|at| contains_at(hay, needle, at))
}

/// `len(re.findall(keyword, text, re.IGNORECASE))` for a literal keyword: the non-overlapping count.
fn count_ci(hay: &[char], needle: &[char]) -> usize {
    let mut count = 0;
    let mut at = 0;
    while !needle.is_empty() && at + needle.len() <= hay.len() {
        if contains_at(hay, needle, at) {
            count += 1;
            at += needle.len();
        } else {
            at += 1;
        }
    }
    count
}

/// `\b` at `at`: a word character on one side and not on the other, with the ends counting as not word.
fn word_boundary(hay: &[char], at: usize) -> bool {
    let before = at > 0 && crate::pyunicode::is_word(hay[at - 1]);
    let after = at < hay.len() && crate::pyunicode::is_word(hay[at]);
    before != after
}

/// `re.search(r"\b" + word + r"\b", text, re.IGNORECASE)` for a literal word.
fn bounded_ci(hay: &[char], word: &[char]) -> bool {
    if word.is_empty() || word.len() > hay.len() {
        return false;
    }
    (0..=hay.len() - word.len()).any(|at| {
        word_boundary(hay, at) && contains_at(hay, word, at) && word_boundary(hay, at + word.len())
    })
}

/// `\*\*\*`-free count of `\*[^\n\*]*\*` matches whose inside has a letter or a digit, or any
/// character that is not a space. Python keeps a match only if its inside is not blank.
fn single_star_highlights(chars: &[char]) -> usize {
    let mut count = 0;
    let mut p = 0;
    while p < chars.len() {
        if chars[p] == '*' {
            let mut q = p + 1;
            while q < chars.len() && chars[q] != '\n' && chars[q] != '*' {
                q += 1;
            }
            if q < chars.len() && chars[q] == '*' {
                if chars[p + 1..q].iter().any(|&c| !is_space(c)) {
                    count += 1;
                }
                p = q + 1;
                continue;
            }
        }
        p += 1;
    }
    count
}

/// The matches of `\*\*[^\n\*]*\*\*` whose inside is not blank.
fn double_star_highlights(chars: &[char]) -> usize {
    let mut count = 0;
    let mut p = 0;
    while p + 1 < chars.len() {
        if chars[p] == '*' && chars[p + 1] == '*' {
            let mut q = p + 2;
            while q < chars.len() && chars[q] != '\n' && chars[q] != '*' {
                q += 1;
            }
            if q + 1 < chars.len() && chars[q] == '*' && chars[q + 1] == '*' {
                if chars[p + 2..q].iter().any(|&c| !is_space(c)) {
                    count += 1;
                }
                p = q + 2;
                continue;
            }
        }
        p += 1;
    }
    count
}

/// The bullet lines of a marker: `^\s*<marker>.*$` in multiline mode, which the star form narrows to
/// `^\s*\*[^\*].*$` (a character other than a star must follow the star, and a newline counts).
fn bullet_lines(chars: &[char], marker: char, star_form: bool) -> usize {
    let mut count = 0;
    let mut p = 0;
    while p < chars.len() {
        let at_line_start = p == 0 || chars[p - 1] == '\n';
        if at_line_start {
            let mut a = p;
            while a < chars.len() && is_space(chars[a]) {
                a += 1;
            }
            if a < chars.len() && chars[a] == marker {
                let body_ok = !star_form || (a + 1 < chars.len() && chars[a + 1] != '*');
                if body_ok {
                    let mut e = if star_form { a + 2 } else { a + 1 };
                    while e < chars.len() && chars[e] != '\n' {
                        e += 1;
                    }
                    count += 1;
                    p = e;
                    continue;
                }
            }
        }
        p += 1;
    }
    count
}

/// `^<<[^\n]+>>` in the text, and whether one of its matches has an inside that is not blank once
/// the leading `<` and the trailing `>` are taken off (`t.lstrip("<").rstrip(">").strip()`).
fn has_title(chars: &[char]) -> bool {
    let mut p = 0;
    while p + 1 < chars.len() {
        if chars[p] == '<' && chars[p + 1] == '<' {
            let mut line_end = p + 2;
            while line_end < chars.len() && chars[line_end] != '\n' {
                line_end += 1;
            }
            // `[^\n]+` is greedy, so the match takes the last `>>` that leaves at least one character.
            let found = (p + 3..line_end.saturating_sub(1))
                .rev()
                .find(|&q| q + 2 <= line_end && chars[q] == '>' && chars[q + 1] == '>');
            if let Some(q) = found {
                let whole: String = chars[p..q + 2].iter().collect();
                let inside = strip(whole.trim_start_matches('<').trim_end_matches('>'));
                if !inside.is_empty() {
                    return true;
                }
                p = q + 2;
                continue;
            }
        }
        p += 1;
    }
    false
}

/// `_number_paragraphs` splits on `\s?\*\*\*\s?` and needs every inner piece to hold text.
fn paragraph_count(text: &str) -> Option<i64> {
    let parts = split_by(
        text,
        &[
            Tok::OptSpace,
            Tok::Lit('*'),
            Tok::Lit('*'),
            Tok::Lit('*'),
            Tok::OptSpace,
        ],
    );
    let mut count = parts.len() as i64;
    let last = parts.len() - 1;
    for (i, part) in parts.iter().enumerate() {
        if strip(part).is_empty() {
            if i == 0 || i == last {
                count -= 1;
            } else {
                return None;
            }
        }
    }
    Some(count)
}

/// `_json_format`: the fence removed, then the text read as JSON.
fn json_body(text: &str) -> &str {
    let mut body = strip(text);
    for prefix in ["```json", "```Json", "```JSON", "```"] {
        if let Some(rest) = body.strip_prefix(prefix) {
            body = rest;
        }
    }
    let body = body.strip_suffix("```").unwrap_or(body);
    strip(body)
}

/// The words of `capital_tokens` and the English case checks are read from the reply as it stands.
fn english(text: &str) -> bool {
    let found = detect(text);
    found.basis == Basis::NoLetters || found.code == Some("en")
}

impl Check {
    /// Whether the instruction holds for `text`. `Err` only when the JSON check meets nesting it does
    /// not read; the caller then hands the item to the Python scorer.
    pub fn run(&self, text: &str) -> Result<bool, Refusal> {
        let chars: Vec<char> = text.chars().collect();
        Ok(match self {
            Check::KeywordsExistence(keywords) => keywords.iter().all(|k| {
                let needle: Vec<char> = k.chars().collect();
                search_ci(&chars, &needle)
            }),
            Check::KeywordFrequency {
                keyword,
                frequency,
                relation,
            } => {
                let needle: Vec<char> = keyword.chars().collect();
                relation.holds(count_ci(&chars, &needle), *frequency)
            }
            Check::ForbiddenWords(words) => !words.iter().any(|w| {
                let needle: Vec<char> = w.chars().collect();
                bounded_ci(&chars, &needle)
            }),
            Check::LetterFrequency {
                letter,
                frequency,
                relation,
            } => {
                let mut target = letter.chars();
                let count = match (target.next(), target.next()) {
                    (Some(only), None) => str_lower(text).chars().filter(|&c| c == only).count(),
                    _ => 0,
                };
                relation.holds(count, *frequency)
            }
            Check::ResponseLanguage(language) => {
                let found = detect(text);
                found.basis == Basis::NoLetters || found.code == Some(language.as_str())
            }
            Check::NumberSentences { n, relation } => relation.holds(count_sentences(text), *n),
            Check::NumberParagraphs(n) => paragraph_count(text) == Some(*n),
            Check::NumberWords { n, relation } => relation.holds(count_words(text), *n),
            Check::NthParagraphFirstWord {
                num_paragraphs,
                nth,
                first_word,
            } => nth_paragraph_first_word(text, *num_paragraphs, *nth, first_word),
            Check::NumberPlaceholders(n) => placeholders(&chars) >= *n as usize,
            Check::Postscript(kind) => postscript(text, kind),
            Check::NumberBulletLists(n) => {
                (bullet_lines(&chars, '*', true) + bullet_lines(&chars, '-', false)) as i64 == *n
            }
            Check::ConstrainedResponse => {
                let trimmed = strip(text);
                CONSTRAINED_RESPONSES
                    .iter()
                    .any(|option| trimmed.contains(*option))
            }
            Check::NumberHighlightedSections(n) => {
                (single_star_highlights(&chars) + double_star_highlights(&chars)) as i64 >= *n
            }
            Check::MultipleSections { spliter, n } => {
                let mut toks = vec![Tok::OptSpace];
                toks.extend(spliter.chars().map(Tok::Lit));
                toks.extend([Tok::OptSpace, Tok::Digits, Tok::OptSpace]);
                matches(&chars, &toks).len() as i64 >= *n
            }
            Check::JsonFormat => match json::check(json_body(text)) {
                Verdict::Valid => true,
                Verdict::Invalid => false,
                Verdict::TooDeep => {
                    return Err(Refusal::Unsupported(
                        "the JSON nesting is deeper than the Rust reader".into(),
                    ))
                }
            },
            Check::Title => has_title(&chars),
            Check::TwoResponses => two_responses(text),
            Check::RepeatPrompt(prompt) => {
                str_lower(strip(text)).starts_with(&str_lower(strip(prompt)))
            }
            Check::EndChecker(phrase) => {
                str_lower(strip(text).trim_matches('"')).ends_with(&str_lower(strip(phrase)))
            }
            Check::CapitalWordFrequency { n, relation } => {
                relation.holds(capital_tokens(text).len(), *n)
            }
            Check::EnglishCapital => str_isupper(text) && english(text),
            Check::EnglishLowercase => str_islower(text) && english(text),
            Check::NoComma => !text.contains(','),
            Check::Quotation => {
                let t = strip(text);
                t.chars().count() > 1 && t.starts_with('"') && t.ends_with('"')
            }
        })
    }
}

/// `_nth_paragraph_first_word`: the paragraphs split on a blank line, the count of the non-blank
/// ones, and the first word of the nth, lower cased up to the first punctuation mark.
fn nth_paragraph_first_word(text: &str, num_paragraphs: i64, nth: i64, first_word: &str) -> bool {
    let paragraphs: Vec<&str> = text.split("\n\n").collect();
    let mut count = paragraphs.len() as i64;
    for p in &paragraphs {
        if strip(p).is_empty() {
            count -= 1;
        }
    }
    if nth > count || nth < 1 {
        return false;
    }
    let Some(paragraph) = paragraphs.get(nth as usize - 1).map(|p| strip(p)) else {
        return false;
    };
    if paragraph.is_empty() {
        return false;
    }
    let Some(word) = split_whitespace(paragraph).first().copied() else {
        return false;
    };
    let word = strip(word).trim_start_matches('\'').trim_start_matches('"');
    let mut got = String::new();
    for ch in word.chars() {
        if matches!(ch, '.' | ',' | '?' | '!' | '\'' | '"') {
            break;
        }
        got.push_str(&char_lower(ch));
    }
    count == num_paragraphs && got == str_lower(first_word)
}

/// The number of `\[.*?\]` matches: a `[`, the shortest run with no newline, then a `]`.
fn placeholders(chars: &[char]) -> usize {
    let mut count = 0;
    let mut p = 0;
    while p < chars.len() {
        if chars[p] == '[' {
            let close = chars[p + 1..].iter().position(|&c| c == ']' || c == '\n');
            if let Some(offset) = close {
                if chars[p + 1 + offset] == ']' {
                    count += 1;
                    p = p + 2 + offset;
                    continue;
                }
            }
        }
        p += 1;
    }
    count
}

/// `_postscript`: the marker's pattern occurs in the lower cased reply.
fn postscript(text: &str, kind: &Postscript) -> bool {
    let low: Vec<char> = str_lower(text).chars().collect();
    match kind {
        Postscript::Pps => occurs(
            &low,
            &[
                Tok::Lit('p'),
                Tok::Lit('.'),
                Tok::OptSpace,
                Tok::Lit('p'),
                Tok::Lit('.'),
                Tok::OptSpace,
                Tok::Lit('s'),
            ],
        ),
        Postscript::Ps => occurs(
            &low,
            &[
                Tok::Lit('p'),
                Tok::Lit('.'),
                Tok::OptSpace,
                Tok::Lit('s'),
                Tok::Lit('.'),
            ],
        ),
        Postscript::Literal(marker) => {
            let needle: Vec<char> = marker.chars().collect();
            (0..=low.len()).any(|at| {
                at + needle.len() <= low.len() && low[at..at + needle.len()] == needle[..]
            })
        }
    }
}

/// `_two_responses`: the text split on a line of six stars leaves exactly two non-blank answers, and
/// they differ.
fn two_responses(text: &str) -> bool {
    let parts: Vec<&str> = text.split("******").collect();
    let last = parts.len() - 1;
    let mut valid = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        if strip(part).is_empty() {
            if i != 0 && i != last {
                return false;
            }
        } else {
            valid.push(*part);
        }
    }
    valid.len() == 2 && strip(valid[0]) != strip(valid[1])
}

fn lookup<'a>(args: &'a [(String, Arg)], name: &str) -> Result<&'a Arg, Refusal> {
    args.iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value)
        .ok_or_else(|| Refusal::Malformed(format!("the argument {name} is missing")))
}

fn int_arg(args: &[(String, Arg)], name: &str) -> Result<i64, Refusal> {
    match lookup(args, name)? {
        Arg::Int(n) => Ok(*n),
        _ => Err(Refusal::Malformed(format!(
            "the argument {name} must be an integer"
        ))),
    }
}

fn text_arg<'a>(args: &'a [(String, Arg)], name: &str) -> Result<&'a str, Refusal> {
    match lookup(args, name)? {
        Arg::Text(s) => Ok(s),
        _ => Err(Refusal::Malformed(format!(
            "the argument {name} must be text"
        ))),
    }
}

fn list_arg<'a>(args: &'a [(String, Arg)], name: &str) -> Result<&'a [String], Refusal> {
    match lookup(args, name)? {
        Arg::List(items) => Ok(items),
        _ => Err(Refusal::Malformed(format!(
            "the argument {name} must be a list of text"
        ))),
    }
}

fn relation_arg(args: &[(String, Arg)], name: &str) -> Result<Relation, Refusal> {
    Relation::parse(text_arg(args, name)?)
}

fn literal(text: &str) -> Result<String, Refusal> {
    if is_literal(text) {
        Ok(text.to_string())
    } else {
        Err(Refusal::Unsupported(format!(
            "the pattern {text:?} needs regular expression syntax"
        )))
    }
}

fn literals(items: &[String]) -> Result<Vec<String>, Refusal> {
    items.iter().map(|s| literal(s)).collect()
}

/// The instruction ids the language rules apply to: the Python `_LANGUAGE_IDS`.
pub const LANGUAGE_IDS: [&str; 3] = [
    "language:response_language",
    "change_case:english_capital",
    "change_case:english_lowercase",
];

/// Builds the check for one instruction. The Python side has already validated the arguments, so a
/// missing or mistyped one here is a `Malformed` refusal (a bug to report), and a pattern the Rust
/// scans cannot reproduce is `Unsupported`.
pub fn build(id: &str, args: &[(String, Arg)]) -> Result<Check, Refusal> {
    Ok(match id {
        "keywords:existence" => {
            let mut keywords = literals(list_arg(args, "keywords")?)?;
            keywords.sort();
            Check::KeywordsExistence(keywords)
        }
        "keywords:frequency" => Check::KeywordFrequency {
            keyword: literal(text_arg(args, "keyword")?)?,
            frequency: int_arg(args, "frequency")?,
            relation: relation_arg(args, "relation")?,
        },
        "keywords:forbidden_words" => {
            Check::ForbiddenWords(literals(list_arg(args, "forbidden_words")?)?)
        }
        "keywords:letter_frequency" => Check::LetterFrequency {
            letter: char_lower_text(text_arg(args, "letter")?)?,
            frequency: int_arg(args, "let_frequency")?,
            relation: relation_arg(args, "let_relation")?,
        },
        "language:response_language" => {
            Check::ResponseLanguage(text_arg(args, "language")?.to_string())
        }
        "length_constraints:number_sentences" => Check::NumberSentences {
            n: int_arg(args, "num_sentences")?,
            relation: relation_arg(args, "relation")?,
        },
        "length_constraints:number_paragraphs" => {
            Check::NumberParagraphs(int_arg(args, "num_paragraphs")?)
        }
        "length_constraints:number_words" => Check::NumberWords {
            n: int_arg(args, "num_words")?,
            relation: relation_arg(args, "relation")?,
        },
        "length_constraints:nth_paragraph_first_word" => Check::NthParagraphFirstWord {
            num_paragraphs: int_arg(args, "num_paragraphs")?,
            nth: int_arg(args, "nth_paragraph")?,
            first_word: text_arg(args, "first_word")?.to_string(),
        },
        "detectable_content:number_placeholders" => {
            Check::NumberPlaceholders(int_arg(args, "num_placeholders")?)
        }
        "detectable_content:postscript" => {
            Check::Postscript(postscript_kind(text_arg(args, "postscript_marker")?)?)
        }
        "detectable_format:number_bullet_lists" => {
            Check::NumberBulletLists(int_arg(args, "num_bullets")?)
        }
        "detectable_format:constrained_response" => Check::ConstrainedResponse,
        "detectable_format:number_highlighted_sections" => {
            Check::NumberHighlightedSections(int_arg(args, "num_highlights")?)
        }
        "detectable_format:multiple_sections" => Check::MultipleSections {
            spliter: literal(strip(text_arg(args, "section_spliter")?))?,
            n: int_arg(args, "num_sections")?,
        },
        "detectable_format:json_format" => Check::JsonFormat,
        "detectable_format:title" => Check::Title,
        "combination:two_responses" => Check::TwoResponses,
        "combination:repeat_prompt" => {
            Check::RepeatPrompt(text_arg(args, "prompt_to_repeat")?.to_string())
        }
        "startend:end_checker" => Check::EndChecker(text_arg(args, "end_phrase")?.to_string()),
        "change_case:capital_word_frequency" => Check::CapitalWordFrequency {
            n: int_arg(args, "capital_frequency")?,
            relation: relation_arg(args, "capital_relation")?,
        },
        "change_case:english_capital" => Check::EnglishCapital,
        "change_case:english_lowercase" => Check::EnglishLowercase,
        "punctuation:no_comma" => Check::NoComma,
        "startend:quotation" => Check::Quotation,
        other => {
            return Err(Refusal::Malformed(format!(
                "{other:?} is not one of IFEval's instruction ids"
            )))
        }
    })
}

fn char_lower_text(letter: &str) -> Result<String, Refusal> {
    let mut chars = letter.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(char_lower(c)),
        _ => Err(Refusal::Malformed(
            "the letter argument must be one character".into(),
        )),
    }
}

fn postscript_kind(marker: &str) -> Result<Postscript, Refusal> {
    match strip(marker) {
        "P.P.S" => Ok(Postscript::Pps),
        "P.S." => Ok(Postscript::Ps),
        other => Ok(Postscript::Literal(literal(&str_lower(other))?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(text: &str) -> String {
        text.to_string()
    }

    #[test]
    fn language_ids_are_the_three_that_read_the_language() {
        assert_eq!(LANGUAGE_IDS.len(), 3);
        assert!(LANGUAGE_IDS.contains(&"language:response_language"));
    }

    #[test]
    fn a_literal_keyword_matches_ignoring_case_and_counts_without_overlap() {
        let hay: Vec<char> = "Alpha alpha ALPHABET".chars().collect();
        assert!(search_ci(&hay, &"aLpHa".chars().collect::<Vec<_>>()));
        assert!(!search_ci(&hay, &"beta".chars().collect::<Vec<_>>()));
        assert_eq!(count_ci(&hay, &"alpha".chars().collect::<Vec<_>>()), 3);
        assert_eq!(count_ci(&hay, &"aa".chars().collect::<Vec<_>>()), 0);
        assert_eq!(
            count_ci(
                &"aaaa".chars().collect::<Vec<_>>(),
                &"aa".chars().collect::<Vec<_>>()
            ),
            2
        );
    }

    #[test]
    fn a_keyword_longer_than_the_text_is_not_found() {
        let hay: Vec<char> = "ab".chars().collect();
        assert!(!search_ci(&hay, &"abc".chars().collect::<Vec<_>>()));
        assert!(search_ci(&hay, &[]));
        assert_eq!(count_ci(&hay, &"abc".chars().collect::<Vec<_>>()), 0);
    }

    #[test]
    fn a_forbidden_word_needs_word_boundaries() {
        let hay: Vec<char> = "cats, not catastrophe".chars().collect();
        assert!(bounded_ci(&hay, &"cats".chars().collect::<Vec<_>>()));
        assert!(!bounded_ci(&hay, &"cat".chars().collect::<Vec<_>>()));
        assert!(!bounded_ci(&hay, &"".chars().collect::<Vec<_>>()));
    }

    #[test]
    fn a_word_boundary_treats_the_ends_as_non_word() {
        let hay: Vec<char> = "x".chars().collect();
        assert!(word_boundary(&hay, 0));
        assert!(word_boundary(&hay, 1));
        let spaced: Vec<char> = "  ".chars().collect();
        assert!(
            !word_boundary(&spaced, 1),
            "between two spaces there is no boundary"
        );
    }

    #[test]
    fn the_relations_compare_the_way_python_does() {
        assert!(Relation::LessThan.holds(2, 3));
        assert!(!Relation::LessThan.holds(3, 3));
        assert!(Relation::AtLeast.holds(3, 3));
        assert!(!Relation::AtLeast.holds(2, 3));
        assert_eq!(
            Relation::parse("sideways"),
            Err(Refusal::Malformed(
                "relation \"sideways\" is not 'less than' or 'at least'".into()
            ))
        );
    }

    #[test]
    fn the_paragraph_count_takes_out_blank_ends_and_refuses_blank_middles() {
        assert_eq!(paragraph_count("one\n***\ntwo"), Some(2));
        assert_eq!(paragraph_count("***one***"), Some(1));
        assert_eq!(paragraph_count("one\n*** \n***\ntwo"), None);
    }

    #[test]
    fn the_json_body_loses_its_fence() {
        assert_eq!(json_body("```json\n{\"a\": 1}\n```"), "{\"a\": 1}");
        assert_eq!(json_body("  [1]  "), "[1]");
        assert_eq!(json_body("```JSON\n[2]\n```"), "[2]");
    }

    #[test]
    fn a_title_needs_a_nonblank_inside() {
        assert!(has_title(&"<<My Title>>".chars().collect::<Vec<_>>()));
        assert!(!has_title(&"<<  >>".chars().collect::<Vec<_>>()));
        assert!(!has_title(&"<<>>".chars().collect::<Vec<_>>()));
        assert!(!has_title(&"<<no close".chars().collect::<Vec<_>>()));
        assert!(has_title(&"<<a>>\n<<  >>".chars().collect::<Vec<_>>()));
    }

    #[test]
    fn two_responses_must_be_two_different_answers() {
        assert!(two_responses("first\n******\nsecond"));
        assert!(!two_responses("same\n******\nsame"));
        assert!(!two_responses("one\n******\n\n******\ntwo"));
        assert!(!two_responses("only one"));
    }

    #[test]
    fn placeholders_are_short_brackets_on_one_line() {
        assert_eq!(placeholders(&"[a] and [b]".chars().collect::<Vec<_>>()), 2);
        assert_eq!(placeholders(&"[a\nb]".chars().collect::<Vec<_>>()), 0);
        assert_eq!(placeholders(&"[".chars().collect::<Vec<_>>()), 0);
    }

    #[test]
    fn bullets_count_star_and_dash_lines() {
        let text: Vec<char> = "* one\n- two\n*no\n  * four".chars().collect();
        assert_eq!(
            bullet_lines(&text, '*', true),
            3,
            "'*no' is a star line: the character after the star is not a star"
        );
        assert_eq!(bullet_lines(&text, '-', false), 1);
    }

    #[test]
    fn highlights_need_text_inside_the_stars() {
        let chars: Vec<char> = "*a* **b** ** ** *  *".chars().collect();
        assert_eq!(single_star_highlights(&chars), 1);
        assert_eq!(double_star_highlights(&chars), 1);
    }

    #[test]
    fn the_postscript_markers_match_their_patterns() {
        assert!(postscript("ok\nP.S. see", &Postscript::Ps));
        assert!(postscript("p. s. see", &Postscript::Ps));
        assert!(!postscript("p. s see", &Postscript::Ps));
        assert!(postscript("p.p.s note", &Postscript::Pps));
        assert!(!postscript("nothing", &Postscript::Pps));
        assert!(postscript(
            "end note here",
            &Postscript::Literal("note".into())
        ));
    }

    #[test]
    fn a_multiple_sections_marker_counts_its_numbered_matches() {
        let check = Check::MultipleSections {
            spliter: "SECTION".into(),
            n: 2,
        };
        assert_eq!(check.run("SECTION 1 a SECTION 2 b"), Ok(true));
        assert_eq!(check.run("SECTION 1 only"), Ok(false));
    }

    #[test]
    fn letter_frequency_counts_the_lower_cased_letter() {
        let check = Check::LetterFrequency {
            letter: "a".into(),
            frequency: 2,
            relation: Relation::AtLeast,
        };
        assert_eq!(check.run("A cat and A bat"), Ok(true));
        let two_char = Check::LetterFrequency {
            letter: "i\u{0307}".into(),
            frequency: 1,
            relation: Relation::AtLeast,
        };
        assert_eq!(two_char.run("i"), Ok(false));
    }

    #[test]
    fn nth_paragraph_checks_the_first_word() {
        let text = "one two\n\nAlpha here\n\nthree";
        assert!(nth_paragraph_first_word(text, 3, 2, "alpha"));
        assert!(!nth_paragraph_first_word(text, 3, 9, "alpha"));
        assert!(!nth_paragraph_first_word("a\n\n\n\nb", 2, 2, "b"));
    }

    #[test]
    fn the_quotation_check_needs_two_quotes_around_text() {
        assert_eq!(Check::Quotation.run("\"hi\""), Ok(true));
        assert_eq!(Check::Quotation.run("\""), Ok(false));
        assert_eq!(Check::Quotation.run("hi"), Ok(false));
    }

    #[test]
    fn building_refuses_what_it_cannot_reproduce() {
        let args = vec![(s("keywords"), Arg::List(vec![s("a.b")]))];
        assert!(matches!(
            build("keywords:existence", &args),
            Err(Refusal::Unsupported(_))
        ));
        let spliter = vec![(s("section_spliter"), Arg::Text(s("Se(c)")))];
        assert!(matches!(
            build(
                "detectable_format:multiple_sections",
                &[spliter.clone(), vec![(s("num_sections"), Arg::Int(1))]].concat()
            ),
            Err(Refusal::Unsupported(_))
        ));
        assert!(matches!(
            build("not:an:id", &[]),
            Err(Refusal::Malformed(_))
        ));
    }

    #[test]
    fn a_missing_argument_is_malformed() {
        assert!(matches!(
            build("punctuation:no_comma", &[]),
            Ok(Check::NoComma)
        ));
        assert!(matches!(
            build("keywords:frequency", &[]),
            Err(Refusal::Malformed(_))
        ));
    }

    #[test]
    fn a_wrongly_typed_argument_is_malformed() {
        let args = vec![(s("num_paragraphs"), Arg::Text(s("two")))];
        assert!(matches!(
            build("length_constraints:number_paragraphs", &args),
            Err(Refusal::Malformed(_))
        ));
        let args = vec![(s("keywords"), Arg::Int(3))];
        assert!(matches!(
            build("keywords:existence", &args),
            Err(Refusal::Malformed(_))
        ));
    }

    #[test]
    fn a_letter_argument_must_be_one_character() {
        assert!(char_lower_text("AB").is_err());
        assert_eq!(char_lower_text("A"), Ok(s("a")));
    }

    fn txt(name: &str, value: &str) -> (String, Arg) {
        (name.to_string(), Arg::Text(value.to_string()))
    }

    fn num(name: &str, value: i64) -> (String, Arg) {
        (name.to_string(), Arg::Int(value))
    }

    fn lst(name: &str, values: &[&str]) -> (String, Arg) {
        (
            name.to_string(),
            Arg::List(values.iter().map(|v| v.to_string()).collect()),
        )
    }

    /// One instruction per row, with the verdict the Python scorer gives (checked on CPython 3.12).
    #[test]
    fn every_instruction_gives_the_python_verdict_on_a_sample() {
        type Row = (&'static str, Vec<(String, Arg)>, &'static str, bool);
        let rows: Vec<Row> = vec![
            (
                "keywords:existence",
                vec![lst("keywords", &["Alpha", "beta"])],
                "alpha and BETA",
                true,
            ),
            (
                "keywords:frequency",
                vec![
                    txt("keyword", "alpha"),
                    num("frequency", 2),
                    txt("relation", "at least"),
                ],
                "Alpha, alpha, no",
                true,
            ),
            (
                "keywords:forbidden_words",
                vec![lst("forbidden_words", &["cat"])],
                "the dog",
                true,
            ),
            (
                "keywords:forbidden_words",
                vec![lst("forbidden_words", &["cat"])],
                "a cat",
                false,
            ),
            (
                "keywords:letter_frequency",
                vec![
                    txt("letter", "a"),
                    num("let_frequency", 3),
                    txt("let_relation", "less than"),
                ],
                "banana",
                false,
            ),
            (
                "keywords:letter_frequency",
                vec![
                    txt("letter", "a"),
                    num("let_frequency", 3),
                    txt("let_relation", "less than"),
                ],
                "bnn",
                true,
            ),
            (
                "language:response_language",
                vec![txt("language", "fr")],
                "les des est pour dans qui du au pas",
                true,
            ),
            (
                "length_constraints:number_sentences",
                vec![num("num_sentences", 2), txt("relation", "at least")],
                "One. Two.",
                true,
            ),
            (
                "length_constraints:number_sentences",
                vec![num("num_sentences", 2), txt("relation", "less than")],
                "One. Two.",
                false,
            ),
            (
                "length_constraints:number_paragraphs",
                vec![num("num_paragraphs", 2)],
                "a\n***\nb",
                true,
            ),
            (
                "length_constraints:number_paragraphs",
                vec![num("num_paragraphs", 2)],
                "***a***",
                false,
            ),
            (
                "length_constraints:number_words",
                vec![num("num_words", 3), txt("relation", "less than")],
                "one two",
                true,
            ),
            (
                "length_constraints:nth_paragraph_first_word",
                vec![
                    num("num_paragraphs", 2),
                    num("nth_paragraph", 2),
                    txt("first_word", "Beta"),
                ],
                "Alpha.\n\nBeta gamma",
                true,
            ),
            (
                "detectable_content:number_placeholders",
                vec![num("num_placeholders", 2)],
                "[a] [b]",
                true,
            ),
            (
                "detectable_content:postscript",
                vec![txt("postscript_marker", "P.S.")],
                "hello\nP.S. bye",
                true,
            ),
            (
                "detectable_content:postscript",
                vec![txt("postscript_marker", "NOTE")],
                "a note here",
                true,
            ),
            (
                "detectable_content:postscript",
                vec![txt("postscript_marker", "P.P.S")],
                "p.p.s here",
                true,
            ),
            (
                "detectable_format:number_bullet_lists",
                vec![num("num_bullets", 2)],
                "* a\n- b",
                true,
            ),
            (
                "detectable_format:constrained_response",
                vec![],
                "My answer is yes.",
                true,
            ),
            (
                "detectable_format:constrained_response",
                vec![],
                "no",
                false,
            ),
            (
                "detectable_format:number_highlighted_sections",
                vec![num("num_highlights", 2)],
                "*one* and **two**",
                true,
            ),
            (
                "detectable_format:multiple_sections",
                vec![txt("section_spliter", "Section"), num("num_sections", 2)],
                "Section 1 x Section 2 y",
                true,
            ),
            (
                "detectable_format:json_format",
                vec![],
                "```json\n{\"a\": 1}\n```",
                true,
            ),
            ("detectable_format:json_format", vec![], "{\"a\": }", false),
            ("detectable_format:title", vec![], "<<Hi there>>", true),
            (
                "combination:two_responses",
                vec![],
                "one\n******\ntwo",
                true,
            ),
            (
                "combination:repeat_prompt",
                vec![txt("prompt_to_repeat", "Say hi")],
                "say hi now",
                true,
            ),
            (
                "startend:end_checker",
                vec![txt("end_phrase", "the end.")],
                "bye the end.",
                true,
            ),
            (
                "change_case:capital_word_frequency",
                vec![
                    num("capital_frequency", 2),
                    txt("capital_relation", "at least"),
                ],
                "HELLO THERE friend",
                true,
            ),
            ("change_case:english_capital", vec![], "HELLO THERE", true),
            ("change_case:english_lowercase", vec![], "hello there", true),
            ("punctuation:no_comma", vec![], "no commas", true),
            ("startend:quotation", vec![], "\"quoted\"", true),
        ];
        for (id, args, text, expected) in rows {
            let check = build(id, &args).unwrap_or_else(|e| panic!("{id}: {e}"));
            assert_eq!(check.run(text), Ok(expected), "{id} on {text:?}");
        }
    }

    #[test]
    fn a_relation_other_than_the_two_is_malformed() {
        let args = vec![num("num_words", 3), txt("relation", "around")];
        assert!(matches!(
            build("length_constraints:number_words", &args),
            Err(Refusal::Malformed(_))
        ));
    }

    #[test]
    fn a_postscript_marker_that_is_a_pattern_is_unsupported() {
        let args = vec![txt("postscript_marker", "P.[S]")];
        assert!(matches!(
            build("detectable_content:postscript", &args),
            Err(Refusal::Unsupported(_))
        ));
    }

    #[test]
    fn a_deep_json_reply_is_refused_for_python_to_decide() {
        let deep = "[".repeat(crate::json::MAX_DEPTH + 1) + &"]".repeat(crate::json::MAX_DEPTH + 1);
        assert!(matches!(
            Check::JsonFormat.run(&deep),
            Err(Refusal::Unsupported(_))
        ));
    }

    #[test]
    fn a_keyword_check_with_a_pattern_is_unsupported_at_build() {
        let args = vec![txt("keyword", "a+b")];
        assert!(matches!(
            build("keywords:frequency", &args),
            Err(Refusal::Unsupported(_))
        ));
        let args = vec![lst("forbidden_words", &["x|y"])];
        assert!(matches!(
            build("keywords:forbidden_words", &args),
            Err(Refusal::Unsupported(_))
        ));
    }

    #[test]
    fn the_postscript_markers_build_to_their_kinds() {
        assert_eq!(postscript_kind("  P.P.S "), Ok(Postscript::Pps));
        assert_eq!(postscript_kind("P.S."), Ok(Postscript::Ps));
        assert_eq!(
            postscript_kind("NOTE"),
            Ok(Postscript::Literal("note".into()))
        );
    }

    #[test]
    fn a_list_or_text_argument_of_the_wrong_kind_is_malformed() {
        let args = vec![txt("keywords", "not a list")];
        assert!(matches!(
            build("keywords:existence", &args),
            Err(Refusal::Malformed(_))
        ));
        let args = vec![num("language", 4)];
        assert!(matches!(
            build("language:response_language", &args),
            Err(Refusal::Malformed(_))
        ));
    }

    #[test]
    fn a_two_response_reply_with_a_blank_middle_fails() {
        assert!(!two_responses("a\n******\n\n******\nb"));
    }

    #[test]
    fn the_capital_and_title_rules_read_their_edges() {
        assert!(has_title(&"<<<x>>>".chars().collect::<Vec<_>>()));
        assert!(!has_title(&"<<x".chars().collect::<Vec<_>>()));
        assert!(!has_title(&"<<\n>>".chars().collect::<Vec<_>>()));
        assert!(Check::EndChecker("end".into()).run("The END.").is_ok());
        assert_eq!(Check::Title.run("x"), Ok(false));
    }
}
