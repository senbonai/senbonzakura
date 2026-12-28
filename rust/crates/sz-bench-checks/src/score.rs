// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Marking one reply against its instructions: the strict verdicts, the loose verdicts, and what the
//! language rules saw. This is `score_ifeval` in `scorers/ifeval.py` after its argument checks, which
//! stay on the Python side so their error messages are the Python ones.

use crate::checks::{build, Check, LANGUAGE_IDS};
use crate::lang::{detect, Detection};
use crate::pyunicode::strip;
use crate::{Arg, Refusal};

/// What marking one reply produced. The Python side turns this into the score record.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// Each instruction held as the reply is written.
    pub strict: Vec<bool>,
    /// Each instruction held in one of the loose variants.
    pub loose: Vec<bool>,
    /// The reply is empty or only whitespace, so no instruction holds.
    pub empty: bool,
    /// What the language rules saw, present when an instruction is a language one and the reply is
    /// not empty.
    pub language: Option<Detection>,
}

/// The loose variants: the reply whole, without its first line, without its last line, without
/// either, and each of those with every asterisk removed. The Python order is kept, because the
/// loose verdict only asks whether some variant passes.
pub fn loose_variants(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.split('\n').collect();
    let n = lines.len();
    let first = lines[1..].join("\n");
    let last = lines[..n - 1].join("\n");
    let both = if n >= 2 {
        lines[1..n - 1].join("\n")
    } else {
        String::new()
    };
    let plain = [
        text.to_string(),
        strip(&first).to_string(),
        strip(&last).to_string(),
        strip(&both).to_string(),
    ];
    let starred: Vec<String> = plain.iter().map(|v| v.replace('*', "")).collect();
    plain.into_iter().chain(starred).collect()
}

/// Marks one reply. `ids` and `args` are parallel: `args[i]` holds the arguments of `ids[i]`.
pub fn score(text: &str, ids: &[String], args: &[Vec<(String, Arg)>]) -> Result<Outcome, Refusal> {
    if ids.len() != args.len() {
        return Err(Refusal::Malformed(
            "the instruction ids and their arguments differ in number".into(),
        ));
    }
    let checks: Vec<Check> = ids
        .iter()
        .zip(args)
        .map(|(id, a)| build(id, a))
        .collect::<Result<_, _>>()?;
    let empty = strip(text).is_empty();
    let variants: Vec<String> = if empty {
        Vec::new()
    } else {
        loose_variants(text)
            .into_iter()
            .filter(|v| !strip(v).is_empty())
            .collect()
    };
    let mut strict = Vec::with_capacity(checks.len());
    let mut loose = Vec::with_capacity(checks.len());
    for check in &checks {
        strict.push(!empty && check.run(text)?);
        let mut any_variant = false;
        for variant in &variants {
            if check.run(variant)? {
                any_variant = true;
                break;
            }
        }
        loose.push(!empty && any_variant);
    }
    let language_check = ids.iter().any(|i| LANGUAGE_IDS.contains(&i.as_str()));
    let language = if language_check && !empty {
        Some(detect(text))
    } else {
        None
    };
    Ok(Outcome {
        strict,
        loose,
        empty,
        language,
    })
}

/// Whether a reply is empty or only whitespace, the Python `not text.strip()`.
pub fn is_empty_reply(text: &str) -> bool {
    strip(text).is_empty()
}

/// Exposes one check's verdict for the parity harness, which runs the checks one at a time.
pub fn run_one(id: &str, args: &[(String, Arg)], text: &str) -> Result<bool, Refusal> {
    build(id, args)?.run(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_come_in_python_order_and_drop_nothing() {
        let v = loose_variants("first\n*middle*\nlast");
        assert_eq!(v.len(), 8);
        assert_eq!(v[0], "first\n*middle*\nlast");
        assert_eq!(v[1], "*middle*\nlast");
        assert_eq!(v[2], "first\n*middle*");
        assert_eq!(v[3], "*middle*");
        assert_eq!(v[4], "first\nmiddle\nlast");
        assert_eq!(v[7], "middle");
    }

    #[test]
    fn a_single_line_has_empty_first_last_and_both_variants() {
        let v = loose_variants("only");
        assert_eq!(&v[1..4], &["".to_string(), "".to_string(), "".to_string()]);
    }

    #[test]
    fn an_empty_reply_fails_everything_and_skips_the_checks() {
        let ids = vec!["punctuation:no_comma".to_string()];
        let args = vec![vec![]];
        let out = score("  \n", &ids, &args).unwrap_or_else(|e| panic!("{e:?}"));
        assert!(out.empty);
        assert_eq!(out.strict, vec![false]);
        assert_eq!(out.loose, vec![false]);
        assert!(out.language.is_none());
    }

    #[test]
    fn a_language_check_records_what_it_saw() {
        let ids = vec!["change_case:english_lowercase".to_string()];
        let out = score("hello there", &ids, &[vec![]]).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(out.strict, vec![true]);
        assert!(out.language.is_some());
    }

    #[test]
    fn mismatched_lists_are_malformed() {
        let err = score("x", &["punctuation:no_comma".to_string()], &[]).unwrap_err();
        assert!(matches!(err, Refusal::Malformed(_)));
    }

    #[test]
    fn a_check_that_cannot_be_built_stops_the_whole_reply() {
        let ids = vec!["keywords:existence".to_string()];
        let args = vec![vec![(
            "keywords".to_string(),
            Arg::List(vec!["a.b".to_string()]),
        )]];
        assert!(matches!(
            score("text", &ids, &args),
            Err(Refusal::Unsupported(_))
        ));
    }

    #[test]
    fn run_one_builds_and_checks_a_single_instruction() {
        assert_eq!(run_one("punctuation:no_comma", &[], "no commas"), Ok(true));
        assert_eq!(run_one("punctuation:no_comma", &[], "a, b"), Ok(false));
        assert!(is_empty_reply(" "));
    }
}
