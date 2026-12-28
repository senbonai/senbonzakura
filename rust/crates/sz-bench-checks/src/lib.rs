// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The IFEval checkers, as a pure crate. No Python, no dependencies.
//!
//! The Python scorer in `scorers/ifeval.py` marks a reply against 25 instructions, strict and loose.
//! This crate does the same marking in Rust. It is a port, not a second design: every rule keeps the
//! Python arithmetic, scan order and refusals, and the Python path stays the default until the parity
//! test in `tests/test_bench_checks_parity.py` shows the two agree on every item it runs.
//!
//! What is here: the `str` predicates the rules depend on (`pyunicode`, with tables read from CPython
//! in `tables.rs`), the language guesser (`lang`), the counting rules (`text`), the JSON validity rule
//! (`json`), the checks (`checks`), and the marking of one reply (`score`). `data.rs` holds the word
//! lists and script blocks, copied from the Python modules by a generator, so they cannot drift.
//!
//! What is not here: argument validation, the truncation and length rules, the aggregate figures and
//! the score record. Those stay in Python, where their error messages and rounding already are.
//!
//! Anything the Rust scans cannot reproduce exactly (a keyword that is a regular expression, a JSON
//! nesting past `json::MAX_DEPTH`) is refused with `Refusal::Unsupported`, and the caller uses the
//! Python scorer for that item. Nothing is guessed.

#![forbid(unsafe_code)]

pub mod checks;
pub mod data;
pub mod json;
pub mod lang;
pub mod pyunicode;
pub mod score;
pub mod tables;
pub mod text;

pub use checks::Check;
pub use lang::{Basis, Detection};
pub use score::{loose_variants, score, Outcome};

/// One argument of an instruction, as the Python caller passed it.
#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
    /// A non-negative or positive integer, clamped by the caller to a range the counts can be
    /// compared with.
    Int(i64),
    /// Text: a keyword, a word, a relation name, a language code, a marker.
    Text(String),
    /// A list of text: keywords, forbidden words.
    List(Vec<String>),
}

/// Why a reply could not be marked here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The input is outside what this crate reproduces exactly. The Python scorer answers instead.
    Unsupported(String),
    /// The input does not fit the instruction. The Python validation should have refused it first,
    /// so this is a bug in the caller, and it is reported as one.
    Malformed(String),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::Unsupported(why) | Refusal::Malformed(why) => f.write_str(why),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_shows_its_reason_whichever_kind_it_is() {
        assert_eq!(
            Refusal::Unsupported("the reason".into()).to_string(),
            "the reason"
        );
        assert_eq!(
            Refusal::Malformed("bad input".into()).to_string(),
            "bad input"
        );
    }

    #[test]
    fn the_crate_root_re_exports_the_marking_entry_points() {
        let out = score("hello", &["punctuation:no_comma".to_string()], &[vec![]]);
        assert_eq!(out.map(|o| o.strict), Ok(vec![true]));
        assert_eq!(loose_variants("a")[0], "a");
        assert_eq!(Basis::Script.as_str(), "script");
        assert_eq!(Check::Title, Check::Title);
    }
}
