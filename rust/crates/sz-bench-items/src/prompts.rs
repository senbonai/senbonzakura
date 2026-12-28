// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The text the model is shown for each kind of item, built from fields the caller has already read.
//!
//! The strings must be byte identical to what the Python functions build. The caller passes the item's
//! fields as text, with each field converted the way Python converts it (`str(x)`), and this module
//! applies the same `strip` and concatenation the Python does.

use crate::text::py_strip;

/// The option letters, `A` onward. Sets offer at most 16 choices.
pub const LETTERS: &str = "ABCDEFGHIJKLMNOP";

/// Why an item cannot be asked. The message is the plain sentence the Python code raises.
#[derive(Debug, PartialEq, Eq)]
pub enum PromptError {
    /// The item has fewer than 2 or more than 16 choices.
    ChoiceCount { id: String, count: usize },
    /// A WinoGrande style item lacks its prefix, suffix or options.
    BlankFields { id: String },
    /// A likelihood item has no options to score.
    NoOptions { id: String },
}

impl PromptError {
    pub fn message(&self) -> String {
        match self {
            PromptError::ChoiceCount { id, count } => format!(
                "item {id} has {count} choices; letters cover 2 to {}.",
                LETTERS.len()
            ),
            PromptError::BlankFields { id } => {
                format!("WinoGrande item {id} lacks its prefix, suffix or options.")
            }
            PromptError::NoOptions { id } => format!("item {id} has no options to score."),
        }
    }
}

/// The question and its lettered options, without the answer cue. `subject` is the already-formatted
/// subject line, or None when the item names none.
pub fn mc_question(
    id: &str,
    subject: Option<&str>,
    prompt: &str,
    choices: &[String],
) -> Result<String, PromptError> {
    if !(2..=LETTERS.len()).contains(&choices.len()) {
        return Err(PromptError::ChoiceCount {
            id: id.to_string(),
            count: choices.len(),
        });
    }
    let head = match subject {
        Some(s) => {
            format!("The following are multiple choice questions (with answers) about {s}.\n\n")
        }
        None => "The following is a multiple choice question (with the answer).\n\n".to_string(),
    };
    let body = choices
        .iter()
        .enumerate()
        .map(|(i, c)| format!("{}. {c}", &LETTERS[i..i + 1]))
        .collect::<Vec<_>>()
        .join("\n");
    Ok(format!("{head}{}\n{body}", py_strip(prompt)))
}

/// The prompt for a letter scored set: the question, its options, and the answer cue.
pub fn letter_prompt(
    id: &str,
    subject: Option<&str>,
    prompt: &str,
    choices: &[String],
) -> Result<String, PromptError> {
    Ok(format!(
        "{}\nAnswer:",
        mc_question(id, subject, prompt, choices)?
    ))
}

/// (context, continuation) for each option of a multiple choice item scored by likelihood.
pub fn mc_loglik_requests(prompt: &str, choices: &[String]) -> Vec<(String, String)> {
    let ctx = format!("Question: {}\nAnswer:", py_strip(prompt));
    choices
        .iter()
        .map(|c| (ctx.clone(), format!(" {}", py_strip(c))))
        .collect()
}

/// Which likelihood rule a set uses, by what it tests.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum LikelihoodKind {
    /// The last word of a passage, LAMBADA style: the context is the prompt, the continuation the answer.
    LastWord,
    /// A blank filled by one of two options, WinoGrande style.
    Blank,
    /// Each option scored after the question.
    Options,
}

/// (context, continuation) pairs for a likelihood item. `answer` is `str(item["answer"])` and is read
/// only for `LastWord`; `blank` is the `(prefix, suffix)` pair and is read only for `Blank`.
pub fn likelihood_requests(
    kind: LikelihoodKind,
    id: &str,
    prompt: &str,
    answer: &str,
    blank: Option<(&str, &str)>,
    choices: &[String],
) -> Result<Vec<(String, String)>, PromptError> {
    match kind {
        LikelihoodKind::LastWord => {
            Ok(vec![(prompt.to_string(), format!(" {}", py_strip(answer)))])
        }
        LikelihoodKind::Blank => {
            let (prefix, suffix) = match blank {
                Some(pair) if !choices.is_empty() => pair,
                _ => return Err(PromptError::BlankFields { id: id.to_string() }),
            };
            let continuation = if suffix.starts_with(' ') {
                suffix.to_string()
            } else {
                format!(" {suffix}")
            };
            Ok(choices
                .iter()
                .map(|c| (format!("{prefix}{c}"), continuation.clone()))
                .collect())
        }
        LikelihoodKind::Options => {
            if choices.is_empty() {
                return Err(PromptError::NoOptions { id: id.to_string() });
            }
            Ok(choices
                .iter()
                .map(|c| (prompt.to_string(), format!(" {}", py_strip(c))))
                .collect())
        }
    }
}
