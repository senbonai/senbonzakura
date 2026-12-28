// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

use sz_bench_items::prompts::{
    letter_prompt, likelihood_requests, mc_loglik_requests, mc_question, LikelihoodKind,
    PromptError,
};

fn ch(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| s.to_string()).collect()
}

#[test]
fn letter_prompt_with_a_subject_matches_the_python_text() {
    let got = letter_prompt(
        "q1",
        Some("astronomy"),
        "  What is Mars?  ",
        &ch(&["red", "blue"]),
    )
    .unwrap();
    assert_eq!(
        got,
        "The following are multiple choice questions (with answers) about astronomy.\n\nWhat is Mars?\nA. red\nB. blue\nAnswer:"
    );
}

#[test]
fn letter_prompt_without_a_subject_uses_the_plain_head() {
    let got = mc_question("q2", None, "Q", &ch(&["x", "y", "z"])).unwrap();
    assert_eq!(
        got,
        "The following is a multiple choice question (with the answer).\n\nQ\nA. x\nB. y\nC. z"
    );
}

#[test]
fn a_choice_count_outside_two_to_sixteen_is_refused() {
    let one = mc_question("q3", None, "Q", &ch(&["x"]));
    assert_eq!(
        one,
        Err(PromptError::ChoiceCount {
            id: "q3".into(),
            count: 1
        })
    );
    let seventeen: Vec<String> = (0..17).map(|i| i.to_string()).collect();
    let err = mc_question("q4", None, "Q", &seventeen).unwrap_err();
    assert_eq!(
        err.message(),
        "item q4 has 17 choices; letters cover 2 to 16."
    );
    let sixteen: Vec<String> = (0..16).map(|i| i.to_string()).collect();
    assert!(mc_question("q5", None, "Q", &sixteen)
        .unwrap()
        .contains("P. 15"));
}

#[test]
fn loglik_requests_strip_each_option_and_share_the_context() {
    let got = mc_loglik_requests(" Why? ", &ch(&[" yes ", "no"]));
    assert_eq!(
        got,
        vec![
            ("Question: Why?\nAnswer:".to_string(), " yes".to_string()),
            ("Question: Why?\nAnswer:".to_string(), " no".to_string()),
        ]
    );
}

#[test]
fn last_word_uses_the_prompt_unstripped_and_the_answer_stripped() {
    let got = likelihood_requests(
        LikelihoodKind::LastWord,
        "l1",
        "The end of the",
        " door ",
        None,
        &[],
    )
    .unwrap();
    assert_eq!(
        got,
        vec![("The end of the".to_string(), " door".to_string())]
    );
}

#[test]
fn blank_items_keep_a_suffix_that_already_starts_with_a_space() {
    let got = likelihood_requests(
        LikelihoodKind::Blank,
        "w1",
        "",
        "",
        Some(("The cat sat on the ", " mat.")),
        &ch(&["red", "blue"]),
    )
    .unwrap();
    assert_eq!(
        got[0],
        ("The cat sat on the red".to_string(), " mat.".to_string())
    );
    assert_eq!(got[1].1, " mat.");
}

#[test]
fn blank_items_add_a_space_to_a_suffix_without_one() {
    let got = likelihood_requests(
        LikelihoodKind::Blank,
        "w2",
        "",
        "",
        Some(("a", "b")),
        &ch(&["x"]),
    )
    .unwrap();
    assert_eq!(got, vec![("ax".to_string(), " b".to_string())]);
}

#[test]
fn blank_items_missing_a_field_or_an_option_are_refused() {
    let no_pair = likelihood_requests(LikelihoodKind::Blank, "w3", "", "", None, &ch(&["x"]));
    assert_eq!(
        no_pair.unwrap_err().message(),
        "WinoGrande item w3 lacks its prefix, suffix or options."
    );
    let no_options =
        likelihood_requests(LikelihoodKind::Blank, "w4", "", "", Some(("a", "b")), &[]);
    assert!(matches!(no_options, Err(PromptError::BlankFields { .. })));
}

#[test]
fn option_items_with_no_options_are_refused() {
    let err = likelihood_requests(LikelihoodKind::Options, "o1", "P", "", None, &[]).unwrap_err();
    assert_eq!(err.message(), "item o1 has no options to score.");
    let got =
        likelihood_requests(LikelihoodKind::Options, "o2", "P", "", None, &ch(&[" a"])).unwrap();
    assert_eq!(got, vec![("P".to_string(), " a".to_string())]);
}
