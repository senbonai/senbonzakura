// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The egress frame contract: a port of `validate_egress` in the workbench's `sandbox/egress.py`.
//!
//! The research child reports each outbound attempt it sees as one `egress` frame, and the session may
//! send a count frame, `egress_more`, for the events past its cap. This check accepts exactly the shapes
//! the Python contract accepts and refuses the rest, each with a sentence. It does not block anything:
//! the wall around the child does that.
//!
//! The message arrives as JSON text, so it is read with the same scanner as the frame reader and the
//! same caps. A field name may repeat; the last one written wins, as it does in the Python dict.

use std::collections::HashSet;

use super::ipc::{scan, Node};

/// The kinds of attempt the watcher reports (`KINDS` in `egress.py`).
pub const KINDS: [&str; 5] = ["connect", "lookup", "spawn", "fork", "write"];
/// The most characters one target may carry (`MAX_TARGET_CHARS`).
pub const MAX_TARGET_CHARS: usize = 256;
/// The frame type of one reported attempt (`EGRESS_TYPE`).
pub const EGRESS_TYPE: &str = "egress";
/// The frame type of the count past the cap (`MORE_TYPE`).
pub const MORE_TYPE: &str = "egress_more";

/// Checks one egress message and returns it unchanged. The error names the first rule the message breaks.
pub fn validate_egress(text: &str) -> Result<String, String> {
    let fields = match scan(text)? {
        Node::Obj(fields) => fields,
        _ => return Err("an egress frame is one object".to_string()),
    };
    match lookup(&fields, "type") {
        Some(Node::Str(kind)) if kind == MORE_TYPE => check_more(&fields)?,
        Some(Node::Str(kind)) if kind == EGRESS_TYPE => check_event(&fields)?,
        _ => return Err("the frame type is not an egress frame".to_string()),
    }
    Ok(text.to_string())
}

fn check_more(fields: &[(String, Node)]) -> Result<(), String> {
    if !names_are(fields, &["type", "count"]) {
        return Err("an egress count frame carries only its type and its count".to_string());
    }
    check_count(lookup(fields, "count"))
}

fn check_event(fields: &[(String, Node)]) -> Result<(), String> {
    if !names_are(fields, &["type", "kind", "target", "count"]) {
        return Err("an egress frame carries exactly its type, kind, target and count".to_string());
    }
    match lookup(fields, "kind") {
        Some(Node::Str(kind)) if KINDS.contains(&kind.as_str()) => {}
        _ => return Err(format!("an egress kind must be one of {KINDS:?}")),
    }
    match lookup(fields, "target") {
        Some(Node::Str(target)) if target.chars().count() <= MAX_TARGET_CHARS => {}
        _ => {
            return Err(format!(
                "an egress target is text of at most {MAX_TARGET_CHARS} characters"
            ))
        }
    }
    check_count(lookup(fields, "count"))
}

fn check_count(count: Option<&Node>) -> Result<(), String> {
    match count {
        Some(Node::Int(digits)) if is_whole_at_least_one(digits) => Ok(()),
        _ => Err("an egress count is a whole number of at least 1".to_string()),
    }
}

/// An integer literal that is at least 1. Its text is checked, not its value, because a count may be wider
/// than any Rust integer; a leading minus sign or only zeros makes it smaller than 1.
fn is_whole_at_least_one(digits: &str) -> bool {
    !digits.starts_with('-') && digits.bytes().any(|byte| (b'1'..=b'9').contains(&byte))
}

/// The value of the last field with this name, as Python's dict keeps it.
fn lookup<'a>(fields: &'a [(String, Node)], name: &str) -> Option<&'a Node> {
    fields
        .iter()
        .rev()
        .find(|(key, _)| key == name)
        .map(|(_, node)| node)
}

/// Whether the distinct field names are exactly `expected`.
fn names_are(fields: &[(String, Node)], expected: &[&str]) -> bool {
    let names: HashSet<&str> = fields.iter().map(|(key, _)| key.as_str()).collect();
    names.len() == expected.len() && expected.iter().all(|name| names.contains(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(kind: &str, target: &str, count: &str) -> String {
        format!(
            "{{\"type\":\"egress\",\"kind\":\"{kind}\",\"target\":\"{target}\",\"count\":{count}}}"
        )
    }

    fn refusal(text: &str) -> String {
        match validate_egress(text) {
            Ok(_) => panic!("accepted, but should be refused: {text}"),
            Err(reason) => reason,
        }
    }

    #[test]
    fn every_kind_is_accepted_and_the_message_comes_back_unchanged() {
        for kind in KINDS {
            let text = event(kind, "example.org:443", "1");
            assert_eq!(validate_egress(&text), Ok(text.clone()));
        }
    }

    #[test]
    fn a_target_at_the_character_cap_is_accepted_and_one_more_is_refused() {
        let at_cap = event("connect", &"t".repeat(MAX_TARGET_CHARS), "1");
        assert!(validate_egress(&at_cap).is_ok());
        let over = event("connect", &"t".repeat(MAX_TARGET_CHARS + 1), "1");
        assert!(refusal(&over).contains("at most 256 characters"));
    }

    #[test]
    fn a_target_counts_characters_not_bytes() {
        let at_cap = event("write", &"é".repeat(MAX_TARGET_CHARS), "1");
        assert!(validate_egress(&at_cap).is_ok());
    }

    #[test]
    fn an_unknown_kind_is_refused() {
        assert!(refusal(&event("send", "x", "1")).contains("egress kind must be one of"));
    }

    #[test]
    fn a_kind_that_is_not_text_is_refused() {
        let text = "{\"type\":\"egress\",\"kind\":3,\"target\":\"x\",\"count\":1}";
        assert!(refusal(text).contains("egress kind must be one of"));
    }

    #[test]
    fn a_target_that_is_not_text_is_refused() {
        let text = "{\"type\":\"egress\",\"kind\":\"connect\",\"target\":5,\"count\":1}";
        assert!(refusal(text).contains("at most 256 characters"));
    }

    #[test]
    fn a_counts_that_are_not_whole_numbers_of_at_least_one_are_refused() {
        for count in ["0", "-1", "1.0", "1e2", "\"1\"", "true", "null", "[1]"] {
            assert!(
                refusal(&event("fork", "x", count)).contains("whole number of at least 1"),
                "count {count} was not refused"
            );
        }
    }

    #[test]
    fn a_count_wider_than_a_machine_integer_is_accepted_as_a_whole_number() {
        assert!(validate_egress(&event("spawn", "x", "1000000000000000000000000000000")).is_ok());
    }

    #[test]
    fn an_event_with_a_missing_or_extra_field_is_refused() {
        let missing = "{\"type\":\"egress\",\"kind\":\"lookup\",\"count\":1}";
        assert!(refusal(missing).contains("exactly its type, kind, target and count"));
        let extra =
            "{\"type\":\"egress\",\"kind\":\"lookup\",\"target\":\"x\",\"count\":1,\"pid\":2}";
        assert!(refusal(extra).contains("exactly its type, kind, target and count"));
    }

    #[test]
    fn a_repeated_field_name_is_read_last_one_wins_as_in_python() {
        let text = "{\"type\":\"egress\",\"type\":\"egress\",\"kind\":\"lookup\",\"kind\":\"fork\",\"target\":\"x\",\"count\":1}";
        assert!(validate_egress(text).is_ok());
        let bad_last = "{\"type\":\"egress\",\"kind\":\"fork\",\"target\":\"x\",\"count\":1,\"kind\":\"nope\"}";
        assert!(refusal(bad_last).contains("egress kind must be one of"));
    }

    #[test]
    fn a_frame_type_that_is_neither_event_nor_count_is_refused() {
        assert!(refusal("{\"type\":\"stdout\",\"count\":1}").contains("not an egress frame"));
        assert!(refusal("{\"type\":7,\"count\":1}").contains("not an egress frame"));
        assert!(refusal("{\"count\":1}").contains("not an egress frame"));
    }

    #[test]
    fn a_message_that_is_not_one_object_is_refused() {
        assert!(refusal("[]").contains("one object"));
        assert!(refusal("\"egress\"").contains("one object"));
    }

    #[test]
    fn a_count_frame_is_accepted_and_carries_only_its_type_and_count() {
        assert!(validate_egress("{\"type\":\"egress_more\",\"count\":5}").is_ok());
        assert!(refusal("{\"type\":\"egress_more\",\"count\":0}").contains("whole number"));
        assert!(
            refusal("{\"type\":\"egress_more\",\"count\":5,\"kind\":\"fork\"}")
                .contains("only its type and its count")
        );
        assert!(refusal("{\"type\":\"egress_more\"}").contains("only its type and its count"));
    }

    #[test]
    fn a_body_that_is_not_valid_json_is_refused_by_the_scanner() {
        assert!(refusal("{\"type\":").contains("ends too early"));
        assert!(refusal("{\"type\":\"egress\",\"count\":NaN}").contains("not finite"));
    }

    #[test]
    fn a_lone_surrogate_in_a_target_is_refused_because_text_cannot_hold_it() {
        let text = "{\"type\":\"egress\",\"kind\":\"connect\",\"target\":\"\\ud800\",\"count\":1}";
        assert!(refusal(text).contains("lone high surrogate"));
    }
}
