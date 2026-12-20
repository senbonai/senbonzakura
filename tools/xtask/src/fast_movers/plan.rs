// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! What the job would do with each candidate, and the report that says so.
//!
//! The rules are the ones `src/senbonzakura/vendoring.py` already applies to the vendored
//! pins: a release is adopted only once it has aged past the cooldown, the newest such release
//! wins, and a release never replaces one that is already at least as new. The cooldown boundary
//! is inclusive, so a release exactly seven days old qualifies. `boundary_matches_vendoring` pins
//! the same cases the Python tests pin, so the two readings cannot drift apart silently.

use std::fmt::Write as _;

use super::candidates::Ecosystem;
use super::dates::Day;
use super::holds::{self, Hold};
use super::releases::Release;

/// The project's default cooldown, the same value `vendoring.py` uses.
pub const COOLDOWN_DAYS: i64 = 7;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The locked version is already the newest that has aged, or newer.
    Current,
    /// Nothing upstream has cleared the cooldown yet. A real state, not an error.
    NothingAged,
    /// The newest aged release is blocked by a hold.
    Held { version: String, held_on: Day },
    /// The newest aged release would be adopted.
    Due { version: String, published: Day },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub name: String,
    pub ecosystem: Ecosystem,
    pub id: String,
    /// The release the lock pins, without any lane suffix.
    pub current: String,
    /// Every locked version of that release, sorted, one per lane (`2.14.1` and `2.14.1+cpu`).
    pub lanes: Vec<String>,
    pub outcome: Outcome,
}

/// Has this release aged past the cooldown? Inclusive at the boundary, like `vendoring.eligible`.
/// A release dated after today has a negative age and never qualifies.
pub fn eligible(published: Day, today: Day, cooldown: i64) -> bool {
    today.days_since(published) >= cooldown
}

/// The newest release that has cleared the cooldown. Ties on the day go to the later version
/// string, the same tie break `vendoring.choose_release` uses.
pub fn newest_eligible(releases: &[Release], today: Day, cooldown: i64) -> Option<&Release> {
    releases
        .iter()
        .filter(|r| eligible(r.published, today, cooldown))
        .max_by(|a, b| {
            a.published
                .cmp(&b.published)
                .then_with(|| a.version.cmp(&b.version))
        })
}

/// The plan for one candidate.
pub fn decide(
    name: &str,
    current: &str,
    releases: &[Release],
    holds: &[Hold],
    today: Day,
) -> Outcome {
    let Some(best) = newest_eligible(releases, today, COOLDOWN_DAYS) else {
        return Outcome::NothingAged;
    };
    if let Some(now) = releases.iter().find(|r| r.version == current) {
        if now.published >= best.published {
            return Outcome::Current;
        }
    }
    if best.version == current {
        return Outcome::Current;
    }
    if let Some(hold) = holds
        .iter()
        .find(|h| h.name == name && holds::is_active(h, &best.version, today))
    {
        return Outcome::Held {
            version: hold.version.clone(),
            held_on: hold.held_on,
        };
    }
    Outcome::Due {
        version: best.version.clone(),
        published: best.published,
    }
}

/// The markdown report. It depends only on its inputs, and it sorts everything it prints, so the
/// same inputs give the same bytes whatever order they arrived in.
pub fn render(
    today: Day,
    decisions: &[Decision],
    unchecked: &[(String, String)],
    holds: &[Hold],
) -> String {
    let mut sorted: Vec<&Decision> = decisions.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    let mut skipped: Vec<&(String, String)> = unchecked.iter().collect();
    skipped.sort();
    let mut held: Vec<&Hold> = holds.iter().collect();
    held.sort_by(|a, b| (&a.name, &a.version).cmp(&(&b.name, &b.version)));

    let mut out = String::new();
    let _ = writeln!(out, "# Fast mover plan for {today}");
    out.push('\n');
    out.push_str("Plan only. Nothing was bumped, tested, merged or pushed.\n\n");

    out.push_str("## Open holds\n\n");
    if held.is_empty() {
        out.push_str("None.\n\n");
    }
    for h in &held {
        let state = if holds::is_active(h, &h.version, today) {
            "active"
        } else {
            "lapsed"
        };
        let _ = writeln!(
            out,
            "- {} {} failed {} on {} ({state})",
            h.name, h.version, h.step, h.held_on
        );
    }
    if !held.is_empty() {
        out.push('\n');
    }

    out.push_str("## Candidates\n\n");
    out.push_str("| Candidate | Ecosystem | Locked | Outcome |\n|---|---|---|---|\n");
    for d in &sorted {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} |",
            d.name,
            ecosystem_label(d.ecosystem),
            locked_cell(d),
            describe(&d.outcome)
        );
    }
    out.push('\n');

    if !skipped.is_empty() {
        out.push_str("## Unchecked\n\n");
        for (name, reason) in &skipped {
            let _ = writeln!(out, "- {name}: {reason}");
        }
        out.push('\n');
    }

    let transformers_due: Vec<&Decision> = sorted
        .iter()
        .copied()
        .filter(|d| d.id == "transformers" && matches!(d.outcome, Outcome::Due { .. }))
        .collect();
    if !transformers_due.is_empty() {
        out.push_str("## Notes\n\n");
        out.push_str("- A transformers bump also needs `KNOWN_TRANSFORMERS` in `src/senbonzakura/legacyremote.py` to gain the new version, with a test that pins it. The job does not do that edit; it is part of the same change.\n");
    }
    out
}

/// The locked column. A release on two lanes names both, so the reader sees the bump will move both.
fn locked_cell(d: &Decision) -> String {
    if d.lanes.len() > 1 {
        format!("{} (lanes {})", d.current, d.lanes.join(", "))
    } else {
        d.current.clone()
    }
}

fn ecosystem_label(ecosystem: Ecosystem) -> &'static str {
    match ecosystem {
        Ecosystem::PyPi => "PyPI",
        Ecosystem::Crates => "crates.io",
        Ecosystem::Npm => "npm",
    }
}

fn describe(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Current => "current".to_string(),
        Outcome::NothingAged => format!("nothing has cleared the {COOLDOWN_DAYS} day cooldown yet"),
        Outcome::Held { version, held_on } => format!("held at {version} since {held_on}"),
        Outcome::Due { version, published } => format!("due, to {version} (published {published})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel(version: &str, published: &str) -> Release {
        Release {
            version: version.into(),
            published: Day::parse(published).unwrap(),
        }
    }

    fn hold(name: &str, version: &str, on: &str) -> Hold {
        Hold {
            name: name.into(),
            version: version.into(),
            step: "cpu-tests".into(),
            held_on: Day::parse(on).unwrap(),
        }
    }

    fn today() -> Day {
        Day::parse("2026-12-17").unwrap()
    }

    #[test]
    fn boundary_matches_vendoring() {
        // The same cases tools/ci and vendoring.py pin: six days is too young, seven is old enough,
        // the same day is too young, and a future date never qualifies.
        let t = today();
        assert!(
            !eligible(Day::parse("2026-12-11").unwrap(), t, COOLDOWN_DAYS),
            "six days"
        );
        assert!(
            eligible(Day::parse("2026-12-10").unwrap(), t, COOLDOWN_DAYS),
            "seven days"
        );
        assert!(!eligible(t, t, COOLDOWN_DAYS), "same day");
        assert!(
            !eligible(Day::parse("2026-12-20").unwrap(), t, COOLDOWN_DAYS),
            "future"
        );
    }

    #[test]
    fn a_timestamp_counts_from_its_calendar_day() {
        let t = today();
        assert!(eligible(
            Day::parse("2026-12-10T23:59:59Z").unwrap(),
            t,
            COOLDOWN_DAYS
        ));
        assert!(!eligible(
            Day::parse("2026-12-11T00:00:01Z").unwrap(),
            t,
            COOLDOWN_DAYS
        ));
    }

    #[test]
    fn the_newest_aged_release_wins_and_young_ones_are_ignored() {
        let releases = vec![
            rel("1.0", "2026-01-01"),
            rel("1.1", "2026-09-01"),
            rel("1.2", "2026-12-16"),
        ];
        assert_eq!(
            newest_eligible(&releases, today(), COOLDOWN_DAYS)
                .unwrap()
                .version,
            "1.1"
        );
    }

    #[test]
    fn a_tie_on_the_day_goes_to_the_later_version_string() {
        let releases = vec![rel("2.0.0", "2026-09-01"), rel("2.0.1", "2026-09-01")];
        assert_eq!(
            newest_eligible(&releases, today(), COOLDOWN_DAYS)
                .unwrap()
                .version,
            "2.0.1"
        );
    }

    #[test]
    fn nothing_aged_is_a_state_and_not_an_error() {
        let releases = vec![rel("1.0", "2026-12-16")];
        assert!(newest_eligible(&releases, today(), COOLDOWN_DAYS).is_none());
        assert_eq!(
            decide("x", "0.9", &releases, &[], today()),
            Outcome::NothingAged
        );
        assert_eq!(decide("x", "0.9", &[], &[], today()), Outcome::NothingAged);
    }

    #[test]
    fn a_release_already_locked_is_current() {
        let releases = vec![rel("1.0", "2026-01-01"), rel("1.1", "2026-09-01")];
        assert_eq!(
            decide("x", "1.1", &releases, &[], today()),
            Outcome::Current
        );
    }

    #[test]
    fn a_locked_release_newer_than_the_best_aged_one_is_not_downgraded() {
        let releases = vec![rel("1.0", "2026-01-01"), rel("1.2", "2026-12-16")];
        assert_eq!(
            decide("x", "1.2", &releases, &[], today()),
            Outcome::Current
        );
    }

    #[test]
    fn a_locked_version_missing_from_the_index_is_replaced_by_the_newest_aged_one() {
        let releases = vec![rel("1.0", "2026-01-01")];
        assert_eq!(
            decide("x", "0.5", &releases, &[], today()),
            Outcome::Due {
                version: "1.0".into(),
                published: Day::parse("2026-01-01").unwrap()
            }
        );
    }

    #[test]
    fn an_older_locked_version_is_due_for_the_newest_aged_one() {
        let releases = vec![rel("1.0", "2026-01-01"), rel("1.1", "2026-09-01")];
        assert_eq!(
            decide("x", "1.0", &releases, &[], today()),
            Outcome::Due {
                version: "1.1".into(),
                published: Day::parse("2026-09-01").unwrap()
            }
        );
    }

    #[test]
    fn an_active_hold_blocks_only_its_own_candidate() {
        let releases = vec![rel("1.1", "2026-09-01")];
        let holds = vec![hold("rustls", "1.1", "2026-12-10")];
        assert_eq!(
            decide("rustls", "1.0", &releases, &holds, today()),
            Outcome::Held {
                version: "1.1".into(),
                held_on: Day::parse("2026-12-10").unwrap()
            }
        );
        assert_eq!(
            decide("setuptools-rust", "1.0", &releases, &holds, today()),
            Outcome::Due {
                version: "1.1".into(),
                published: Day::parse("2026-09-01").unwrap()
            },
            "a hold on one candidate must not isolate the others as held"
        );
    }

    #[test]
    fn a_newer_release_lifts_a_hold_and_an_old_hold_lapses() {
        let releases = vec![rel("1.1", "2026-09-01"), rel("1.2", "2026-12-08")];
        let holds = vec![hold("rustls", "1.1", "2026-12-10")];
        assert_eq!(
            decide("rustls", "1.0", &releases, &holds, today()),
            Outcome::Due {
                version: "1.2".into(),
                published: Day::parse("2026-12-08").unwrap()
            }
        );
        let releases = vec![rel("1.1", "2026-01-01")];
        let lapsed = vec![hold("rustls", "1.1", "2026-08-01")];
        assert_eq!(
            decide("rustls", "1.0", &releases, &lapsed, today()),
            Outcome::Due {
                version: "1.1".into(),
                published: Day::parse("2026-01-01").unwrap()
            }
        );
    }

    #[test]
    fn the_report_is_identical_whatever_order_its_inputs_arrive_in() {
        let a = Decision {
            name: "b".into(),
            ecosystem: Ecosystem::Npm,
            id: "b".into(),
            current: "1".into(),
            lanes: vec!["1".into()],
            outcome: Outcome::Current,
        };
        let b = Decision {
            name: "a".into(),
            ecosystem: Ecosystem::PyPi,
            id: "a".into(),
            current: "2".into(),
            lanes: vec!["2".into()],
            outcome: Outcome::NothingAged,
        };
        let holds_in_order = vec![hold("z", "1", "2026-12-01"), hold("a", "2", "2026-12-02")];
        let holds_reversed: Vec<Hold> = holds_in_order.iter().rev().cloned().collect();
        let unchecked = vec![
            ("y".to_string(), "x".to_string()),
            ("c".to_string(), "d".to_string()),
        ];
        let unchecked_rev: Vec<(String, String)> = unchecked.iter().rev().cloned().collect();
        let first = render(
            today(),
            &[a.clone(), b.clone()],
            &unchecked,
            &holds_in_order,
        );
        let second = render(today(), &[b, a], &unchecked_rev, &holds_reversed);
        assert_eq!(first, second);
        assert!(first.starts_with("# Fast mover plan for 2026-12-17"));
    }

    #[test]
    fn the_report_lists_holds_first_and_marks_each_one() {
        let holds = vec![
            hold("rustls", "0.23.47", "2026-12-10"),
            hold("old", "1.0", "2026-08-01"),
        ];
        let text = render(today(), &[], &[], &holds);
        let held_at = text.find("## Open holds").unwrap();
        let candidates_at = text.find("## Candidates").unwrap();
        assert!(held_at < candidates_at);
        assert!(text.contains("rustls 0.23.47 failed cpu-tests on 2026-12-10 (active)"));
        assert!(text.contains("old 1.0 failed cpu-tests on 2026-08-01 (lapsed)"));
        assert!(text.contains("Plan only"));
    }

    #[test]
    fn an_empty_plan_says_so_and_names_no_unchecked_section() {
        let text = render(today(), &[], &[], &[]);
        assert!(text.contains("None."));
        assert!(!text.contains("## Unchecked"));
        assert!(!text.contains("## Notes"));
    }

    #[test]
    fn a_release_on_two_lanes_names_both_lanes_in_the_locked_column() {
        let two = Decision {
            name: "torch".into(),
            ecosystem: Ecosystem::PyPi,
            id: "torch".into(),
            current: "2.14.1".into(),
            lanes: vec!["2.14.1".into(), "2.14.1+cpu".into()],
            outcome: Outcome::Current,
        };
        let text = render(today(), &[two], &[], &[]);
        assert!(
            text.contains("| torch | PyPI | 2.14.1 (lanes 2.14.1, 2.14.1+cpu) | current |"),
            "{text}"
        );
    }

    #[test]
    fn a_due_transformers_bump_carries_the_known_transformers_reminder() {
        let due = Decision {
            name: "transformers".into(),
            ecosystem: Ecosystem::PyPi,
            id: "transformers".into(),
            current: "5.20.1".into(),
            lanes: vec!["5.20.1".into()],
            outcome: Outcome::Due {
                version: "5.26.0".into(),
                published: Day::parse("2026-12-01").unwrap(),
            },
        };
        let text = render(today(), &[due], &[], &[]);
        assert!(text.contains("KNOWN_TRANSFORMERS"));
        assert!(text.contains("due, to 5.26.0 (published 2026-12-01)"));
    }

    #[test]
    fn unchecked_candidates_are_listed_with_their_reason() {
        let text = render(
            today(),
            &[],
            &[("windows-sys".into(), "two locked versions".into())],
            &[],
        );
        assert!(text.contains("## Unchecked"));
        assert!(text.contains("- windows-sys: two locked versions"));
    }

    #[test]
    fn every_outcome_has_a_plain_description() {
        assert_eq!(describe(&Outcome::Current), "current");
        assert!(describe(&Outcome::NothingAged).contains("7 day cooldown"));
        assert!(describe(&Outcome::Held {
            version: "1".into(),
            held_on: Day::parse("2026-01-01").unwrap()
        })
        .contains("held at 1"));
        assert_eq!(ecosystem_label(Ecosystem::Crates), "crates.io");
        assert_eq!(ecosystem_label(Ecosystem::Npm), "npm");
    }
}
