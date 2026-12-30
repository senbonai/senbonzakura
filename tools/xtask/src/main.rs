// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Repository gates. Run one with `cargo run --locked --manifest-path tools/xtask/Cargo.toml -- <task>`.

mod check_action_pins;
mod check_pickle_loads;
mod check_user_wording;
mod fast_movers;
mod run_records;
mod sha256;
mod versions;

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    run_cli(&args)
}

/// The whole command line, returning the exit code. Split from `main` so the usage path is
/// testable without starting a process.
fn run_cli(args: &[String]) -> ExitCode {
    dispatch(args).unwrap_or_else(|| {
        eprintln!("usage: xtask check-action-pins | check-pickle-loads | check-user-wording [--root <dir>] | check-run-records [--root <dir>] | check-figures --record FILE --measure NAME --shown FRACTION --engine-root DIR [--python PY] [--timeout-secs S] | versions check|apply|set | fast-movers --today YYYY-MM-DD (--manual | --runner-marker FILE)");
        ExitCode::from(2)
    })
}

/// Runs the named task, or returns `None` when no task has that name.
fn dispatch(args: &[String]) -> Option<ExitCode> {
    let (task, rest) = args.split_first()?;
    match task.as_str() {
        "check-action-pins" => Some(check_action_pins::run(rest)),
        "check-pickle-loads" => Some(check_pickle_loads::run(rest)),
        "check-user-wording" => Some(check_user_wording::run(rest)),
        "fast-movers" => Some(fast_movers::run(rest)),
        "versions" => Some(versions::run(rest)),
        "check-run-records" => Some(run_records::run_check(rest)),
        "check-figures" => Some(run_records::run_figure(rest)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_movers_is_routed_and_unknown_or_missing_tasks_are_not() {
        assert!(dispatch(&["fast-movers".to_string()]).is_some());
        let routed = |words: &[&str]| {
            dispatch(&words.iter().map(|w| w.to_string()).collect::<Vec<_>>()).is_some()
        };
        assert!(routed(&[
            "check-run-records",
            "--root",
            "/nonexistent-xtask-root"
        ]));
        assert!(routed(&["check-figures"]));
        assert!(routed(&["versions"]));
        assert!(dispatch(&["no-such-task".to_string()]).is_none());
        assert!(dispatch(&[]).is_none());
    }

    #[test]
    fn a_missing_or_unknown_task_prints_usage_and_exits_two() {
        assert_eq!(run_cli(&[]), ExitCode::from(2));
        assert_eq!(run_cli(&["no-such-task".to_string()]), ExitCode::from(2));
    }
}
