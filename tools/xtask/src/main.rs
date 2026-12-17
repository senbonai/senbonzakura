// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Repository gates. Run one with `cargo run --locked --manifest-path tools/xtask/Cargo.toml -- <task>`.

mod check_action_pins;
mod check_pickle_loads;
mod check_user_wording;
mod fast_movers;

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dispatch(&args) {
        Some(code) => code,
        None => {
            eprintln!("usage: xtask check-action-pins | check-pickle-loads | check-user-wording [--root <dir>] | fast-movers --today YYYY-MM-DD (--manual | --runner-marker FILE)");
            ExitCode::from(2)
        }
    }
}

/// Runs the named task, or returns `None` when no task has that name.
fn dispatch(args: &[String]) -> Option<ExitCode> {
    let (task, rest) = args.split_first()?;
    match task.as_str() {
        "check-action-pins" => Some(check_action_pins::run(rest)),
        "check-pickle-loads" => Some(check_pickle_loads::run(rest)),
        "check-user-wording" => Some(check_user_wording::run(rest)),
        "fast-movers" => Some(fast_movers::run(rest)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_movers_is_routed_and_unknown_or_missing_tasks_are_not() {
        assert!(dispatch(&["fast-movers".to_string()]).is_some());
        assert!(dispatch(&["no-such-task".to_string()]).is_none());
        assert!(dispatch(&[]).is_none());
    }
}
