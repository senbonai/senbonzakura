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
    match args.split_first() {
        Some((task, rest)) if task.as_str() == "check-action-pins" => check_action_pins::run(rest),
        Some((task, rest)) if task.as_str() == "check-pickle-loads" => {
            check_pickle_loads::run(rest)
        }
        Some((task, rest)) if task.as_str() == "check-user-wording" => {
            check_user_wording::run(rest)
        }
        Some((task, rest)) if task.as_str() == "fast-movers" => fast_movers::run(rest),
        _ => {
            eprintln!("usage: xtask check-action-pins | check-pickle-loads | check-user-wording [--root <dir>] | fast-movers --today YYYY-MM-DD (--manual | --runner-marker FILE)");
            ExitCode::from(2)
        }
    }
}
