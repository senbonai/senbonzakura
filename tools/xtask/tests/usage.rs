// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Runs the built `xtask` binary, so the path through `main` is exercised as CI runs it.

use std::process::{Command, Output};

fn run_xtask(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("cannot start the xtask binary: {e}"))
}

#[test]
fn no_arguments_prints_usage_and_exits_two() {
    let out = run_xtask(&[]);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("usage: xtask check-action-pins"),
        "{stderr}"
    );
    assert!(
        stderr.contains("fast-movers --today YYYY-MM-DD"),
        "{stderr}"
    );
}

#[test]
fn unknown_task_prints_usage_and_exits_two() {
    let out = run_xtask(&["no-such-task"]);
    assert_eq!(out.status.code(), Some(2), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("usage: xtask check-action-pins"),
        "{stderr}"
    );
}
