// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Resource limits for the child, and the free memory figure they are computed from.
//!
//! The numbers are computed here, as plain data, and applied in the child before it runs (`linux.rs`).
//! Nothing in this module is an input from the model. The free memory comes from the platform's own
//! counters through `hostmem`, and on Linux, where `hostmem` has no answer by design, from
//! `/proc/meminfo`, read through a bounded reader.

use std::io::Read;

use super::CageSpec;

/// The largest `/proc/meminfo` read. The real file is a few kilobytes; the cap stops a hostile or
/// broken file from growing without bound.
const MEMINFO_CAP_BYTES: u64 = 64 * 1024;

/// The seconds between the soft and the hard processor-time limit. One second is enough for the kernel
/// to deliver the warning and for the child to end, and short enough that the hard kill is prompt.
pub const CPU_HARD_GRACE_SECONDS: u64 = 1;

/// The limits the child gets, as numbers. Address space is in bytes, the others are counts or seconds.
/// The process count is not here: it is the child's systemd scope (`scoped_argv`), because
/// `RLIMIT_NPROC` counts every task the user owns, and a number fixed at spawn is stale by the time
/// the child forks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RlimitPlan {
    pub address_space: u64,
    /// The soft processor-time limit. Reaching it sends SIGXCPU, which ends a child that does not catch it.
    pub cpu_seconds: u64,
    /// The hard processor-time limit: `cpu_seconds` plus a grace second, so a child that ignores SIGXCPU
    /// is still stopped by the kernel.
    pub cpu_hard_seconds: u64,
    /// The largest single file the child may write, in bytes (`RLIMIT_FSIZE`).
    pub fsize: u64,
    /// The open descriptors the child may hold (`RLIMIT_NOFILE`).
    pub nofile: u64,
    /// The stack each thread reserves (`RLIMIT_STACK`, which glibc uses as the default for every thread).
    pub stack: u64,
}

/// The limits for a spec and a memory figure resolved at spawn.
pub fn rlimit_plan(spec: &CageSpec, memory_bytes: u64) -> RlimitPlan {
    RlimitPlan {
        address_space: memory_bytes,
        cpu_seconds: spec.cpu_seconds,
        cpu_hard_seconds: spec.cpu_seconds.saturating_add(CPU_HARD_GRACE_SECONDS),
        fsize: spec.scratch_cap_bytes,
        nofile: spec.nofile,
        stack: crate::cage::THREAD_STACK_BYTES,
    }
}

/// The argv that runs `argv` inside a new systemd user scope whose `TasksMax` is `tasks`.
///
/// The pids controller of a scope counts the tasks inside that scope and no others, so the limit is
/// the child's own tree: other processes of the same user, whatever their number, cannot starve it,
/// and the child cannot exceed `tasks` threads or processes. `--scope` runs the command in place, so
/// its exit status and signals reach the launcher unchanged. `--quiet` keeps systemd's notice off
/// standard error.
pub fn scoped_argv(systemd_run: &str, tasks: u64, unit: &str, argv: &[String]) -> Vec<String> {
    let mut wrapped = vec![
        systemd_run.to_string(),
        "--user".into(),
        "--scope".into(),
        "--quiet".into(),
        "--unit".into(),
        unit.to_string(),
        "-p".into(),
        format!("TasksMax={tasks}"),
        "--".into(),
    ];
    wrapped.extend(argv.iter().cloned());
    wrapped
}

/// The argv for the scope, where the command is `prlimit` with the child's resource limits, then `argv`.
///
/// The limits must not be set on the wrapper: a descriptor cap of 256 on `systemd-run` makes it fail to register
/// the scope ("Too many references: cannot splice"). `systemd-run --scope` also refuses the `Limit*` properties,
/// so `prlimit` sets them instead, inside the scope and before it execs `argv`. The wrapper keeps its own limits,
/// and the child and everything it starts get the plan's.
pub fn scoped_argv_with_limits(
    systemd_run: &str,
    tasks: u64,
    unit: &str,
    prlimit: &str,
    plan: &RlimitPlan,
    argv: &[String],
) -> Vec<String> {
    let mut inner = vec![
        prlimit.to_string(),
        format!("--as={}:{}", plan.address_space, plan.address_space),
        format!("--cpu={}:{}", plan.cpu_seconds, plan.cpu_hard_seconds),
        format!("--fsize={}:{}", plan.fsize, plan.fsize),
        format!("--nofile={}:{}", plan.nofile, plan.nofile),
        format!("--stack={}:{}", plan.stack, plan.stack),
        "--".into(),
    ];
    inner.extend(argv.iter().cloned());
    scoped_argv(systemd_run, tasks, unit, &inner)
}

/// The environment the scope wrapper runs with. systemd-run reaches the user's manager through the
/// user bus, which these two variables locate, so they are passed through from the launcher and
/// nothing else is. Bubblewrap clears the child's environment, so this never reaches the child.
pub fn scope_bus_env() -> Vec<(&'static str, std::ffi::OsString)> {
    ["XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"]
        .into_iter()
        .filter_map(|name| std::env::var_os(name).map(|value| (name, value)))
        .collect()
}

/// The value of `MemAvailable` in a `/proc/meminfo` text, in bytes. Returns None when the line is
/// missing or does not parse, so the caller refuses rather than assuming a figure.
pub fn parse_mem_available(meminfo: &str) -> Option<u64> {
    let line = meminfo
        .lines()
        .find(|line| line.starts_with("MemAvailable:"))?;
    let mut parts = line.split_whitespace().skip(1);
    let kib: u64 = parts.next()?.parse().ok()?;
    if parts.next()? != "kB" {
        return None;
    }
    kib.checked_mul(1024)
}

/// Free memory in bytes, or None when it cannot be read. Windows and macOS answer through `hostmem`;
/// Linux falls through to `/proc/meminfo`.
pub fn free_ram_bytes() -> Option<u64> {
    if let Some(bytes) = crate::hostmem::available_bytes() {
        return Some(bytes);
    }
    let file = std::fs::File::open("/proc/meminfo").ok()?;
    let mut text = String::new();
    file.take(MEMINFO_CAP_BYTES)
        .read_to_string(&mut text)
        .ok()?;
    parse_mem_available(&text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cage::CageSpec;

    #[test]
    fn the_scope_argv_puts_the_child_in_a_scope_with_the_spec_task_limit() {
        let mut spec = CageSpec::new("/m", "/s", vec!["/x".into()]);
        assert_eq!(spec.nproc, crate::cage::host_task_limit());
        let bwrap: Vec<String> = vec!["/usr/bin/bwrap".into(), "--die-with-parent".into()];
        assert_eq!(
            scoped_argv("/usr/bin/systemd-run", 64, "sbz-cage-1-2-3", &bwrap),
            vec![
                "/usr/bin/systemd-run",
                "--user",
                "--scope",
                "--quiet",
                "--unit",
                "sbz-cage-1-2-3",
                "-p",
                "TasksMax=64",
                "--",
                "/usr/bin/bwrap",
                "--die-with-parent",
            ]
        );
        spec.nproc = 17;
        assert!(
            scoped_argv("/usr/bin/systemd-run", spec.nproc, "sbz-cage-1-2-3", &bwrap)
                .contains(&"TasksMax=17".to_string()),
            "the task limit comes from the spec"
        );
    }

    #[test]
    fn the_scope_argv_separates_its_own_options_from_the_command_it_runs() {
        let bwrap: Vec<String> = vec!["/usr/bin/bwrap".into(), "--".into(), "/x".into()];
        let wrapped = scoped_argv("/usr/bin/systemd-run", 64, "sbz-cage-1-2-3", &bwrap);
        let separator = wrapped
            .iter()
            .position(|arg| arg == "--")
            .expect("a separator");
        assert_eq!(&wrapped[separator + 1..], &bwrap[..]);
    }

    #[test]
    fn the_scope_runs_the_child_through_prlimit_so_the_wrapper_keeps_its_own_limits() {
        let plan = RlimitPlan {
            address_space: 4096,
            cpu_seconds: 90,
            cpu_hard_seconds: 91,
            fsize: 2_000_000_000,
            nofile: 256,
            stack: 4 << 20,
        };
        let bwrap: Vec<String> = vec!["/usr/bin/bwrap".into(), "--".into(), "/x".into()];
        let wrapped = scoped_argv_with_limits(
            "/usr/bin/systemd-run",
            64,
            "sbz-cage-1-2-3",
            "/usr/bin/prlimit",
            &plan,
            &bwrap,
        );
        let separator = wrapped
            .iter()
            .position(|arg| arg == "--")
            .expect("the scope separator");
        assert!(wrapped[..separator].contains(&"TasksMax=64".to_string()));
        assert!(
            !wrapped[..separator]
                .iter()
                .any(|arg| arg.starts_with("Limit") || arg.starts_with("--nofile")),
            "no limit is set on the wrapper"
        );
        assert_eq!(
            &wrapped[separator + 1..],
            &[
                "/usr/bin/prlimit",
                "--as=4096:4096",
                "--cpu=90:91",
                "--fsize=2000000000:2000000000",
                "--nofile=256:256",
                "--stack=4194304:4194304",
                "--",
                "/usr/bin/bwrap",
                "--",
                "/x",
            ]
            .map(String::from)[..],
            "the limits are applied to the command, which then runs bwrap unchanged"
        );
    }

    #[test]
    fn the_scope_argv_with_limits_adds_only_scope_options_before_the_command() {
        let plan = RlimitPlan {
            address_space: 1,
            cpu_seconds: 1,
            cpu_hard_seconds: 2,
            fsize: 1,
            nofile: 256,
            stack: 4 << 20,
        };
        let bwrap: Vec<String> = vec!["/usr/bin/bwrap".into()];
        let wrapped = scoped_argv_with_limits(
            "/usr/bin/systemd-run",
            64,
            "sbz-cage-1-2-3",
            "/usr/bin/prlimit",
            &plan,
            &bwrap,
        );
        let separator = wrapped
            .iter()
            .position(|arg| arg == "--")
            .expect("a separator");
        for arg in &wrapped[..separator] {
            assert!(
                matches!(
                    arg.as_str(),
                    "/usr/bin/systemd-run" | "--user" | "--scope" | "--quiet" | "-p"
                ) || arg.starts_with("TasksMax=")
                    || arg == "--unit"
                    || arg.starts_with("sbz-cage-"),
                "{arg} is not a scope option"
            );
        }
    }

    #[test]
    fn the_scope_environment_carries_only_the_user_bus_names() {
        for (name, _) in scope_bus_env() {
            assert!(
                name == "XDG_RUNTIME_DIR" || name == "DBUS_SESSION_BUS_ADDRESS",
                "{name} must not reach the wrapper"
            );
        }
    }

    #[test]
    fn rlimit_plan_carries_the_memory_and_cpu_figures() {
        let mut spec = CageSpec::new("/m", "/s", vec!["/x".into()]);
        spec.cpu_seconds = 90;
        let plan = rlimit_plan(&spec, 4096);
        assert_eq!(plan.address_space, 4096);
        assert_eq!(plan.cpu_seconds, 90);
        assert_eq!(
            plan.cpu_hard_seconds,
            90 + CPU_HARD_GRACE_SECONDS,
            "the hard processor-time limit sits just above the soft one"
        );
    }

    #[test]
    fn the_thread_stack_limit_is_the_sizing_constant_so_the_reservation_matches_what_is_set() {
        let spec = CageSpec::new("/m", "/s", vec!["/x".into()]);
        assert_eq!(
            rlimit_plan(&spec, 4096).stack,
            crate::cage::THREAD_STACK_BYTES
        );
    }

    #[test]
    fn the_hard_processor_time_limit_never_wraps() {
        let mut spec = CageSpec::new("/m", "/s", vec!["/x".into()]);
        spec.cpu_seconds = u64::MAX;
        assert_eq!(rlimit_plan(&spec, 4096).cpu_hard_seconds, u64::MAX);
    }

    #[test]
    fn the_file_size_cap_is_the_scratch_cap_and_the_default_is_two_gigabytes() {
        let spec = CageSpec::new("/m", "/s", vec!["/x".into()]);
        assert_eq!(
            spec.scratch_cap_bytes, 2_000_000_000,
            "the scratch cap is 2 GB"
        );
        assert_eq!(rlimit_plan(&spec, 4096).fsize, 2_000_000_000);
        let mut small = spec.clone();
        small.scratch_cap_bytes = 1 << 20;
        assert_eq!(
            rlimit_plan(&small, 4096).fsize,
            1 << 20,
            "a lower cap from the spec reaches the kernel limit"
        );
    }

    #[test]
    fn the_descriptor_cap_comes_from_the_spec() {
        let mut spec = CageSpec::new("/m", "/s", vec!["/x".into()]);
        assert_eq!(rlimit_plan(&spec, 4096).nofile, 1024);
        spec.nofile = 64;
        assert_eq!(rlimit_plan(&spec, 4096).nofile, 64);
    }

    #[test]
    fn parses_mem_available_from_a_real_shaped_meminfo() {
        let text = "MemTotal:       16318736 kB\nMemFree:         1004312 kB\nMemAvailable:    8123456 kB\n";
        assert_eq!(parse_mem_available(text), Some(8_123_456 * 1024));
    }

    #[test]
    fn refuses_a_meminfo_without_the_line_or_with_another_unit() {
        assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
        assert_eq!(parse_mem_available("MemAvailable: 12 MB\n"), None);
        assert_eq!(parse_mem_available("MemAvailable: twelve kB\n"), None);
        assert_eq!(parse_mem_available("MemAvailable:\n"), None);
    }

    #[test]
    fn a_huge_meminfo_value_is_refused_rather_than_wrapped() {
        let text = format!("MemAvailable: {} kB\n", u64::MAX);
        assert_eq!(parse_mem_available(&text), None);
    }

    #[test]
    fn free_ram_is_read_on_linux() {
        if cfg!(target_os = "linux") {
            assert!(free_ram_bytes().is_some_and(|bytes| bytes > 0));
        }
    }
}
