// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Daniel Iwugo <ops@themalwarefiles.com>
// Author:  Daniel Iwugo
// Comment: Christ is King

//! The bump stage. Each due candidate that is not reserved moves its lock to the newest release that
//! has cleared the cooldown, and the lock must then build on every lane. A candidate that fails a
//! lane is held and its lock is written back as it was. The survivors are committed on a ready
//! branch made from the base ref.
//!
//! Nothing here merges, tags, pushes or rewrites history. Every command the stage runs goes through
//! [`Runner`], and a test checks that none of them is one of those verbs.

use std::cell::Cell;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::candidates::{Candidate, Ecosystem};
use super::dates::Day;
use super::holds::{self, Hold};
use super::plan::{Decision, Outcome, COOLDOWN_DAYS};
use super::{read_text, write_atomic};

/// The most output kept from a failing step, for its reason.
const TAIL_BYTES: u64 = 2048;
/// The largest `pyproject.toml` read to find the uv pin.
const PYPROJECT_MAX_BYTES: u64 = 1024 * 1024;
/// The desktop app's staging script, which fetches the pinned uv for one target and checks it.
const STAGE_UV_SCRIPT: &str = "desktop/tools/stage-uv.sh";
/// Where the desktop build script looks for the bundled uv.
const STAGE_UV_OUTPUT: &str = "desktop/src-tauri/resources/bin";
/// The largest Cargo.toml read to find an exact pin.
const MANIFEST_MAX_BYTES: u64 = 1024 * 1024;
const POLL: Duration = Duration::from_millis(500);

/// One external command. Owned, so a step can be built and logged without borrowing anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    pub label: String,
    pub program: String,
    pub args: Vec<String>,
    pub cwd: PathBuf,
}

/// How a step ended. Its whole output is in `log`; `tail` is the end of it, for a reason.
#[derive(Debug, Clone)]
pub struct Finished {
    pub success: bool,
    pub log: PathBuf,
    pub tail: String,
}

/// Runs one step. The real one starts a process; the tests use a fake, so the orchestration can be
/// checked without building anything.
pub trait Runner {
    fn run(&self, step: &Step) -> Result<Finished, String>;
}

/// Starts each step as a child process, writes its output to a numbered log, kills it past the
/// deadline, and says it is still running every `heartbeat`.
pub struct ProcessRunner {
    logs: PathBuf,
    deadline: Duration,
    heartbeat: Duration,
    count: Cell<u32>,
}

impl ProcessRunner {
    pub fn new(logs: PathBuf, deadline: Duration, heartbeat: Duration) -> ProcessRunner {
        ProcessRunner {
            logs,
            deadline,
            heartbeat,
            count: Cell::new(0),
        }
    }
}

impl Runner for ProcessRunner {
    fn run(&self, step: &Step) -> Result<Finished, String> {
        fs::create_dir_all(&self.logs)
            .map_err(|e| format!("could not create {}: {e}", self.logs.display()))?;
        let number = self.count.get() + 1;
        self.count.set(number);
        let log = self.logs.join(format!("{number:03}-{}.log", step.label));
        let out = File::create(&log)
            .map_err(|e| format!("could not create the log {}: {e}", log.display()))?;
        let err = out
            .try_clone()
            .map_err(|e| format!("could not share the log {}: {e}", log.display()))?;
        let mut child = Command::new(&step.program)
            .args(&step.args)
            .current_dir(&step.cwd)
            .stdin(Stdio::null())
            .stdout(Stdio::from(out))
            .stderr(Stdio::from(err))
            .spawn()
            .map_err(|e| format!("could not start {}: {e}", step.program))?;
        let started = Instant::now();
        let mut last_beat = started;
        loop {
            if let Some(status) = child
                .try_wait()
                .map_err(|e| format!("could not check {}: {e}", step.label))?
            {
                return Ok(Finished {
                    success: status.success(),
                    tail: read_tail(&log)?,
                    log,
                });
            }
            if started.elapsed() >= self.deadline {
                child.kill().map_err(|e| {
                    format!(
                        "{} passed its deadline and could not be stopped: {e}",
                        step.label
                    )
                })?;
                child.wait().map_err(|e| {
                    format!("{} was stopped but could not be reaped: {e}", step.label)
                })?;
                return Err(format!(
                    "{} ran past its {} second deadline; its output is in {}",
                    step.label,
                    self.deadline.as_secs(),
                    log.display()
                ));
            }
            if last_beat.elapsed() >= self.heartbeat {
                eprintln!(
                    "fast-movers: still running {} after {} seconds",
                    step.label,
                    started.elapsed().as_secs()
                );
                last_beat = Instant::now();
            }
            std::thread::sleep(POLL);
        }
    }
}

fn read_tail(log: &Path) -> Result<String, String> {
    let mut file =
        File::open(log).map_err(|e| format!("could not reopen {}: {e}", log.display()))?;
    let len = file
        .metadata()
        .map_err(|e| format!("could not size {}: {e}", log.display()))?
        .len();
    file.seek(SeekFrom::Start(len.saturating_sub(TAIL_BYTES)))
        .map_err(|e| format!("could not read {}: {e}", log.display()))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| format!("could not read {}: {e}", log.display()))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Everything the stage needs, borrowed from the run that called it.
pub struct Request<'a> {
    /// The clone the candidates, holds and pins are read from.
    pub repo: &'a Path,
    /// The ref the ready branch starts from, such as `dev`.
    pub base: &'a str,
    pub branch: &'a str,
    /// A folder that must not exist yet. It holds the worktree, the logs and the commit message.
    pub scratch: &'a Path,
    /// The pinned uv, as typed on the command line.
    pub uv: &'a str,
    /// One cargo per lane. A Rust candidate must build on every one.
    pub cargo: &'a [String],
    /// Target triples whose pinned uv the desktop build script needs staged before a lane builds.
    pub stage_triples: &'a [String],
    /// Where the hold file lives, relative to the repository root.
    pub holds_rel: &'a str,
    pub today: Day,
    pub candidates: &'a [Candidate],
    pub decisions: &'a [Decision],
    pub holds: Vec<Hold>,
}

/// One lane's result for one candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lane {
    pub label: String,
    pub passed: bool,
}

/// One candidate the stage tried to move. `failure` is set when it was held instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attempt {
    pub name: String,
    pub lock: String,
    pub from: String,
    pub to: String,
    pub released: Day,
    pub lanes: Vec<Lane>,
    /// The manifest whose exact pin was moved with the lock, relative to the repository root.
    pub manifest: Option<String>,
    pub failure: Option<String>,
}

#[derive(Debug)]
pub struct Summary {
    /// The ready branch, or `None` when nothing was due and no hold changed.
    pub branch: Option<String>,
    pub attempts: Vec<Attempt>,
    pub holds: Vec<Hold>,
    /// Name and reason for every reserved candidate.
    pub reserved: Vec<(String, String)>,
    /// The text written to `bump-report.md`.
    pub report: String,
}

impl Summary {
    pub fn all_passed(&self) -> bool {
        self.attempts.iter().all(|a| a.failure.is_none())
    }
}

/// Runs the stage. The worktree is removed on every path, so a failed run leaves no folder behind.
pub fn run(req: &Request<'_>, runner: &dyn Runner) -> Result<Summary, String> {
    if req.cargo.is_empty() {
        return Err(
            "a bump needs at least one cargo lane, because every Rust candidate is built on it"
                .to_string(),
        );
    }
    if req.scratch.exists() {
        return Err(format!(
            "{} already exists; a bump needs a folder that does not exist yet",
            req.scratch.display()
        ));
    }
    preflight_uv(req, runner)?;
    fs::create_dir_all(req.scratch)
        .map_err(|e| format!("could not create {}: {e}", req.scratch.display()))?;
    let worktree = req.scratch.join("worktree");
    let worktree_text = path_text(&worktree)?;
    git(
        runner,
        req.repo,
        &["worktree", "add", "--detach", &worktree_text, req.base],
    )?;
    let outcome = bump_in_worktree(req, &worktree, runner);
    let removal = git(
        runner,
        req.repo,
        &["worktree", "remove", "--force", &worktree_text],
    );
    match (outcome, removal) {
        (Ok(summary), Ok(())) => Ok(summary),
        (Ok(_), Err(e)) => Err(format!(
            "the bump finished, but its worktree could not be removed: {e}"
        )),
        (Err(e), Ok(())) => Err(e),
        (Err(e), Err(r)) => Err(format!(
            "{e}; and the worktree could not be removed either: {r}"
        )),
    }
}

fn bump_in_worktree(req: &Request<'_>, wt: &Path, runner: &dyn Runner) -> Result<Summary, String> {
    let mut holds = req.holds.clone();
    let mut attempts = Vec::new();
    let mut reserved = Vec::new();
    let mut holds_changed = false;
    let mut decisions: Vec<&Decision> = req.decisions.iter().collect();
    decisions.sort_by(|a, b| a.name.cmp(&b.name));
    for decision in decisions {
        let candidate = req
            .candidates
            .iter()
            .find(|c| c.name == decision.name)
            .ok_or_else(|| format!("{} has a decision but no candidate entry", decision.name))?;
        if let Some(reason) = &candidate.reserved {
            reserved.push((candidate.name.clone(), reason.clone()));
            if let Outcome::Due { version, .. } = &decision.outcome {
                holds_changed |= holds::upsert(
                    &mut holds,
                    Hold {
                        name: candidate.name.clone(),
                        version: version.clone(),
                        step: format!("reserved: {reason}"),
                        held_on: req.today,
                    },
                );
            }
            continue;
        }
        if let Outcome::Due { version, published } = &decision.outcome {
            let attempt = attempt(
                req,
                wt,
                runner,
                candidate,
                &decision.current,
                version,
                *published,
            )?;
            if let Some(step) = &attempt.failure {
                holds_changed |= holds::upsert(
                    &mut holds,
                    Hold {
                        name: candidate.name.clone(),
                        version: attempt.to.clone(),
                        step: step.clone(),
                        held_on: req.today,
                    },
                );
            }
            attempts.push(attempt);
        }
    }

    let report = render_report(req.today, &attempts, &holds, &reserved);
    write_atomic(&wt.join("bump-report.md"), &report)?;
    let holds_path = wt.join(req.holds_rel);
    if let Some(parent) = holds_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
    }
    write_atomic(&holds_path, &holds::render(&holds))?;

    if attempts.is_empty() && !holds_changed {
        return Ok(Summary {
            branch: None,
            attempts,
            holds,
            reserved,
            report,
        });
    }

    let message_path = req.scratch.join("commit-message.txt");
    write_atomic(
        &message_path,
        &commit_message(req.today, &attempts, &reserved),
    )?;
    git(runner, wt, &["switch", "-c", req.branch])?;
    let mut add: Vec<String> = vec!["add".into(), "--".into()];
    add.extend(attempts.iter().map(|a| a.lock.clone()));
    add.extend(attempts.iter().filter_map(|a| a.manifest.clone()));
    add.push(req.holds_rel.to_string());
    add.push("bump-report.md".into());
    git_owned(runner, wt, &add)?;
    git(runner, wt, &["commit", "-F", &path_text(&message_path)?])?;
    Ok(Summary {
        branch: Some(req.branch.to_string()),
        attempts,
        holds,
        reserved,
        report,
    })
}

fn attempt(
    req: &Request<'_>,
    wt: &Path,
    runner: &dyn Runner,
    candidate: &Candidate,
    from: &str,
    to: &str,
    released: Day,
) -> Result<Attempt, String> {
    let lock_path = wt.join(&candidate.lock);
    let original = fs::read_to_string(&lock_path)
        .map_err(|e| format!("could not read {} in the worktree: {e}", candidate.lock))?;
    let manifest_path = lock_dir(wt, &candidate.lock).join("Cargo.toml");
    let original_manifest = if matches!(candidate.ecosystem, Ecosystem::Crates) {
        Some(read_text(&manifest_path, MANIFEST_MAX_BYTES).map_err(|e| {
            format!(
                "could not read {} in the worktree: {e}",
                manifest_rel(&candidate.lock)
            )
        })?)
    } else {
        None
    };
    let mut lanes = Vec::new();
    let mut manifest = None;
    let failure = run_candidate(
        req,
        wt,
        runner,
        candidate,
        (from, to),
        &mut lanes,
        &mut manifest,
    )?;
    if failure.is_some() {
        write_atomic(&lock_path, &original)?;
        if let Some(text) = &original_manifest {
            write_atomic(&manifest_path, text)?;
        }
        manifest = None;
    }
    Ok(Attempt {
        name: candidate.name.clone(),
        lock: candidate.lock.clone(),
        from: from.to_string(),
        to: to.to_string(),
        released,
        lanes,
        manifest,
        failure,
    })
}

/// The manifest that sits beside a Rust lock, relative to the repository root.
fn manifest_rel(lock: &str) -> String {
    match lock.rsplit_once('/') {
        Some((dir, _)) => format!("{dir}/Cargo.toml"),
        None => "Cargo.toml".to_string(),
    }
}

/// Moves one lock and proves it. `Ok(Some(step))` is a failed check, held with that step name.
/// `Err` is a broken run (a tool that will not start), which stops the whole stage.
fn run_candidate(
    req: &Request<'_>,
    wt: &Path,
    runner: &dyn Runner,
    candidate: &Candidate,
    versions: (&str, &str),
    lanes: &mut Vec<Lane>,
    manifest_moved: &mut Option<String>,
) -> Result<Option<String>, String> {
    let (from, to) = versions;
    let lock_dir = lock_dir(wt, &candidate.lock);
    match candidate.ecosystem {
        Ecosystem::Crates => {
            let manifest_path = lock_dir.join("Cargo.toml");
            let manifest = path_text(&manifest_path)?;
            let text = read_text(&manifest_path, MANIFEST_MAX_BYTES).map_err(|e| {
                format!(
                    "could not read {} in the worktree: {e}",
                    manifest_rel(&candidate.lock)
                )
            })?;
            match move_exact_pin(&text, &candidate.id, from, to) {
                Err(reason) => {
                    return Ok(Some(format!(
                        "the exact pin in {} cannot be moved: {reason}",
                        manifest_rel(&candidate.lock)
                    )))
                }
                Ok(None) => {}
                Ok(Some(new_text)) => {
                    write_atomic(&manifest_path, &new_text)?;
                    *manifest_moved = Some(manifest_rel(&candidate.lock));
                }
            }
            let update = Step {
                label: format!("update-{}", candidate.name),
                program: req.cargo[0].clone(),
                args: vec![
                    "update".into(),
                    "--manifest-path".into(),
                    manifest.clone(),
                    "-p".into(),
                    candidate.id.clone(),
                    "--precise".into(),
                    to.to_string(),
                ],
                cwd: wt.to_path_buf(),
            };
            let done = runner.run(&update)?;
            if !done.success {
                return Ok(Some(format!("lock update failed: {}", explain(&done))));
            }
            for triple in req.stage_triples {
                let stage = Step {
                    label: format!("stage-uv-{triple}"),
                    program: "bash".into(),
                    args: vec![
                        path_text(&wt.join(STAGE_UV_SCRIPT))?,
                        triple.clone(),
                        path_text(&wt.join(STAGE_UV_OUTPUT))?,
                    ],
                    cwd: wt.to_path_buf(),
                };
                let done = runner.run(&stage)?;
                if !done.success {
                    return Ok(Some(format!(
                        "the bundled uv could not be staged for {triple}: {}",
                        explain(&done)
                    )));
                }
            }
            let total = req.cargo.len();
            for (index, cargo) in req.cargo.iter().enumerate() {
                let lane = index + 1;
                // Relative to the worktree, which is the working directory. A Windows cargo cannot read
                // a Linux absolute path such as /mnt/c/..., so the lane paths stay relative.
                let build = Step {
                    label: format!("build-{}-lane-{lane}", candidate.name),
                    program: cargo.clone(),
                    args: vec![
                        "build".into(),
                        "--locked".into(),
                        "--manifest-path".into(),
                        manifest_rel(&candidate.lock),
                        "--target-dir".into(),
                        format!("target-lane-{lane}"),
                    ],
                    cwd: wt.to_path_buf(),
                };
                let done = runner.run(&build)?;
                lanes.push(Lane {
                    label: format!("cargo build, lane {lane} of {total}"),
                    passed: done.success,
                });
                if !done.success {
                    return Ok(Some(format!(
                        "cargo build failed on lane {lane} of {total}: {}",
                        explain(&done)
                    )));
                }
            }
            Ok(None)
        }
        Ecosystem::PyPi => {
            let cutoff = req.today.minus_days(COOLDOWN_DAYS).to_string();
            let update = Step {
                label: format!("update-{}", candidate.name),
                program: req.uv.to_string(),
                args: vec![
                    "lock".into(),
                    "--upgrade-package".into(),
                    candidate.id.clone(),
                    "--exclude-newer".into(),
                    cutoff,
                ],
                cwd: lock_dir.clone(),
            };
            let done = runner.run(&update)?;
            if !done.success {
                return Ok(Some(format!("lock update failed: {}", explain(&done))));
            }
            let check = Step {
                label: format!("check-{}", candidate.name),
                program: req.uv.to_string(),
                args: vec!["lock".into(), "--check".into()],
                cwd: lock_dir,
            };
            let done = runner.run(&check)?;
            lanes.push(Lane {
                label: "uv lock --check".to_string(),
                passed: done.success,
            });
            if !done.success {
                return Ok(Some(format!("uv lock --check failed: {}", explain(&done))));
            }
            Ok(None)
        }
        Ecosystem::Npm => Err(format!(
            "{} is an npm candidate, and npm bumps are not built yet",
            candidate.name
        )),
    }
}

fn lock_dir(wt: &Path, lock: &str) -> PathBuf {
    wt.join(Path::new(lock).parent().unwrap_or(Path::new("")))
}

/// Moves an exact `=` pin on `dependency` from `from` to `to`, and nothing else. The pin stays exact,
/// so it is never widened to a range. `Ok(None)` means the manifest does not pin the dependency
/// exactly, and the lock update alone moves it. A pin on another version, or a dependency written as
/// a table, is refused rather than guessed at.
fn move_exact_pin(
    manifest: &str,
    dependency: &str,
    from: &str,
    to: &str,
) -> Result<Option<String>, String> {
    let from_pin = format!("\"={from}\"");
    let to_pin = format!("\"={to}\"");
    let table_suffix = format!(".{dependency}]");
    let mut out = String::with_capacity(manifest.len());
    let mut moved = 0usize;
    for piece in manifest.split_inclusive('\n') {
        let line = piece.trim_start();
        if line.starts_with('[') && line.trim_end().ends_with(&table_suffix) {
            return Err(format!(
                "{dependency} is written as a table, which this job does not rewrite"
            ));
        }
        let key = line.split('=').next().unwrap_or("").trim();
        if key == dependency && line.contains('=') && line.contains("\"=") {
            if piece.contains(&from_pin) {
                out.push_str(&piece.replacen(&from_pin, &to_pin, 1));
                moved += 1;
                continue;
            }
            return Err(format!(
                "{dependency} is pinned exactly to another version on this line: {}",
                line.trim_end()
            ));
        }
        out.push_str(piece);
    }
    Ok((moved > 0).then_some(out))
}

/// The cargo or uv line that explains a failed step, with the log that holds the rest. The last
/// error line is the one a reader needs; without one, the last line of output is the best there is.
fn explain(done: &Finished) -> String {
    let lines: Vec<&str> = done
        .tail
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let line = lines
        .iter()
        .rev()
        .find(|l| l.starts_with("error"))
        .or_else(|| lines.last())
        .copied()
        .unwrap_or("no output was written");
    format!("{line}; output in {}", done.log.display())
}

/// The uv on the command line must be the version the repository pins, because a lock written by
/// another uv is not the lock the repository committed.
fn preflight_uv(req: &Request<'_>, runner: &dyn Runner) -> Result<(), String> {
    let pin = pinned_uv(&req.repo.join("pyproject.toml"))?;
    let step = Step {
        label: "uv-version".into(),
        program: req.uv.to_string(),
        args: vec!["--version".into()],
        cwd: req.repo.to_path_buf(),
    };
    let done = runner
        .run(&step)
        .map_err(|e| format!("could not run the pinned uv {}: {e}", req.uv))?;
    if !done.success {
        return Err(format!("uv --version failed: {}", done.tail.trim()));
    }
    let found = uv_version_of(&done.tail).ok_or_else(|| {
        format!(
            "could not read a version from uv --version: {:?}",
            done.tail.trim()
        )
    })?;
    if found != pin {
        return Err(format!(
            "uv is {found} but pyproject.toml pins {pin}; run the bump with the pinned uv"
        ));
    }
    Ok(())
}

fn pinned_uv(pyproject: &Path) -> Result<String, String> {
    let text = read_text(pyproject, PYPROJECT_MAX_BYTES)
        .map_err(|e| format!("could not read {}: {e}", pyproject.display()))?;
    for line in text.lines() {
        let line = line.trim();
        if !line.starts_with("required-version") {
            continue;
        }
        if let Some((_, rest)) = line.split_once("==") {
            let version = rest.trim().trim_end_matches('"');
            if !version.is_empty() {
                return Ok(version.to_string());
            }
        }
    }
    Err("pyproject.toml has no uv required-version pin".to_string())
}

fn uv_version_of(text: &str) -> Option<String> {
    let mut words = text.split_whitespace();
    if words.next()? != "uv" {
        return None;
    }
    Some(words.next()?.to_string())
}

fn git(runner: &dyn Runner, cwd: &Path, args: &[&str]) -> Result<(), String> {
    git_owned(
        runner,
        cwd,
        &args.iter().map(|a| a.to_string()).collect::<Vec<_>>(),
    )
}

fn git_owned(runner: &dyn Runner, cwd: &Path, args: &[String]) -> Result<(), String> {
    let step = Step {
        label: format!("git-{}", args.first().map_or("command", String::as_str)),
        program: "git".into(),
        args: args.to_vec(),
        cwd: cwd.to_path_buf(),
    };
    let done = runner.run(&step)?;
    if done.success {
        Ok(())
    } else {
        Err(format!(
            "git {} failed: {}; output in {}",
            args.join(" "),
            done.tail.trim(),
            done.log.display()
        ))
    }
}

fn path_text(path: &Path) -> Result<String, String> {
    path.to_str().map(str::to_string).ok_or_else(|| {
        format!(
            "{} is not valid UTF-8, so it cannot go to a tool",
            path.display()
        )
    })
}

fn render_report(
    today: Day,
    attempts: &[Attempt],
    holds: &[Hold],
    reserved: &[(String, String)],
) -> String {
    let mut out = format!("# Fast mover bump report for {today}\n\n");
    out.push_str("Nothing was merged, tagged or pushed. This branch is for review.\n\n");

    out.push_str("## Open holds\n\n");
    if holds.is_empty() {
        out.push_str("None.\n\n");
    }
    let mut sorted: Vec<&Hold> = holds.iter().collect();
    sorted.sort_by(|a, b| (&a.name, &a.version).cmp(&(&b.name, &b.version)));
    for hold in sorted {
        out.push_str(&format!(
            "- {} {}: {} (held {})\n",
            hold.name, hold.version, hold.step, hold.held_on
        ));
    }
    if !holds.is_empty() {
        out.push('\n');
    }

    out.push_str("## Bumped\n\n");
    let bumped: Vec<&Attempt> = attempts.iter().filter(|a| a.failure.is_none()).collect();
    if bumped.is_empty() {
        out.push_str("None.\n\n");
    } else {
        out.push_str("| Candidate | Lock | From | To | Released | Lanes |\n");
        out.push_str("|---|---|---|---|---|---|\n");
        for a in bumped {
            let lanes: Vec<String> = a
                .lanes
                .iter()
                .map(|l| {
                    let result = if l.passed { "passed" } else { "failed" };
                    format!("{}: {result}", l.label)
                })
                .collect();
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} |\n",
                a.name,
                a.lock,
                a.from,
                a.to,
                a.released,
                lanes.join("; ")
            ));
        }
        out.push('\n');
        for a in attempts.iter().filter(|a| a.failure.is_none()) {
            if let Some(manifest) = &a.manifest {
                out.push_str(&format!(
                    "The exact pin of {} in {manifest} moved from ={} to ={}.\n\n",
                    a.name, a.from, a.to
                ));
            }
        }
    }

    out.push_str("## Held this run\n\n");
    let held: Vec<&Attempt> = attempts.iter().filter(|a| a.failure.is_some()).collect();
    if held.is_empty() {
        out.push_str("None.\n\n");
    } else {
        for a in held {
            out.push_str(&format!(
                "- {} {}: {}\n",
                a.name,
                a.to,
                a.failure.as_deref().unwrap_or("")
            ));
        }
        out.push('\n');
    }

    out.push_str("## Reserved\n\n");
    if reserved.is_empty() {
        out.push_str("None.\n\n");
    }
    for (name, reason) in reserved {
        out.push_str(&format!("- {name}: {reason}\n"));
    }
    if !reserved.is_empty() {
        out.push('\n');
    }

    out.push_str("## Remeasure\n\nNot run in this stage.\n");
    out
}

fn commit_message(today: Day, attempts: &[Attempt], reserved: &[(String, String)]) -> String {
    let bumped: Vec<String> = attempts
        .iter()
        .filter(|a| a.failure.is_none())
        .map(|a| format!("{} to {}", a.name, a.to))
        .collect();
    let subject = if bumped.is_empty() {
        format!("Hold fast movers that failed their checks on {today}")
    } else {
        format!("Bump fast movers: {}", bumped.join(", "))
    };
    let mut out = format!("{subject}\n\n");
    out.push_str(
        "Each candidate moved to the newest release older than the cooldown, and its lock was kept\n\
         only where every lane built. A candidate that failed a lane is held with the step that\n\
         failed, and its lock is written back as it was.\n\n",
    );
    for a in attempts {
        match &a.failure {
            None => {
                out.push_str(&format!(
                    "{}: {} to {}, released {}\n",
                    a.name, a.from, a.to, a.released
                ));
                if let Some(manifest) = &a.manifest {
                    out.push_str(&format!(
                        "{}: exact pin in {manifest} moved from ={} to ={}\n",
                        a.name, a.from, a.to
                    ));
                }
            }
            Some(step) => out.push_str(&format!("{}: {} held, {step}\n", a.name, a.to)),
        }
    }
    for (name, reason) in reserved {
        out.push_str(&format!("{name}: reserved, not bumped: {reason}\n"));
    }
    out.push_str("\nCo-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>\n");
    out
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::time::Duration;

    use super::*;
    use crate::fast_movers::candidates::LockFormat;
    use crate::fast_movers::guard::testutil::scratch_dir;

    /// Records every step, writes a log per step, and fails the steps whose command line contains
    /// one of `fail`. A `worktree add` copies the base files in, and a lock update writes a marker,
    /// so the tests can see whether a lock was changed and restored.
    struct Fake {
        repo: PathBuf,
        logs: PathBuf,
        uv_version: String,
        fail: Vec<&'static str>,
        calls: RefCell<Vec<Step>>,
    }

    impl Fake {
        fn new(repo: PathBuf, logs: PathBuf) -> Fake {
            Fake {
                repo,
                logs,
                uv_version: "0.11.28".to_string(),
                fail: Vec::new(),
                calls: RefCell::new(Vec::new()),
            }
        }

        fn commands(&self) -> Vec<String> {
            self.calls
                .borrow()
                .iter()
                .map(|s| format!("{} {}", s.program, s.args.join(" ")))
                .collect()
        }
    }

    impl Runner for Fake {
        fn run(&self, step: &Step) -> Result<Finished, String> {
            self.calls.borrow_mut().push(step.clone());
            let line = format!("{} {}", step.program, step.args.join(" "));
            let first = step.args.first().map(String::as_str);
            let success = !self.fail.iter().any(|f| line.contains(f));
            let text = if !success {
                format!("warning: noise\nerror: {} failed on purpose\n", step.label)
            } else if first == Some("--version") {
                format!("uv {}\n", self.uv_version)
            } else {
                format!("output of {}\n", step.label)
            };
            fs::create_dir_all(&self.logs).expect("fake logs folder");
            let log = self.logs.join(format!("{}.log", step.label));
            fs::write(&log, &text).expect("fake log");
            if first == Some("worktree") && step.args.get(1).map(String::as_str) == Some("add") {
                let dest = PathBuf::from(&step.args[3]);
                for rel in [
                    "desktop/src-tauri/Cargo.lock",
                    "desktop/src-tauri/Cargo.toml",
                    "uv.lock",
                    "pyproject.toml",
                ] {
                    let to = dest.join(rel);
                    fs::create_dir_all(to.parent().expect("parent")).expect("worktree folder");
                    fs::copy(self.repo.join(rel), &to).expect("copy base file");
                }
            }
            if first == Some("update") {
                let lock = Path::new(&step.args[2]).with_file_name("Cargo.lock");
                fs::write(lock, "[bumped]\n").expect("marker");
            }
            if step.args.get(1).map(String::as_str) == Some("--upgrade-package") {
                fs::write(step.cwd.join("uv.lock"), "[bumped]\n").expect("marker");
            }
            Ok(Finished {
                success,
                log,
                tail: text,
            })
        }
    }

    const RUSTLS_MANIFEST: &str = "[dependencies]\nrustls = { version = \"=0.23.46\", default-features = false, features = [\"ring\", \"std\"] }\nrustls-webpki = \"=0.103.0\"\n";

    fn base_repo(tag: &str) -> PathBuf {
        let repo = scratch_dir(tag).join("repo");
        fs::create_dir_all(repo.join("desktop/src-tauri")).unwrap();
        fs::write(repo.join("desktop/src-tauri/Cargo.lock"), "lock-v1\n").unwrap();
        fs::write(repo.join("desktop/src-tauri/Cargo.toml"), RUSTLS_MANIFEST).unwrap();
        fs::write(repo.join("uv.lock"), "uv-lock-v1\n").unwrap();
        fs::write(
            repo.join("pyproject.toml"),
            "[tool.uv]\nrequired-version = \"==0.11.28\"\n",
        )
        .unwrap();
        repo
    }

    fn rustls() -> Candidate {
        Candidate {
            name: "rustls".into(),
            ecosystem: Ecosystem::Crates,
            id: "rustls".into(),
            lock: "desktop/src-tauri/Cargo.lock".into(),
            lock_format: LockFormat::Cargo,
            reserved: None,
        }
    }

    fn torch() -> Candidate {
        Candidate {
            name: "torch".into(),
            ecosystem: Ecosystem::PyPi,
            id: "torch".into(),
            lock: "uv.lock".into(),
            lock_format: LockFormat::Uv,
            reserved: Some("lane-t526 moves torch to 2.15.0 and merges separately".into()),
        }
    }

    fn setuptools() -> Candidate {
        Candidate {
            name: "setuptools-rust".into(),
            ecosystem: Ecosystem::PyPi,
            id: "setuptools-rust".into(),
            lock: "uv.lock".into(),
            lock_format: LockFormat::Uv,
            reserved: None,
        }
    }

    fn due(name: &str, current: &str, to: &str) -> Decision {
        Decision {
            name: name.into(),
            ecosystem: Ecosystem::Crates,
            id: name.into(),
            current: current.into(),
            lanes: vec![current.into()],
            outcome: Outcome::Due {
                version: to.into(),
                published: Day::parse("2026-12-03").unwrap(),
            },
        }
    }

    fn cargo_lanes() -> Vec<String> {
        vec!["cargo-a".to_string(), "cargo-b".to_string()]
    }

    fn today() -> Day {
        Day::parse("2026-12-17").unwrap()
    }

    fn request<'a>(
        repo: &'a Path,
        scratch: &'a Path,
        cargo: &'a [String],
        candidates: &'a [Candidate],
        decisions: &'a [Decision],
    ) -> Request<'a> {
        Request {
            repo,
            base: "dev",
            branch: "auto/fast-movers-2026-12-17",
            scratch,
            uv: "uv",
            cargo,
            stage_triples: &[],
            holds_rel: "tools/fast-movers/holds.json",
            today: today(),
            candidates,
            decisions,
            holds: Vec::new(),
        }
    }

    #[test]
    fn a_passing_bump_is_committed_on_the_ready_branch_with_its_report_and_holds() {
        let repo = base_repo("bump-pass");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        let summary = run(&req, &fake).unwrap();

        assert_eq!(
            summary.branch.as_deref(),
            Some("auto/fast-movers-2026-12-17")
        );
        assert!(summary.all_passed());
        assert_eq!(summary.attempts[0].lanes.len(), 2);
        assert!(summary.attempts[0].lanes.iter().all(|l| l.passed));
        let commands = fake.commands().join("\n");
        assert!(
            commands.contains("git switch -c auto/fast-movers-2026-12-17"),
            "{commands}"
        );
        assert!(commands.contains("git commit -F"), "{commands}");
        assert!(
            commands.contains("git worktree remove --force"),
            "{commands}"
        );
        assert!(
            summary.report.contains(
                "| rustls | desktop/src-tauri/Cargo.lock | 0.23.46 | 0.23.48 | 2026-12-03 |"
            ),
            "{}",
            summary.report
        );
        assert!(
            summary.report.contains("## Held this run\n\nNone."),
            "{}",
            summary.report
        );
        let message = fs::read_to_string(scratch.join("commit-message.txt")).unwrap();
        assert!(
            message.starts_with("Bump fast movers: rustls to 0.23.48\n"),
            "{message}"
        );
        assert!(message.ends_with("Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>\n"));
        let manifest =
            fs::read_to_string(scratch.join("worktree/desktop/src-tauri/Cargo.toml")).unwrap();
        assert!(manifest.contains("version = \"=0.23.48\""), "{manifest}");
        assert!(!manifest.contains("=0.23.46"), "{manifest}");
        assert!(
            fake.commands().iter().any(|c| c
                .contains("git add -- desktop/src-tauri/Cargo.lock desktop/src-tauri/Cargo.toml")),
            "{:?}",
            fake.commands()
        );
        assert!(
            message.contains(
                "rustls: exact pin in desktop/src-tauri/Cargo.toml moved from =0.23.46 to =0.23.48"
            ),
            "{message}"
        );
        assert!(summary.report.contains("The exact pin of rustls in desktop/src-tauri/Cargo.toml moved from =0.23.46 to =0.23.48."));
    }

    #[test]
    fn a_failing_lane_holds_the_candidate_and_writes_its_lock_back_unchanged() {
        let repo = base_repo("bump-lane");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let mut fake = Fake::new(repo.clone(), scratch.join("logs"));
        fake.fail = vec!["cargo-b build"];
        let summary = run(&req, &fake).unwrap();

        let attempt = &summary.attempts[0];
        let step = attempt.failure.clone().unwrap_or_default();
        assert!(
            step.starts_with(
                "cargo build failed on lane 2 of 2: error: build-rustls-lane-2 failed"
            ),
            "{step}"
        );
        assert_eq!(
            fs::read_to_string(scratch.join("worktree/desktop/src-tauri/Cargo.toml")).unwrap(),
            RUSTLS_MANIFEST,
            "a held pin is written back exactly as it was"
        );
        assert!(attempt.manifest.is_none());
        assert_eq!(
            attempt.lanes.iter().map(|l| l.passed).collect::<Vec<_>>(),
            vec![true, false]
        );
        assert_eq!(
            fs::read_to_string(scratch.join("worktree/desktop/src-tauri/Cargo.lock")).unwrap(),
            "lock-v1\n",
            "the held lock is written back"
        );
        assert_eq!(summary.holds.len(), 1);
        assert_eq!(summary.holds[0].version, "0.23.48");
        assert!(
            summary.holds[0].step.starts_with(
                "cargo build failed on lane 2 of 2: error: build-rustls-lane-2 failed on purpose; output in "
            ),
            "{}",
            summary.holds[0].step
        );
        assert!(summary.holds[0].step.ends_with("build-rustls-lane-2.log"));
        assert_eq!(
            summary.branch.as_deref(),
            Some("auto/fast-movers-2026-12-17")
        );
        assert!(summary
            .report
            .contains("## Held this run\n\n- rustls 0.23.48: cargo build failed on lane 2 of 2"));
        assert!(!summary.all_passed());
    }

    #[test]
    fn a_lock_that_will_not_update_is_held_before_any_build_runs() {
        let repo = base_repo("bump-update");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let mut fake = Fake::new(repo.clone(), scratch.join("logs"));
        fake.fail = vec!["cargo-a update"];
        let summary = run(&req, &fake).unwrap();
        let step = summary.attempts[0].failure.clone().unwrap_or_default();
        assert!(
            step.starts_with(
                "lock update failed: error: update-rustls failed on purpose; output in "
            ),
            "{step}"
        );
        assert!(summary.attempts[0].lanes.is_empty());
        assert!(!fake.commands().iter().any(|c| c.contains("build")));
    }

    #[test]
    fn a_reserved_candidate_is_never_bumped_and_its_hold_carries_the_reason() {
        let repo = base_repo("bump-reserved");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls(), torch()];
        let decisions = vec![
            due("rustls", "0.23.46", "0.23.48"),
            due("torch", "2.14.1", "2.15.0"),
        ];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        let summary = run(&req, &fake).unwrap();

        assert!(!fake
            .commands()
            .iter()
            .any(|c| c.contains("--upgrade-package")));
        let torch_hold = summary
            .holds
            .iter()
            .find(|h| h.name == "torch")
            .expect("a torch hold");
        assert_eq!(torch_hold.version, "2.15.0");
        assert_eq!(
            torch_hold.step,
            "reserved: lane-t526 moves torch to 2.15.0 and merges separately"
        );
        assert_eq!(summary.reserved.len(), 1);
        assert!(summary
            .report
            .contains("- torch: lane-t526 moves torch to 2.15.0 and merges separately"));
        assert!(summary.all_passed());
    }

    #[test]
    fn a_pypi_bump_upgrades_under_the_cooldown_cutoff_and_checks_the_lock() {
        let repo = base_repo("bump-uv");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![setuptools()];
        let decisions = vec![Decision {
            name: "setuptools-rust".into(),
            ecosystem: Ecosystem::PyPi,
            id: "setuptools-rust".into(),
            current: "1.13.0".into(),
            lanes: vec!["1.13.0".into()],
            outcome: Outcome::Due {
                version: "1.14.0".into(),
                published: Day::parse("2026-12-03").unwrap(),
            },
        }];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        let summary = run(&req, &fake).unwrap();
        let commands = fake.commands();
        assert!(
            commands.iter().any(
                |c| c == "uv lock --upgrade-package setuptools-rust --exclude-newer 2026-12-10"
            ),
            "{commands:?}"
        );
        assert!(
            commands.iter().any(|c| c == "uv lock --check"),
            "{commands:?}"
        );
        assert!(summary.all_passed());
        assert_eq!(summary.attempts[0].lanes[0].label, "uv lock --check");
    }

    #[test]
    fn a_pypi_lock_that_fails_its_check_is_restored_and_held() {
        let repo = base_repo("bump-uv-check");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![setuptools()];
        let decisions = vec![Decision {
            name: "setuptools-rust".into(),
            ecosystem: Ecosystem::PyPi,
            id: "setuptools-rust".into(),
            current: "1.13.0".into(),
            lanes: vec!["1.13.0".into()],
            outcome: Outcome::Due {
                version: "1.14.0".into(),
                published: Day::parse("2026-12-03").unwrap(),
            },
        }];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let mut fake = Fake::new(repo.clone(), scratch.join("logs"));
        fake.fail = vec!["lock --check"];
        let summary = run(&req, &fake).unwrap();
        let step = summary.attempts[0].failure.clone().unwrap_or_default();
        assert!(
            step.starts_with("uv lock --check failed: error: check-setuptools-rust failed on purpose; output in "),
            "{step}"
        );
        assert_eq!(
            fs::read_to_string(scratch.join("worktree/uv.lock")).unwrap(),
            "uv-lock-v1\n"
        );
    }

    #[test]
    fn nothing_due_means_no_branch_and_no_commit() {
        let repo = base_repo("bump-none");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![Decision {
            name: "rustls".into(),
            ecosystem: Ecosystem::Crates,
            id: "rustls".into(),
            current: "0.23.46".into(),
            lanes: vec!["0.23.46".into()],
            outcome: Outcome::Current,
        }];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        let summary = run(&req, &fake).unwrap();
        assert!(summary.branch.is_none());
        assert!(!fake
            .commands()
            .iter()
            .any(|c| c.contains("switch") || c.contains("commit")));
        assert!(fake
            .commands()
            .iter()
            .any(|c| c.contains("worktree remove")));
    }

    #[test]
    fn the_stage_never_merges_tags_resets_or_pushes() {
        let repo = base_repo("bump-verbs");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls(), torch(), setuptools()];
        let decisions = vec![
            due("rustls", "0.23.46", "0.23.48"),
            due("torch", "2.14.1", "2.15.0"),
        ];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        run(&req, &fake).unwrap();
        let verbs = [
            "push", "merge", "tag", "rebase", "reset", "fetch", "pull", "clean", "stash",
        ];
        for step in fake.calls.borrow().iter().filter(|s| s.program == "git") {
            let verb = step.args.first().map(String::as_str).unwrap_or("");
            assert!(!verbs.contains(&verb), "forbidden git verb: {step:?}");
        }
    }

    #[test]
    fn a_uv_of_another_version_is_refused_before_a_worktree_exists() {
        let repo = base_repo("bump-uv-version");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let mut fake = Fake::new(repo.clone(), scratch.join("logs"));
        fake.uv_version = "0.11.15".into();
        let err = run(&req, &fake).unwrap_err();
        assert!(
            err.contains("uv is 0.11.15 but pyproject.toml pins 0.11.28"),
            "{err}"
        );
        assert_eq!(fake.commands(), vec!["uv --version".to_string()]);
        assert!(!scratch.join("worktree").exists());
    }

    #[test]
    fn a_scratch_folder_that_exists_is_refused_before_anything_runs() {
        let repo = base_repo("bump-scratch");
        let scratch = repo.parent().unwrap().join("scratch");
        fs::create_dir_all(&scratch).unwrap();
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        let err = run(&req, &fake).unwrap_err();
        assert!(err.contains("already exists"), "{err}");
        assert!(fake.commands().is_empty());
    }

    #[test]
    fn a_bump_without_a_cargo_lane_is_refused() {
        let repo = base_repo("bump-no-cargo");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo: Vec<String> = Vec::new();
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        assert!(run(&req, &fake)
            .unwrap_err()
            .contains("at least one cargo lane"));
    }

    #[test]
    fn a_failed_worktree_is_reported_with_its_log_and_nothing_is_removed() {
        let repo = base_repo("bump-git");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let mut fake = Fake::new(repo.clone(), scratch.join("logs"));
        fake.fail = vec!["worktree add"];
        let err = run(&req, &fake).unwrap_err();
        assert!(err.contains("git worktree add --detach"), "{err}");
        assert!(err.contains("output in"), "{err}");
        assert!(!fake
            .commands()
            .iter()
            .any(|c| c.contains("worktree remove")));
    }

    #[test]
    fn a_lock_the_candidate_names_but_the_base_lacks_is_an_error() {
        let repo = base_repo("bump-missing-lock");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let mut missing = rustls();
        missing.lock = "nowhere/Cargo.lock".into();
        let candidates = vec![missing];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        let err = run(&req, &fake).unwrap_err();
        assert!(err.contains("could not read nowhere/Cargo.lock"), "{err}");
    }

    #[test]
    fn npm_candidates_are_refused_until_they_are_built() {
        let repo = base_repo("bump-npm");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let mut npm = rustls();
        npm.ecosystem = Ecosystem::Npm;
        let candidates = vec![npm];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        assert!(run(&req, &fake)
            .unwrap_err()
            .contains("npm bumps are not built yet"));
    }

    #[test]
    fn a_decision_without_a_candidate_is_an_error_not_a_skip() {
        let repo = base_repo("bump-orphan");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates: Vec<Candidate> = Vec::new();
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        assert!(run(&req, &fake).unwrap_err().contains("no candidate entry"));
    }

    #[test]
    fn a_worktree_that_will_not_be_removed_is_named_after_a_good_bump() {
        let repo = base_repo("bump-remove");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let mut fake = Fake::new(repo.clone(), scratch.join("logs"));
        fake.fail = vec!["worktree remove"];
        let err = run(&req, &fake).unwrap_err();
        assert!(
            err.contains("the bump finished, but its worktree could not be removed"),
            "{err}"
        );
    }

    #[test]
    fn a_failed_bump_and_a_failed_cleanup_are_both_named() {
        let repo = base_repo("bump-both");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let mut missing = rustls();
        missing.lock = "nowhere/Cargo.lock".into();
        let candidates = vec![missing];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let mut fake = Fake::new(repo.clone(), scratch.join("logs"));
        fake.fail = vec!["worktree remove"];
        let err = run(&req, &fake).unwrap_err();
        assert!(err.contains("could not read nowhere/Cargo.lock"), "{err}");
        assert!(err.contains("could not be removed either"), "{err}");
    }

    #[test]
    fn a_commit_that_fails_is_an_error_and_names_the_git_command() {
        let repo = base_repo("bump-commit");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let mut fake = Fake::new(repo.clone(), scratch.join("logs"));
        fake.fail = vec!["commit -F"];
        let err = run(&req, &fake).unwrap_err();
        assert!(err.contains("git commit -F"), "{err}");
    }

    #[test]
    fn a_candidate_with_nothing_aged_is_left_alone_and_makes_no_branch() {
        let repo = base_repo("bump-aged");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![Decision {
            name: "rustls".into(),
            ecosystem: Ecosystem::Crates,
            id: "rustls".into(),
            current: "0.23.46".into(),
            lanes: vec!["0.23.46".into()],
            outcome: Outcome::NothingAged,
        }];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        let summary = run(&req, &fake).unwrap();
        assert!(summary.branch.is_none());
        assert!(summary.attempts.is_empty());
        assert!(!fake.commands().iter().any(|c| c.contains("update")));
    }

    #[test]
    fn the_bundled_uv_is_staged_for_each_triple_before_any_lane_builds() {
        let repo = base_repo("bump-stage");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let triples = vec![
            "x86_64-unknown-linux-gnu".to_string(),
            "x86_64-pc-windows-msvc".to_string(),
        ];
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let mut req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        req.stage_triples = &triples;
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        let summary = run(&req, &fake).unwrap();
        assert!(summary.all_passed());
        let commands = fake.commands();
        let position = |needle: &str| {
            commands
                .iter()
                .position(|c| c.contains(needle))
                .unwrap_or_else(|| panic!("no step containing {needle}: {commands:?}"))
        };
        let stage_linux = position("stage-uv.sh x86_64-unknown-linux-gnu");
        let stage_windows = position("stage-uv.sh x86_64-pc-windows-msvc");
        let first_build = position("cargo-a build");
        assert!(
            stage_linux < stage_windows && stage_windows < first_build,
            "{commands:?}"
        );
    }

    #[test]
    fn a_failed_uv_stage_holds_the_candidate_and_names_the_triple() {
        let repo = base_repo("bump-stage-fail");
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let triples = vec!["x86_64-pc-windows-msvc".to_string()];
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let mut req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        req.stage_triples = &triples;
        let mut fake = Fake::new(repo.clone(), scratch.join("logs"));
        fake.fail = vec!["x86_64-pc-windows-msvc"];
        let summary = run(&req, &fake).unwrap();
        let step = summary.attempts[0].failure.clone().unwrap_or_default();
        assert!(
            step.starts_with(
                "the bundled uv could not be staged for x86_64-pc-windows-msvc: error: "
            ),
            "{step}"
        );
        assert!(!fake.commands().iter().any(|c| c.contains("build")));
    }

    #[test]
    fn an_exact_pin_moves_to_the_new_version_and_stays_exact() {
        let moved = move_exact_pin(RUSTLS_MANIFEST, "rustls", "0.23.46", "0.23.48")
            .unwrap()
            .expect("a moved pin");
        assert!(
            moved.contains("rustls = { version = \"=0.23.48\", default-features = false, features = [\"ring\", \"std\"] }"),
            "{moved}"
        );
        assert!(
            !moved.contains("\"0.23.48\""),
            "the pin must not lose its =: {moved}"
        );
        assert!(!moved.contains("0.23.46"), "{moved}");
        assert!(
            moved.contains("rustls-webpki = \"=0.103.0\""),
            "a similar name is untouched: {moved}"
        );
        assert!(moved.ends_with('\n'), "the final newline survives");
    }

    #[test]
    fn a_range_or_an_absent_dependency_leaves_the_manifest_alone() {
        assert_eq!(
            move_exact_pin("rustls = \"0.23\"\n", "rustls", "0.23.46", "0.23.48").unwrap(),
            None
        );
        assert_eq!(
            move_exact_pin("serde = \"1\"\n", "rustls", "0.23.46", "0.23.48").unwrap(),
            None
        );
    }

    #[test]
    fn an_exact_pin_on_another_version_is_refused_with_the_line() {
        let err =
            move_exact_pin("rustls = \"=0.23.40\"\n", "rustls", "0.23.46", "0.23.48").unwrap_err();
        assert!(err.contains("pinned exactly to another version"), "{err}");
        assert!(err.contains("=0.23.40"), "{err}");
    }

    #[test]
    fn a_dependency_written_as_a_table_is_refused() {
        let plain = "[dependencies.rustls]\nversion = \"=0.23.46\"\n";
        let err = move_exact_pin(plain, "rustls", "0.23.46", "0.23.48").unwrap_err();
        assert!(err.contains("written as a table"), "{err}");
        let target = "[target.'cfg(unix)'.dependencies.rustls]\nversion = \"=0.23.46\"\n";
        assert!(move_exact_pin(target, "rustls", "0.23.46", "0.23.48").is_err());
    }

    #[test]
    fn a_pin_that_cannot_be_moved_holds_the_candidate_and_names_the_manifest() {
        let repo = base_repo("bump-pin-refused");
        fs::write(
            repo.join("desktop/src-tauri/Cargo.toml"),
            "rustls = \"=0.23.40\"\n",
        )
        .unwrap();
        let scratch = repo.parent().unwrap().join("scratch");
        let cargo = cargo_lanes();
        let candidates = vec![rustls()];
        let decisions = vec![due("rustls", "0.23.46", "0.23.48")];
        let req = request(&repo, &scratch, &cargo, &candidates, &decisions);
        let fake = Fake::new(repo.clone(), scratch.join("logs"));
        let summary = run(&req, &fake).unwrap();
        let step = summary.attempts[0].failure.clone().unwrap_or_default();
        assert!(
            step.starts_with("the exact pin in desktop/src-tauri/Cargo.toml cannot be moved: "),
            "{step}"
        );
        assert!(!fake.commands().iter().any(|c| c.contains("update")));
    }

    #[test]
    fn the_held_step_names_the_cargo_error_and_its_log() {
        let done = Finished {
            success: false,
            log: PathBuf::from("/logs/003-update-rustls.log"),
            tail: "    Updating crates.io index\nerror: failed to select a version\n  required by package x\n".into(),
        };
        assert_eq!(
            explain(&done),
            "error: failed to select a version; output in /logs/003-update-rustls.log"
        );
        let silent = Finished {
            success: false,
            log: PathBuf::from("/logs/x.log"),
            tail: "\n   \n".into(),
        };
        assert_eq!(
            explain(&silent),
            "no output was written; output in /logs/x.log"
        );
        let no_error_line = Finished {
            success: false,
            log: PathBuf::from("/logs/y.log"),
            tail: "something went wrong\n".into(),
        };
        assert_eq!(
            explain(&no_error_line),
            "something went wrong; output in /logs/y.log"
        );
    }

    #[test]
    fn the_pin_and_the_uv_version_are_read_from_their_text() {
        assert_eq!(
            uv_version_of("uv 0.11.28 (abc 2026-11-01)\n").as_deref(),
            Some("0.11.28")
        );
        assert_eq!(uv_version_of("cargo 1.0\n"), None);
        assert_eq!(uv_version_of("uv\n"), None);
        let repo = base_repo("bump-pin");
        assert_eq!(pinned_uv(&repo.join("pyproject.toml")).unwrap(), "0.11.28");
        fs::write(repo.join("pyproject.toml"), "[project]\nname = \"x\"\n").unwrap();
        assert!(pinned_uv(&repo.join("pyproject.toml"))
            .unwrap_err()
            .contains("no uv required-version pin"));
        assert!(pinned_uv(&repo.join("absent.toml")).is_err());
    }

    #[test]
    fn the_real_runner_reports_success_and_keeps_the_output() {
        let logs = scratch_dir("bump-real-ok").join("logs");
        let runner = ProcessRunner::new(
            logs.clone(),
            Duration::from_secs(60),
            Duration::from_secs(60),
        );
        let step = Step {
            label: "list-tests".into(),
            program: std::env::current_exe().unwrap().display().to_string(),
            args: vec!["--list".into()],
            cwd: std::env::temp_dir(),
        };
        let done = runner.run(&step).unwrap();
        assert!(done.success);
        assert!(done.log.starts_with(&logs));
        assert!(done.tail.contains("tests"), "{}", done.tail);
    }

    #[test]
    fn the_real_runner_names_a_program_it_cannot_start() {
        let logs = scratch_dir("bump-real-missing").join("logs");
        let runner = ProcessRunner::new(logs, Duration::from_secs(60), Duration::from_secs(60));
        let step = Step {
            label: "absent".into(),
            program: "sbz-definitely-not-a-program".into(),
            args: Vec::new(),
            cwd: std::env::temp_dir(),
        };
        let err = runner.run(&step).unwrap_err();
        assert!(
            err.contains("could not start sbz-definitely-not-a-program"),
            "{err}"
        );
    }

    /// Never run by a normal test pass. The runner's deadline test starts this test alone, and it
    /// has to be stopped by the runner.
    #[test]
    #[ignore = "only run as a child process by the runner's deadline test"]
    fn hang_for_the_runner_deadline_test() {
        loop {
            std::thread::sleep(Duration::from_secs(60));
        }
    }

    #[test]
    fn a_step_past_its_deadline_is_stopped_and_says_so() {
        let logs = scratch_dir("bump-real-deadline").join("logs");
        let runner = ProcessRunner::new(logs, Duration::from_secs(1), Duration::ZERO);
        let step = Step {
            label: "hang".into(),
            program: std::env::current_exe().unwrap().display().to_string(),
            args: vec![
                "--ignored".into(),
                "--exact".into(),
                "fast_movers::bump::tests::hang_for_the_runner_deadline_test".into(),
            ],
            cwd: std::env::temp_dir(),
        };
        let err = runner.run(&step).unwrap_err();
        assert!(err.contains("ran past its 1 second deadline"), "{err}");
    }

    #[test]
    fn the_report_and_message_read_plainly_for_a_mixed_outcome() {
        let attempts = vec![Attempt {
            name: "rustls".into(),
            lock: "desktop/src-tauri/Cargo.lock".into(),
            from: "0.23.46".into(),
            to: "0.23.48".into(),
            released: Day::parse("2026-12-03").unwrap(),
            lanes: vec![Lane {
                label: "cargo build, lane 1 of 1".into(),
                passed: true,
            }],
            manifest: None,
            failure: None,
        }];
        let report = render_report(today(), &attempts, &[], &[]);
        assert!(report.contains("## Open holds\n\nNone.\n"), "{report}");
        assert!(
            report.contains("cargo build, lane 1 of 1: passed"),
            "{report}"
        );
        let message = commit_message(today(), &attempts, &[]);
        assert!(message.starts_with("Bump fast movers: rustls to 0.23.48\n"));
        let all_held = vec![Attempt {
            failure: Some("lock update failed".into()),
            lanes: Vec::new(),
            ..attempts[0].clone()
        }];
        assert!(commit_message(today(), &all_held, &[])
            .starts_with("Hold fast movers that failed their checks on 2026-12-17\n"));
    }
}
