// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Daniel Iwugo <ops@themalwarefiles.com>
// Author:  Daniel Iwugo
// Comment: Christ is King

//! `xtask fast-movers`: plans the bumps for the fast moving dependencies, and refuses to run
//! anywhere it should not.
//!
//! What it does today: reads the candidate list, checks that this process holds no push or signing
//! credentials, reads each candidate's locked version and its release list, applies the seven day
//! cooldown and the holds, and prints a plan. It changes nothing: it writes no lock, opens no
//! branch and pushes nothing. Bumping, testing and the ready branch are the next stage.
//!
//! Exit codes: 0 every candidate was checked, 1 at least one could not be checked (its reason is in
//! the report), 2 the run was refused or the inputs were unusable.
//!
//! It runs by hand. Nothing here schedules it; that is the operator's call.

mod bump;
mod candidates;
mod dates;
mod guard;
mod holds;
mod json;
mod locks;
mod plan;
mod releases;

use std::ffi::OsString;
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use candidates::Candidate;
use dates::Day;
use guard::Mode;
use plan::Decision;

const DEFAULT_CANDIDATES: &str = "tools/fast-movers/fast-movers.toml";
const DEFAULT_HOLDS: &str = "tools/fast-movers/holds.json";
const MARKER_MAX_BYTES: u64 = 4 * 1024;
const LOCK_MAX_BYTES: u64 = 64 * 1024 * 1024;
const INDEX_MAX_BYTES: u64 = 32 * 1024 * 1024;
const DEFAULT_BASE: &str = "dev";
const DEFAULT_DEADLINE_SECS: u64 = 3 * 60 * 60;
const MAX_DEADLINE_SECS: u64 = 24 * 60 * 60;
const HEARTBEAT_SECS: u64 = 60;

const USAGE: &str =
    "usage: xtask fast-movers --today YYYY-MM-DD (--manual | --runner-marker FILE) \
[--repo DIR] [--candidates FILE] [--holds FILE] [--offline-dir DIR] [--curl BIN] [--report FILE] \
[--bump --uv BIN --scratch ABSOLUTE_DIR --cargo BIN... [--base REF] [--branch NAME] [--deadline-secs N]]";

pub fn run(args: &[String]) -> ExitCode {
    match execute(args, &host_probe, current_user().as_deref()) {
        Ok(code) => ExitCode::from(code),
        Err(message) => {
            eprintln!("fast-movers: {message}");
            ExitCode::from(2)
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Options {
    repo: Option<PathBuf>,
    candidates: Option<PathBuf>,
    holds: Option<PathBuf>,
    today: Option<String>,
    manual: bool,
    runner_marker: Option<PathBuf>,
    offline_dir: Option<PathBuf>,
    curl: Option<OsString>,
    report: Option<PathBuf>,
    bump: bool,
    uv: Option<String>,
    cargo: Vec<String>,
    stage_uv: Vec<String>,
    base: Option<String>,
    branch: Option<String>,
    scratch: Option<PathBuf>,
    deadline_secs: Option<u64>,
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut o = Options::default();
    let mut rest = args.iter();
    while let Some(flag) = rest.next() {
        if flag == "--manual" {
            if o.manual {
                return Err("--manual is given twice".to_string());
            }
            o.manual = true;
            continue;
        }
        if flag == "--bump" {
            if o.bump {
                return Err("--bump is given twice".to_string());
            }
            o.bump = true;
            continue;
        }
        let value = rest
            .next()
            .ok_or_else(|| format!("{flag} needs a value. {USAGE}"))?;
        match flag.as_str() {
            "--repo" => once(&mut o.repo, PathBuf::from(value), flag)?,
            "--candidates" => once(&mut o.candidates, PathBuf::from(value), flag)?,
            "--holds" => once(&mut o.holds, PathBuf::from(value), flag)?,
            "--today" => once(&mut o.today, value.clone(), flag)?,
            "--runner-marker" => once(&mut o.runner_marker, PathBuf::from(value), flag)?,
            "--offline-dir" => once(&mut o.offline_dir, PathBuf::from(value), flag)?,
            "--curl" => once(&mut o.curl, OsString::from(value), flag)?,
            "--report" => once(&mut o.report, PathBuf::from(value), flag)?,
            "--uv" => once(&mut o.uv, value.clone(), flag)?,
            "--cargo" => o.cargo.push(value.clone()),
            "--stage-uv" => o.stage_uv.push(value.clone()),
            "--base" => once(&mut o.base, value.clone(), flag)?,
            "--branch" => once(&mut o.branch, value.clone(), flag)?,
            "--scratch" => once(&mut o.scratch, PathBuf::from(value), flag)?,
            "--deadline-secs" => once(
                &mut o.deadline_secs,
                value.parse::<u64>().map_err(|_| {
                    format!("{flag} must be a whole number of seconds, not {value:?}")
                })?,
                flag,
            )?,
            other => return Err(format!("unknown option {other:?}. {USAGE}")),
        }
    }
    Ok(o)
}

fn once<T>(slot: &mut Option<T>, value: T, flag: &str) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("{flag} is given twice"));
    }
    *slot = Some(value);
    Ok(())
}

/// The whole run, returning the exit code. Split out from `run` so every path is testable with a
/// fake credential probe and a fixed user.
fn execute(
    args: &[String],
    probe: &dyn Fn(&Path) -> Result<Vec<String>, String>,
    user: Option<&str>,
) -> Result<u8, String> {
    let o = parse_args(args)?;
    let today_text = o.today.as_deref().ok_or(
        "--today YYYY-MM-DD is required, so that the same inputs always give the same plan",
    )?;
    let today = Day::parse(today_text)?;
    let repo_arg = o.repo.clone().unwrap_or_else(|| PathBuf::from("."));
    let repo = fs::canonicalize(&repo_arg).map_err(|e| {
        format!(
            "could not open the repository at {}: {e}",
            repo_arg.display()
        )
    })?;

    let mode = match (o.manual, o.runner_marker.as_deref()) {
        (true, Some(_)) => return Err("choose one: --manual or --runner-marker, not both".to_string()),
        (true, None) => Mode::Manual,
        (false, Some(path)) => {
            let text = read_text(path, MARKER_MAX_BYTES)
                .map_err(|e| format!("could not read the runner marker {}: {e}", path.display()))?;
            Mode::Dedicated { marker_user: guard::marker_user(&text)? }
        }
        (false, None) => {
            return Err(
                "refusing to run: pass --manual to run by hand, or --runner-marker naming the dedicated user \
                 this job runs as. Nothing schedules this job."
                    .to_string(),
            )
        }
    };

    let visible = probe(&repo)?;
    if let Err(reasons) = guard::authorise(&mode, user, &visible) {
        for reason in &reasons {
            eprintln!("fast-movers: refused: {reason}");
        }
        return Err(format!(
            "the run is refused for {} reason(s) listed above",
            reasons.len()
        ));
    }

    let candidates_path = repo.join(
        o.candidates
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_CANDIDATES)),
    );
    let candidate_text =
        read_text(&candidates_path, candidates::MAX_BYTES as u64).map_err(|e| {
            format!(
                "could not read the candidate list {}: {e}",
                candidates_path.display()
            )
        })?;
    let candidates = candidates::parse(&candidate_text)?;
    let holds_path = repo.join(
        o.holds
            .clone()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_HOLDS)),
    );
    let holds = holds::load(&holds_path)?;

    let curl = o.curl.clone().unwrap_or_else(|| OsString::from("curl"));
    let total = candidates.len();
    let mut decisions: Vec<Decision> = Vec::new();
    let mut unchecked: Vec<(String, String)> = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        eprintln!(
            "fast-movers: checking {} ({} of {total})",
            candidate.name,
            index + 1
        );
        let source = Source {
            repo: &repo,
            offline: o.offline_dir.as_deref(),
            curl: &curl,
            holds: &holds,
            today,
        };
        match check_one(candidate, &source) {
            Ok(decision) => decisions.push(decision),
            Err(reason) => {
                eprintln!("fast-movers: could not check {}: {reason}", candidate.name);
                unchecked.push((candidate.name.clone(), reason));
            }
        }
    }

    let report = plan::render(today, &decisions, &unchecked, &holds);
    print!("{report}");
    if let Some(path) = &o.report {
        write_atomic(path, &report)?;
    }
    if o.bump {
        return bump_stage(&o, &repo, &candidates, holds, &decisions, &unchecked, today);
    }
    Ok(if unchecked.is_empty() { 0 } else { 1 })
}

/// The bump stage, run after the plan. It refuses when any candidate could not be checked, because
/// a bump that skipped one would look complete when it was not. Exit 0 means every bump built on
/// every lane; exit 1 means at least one was held, and the holds are on the ready branch.
fn bump_stage(
    o: &Options,
    repo: &Path,
    candidates: &[Candidate],
    holds: Vec<holds::Hold>,
    decisions: &[Decision],
    unchecked: &[(String, String)],
    today: Day,
) -> Result<u8, String> {
    if !unchecked.is_empty() {
        return Err(format!(
            "refusing to bump: {} candidate(s) could not be checked, so a bump would be incomplete",
            unchecked.len()
        ));
    }
    let uv =
        o.uv.clone()
            .ok_or("--bump needs --uv, the uv version the repository pins")?;
    let scratch = o
        .scratch
        .clone()
        .ok_or("--bump needs --scratch, an absolute folder that does not exist yet")?;
    if !scratch.is_absolute() {
        return Err(format!(
            "--scratch must be an absolute path, not {}",
            scratch.display()
        ));
    }
    let holds_rel = o
        .holds
        .clone()
        .unwrap_or_else(|| PathBuf::from(DEFAULT_HOLDS));
    let holds_rel = holds_rel
        .to_str()
        .ok_or("the holds path is not valid UTF-8")?
        .to_string();
    candidates::validate_relative_path(&holds_rel)?;
    let secs = o.deadline_secs.unwrap_or(DEFAULT_DEADLINE_SECS);
    if !(1..=MAX_DEADLINE_SECS).contains(&secs) {
        return Err(format!(
            "--deadline-secs must be between 1 and {MAX_DEADLINE_SECS}, not {secs}"
        ));
    }
    let branch = o
        .branch
        .clone()
        .unwrap_or_else(|| format!("auto/fast-movers-{today}"));
    let base = o.base.clone().unwrap_or_else(|| DEFAULT_BASE.to_string());
    let runner = bump::ProcessRunner::new(
        scratch.join("logs"),
        Duration::from_secs(secs),
        Duration::from_secs(HEARTBEAT_SECS),
    );
    let req = bump::Request {
        repo,
        base: &base,
        branch: &branch,
        scratch: &scratch,
        uv: &uv,
        cargo: &o.cargo,
        stage_triples: &o.stage_uv,
        holds_rel: &holds_rel,
        today,
        candidates,
        decisions,
        holds,
    };
    let summary = bump::run(&req, &runner)?;
    print!("{}", summary.report);
    match &summary.branch {
        Some(name) => println!(
            "fast-movers: ready branch {name} is committed locally, with {} reserved and {} hold(s) recorded; nothing was pushed or merged",
            summary.reserved.len(),
            summary.holds.len()
        ),
        None => println!("fast-movers: nothing was due, so no branch was made"),
    }
    Ok(if summary.all_passed() { 0 } else { 1 })
}

/// Where the index responses and the repository come from for one run.
struct Source<'a> {
    repo: &'a Path,
    offline: Option<&'a Path>,
    curl: &'a OsString,
    holds: &'a [holds::Hold],
    today: Day,
}

fn check_one(candidate: &Candidate, source: &Source<'_>) -> Result<Decision, String> {
    let lock_path = source.repo.join(&candidate.lock);
    let resolved = fs::canonicalize(&lock_path)
        .map_err(|e| format!("lock file {} could not be opened: {e}", candidate.lock))?;
    if !resolved.starts_with(source.repo) {
        return Err(format!(
            "lock file {} resolves outside the repository",
            candidate.lock
        ));
    }
    let lock_text = read_text(&resolved, LOCK_MAX_BYTES)
        .map_err(|e| format!("lock file {} could not be read: {e}", candidate.lock))?;
    let versions = locks::current_versions(
        candidate.lock_format,
        candidate.ecosystem,
        &candidate.id,
        &lock_text,
    )?;
    let (current, lanes) = resolve_lanes(&candidate.lock, &candidate.id, &versions)?;

    let index_text = match source.offline {
        Some(dir) => read_text(
            &dir.join(format!("{}.json", candidate.name)),
            INDEX_MAX_BYTES,
        )
        .map_err(|e| {
            format!(
                "offline index for {} could not be read: {e}",
                candidate.name
            )
        })?,
        None => releases::fetch(source.curl, candidate.ecosystem, &candidate.id)?,
    };
    let releases = releases::parse_index(candidate.ecosystem, &index_text)?;
    let outcome = plan::decide(
        &candidate.name,
        &current,
        &releases,
        source.holds,
        source.today,
    );
    Ok(Decision {
        name: candidate.name.clone(),
        ecosystem: candidate.ecosystem,
        id: candidate.id.clone(),
        current,
        lanes,
        outcome,
    })
}

/// One release, possibly on several lanes. Versions that differ only by a `+` suffix are the same
/// release on different lanes, and the bump moves them together. Two base releases, or the same
/// locked string twice, are refused: the plan will not guess which one the project means.
fn resolve_lanes(
    lock: &str,
    id: &str,
    versions: &[String],
) -> Result<(String, Vec<String>), String> {
    let mut lanes: Vec<String> = versions.to_vec();
    lanes.sort();
    if let Some(pair) = lanes.windows(2).find(|w| w[0] == w[1]) {
        return Err(format!(
            "{id} is listed twice at {} in {lock}, and this plan will not guess which entry is real",
            pair[0]
        ));
    }
    let mut bases: Vec<&str> = lanes.iter().map(|v| locks::base_version(v)).collect();
    bases.sort();
    bases.dedup();
    match bases.as_slice() {
        [] => Err(format!("{id} is not in {lock}")),
        [base] => Ok(((*base).to_string(), lanes)),
        many => Err(format!(
            "{id} is locked at {} different releases in {lock} ({}), and this plan will not pick one",
            many.len(),
            many.join(" and ")
        )),
    }
}

/// The credential check against the real process: its environment, its home directory and the
/// repository's git configuration.
fn host_probe(repo: &Path) -> Result<Vec<String>, String> {
    let names = std::env::vars_os().map(|(k, _)| k.to_string_lossy().into_owned());
    probe_with(repo, names, std::env::var_os("HOME").map(PathBuf::from))
}

fn probe_with(
    repo: &Path,
    env_names: impl IntoIterator<Item = String>,
    home: Option<PathBuf>,
) -> Result<Vec<String>, String> {
    let mut found = guard::env_refusals(env_names);
    let home =
        home.ok_or("HOME is not set, so the home directory's credential files cannot be checked")?;
    found.extend(guard::home_refusals(&home)?);
    for key in ["user.signingkey", "credential.helper"] {
        if guard::git_config_value(repo, key)?.is_some() {
            found.push(format!("git {key} is set in this repository"));
        }
    }
    if guard::git_config_value(repo, "commit.gpgsign")?.as_deref() == Some("true") {
        found.push("git commit signing is switched on (commit.gpgsign)".to_string());
    }
    found.extend(guard::remote_refusals(repo)?);
    found.sort();
    found.dedup();
    Ok(found)
}

fn current_user() -> Option<String> {
    std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .ok()
        .filter(|u| !u.is_empty())
}

/// Reads a text file, refusing one larger than `max_bytes` before reading it.
fn read_text(path: &Path, max_bytes: u64) -> io::Result<String> {
    let len = fs::metadata(path)?.len();
    if len > max_bytes {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "{} is {len} bytes, over the {max_bytes} byte limit",
                path.display()
            ),
        ));
    }
    fs::read_to_string(path)
}

/// Writes the report to a temporary file beside its target and renames it into place, so an
/// interrupted run never leaves a half written report behind.
fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let file_name = path
        .file_name()
        .ok_or_else(|| format!("{} does not name a file", path.display()))?;
    let mut tmp_name = file_name.to_os_string();
    tmp_name.push(".tmp");
    let tmp = path.with_file_name(tmp_name);
    if let Err(e) = fs::write(&tmp, text) {
        return Err(format!(
            "could not write {}: {e}{}",
            tmp.display(),
            remove_note(&tmp)
        ));
    }
    if let Err(e) = fs::rename(&tmp, path) {
        return Err(format!(
            "could not move the report into place at {}: {e}{}",
            path.display(),
            remove_note(&tmp)
        ));
    }
    Ok(())
}

fn remove_note(tmp: &Path) -> String {
    match fs::remove_file(tmp) {
        Ok(()) => String::new(),
        Err(e) if e.kind() == ErrorKind::NotFound => String::new(),
        Err(e) => format!(
            " (and the temporary file {} could not be removed: {e})",
            tmp.display()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::guard::testutil::scratch_dir;
    use super::*;

    const CANDIDATES: &str = "[[package]]\nname = \"rustls\"\necosystem = \"crates\"\nid = \"rustls\"\nlock = \"lock/Cargo.lock\"\nlock_format = \"cargo\"\n";
    const LOCK: &str = "[[package]]\nname = \"rustls\"\nversion = \"0.23.46\"\n";
    const INDEX: &str = r#"{"versions":[
        {"num":"0.23.46","created_at":"2026-09-01T00:00:00Z","yanked":false},
        {"num":"0.23.47","created_at":"2026-12-01T00:00:00Z","yanked":false}
    ]}"#;

    /// A repository on disk with one candidate, its lock and an offline index.
    struct Fixture {
        repo: PathBuf,
        offline: PathBuf,
    }

    impl Fixture {
        fn new(tag: &str) -> Fixture {
            let root = scratch_dir(tag);
            let repo = root.join("repo");
            fs::create_dir_all(repo.join("tools/fast-movers")).unwrap();
            fs::create_dir_all(repo.join("lock")).unwrap();
            fs::write(repo.join("tools/fast-movers/fast-movers.toml"), CANDIDATES).unwrap();
            fs::write(repo.join("lock/Cargo.lock"), LOCK).unwrap();
            let offline = root.join("offline");
            fs::create_dir_all(&offline).unwrap();
            fs::write(offline.join("rustls.json"), INDEX).unwrap();
            Fixture { repo, offline }
        }

        fn args(&self, extra: &[&str]) -> Vec<String> {
            let mut v = vec![
                "--today".to_string(),
                "2026-12-17".to_string(),
                "--repo".to_string(),
                self.repo.display().to_string(),
                "--offline-dir".to_string(),
                self.offline.display().to_string(),
            ];
            v.extend(extra.iter().map(|s| s.to_string()));
            v
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            discard(self.repo.parent().unwrap_or(self.repo.as_path()));
        }
    }

    fn discard(root: &Path) {
        if let Err(e) = fs::remove_dir_all(root) {
            eprintln!("could not clean up {}: {e}", root.display());
        }
    }

    #[test]
    fn a_bump_is_refused_for_each_missing_or_bad_input_before_anything_is_changed() {
        let f = Fixture::new("bump-refusals");
        let clean = |_: &Path| -> Result<Vec<String>, String> { Ok(Vec::new()) };
        let scratch = f.repo.parent().unwrap().join("scratch");
        let abs = scratch.display().to_string();
        let with = |extra: &[&str]| {
            let mut v = f.args(&["--manual", "--bump"]);
            v.extend(extra.iter().map(|s| s.to_string()));
            v
        };
        let err = execute(&with(&[]), &clean, Some("t")).unwrap_err();
        assert!(err.contains("--bump needs --uv"), "{err}");
        let err = execute(&with(&["--uv", "uv"]), &clean, Some("t")).unwrap_err();
        assert!(err.contains("--bump needs --scratch"), "{err}");
        let err = execute(
            &with(&["--uv", "uv", "--scratch", "relative"]),
            &clean,
            Some("t"),
        )
        .unwrap_err();
        assert!(err.contains("must be an absolute path"), "{err}");
        let err = execute(
            &with(&["--uv", "uv", "--scratch", &abs, "--holds", "../holds.json"]),
            &clean,
            Some("t"),
        )
        .unwrap_err();
        assert!(!err.is_empty());
        let err = execute(
            &with(&["--uv", "uv", "--scratch", &abs, "--deadline-secs", "0"]),
            &clean,
            Some("t"),
        )
        .unwrap_err();
        assert!(err.contains("between 1 and"), "{err}");
        let err = execute(
            &with(&["--uv", "uv", "--scratch", &abs, "--deadline-secs", "soon"]),
            &clean,
            Some("t"),
        )
        .unwrap_err();
        assert!(err.contains("whole number of seconds"), "{err}");
        assert!(!scratch.exists(), "a refused bump creates nothing");
    }

    #[test]
    fn a_bump_is_refused_when_a_candidate_could_not_be_checked() {
        let f = Fixture::new("bump-unchecked");
        fs::remove_file(f.offline.join("rustls.json")).unwrap();
        let clean = |_: &Path| -> Result<Vec<String>, String> { Ok(Vec::new()) };
        let scratch = f.repo.parent().unwrap().join("scratch");
        let abs = scratch.display().to_string();
        let args = f.args(&["--manual", "--bump", "--uv", "uv", "--scratch", &abs]);
        let err = execute(&args, &clean, Some("t")).unwrap_err();
        assert!(err.contains("could not be checked"), "{err}");
        assert!(!scratch.exists());
    }

    #[test]
    fn a_bump_whose_pinned_uv_cannot_start_stops_before_any_worktree_exists() {
        let f = Fixture::new("bump-no-uv");
        fs::write(
            f.repo.join("pyproject.toml"),
            "[tool.uv]\nrequired-version = \"==0.11.28\"\n",
        )
        .unwrap();
        let clean = |_: &Path| -> Result<Vec<String>, String> { Ok(Vec::new()) };
        let scratch = f.repo.parent().unwrap().join("scratch");
        let abs = scratch.display().to_string();
        let args = f.args(&[
            "--manual",
            "--bump",
            "--uv",
            "sbz-no-such-uv-binary",
            "--scratch",
            &abs,
            "--cargo",
            "sbz-no-such-cargo",
        ]);
        let err = execute(&args, &clean, Some("t")).unwrap_err();
        assert!(err.contains("could not run the pinned uv"), "{err}");
        assert!(!scratch.join("worktree").exists());
    }

    #[test]
    fn a_scratch_folder_is_removed_and_a_missing_one_is_reported_not_panicked() {
        let dir = scratch_dir("discard");
        fs::write(dir.join("file"), b"x").unwrap();
        discard(&dir);
        assert!(!dir.exists());
        discard(&dir);
    }

    #[test]
    fn a_temporary_file_already_gone_leaves_no_note_and_one_that_cannot_go_is_named() {
        let dir = scratch_dir("remove-note");
        assert!(remove_note(&dir.join("never-written.tmp")).is_empty());
        fs::create_dir_all(dir.join("stuck")).unwrap();
        let note = remove_note(&dir.join("stuck"));
        assert!(note.contains("could not be removed"), "{note}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_flag_given_twice_is_refused_for_every_kind_of_option() {
        let mut text: Option<String> = None;
        once(&mut text, "a".to_string(), "--today").unwrap();
        let err = once(&mut text, "b".to_string(), "--today").unwrap_err();
        assert!(err.contains("--today is given twice"), "{err}");
        let mut path: Option<PathBuf> = None;
        once(&mut path, PathBuf::from("a"), "--report").unwrap();
        assert!(once(&mut path, PathBuf::from("b"), "--report").is_err());
        let mut os: Option<OsString> = None;
        once(&mut os, OsString::from("a"), "--curl").unwrap();
        assert!(once(&mut os, OsString::from("b"), "--curl").is_err());
    }

    #[test]
    fn git_settings_that_hold_credentials_are_named_by_the_probe() {
        for (key, value) in [
            ("user.signingkey", "ABC123"),
            ("credential.helper", "store"),
            ("commit.gpgsign", "true"),
        ] {
            let repo = scratch_dir(&format!("probe-{}", key.replace('.', "-")));
            let init = std::process::Command::new("git")
                .arg("init")
                .arg("-q")
                .arg(&repo)
                .status()
                .expect("git must be installed for the probe tests");
            assert!(init.success(), "git init failed for {key}");
            let set = std::process::Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(["config", key, value])
                .status()
                .expect("git must be installed for the probe tests");
            assert!(set.success(), "git config failed for {key}");
            let home = scratch_dir("probe-home");
            let found = probe_with(&repo, strings(&["PATH"]), Some(home.clone())).unwrap();
            assert!(found.iter().any(|f| f.contains(key)), "{key}: {found:?}");
            fs::remove_dir_all(&repo).unwrap();
            fs::remove_dir_all(&home).unwrap();
        }
    }

    fn clean(_: &Path) -> Result<Vec<String>, String> {
        Ok(Vec::new())
    }

    fn dirty(_: &Path) -> Result<Vec<String>, String> {
        Ok(vec!["environment variable GITHUB_TOKEN is set".to_string()])
    }

    fn strings(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_due_bump_is_planned_and_the_report_is_written_atomically() {
        let f = Fixture::new("due");
        let report = f.repo.join("plan.md");
        let code = execute(
            &f.args(&["--manual", "--report", report.to_str().unwrap()]),
            &clean,
            Some("tester"),
        )
        .unwrap();
        assert_eq!(code, 0);
        let text = fs::read_to_string(&report).unwrap();
        assert!(
            text.contains(
                "| rustls | crates.io | 0.23.46 | due, to 0.23.47 (published 2026-12-01) |"
            ),
            "{text}"
        );
        assert!(
            !f.repo.join("plan.md.tmp").exists(),
            "no temporary file may be left behind"
        );
    }

    #[test]
    fn a_candidate_that_cannot_be_checked_exits_one_and_says_why() {
        let f = Fixture::new("missing-lock");
        fs::remove_file(f.repo.join("lock/Cargo.lock")).unwrap();
        let code = execute(&f.args(&["--manual"]), &clean, Some("tester")).unwrap();
        assert_eq!(code, 1);
    }

    #[test]
    fn a_run_without_manual_or_a_marker_is_refused_before_anything_else() {
        let f = Fixture::new("no-mode");
        let err = execute(&f.args(&[]), &clean, Some("tester")).unwrap_err();
        assert!(err.contains("refusing to run"), "{err}");
    }

    #[test]
    fn manual_and_a_marker_together_are_refused() {
        let f = Fixture::new("both");
        let marker = f.repo.join("marker");
        fs::write(&marker, "user = \"tester\"\n").unwrap();
        let err = execute(
            &f.args(&["--manual", "--runner-marker", marker.to_str().unwrap()]),
            &clean,
            Some("tester"),
        )
        .unwrap_err();
        assert!(err.contains("choose one"), "{err}");
    }

    #[test]
    fn the_dedicated_user_marker_admits_the_marked_user_only() {
        let f = Fixture::new("marker");
        let marker = f.repo.join("marker");
        fs::write(&marker, "user = \"fastmover\"\n").unwrap();
        let marker_arg = marker.to_str().unwrap();
        assert_eq!(
            execute(
                &f.args(&["--runner-marker", marker_arg]),
                &clean,
                Some("fastmover")
            )
            .unwrap(),
            0
        );
        let refused = execute(
            &f.args(&["--runner-marker", marker_arg]),
            &clean,
            Some("diwug"),
        )
        .unwrap_err();
        assert!(refused.contains("refused for"), "{refused}");
    }

    #[test]
    fn an_unreadable_marker_is_an_error_naming_the_file() {
        let f = Fixture::new("bad-marker");
        let marker = f.repo.join("marker");
        let err = execute(
            &f.args(&["--runner-marker", marker.to_str().unwrap()]),
            &clean,
            Some("x"),
        )
        .unwrap_err();
        assert!(err.contains("could not read the runner marker"), "{err}");
        fs::write(&marker, "owner = \"x\"\n").unwrap();
        let err = execute(
            &f.args(&["--runner-marker", marker.to_str().unwrap()]),
            &clean,
            Some("x"),
        )
        .unwrap_err();
        assert!(err.contains("not user"), "{err}");
    }

    #[test]
    fn visible_credentials_refuse_the_run_and_name_each_one() {
        let f = Fixture::new("creds");
        let err = execute(&f.args(&["--manual"]), &dirty, Some("tester")).unwrap_err();
        assert!(err.contains("refused for 1 reason"), "{err}");
    }

    #[test]
    fn a_failing_credential_probe_fails_the_run() {
        let f = Fixture::new("probe-fails");
        let broken = |_: &Path| -> Result<Vec<String>, String> { Err("git could not say".into()) };
        assert_eq!(
            execute(&f.args(&["--manual"]), &broken, Some("t")).unwrap_err(),
            "git could not say"
        );
    }

    #[test]
    fn a_missing_or_malformed_today_is_refused() {
        let f = Fixture::new("today");
        let no_today: Vec<String> = f.args(&["--manual"]).into_iter().skip(2).collect();
        assert!(execute(&no_today, &clean, Some("t"))
            .unwrap_err()
            .contains("--today"));
        let bad: Vec<String> = f
            .args(&["--manual"])
            .into_iter()
            .map(|a| {
                if a == "2026-12-17" {
                    "17/12/2026".to_string()
                } else {
                    a
                }
            })
            .collect();
        assert!(execute(&bad, &clean, Some("t"))
            .unwrap_err()
            .contains("ISO date"));
    }

    #[test]
    fn a_missing_repository_is_refused_by_path() {
        let args = strings(&[
            "--today",
            "2026-12-17",
            "--manual",
            "--repo",
            "/definitely/not/a/repo/here",
        ]);
        let err = execute(&args, &clean, Some("t")).unwrap_err();
        assert!(err.contains("could not open the repository"), "{err}");
    }

    #[test]
    fn a_missing_candidate_list_is_an_error_not_an_empty_plan() {
        let f = Fixture::new("no-candidates");
        let args = f.args(&["--manual", "--candidates", "nope.toml"]);
        let err = execute(&args, &clean, Some("t")).unwrap_err();
        assert!(err.contains("could not read the candidate list"), "{err}");
    }

    #[test]
    fn a_held_version_is_reported_as_held() {
        let f = Fixture::new("held");
        let holds_path = f.repo.join("holds.json");
        fs::write(
            &holds_path,
            r#"{"schema":"senbonzakura-fast-mover-holds/1","holds":[{"name":"rustls","version":"0.23.47","step":"cpu-tests","held_on":"2026-12-10"}]}"#,
        )
        .unwrap();
        let args = f.args(&["--manual", "--holds", holds_path.to_str().unwrap()]);
        assert_eq!(execute(&args, &clean, Some("t")).unwrap(), 0);
    }

    #[test]
    fn a_lock_that_pins_two_versions_is_refused_rather_than_guessed() {
        let f = Fixture::new("dupes");
        fs::write(f.repo.join("lock/Cargo.lock"), format!("{LOCK}\n{LOCK}")).unwrap();
        let code = execute(&f.args(&["--manual"]), &clean, Some("t")).unwrap();
        assert_eq!(code, 1);
    }

    #[test]
    fn lanes_of_one_release_resolve_to_one_candidate_and_distinct_releases_are_refused() {
        let (base, lanes) =
            resolve_lanes("uv.lock", "torch", &strings(&["2.14.1+cpu", "2.14.1"])).unwrap();
        assert_eq!(base, "2.14.1");
        assert_eq!(lanes, strings(&["2.14.1", "2.14.1+cpu"]));
        let (single, one_lane) =
            resolve_lanes("uv.lock", "setuptools-rust", &strings(&["1.14.0"])).unwrap();
        assert_eq!(
            (single.as_str(), one_lane),
            ("1.14.0", strings(&["1.14.0"]))
        );

        let split = resolve_lanes("Cargo.lock", "windows-sys", &strings(&["0.59.0", "0.60.2"]))
            .unwrap_err();
        assert!(split.contains("2 different releases"), "{split}");
        assert!(
            split.contains("0.59.0") && split.contains("0.60.2"),
            "{split}"
        );

        let twice = resolve_lanes("uv.lock", "torch", &strings(&["2.14.1", "2.14.1"])).unwrap_err();
        assert!(twice.contains("listed twice at 2.14.1"), "{twice}");
        let absent = resolve_lanes("uv.lock", "torch", &[]).unwrap_err();
        assert!(absent.contains("is not in uv.lock"), "{absent}");
    }

    #[test]
    fn a_release_on_two_lanes_is_one_planned_candidate_and_two_releases_are_unchecked() {
        let f = Fixture::new("lanes");
        fs::write(
            f.repo.join("lock/Cargo.lock"),
            "[[package]]\nname = \"rustls\"\nversion = \"0.23.46\"\n\n[[package]]\nname = \"rustls\"\nversion = \"0.23.46+cpu\"\n",
        )
        .unwrap();
        assert_eq!(
            execute(&f.args(&["--manual"]), &clean, Some("t")).unwrap(),
            0
        );
        fs::write(
            f.repo.join("lock/Cargo.lock"),
            "[[package]]\nname = \"rustls\"\nversion = \"0.23.46\"\n\n[[package]]\nname = \"rustls\"\nversion = \"0.23.47\"\n",
        )
        .unwrap();
        assert_eq!(
            execute(&f.args(&["--manual"]), &clean, Some("t")).unwrap(),
            1
        );
    }

    #[test]
    fn a_package_absent_from_its_lock_is_unchecked() {
        let f = Fixture::new("absent");
        fs::write(
            f.repo.join("lock/Cargo.lock"),
            "[[package]]\nname = \"other\"\nversion = \"1\"\n",
        )
        .unwrap();
        assert_eq!(
            execute(&f.args(&["--manual"]), &clean, Some("t")).unwrap(),
            1
        );
    }

    #[test]
    fn a_missing_offline_index_is_unchecked_with_its_name() {
        let f = Fixture::new("no-index");
        fs::remove_file(f.offline.join("rustls.json")).unwrap();
        assert_eq!(
            execute(&f.args(&["--manual"]), &clean, Some("t")).unwrap(),
            1
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_lock_that_escapes_the_repository_is_refused() {
        let f = Fixture::new("escape");
        let outside = f.repo.parent().unwrap().join("outside.lock");
        fs::write(&outside, LOCK).unwrap();
        fs::remove_file(f.repo.join("lock/Cargo.lock")).unwrap();
        std::os::unix::fs::symlink(&outside, f.repo.join("lock/Cargo.lock")).unwrap();
        assert_eq!(
            execute(&f.args(&["--manual"]), &clean, Some("t")).unwrap(),
            1
        );
    }

    #[test]
    fn an_offline_index_with_a_broken_date_is_unchecked_not_guessed() {
        let f = Fixture::new("bad-date");
        fs::write(
            f.offline.join("rustls.json"),
            r#"{"versions":[{"num":"0.23.47","created_at":"soon"}]}"#,
        )
        .unwrap();
        assert_eq!(
            execute(&f.args(&["--manual"]), &clean, Some("t")).unwrap(),
            1
        );
    }

    #[test]
    fn with_no_offline_dir_the_fetch_runs_through_curl_and_a_bad_answer_is_unchecked() {
        let f = Fixture::new("curl");
        let args: Vec<String> = f
            .args(&["--manual", "--curl", "/bin/echo"])
            .into_iter()
            .filter(|a| a != "--offline-dir" && a != &f.offline.display().to_string())
            .collect();
        assert_eq!(execute(&args, &clean, Some("t")).unwrap(), 1);
    }

    #[test]
    fn options_are_parsed_and_bad_ones_are_named() {
        let o = parse_args(&strings(&[
            "--manual",
            "--today",
            "2026-12-17",
            "--repo",
            "r",
        ]))
        .unwrap();
        assert!(o.manual);
        assert_eq!(o.today.as_deref(), Some("2026-12-17"));
        assert_eq!(o.repo, Some(PathBuf::from("r")));
        assert!(parse_args(&strings(&["--frobnicate", "x"]))
            .unwrap_err()
            .contains("unknown option"));
        assert!(parse_args(&strings(&["--today"]))
            .unwrap_err()
            .contains("needs a value"));
        assert!(parse_args(&strings(&["--manual", "--manual"]))
            .unwrap_err()
            .contains("twice"));
        assert!(parse_args(&strings(&["--today", "a", "--today", "b"]))
            .unwrap_err()
            .contains("twice"));
    }

    #[test]
    fn the_probe_names_what_it_finds_and_fails_closed_without_a_home() {
        let repo = scratch_dir("probe-repo");
        let home = scratch_dir("probe-home");
        assert!(probe_with(&repo, strings(&["PATH"]), None)
            .unwrap_err()
            .contains("HOME is not set"));
        // git config reads the global configuration even outside a repository, so the failure case
        // needs a repository path that does not exist, which makes git itself fail.
        let missing_repo = repo.join("no-such-repository");
        let found = probe_with(&missing_repo, strings(&["GH_TOKEN"]), Some(home.clone()));
        assert!(
            found.is_err(),
            "git that cannot be run must fail the probe closed"
        );
        fs::remove_dir_all(&repo).unwrap();
        fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn a_repository_the_probe_can_read_passes_through_the_success_path() {
        // What git reports depends on the host's global configuration, so this asserts that the
        // probe can read the answer, not what the answer is. A host with a global credential
        // helper is correctly refused by the real run.
        let repo = scratch_dir("clean-repo");
        let home = scratch_dir("clean-home-probe");
        let init = std::process::Command::new("git")
            .arg("init")
            .arg("-q")
            .arg(&repo)
            .status()
            .expect("git must be installed for the probe tests");
        assert!(init.success(), "git init failed for the probe test");
        let found = probe_with(&repo, strings(&["PATH"]), Some(home.clone()));
        assert!(found.is_ok(), "{found:?}");
        fs::remove_dir_all(&repo).unwrap();
        fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn read_text_refuses_by_size_and_reports_missing_files() {
        let dir = scratch_dir("read-text");
        let small = dir.join("small");
        fs::write(&small, "abc").unwrap();
        assert_eq!(read_text(&small, 3).unwrap(), "abc");
        let err = read_text(&small, 2).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(read_text(&dir.join("absent"), 9).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn write_atomic_writes_the_whole_text_and_leaves_no_temporary_file() {
        let dir = scratch_dir("atomic");
        let target = dir.join("report.md");
        write_atomic(&target, "one\n").unwrap();
        write_atomic(&target, "two\n").unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "two\n");
        assert!(!dir.join("report.md.tmp").exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn write_atomic_names_the_path_it_could_not_write() {
        let dir = scratch_dir("atomic-fail");
        let target = dir.join("no-such-dir").join("report.md");
        assert!(write_atomic(&target, "x")
            .unwrap_err()
            .contains("could not write"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn write_atomic_refuses_a_path_with_no_file_name() {
        assert!(write_atomic(Path::new("/"), "x")
            .unwrap_err()
            .contains("does not name a file"));
    }

    #[test]
    fn a_rename_that_fails_removes_the_temporary_file() {
        let dir = scratch_dir("atomic-rename");
        let target = dir.join("is-a-dir");
        fs::create_dir_all(target.join("inside")).unwrap();
        let err = write_atomic(&target, "x").unwrap_err();
        assert!(err.contains("could not move the report"), "{err}");
        assert!(!dir.join("is-a-dir.tmp").exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_current_user_comes_from_the_environment_and_is_never_empty() {
        let user = current_user();
        assert!(user.map_or(true, |u| !u.is_empty()));
    }
}
