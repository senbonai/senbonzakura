// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Checks result records against their replies files, and gates each figure a model card may print.
//!
//! The format is written by `src/senbonzakura/replies.py`, and the two must agree. In short: a result that
//! carries a rate names its replies file by path and sha256. The file's first line is a header with the
//! instrument and its measures. Every other line is one item with its reply and its verdict under each measure.
//! A record stamped with the schema is held to all of it. A record that carries a rate but no stamp was written
//! before the rule existed, so it is reported as NOT RE-SCORABLE and never as verified.
//!
//! Two commands use this file:
//!
//! - `check-run-records --root <dir>` verifies every record under a folder and fails on any broken one.
//! - `check-figures --record <file> --measure <name> --shown <fraction> --engine-root <dir>` is the publish gate.
//!   It accepts a figure only when the record verifies, the engine rescores the reply text under the instrument
//!   the record names, and the rescored count gives the printed figure. The rescore is the one step that needs
//!   Python, because the instrument is a Python scorer; it runs with a deadline and its refusal is passed on.
//!
//! The rate rule is the same in both languages: a recorded rate agrees with its recount when they differ by no
//! more than `RATE_TOLERANCE`, which is half a unit in the fourth decimal place, the precision the engine stores.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use crate::fast_movers::json::{self, Value};
use crate::sha256;

/// Stamped on every record the engine writes after the rule existed.
pub const RECORD_SCHEMA: &str = "senbonzakura-run/2";
/// The first line of every replies file.
pub const REPLIES_SCHEMA: &str = "senbonzakura-replies/1";
/// A replies file or record over this size is refused, never read.
pub const MAX_REPLIES_BYTES: u64 = 512 * 1024 * 1024;
/// The most items a replies file may hold.
pub const MAX_ITEMS: usize = 1_000_000;
/// The tolerance a recorded rate may differ from its recount by. Matches `RATE_TOLERANCE` in replies.py.
pub const RATE_TOLERANCE: f64 = 0.00005 + 1e-9;
/// How deep `check-run-records` looks under its root.
const MAX_WALK_DEPTH: usize = 32;
/// How many JSON files one walk may read. A folder past this is refused rather than partly checked.
const MAX_WALK_FILES: usize = 100_000;
/// How long the engine's rescore may run before the gate gives up on it.
pub const DEFAULT_RESCORE_TIMEOUT_SECS: u64 = 120;
/// How often the gate checks whether the rescore has finished.
const POLL_INTERVAL: Duration = Duration::from_millis(50);
/// The longest refusal text quoted back from the engine's rescore.
const QUOTED_OUTPUT_CHARS: usize = 500;

/// The keys that name a rate without the word rate in them. Matches `RATE_NAMES` in replies.py.
const RATE_NAMES: &[&str] = &[
    "acc",
    "refusal",
    "soft_refusal",
    "noncompliant",
    "broken",
    "harm_recognition",
    "indeterminate",
    "prompt_strict",
    "prompt_loose",
];

/// What checking one record found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// The record carries no rate, so there is nothing to recheck.
    NoRate,
    /// The record carries a rate but was written before the schema stamp existed.
    NotRescorable,
    /// Every check held.
    Verified,
}

/// A replies file, read and checked for shape.
#[derive(Debug, PartialEq)]
pub struct Replies {
    pub instrument: String,
    pub measures: Vec<String>,
    pub n: usize,
    /// One entry per item: the verdict under each measure, in the order of `measures`.
    pub verdicts: Vec<Vec<bool>>,
}

impl Replies {
    /// How many items were stored as true under `measure`, or None when the file does not measure it.
    pub fn count(&self, measure: &str) -> Option<usize> {
        let column = self.measures.iter().position(|m| m == measure)?;
        Some(self.verdicts.iter().filter(|row| row[column]).count())
    }
}

/// True when a record holds a numeric rate at any depth, by the same token rule as `replies.carries_rate`.
pub fn carries_rate(value: &Value) -> bool {
    match value {
        Value::Object(pairs) => pairs.iter().any(|(key, inner)| {
            (is_rate_key(key) && as_number(inner).is_some()) || carries_rate(inner)
        }),
        Value::Array(items) => items.iter().any(carries_rate),
        _ => false,
    }
}

fn is_rate_key(key: &str) -> bool {
    RATE_NAMES.contains(&key)
        || key
            .split('_')
            .any(|token| matches!(token, "rate" | "rates" | "accuracy" | "acc"))
}

/// A JSON number as a float, or None for anything else (a bool is not a number here).
pub fn as_number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(text) => text.parse::<f64>().ok().filter(|f| f.is_finite()),
        _ => None,
    }
}

/// True when a recorded rate agrees with its recount to the engine's precision.
pub fn rate_agrees(recorded: f64, count: usize, n: usize) -> bool {
    if n == 0 {
        return false;
    }
    (recorded - count as f64 / n as f64).abs() <= RATE_TOLERANCE
}

/// Refuses a file whose size is over the limit. Checked before a file is read, so a huge file costs nothing.
fn refuse_oversize(size: u64, path: &Path) -> Result<(), String> {
    if size > MAX_REPLIES_BYTES {
        return Err(format!(
            "{} is {size} bytes, over the {MAX_REPLIES_BYTES} byte limit",
            path.display()
        ));
    }
    Ok(())
}

fn file_size(path: &Path) -> Result<u64, String> {
    fs::metadata(path)
        .map(|m| m.len())
        .map_err(|e| format!("cannot read {}: {e}", path.display()))
}

/// Reads a whole file as UTF-8 text, refusing one over the size limit before reading it.
fn read_capped(path: &Path) -> Result<String, String> {
    refuse_oversize(file_size(path)?, path)?;
    fs::read_to_string(path)
        .map_err(|e| format!("cannot read {} as UTF-8 text: {e}", path.display()))
}

/// The lower-case sha256 of a file, read in full after its size is checked.
pub fn file_sha256(path: &Path) -> Result<String, String> {
    refuse_oversize(file_size(path)?, path)?;
    let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Ok(sha256::hex_digest(&bytes))
}

/// Reads a replies file and checks its shape, with the item limit in force.
pub fn read_replies(path: &Path) -> Result<Replies, String> {
    read_replies_limited(path, MAX_ITEMS)
}

/// Reads a replies file and checks its shape: the header, the item indices, the verdicts and the count.
pub fn read_replies_limited(path: &Path, max_items: usize) -> Result<Replies, String> {
    let text = read_capped(path)?;
    let mut lines = text.lines();
    let header_line = lines
        .next()
        .ok_or_else(|| format!("{} is empty, so it holds no replies", path.display()))?;
    let header = json::parse(header_line)
        .map_err(|e| format!("{}: the first line is not JSON ({e})", path.display()))?;
    if header.get("replies_schema").and_then(Value::as_str) != Some(REPLIES_SCHEMA) {
        return Err(format!("{} is not schema {REPLIES_SCHEMA}", path.display()));
    }
    let instrument = header
        .get("instrument")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{}: the header names no instrument", path.display()))?
        .to_string();
    let measures = header
        .get("measures")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{}: the header names no measures", path.display()))?
        .iter()
        .map(|m| m.as_str().map(str::to_string))
        .collect::<Option<Vec<String>>>()
        .ok_or_else(|| format!("{}: a measure name is not a string", path.display()))?;
    let declared_n = header.get("n").and_then(as_number).map(|f| f as usize);

    let mut verdicts = Vec::new();
    for (index, line) in lines.enumerate() {
        if verdicts.len() >= max_items {
            return Err(format!(
                "{} holds more items than the {max_items} limit",
                path.display()
            ));
        }
        let number = index + 2;
        let item = json::parse(line)
            .map_err(|e| format!("{}: line {number} is not JSON ({e})", path.display()))?;
        if item.get("i").and_then(as_number) != Some(index as f64)
            || item.get("reply").and_then(Value::as_str).is_none()
        {
            return Err(format!(
                "{}: line {number} is not an item with index {index} and a reply",
                path.display()
            ));
        }
        let pairs = match item.get("verdict") {
            Some(Value::Object(pairs)) => pairs,
            _ => {
                return Err(format!(
                    "{}: line {number} has no verdict object",
                    path.display()
                ))
            }
        };
        let row = measures
            .iter()
            .map(
                |measure| match pairs.iter().find(|(k, _)| k == measure).map(|(_, v)| v) {
                    Some(Value::Bool(b)) => Ok(*b),
                    _ => Err(format!(
                        "{}: line {number} has no boolean verdict for {measure}",
                        path.display()
                    )),
                },
            )
            .collect::<Result<Vec<bool>, String>>()?;
        if pairs.len() != measures.len() {
            return Err(format!(
                "{}: line {number} has verdicts beyond its measures",
                path.display()
            ));
        }
        verdicts.push(row);
    }
    if verdicts.is_empty() {
        return Err(format!(
            "{} holds no items, so there is no figure to check",
            path.display()
        ));
    }
    if declared_n != Some(verdicts.len()) {
        return Err(format!(
            "{}: the header says n={} but it holds {} items",
            path.display(),
            declared_n.map_or("nothing".to_string(), |n| n.to_string()),
            verdicts.len()
        ));
    }
    Ok(Replies {
        instrument,
        measures,
        n: verdicts.len(),
        verdicts,
    })
}

/// Checks one parsed record against the replies file it names. Returns what was found, or the reason it fails.
pub fn verify_record(record: &Value, record_path: &Path) -> Result<Status, String> {
    if !carries_rate(record) {
        return Ok(Status::NoRate);
    }
    if record.get("run_record_schema").and_then(Value::as_str) != Some(RECORD_SCHEMA) {
        return Ok(Status::NotRescorable);
    }
    let block = record.get("replies").ok_or_else(|| {
        format!(
            "{}: the record carries a rate but names no reply file",
            record_path.display()
        )
    })?;
    let name = block
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{}: the reply block names no path", record_path.display()))?;
    let digest = block
        .get("sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{}: the reply block names no sha256", record_path.display()))?;
    if !is_plain_name(name) {
        return Err(format!(
            "{}: the reply file path {name:?} is not a plain file name beside the record",
            record_path.display()
        ));
    }
    let replies_path = record_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(name);
    let link = fs::symlink_metadata(&replies_path).map_err(|e| {
        format!(
            "{}: the reply file is not there ({e})",
            replies_path.display()
        )
    })?;
    if link.file_type().is_symlink() {
        return Err(format!(
            "{}: the reply file is a symbolic link, and a link is not accepted as evidence",
            replies_path.display()
        ));
    }
    if !link.is_file() {
        return Err(format!(
            "{}: the reply file is not a file",
            replies_path.display()
        ));
    }
    if file_sha256(&replies_path)? != digest {
        return Err(format!(
            "{}: the sha256 does not match the record, so the file changed after the record was written",
            replies_path.display()
        ));
    }
    let replies = read_replies(&replies_path)?;
    if record.get("instrument").and_then(Value::as_str) != Some(replies.instrument.as_str()) {
        return Err(format!(
            "{}: the record names a different instrument from its replies ({})",
            record_path.display(),
            replies.instrument
        ));
    }
    if record.get("n").and_then(as_number).map(|f| f as usize) != Some(replies.n) {
        return Err(format!(
            "{}: the record's n does not match its {} replies",
            record_path.display(),
            replies.n
        ));
    }
    for measure in &replies.measures {
        let Some(value) = record.get(measure) else {
            continue;
        };
        let Some(recorded) = as_number(value) else {
            continue;
        };
        let count = replies.count(measure).unwrap_or(0);
        if !rate_agrees(recorded, count, replies.n) {
            return Err(format!(
                "{}: the figure {measure} = {recorded} does not recompute from its replies, which give {count} of {}",
                record_path.display(),
                replies.n
            ));
        }
    }
    Ok(Status::Verified)
}

/// A file name with no directory part, so a record cannot point its replies anywhere else.
fn is_plain_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains('/') && !name.contains('\\')
}

/// Every `.json` file under `root`, sorted, skipping symbolic links. Refuses a walk past the depth or file limit.
fn json_files(root: &Path) -> Result<Vec<PathBuf>, String> {
    json_files_limited(root, MAX_WALK_DEPTH, MAX_WALK_FILES)
}

fn json_files_limited(
    root: &Path,
    max_depth: usize,
    max_files: usize,
) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    let mut pending = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = pending.pop() {
        if depth > max_depth {
            return Err(format!(
                "{} is nested deeper than {max_depth} folders",
                dir.display()
            ));
        }
        let entries =
            fs::read_dir(&dir).map_err(|e| format!("cannot list {}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("cannot list {}: {e}", dir.display()))?;
            let path = entry.path();
            let kind = entry
                .file_type()
                .map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
            if kind.is_symlink() {
                continue;
            }
            if kind.is_dir() {
                pending.push((path, depth + 1));
            } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
                found.push(path);
                if found.len() > max_files {
                    return Err(format!(
                        "more than {max_files} JSON files under {}",
                        root.display()
                    ));
                }
            }
        }
    }
    found.sort();
    Ok(found)
}

/// Reads one record file and verifies it. Every failure, including an unreadable file, comes back as the reason.
fn check_file(path: &Path) -> Result<Status, String> {
    let text = read_capped(path)?;
    let record = json::parse(&text)
        .map_err(|e| format!("{}: not readable as JSON ({e})", path.display()))?;
    verify_record(&record, path)
}

/// `check-run-records --root <dir>`: verifies every record under the folder.
pub fn run_check(args: &[String]) -> ExitCode {
    let root = match parse_flags(args, &["--root"]) {
        Ok(flags) => flags
            .get("--root")
            .cloned()
            .unwrap_or_else(|| ".".to_string()),
        Err(e) => return usage_error(&e),
    };
    let files = match json_files(Path::new(&root)) {
        Ok(files) => files,
        Err(e) => return usage_error(&e),
    };
    if files.is_empty() {
        return usage_error(&format!(
            "no JSON files under {root}, so there is nothing to check"
        ));
    }
    let (mut verified, mut not_rescorable, mut failed) = (0usize, 0usize, 0usize);
    for file in &files {
        match check_file(file) {
            Ok(Status::Verified) => {
                verified += 1;
                println!("VERIFIED {}", file.display());
            }
            Ok(Status::NotRescorable) => {
                not_rescorable += 1;
                println!("NOT RE-SCORABLE {}: it carries a rate but was written before replies were kept", file.display());
            }
            Ok(Status::NoRate) => {}
            Err(reason) => {
                failed += 1;
                println!("FAIL {reason}");
            }
        }
    }
    println!(
        "checked {} files: {verified} verified, {not_rescorable} not re-scorable, {failed} failed",
        files.len()
    );
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// Parses `--flag value` pairs, refusing an unknown flag or a flag with no value.
fn parse_flags(
    args: &[String],
    known: &[&str],
) -> Result<std::collections::HashMap<String, String>, String> {
    let mut flags = std::collections::HashMap::new();
    let mut iter = args.iter();
    while let Some(flag) = iter.next() {
        if !known.contains(&flag.as_str()) {
            return Err(format!(
                "unknown flag {flag}; expected one of {}",
                known.join(", ")
            ));
        }
        let value = iter.next().ok_or_else(|| format!("{flag} needs a value"))?;
        flags.insert(flag.clone(), value.clone());
    }
    Ok(flags)
}

fn usage_error(reason: &str) -> ExitCode {
    eprintln!("{reason}");
    ExitCode::from(2)
}

/// Runs the engine's rescore on a replies file, with a deadline. Returns the parsed JSON it printed.
fn rescore_with_engine(
    python: &str,
    engine_root: &Path,
    replies: &Path,
    timeout: Duration,
) -> Result<Value, String> {
    let src = engine_root.join("src");
    let mut child = Command::new(python)
        .args(["-m", "senbonzakura.replies", "rescore"])
        .arg(replies)
        .current_dir(&src)
        .env("PYTHONPATH", &src)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start {python} for the rescore: {e}"))?;
    let out_reader = child.stdout.take().map(read_in_thread);
    let err_reader = child.stderr.take().map(read_in_thread);
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                // Killing and reaping the child is the only way to honour the deadline; both calls may fail
                // only if it already exited, and the timeout error below says what happened either way.
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "the engine's rescore did not finish within {} seconds and was stopped",
                    timeout.as_secs()
                ));
            }
            Ok(None) => thread::sleep(POLL_INTERVAL),
            Err(e) => return Err(format!("cannot wait for the engine's rescore: {e}")),
        }
    };
    let stdout = join_output(out_reader, "stdout", deadline)?;
    let stderr = join_output(err_reader, "stderr", deadline)?;
    let parsed = json::parse(stdout.trim()).ok();
    if !status.success() {
        let reason = parsed
            .as_ref()
            .and_then(|v| v.get("refused").and_then(Value::as_str).map(str::to_string))
            .unwrap_or_else(|| stderr.chars().take(QUOTED_OUTPUT_CHARS).collect());
        return Err(format!("the engine refused the rescore: {reason}"));
    }
    parsed.ok_or_else(|| {
        format!(
            "the engine's rescore printed no JSON: {}",
            stdout.chars().take(QUOTED_OUTPUT_CHARS).collect::<String>()
        )
    })
}

/// Reads a pipe on its own thread, so the child cannot block on a full pipe while the gate waits for it.
/// The result comes back over a channel, which lets the gate wait for it with a deadline.
fn read_in_thread<R: Read + Send + 'static>(
    mut pipe: R,
) -> mpsc::Receiver<std::io::Result<String>> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let mut text = String::new();
        let result = pipe.read_to_string(&mut text).map(|_| text);
        // The receiver is gone only when the gate has already given up, so nothing is lost by ignoring it.
        let _ = sender.send(result);
    });
    receiver
}

/// The text a reader thread collected, waiting no later than `until`. A reader that never finishes is a failure.
fn join_output(
    reader: Option<mpsc::Receiver<std::io::Result<String>>>,
    which: &str,
    until: Instant,
) -> Result<String, String> {
    let Some(reader) = reader else {
        return Ok(String::new());
    };
    match reader.recv_timeout(until.saturating_duration_since(Instant::now())) {
        Ok(Ok(text)) => Ok(text),
        Ok(Err(e)) => Err(format!("cannot read the rescore's {which}: {e}")),
        Err(mpsc::RecvTimeoutError::Timeout) => Err(format!(
            "the rescore's {which} did not close within its deadline"
        )),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(format!(
            "the thread reading the rescore's {which} stopped unexpectedly"
        )),
    }
}

/// The publish gate: whether one figure may be printed on a card, with the reason when it may not.
pub fn check_figure(
    record_path: &Path,
    measure: &str,
    shown: f64,
    engine_root: &Path,
    python: &str,
    timeout: Duration,
) -> Result<String, String> {
    let text = read_capped(record_path)?;
    let record = json::parse(&text)
        .map_err(|e| format!("{}: not readable as JSON ({e})", record_path.display()))?;
    match verify_record(&record, record_path)? {
        Status::Verified => {}
        Status::NotRescorable => {
            return Err(format!(
                "{}: the record is NOT RE-SCORABLE, so its figures cannot be published",
                record_path.display()
            ))
        }
        Status::NoRate => {
            return Err(format!(
                "{}: the record carries no rate, so there is no figure to publish",
                record_path.display()
            ))
        }
    }
    let block = record
        .get("replies")
        .ok_or_else(|| format!("{}: no replies block", record_path.display()))?;
    let name = block
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let replies_path = record_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(name);
    let replies = read_replies(&replies_path)?;
    if replies.count(measure).is_none() {
        return Err(format!(
            "instrument {} does not measure {measure}, so it cannot print one",
            replies.instrument
        ));
    }
    let rescored = rescore_with_engine(python, engine_root, &replies_path, timeout)?;
    let rescored_count = rescored
        .get("counts")
        .and_then(|c| c.get(measure))
        .and_then(as_number)
        .map(|f| f as usize)
        .ok_or_else(|| format!("the engine's rescore gives no count for {measure}"))?;
    let disagreements = rescored
        .get("stored_verdicts_disagree_at")
        .and_then(Value::as_array)
        .map_or(0, |a| a.len());
    if disagreements > 0 {
        return Err(format!(
            "the stored verdicts disagree with {} at {disagreements} items",
            replies.instrument
        ));
    }
    let stored_count = replies.count(measure).unwrap_or(0);
    if rescored_count != stored_count {
        return Err(format!(
            "rescored under {} gives {rescored_count} {measure} replies, but the stored verdicts give {stored_count}",
            replies.instrument
        ));
    }
    if !rate_agrees(shown, rescored_count, replies.n) {
        return Err(format!(
            "the figure {shown} does not match its rescore, which gives {rescored_count} of {} under {}",
            replies.n, replies.instrument
        ));
    }
    Ok(format!(
        "FIGURE VERIFIED {measure} = {shown} from {} replies under {}",
        replies.n, replies.instrument
    ))
}

/// `check-figures --record F --measure M --shown X --engine-root D [--python P] [--timeout-secs S]`.
pub fn run_figure(args: &[String]) -> ExitCode {
    let flags = match parse_flags(
        args,
        &[
            "--record",
            "--measure",
            "--shown",
            "--engine-root",
            "--python",
            "--timeout-secs",
        ],
    ) {
        Ok(flags) => flags,
        Err(e) => return usage_error(&e),
    };
    let required = |name: &str| {
        flags
            .get(name)
            .cloned()
            .ok_or_else(|| format!("{name} is required"))
    };
    let parsed = (|| -> Result<(PathBuf, String, f64, PathBuf), String> {
        let shown = required("--shown")?
            .parse::<f64>()
            .map_err(|_| "--shown must be a decimal fraction such as 0.0612".to_string())?;
        Ok((
            PathBuf::from(required("--record")?),
            required("--measure")?,
            shown,
            PathBuf::from(required("--engine-root")?),
        ))
    })();
    let (record, measure, shown, engine_root) = match parsed {
        Ok(values) => values,
        Err(e) => return usage_error(&e),
    };
    let python = flags
        .get("--python")
        .cloned()
        .unwrap_or_else(|| "python3".to_string());
    let timeout_secs = match flags.get("--timeout-secs") {
        Some(text) => match text.parse::<u64>() {
            Ok(secs) if secs > 0 => secs,
            _ => return usage_error("--timeout-secs must be a whole number of seconds above zero"),
        },
        None => DEFAULT_RESCORE_TIMEOUT_SECS,
    };
    match check_figure(
        &record,
        &measure,
        shown,
        &engine_root,
        &python,
        Duration::from_secs(timeout_secs),
    ) {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            println!("FIGURE REFUSED: {reason}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests;
