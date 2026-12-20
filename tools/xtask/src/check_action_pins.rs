// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Every CI reference is pinned, and every download is checked against a hash before it is used.
//!
//! The rules, each with passing and failing fixtures in the tests at the bottom of this file:
//!
//! - `action-ref`: a `uses:` names a commit by its full 40 character lowercase SHA. Local `./`
//!   actions are exempt. A `docker://` image needs a `@sha256:` digest. A tag can be moved to point
//!   at other code, and that code runs with the workflow's token (baseline section 5).
//! - `pull-request-target`: no workflow triggers on `pull_request_target`, which runs with the base
//!   repository's secrets against code from a fork (threat T15). The only way past it is an entry
//!   in `PULL_REQUEST_TARGET_ALLOW`, which needs a reason next to it.
//! - `image-digest`: every image a `FROM` line or a `docker run` or `docker pull` names is pinned by
//!   digest, except an image the same file builds itself with `docker build -t` or `tags:`.
//! - `pipe-to-shell`: nothing fetched by curl or wget is piped into an interpreter, and nothing is
//!   run through `<(curl ...)`. The code would run before anyone could check it.
//! - `unverified-download`: a step that fetches with curl or wget also compares the result against a
//!   known hash (`sha256sum -c` and its siblings) before the step ends. Fetches whose output is
//!   thrown away (`-o /dev/null`) read no content and are exempt.
//!
//! WHAT THIS CANNOT SEE. It reads text, not behaviour. It does not know whether a hash it finds in
//! a step is a hash a person verified, because a step can compare a file against a value it just
//! computed from that same file. It reads one logical shell line at a time, so a shell variable
//! standing in for an image name is refused rather than followed. Both limits are stated so a
//! passing run is not read as more than it proves.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Largest workflow or Dockerfile the gate will read. The real ones are a few tens of kilobytes; a
/// file this size is almost certainly not one of ours, and reading it unbounded is the risk.
const MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Files allowed to trigger on `pull_request_target`, by base name. Empty: nothing in this
/// repository needs it. An entry is a reviewed decision and must carry the reason beside it.
const PULL_REQUEST_TARGET_ALLOW: &[&str] = &[];

/// The commands that compare a file against a known hash and exit non-zero on a mismatch.
const COMPARE_TOKENS: &[&str] = &[
    "sha256sum -c",
    "sha256sum --check",
    "sha512sum -c",
    "sha512sum --check",
    "shasum -a 256 -c",
    "shasum -a 256 --check",
    "shasum -c",
];

/// Shells and language runtimes that execute whatever they read on standard input.
const INTERPRETERS: &[&str] = &[
    "sh", "bash", "zsh", "dash", "ksh", "python", "python3", "perl", "ruby", "node", "pwsh",
];

/// Words that can come before a command without being the command itself.
const LEADING_WORDS: &[&str] = &[
    "if", "then", "else", "elif", "do", "while", "until", "!", "{", "time", "sudo",
];

/// `docker run` flags that take their value as the next word, so that word is not the image.
const VALUE_FLAGS: &[&str] = &[
    "-v",
    "--volume",
    "-e",
    "--env",
    "-p",
    "--publish",
    "-w",
    "--workdir",
    "-u",
    "--user",
    "--name",
    "--entrypoint",
    "--network",
    "--net",
    "--gpus",
    "--platform",
    "-l",
    "--label",
    "--memory",
    "--cpus",
    "--mount",
    "--env-file",
    "--add-host",
    "--ulimit",
    "--shm-size",
    "-h",
    "--hostname",
    "--restart",
    "--device",
];

const WORKFLOW_DIRS: &[&str] = &[
    ".github/workflows",
    ".gitea/workflows",
];

/// A finding the gate accepts, with the reason it is accepted. Each is matched by file name and by
/// text on the offending line, so it cannot silently cover a different line later. An allowance
/// that matches nothing fails the run, so a fixed breach cannot leave its allowance behind.
struct Allowance {
    file: &'static str,
    contains: &'static str,
    reason: &'static str,
}

const ALLOWANCES: &[Allowance] = &[];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    ActionRef,
    PullRequestTarget,
    ImageDigest,
    PipeToShell,
    UnverifiedDownload,
}

impl Rule {
    pub fn id(self) -> &'static str {
        match self {
            Rule::ActionRef => "action-ref",
            Rule::PullRequestTarget => "pull-request-target",
            Rule::ImageDigest => "image-digest",
            Rule::PipeToShell => "pipe-to-shell",
            Rule::UnverifiedDownload => "unverified-download",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub file: String,
    pub line: usize,
    pub rule: Rule,
    pub message: String,
    pub snippet: String,
}

impl Finding {
    fn new(file: &str, line: usize, rule: Rule, message: &str, snippet: &str) -> Finding {
        Finding {
            file: file.to_string(),
            line,
            rule,
            message: message.to_string(),
            snippet: snippet.trim().to_string(),
        }
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub scanned: Vec<String>,
    pub violations: Vec<Finding>,
    pub allowed: Vec<(Finding, &'static str)>,
    pub stale_allowances: Vec<String>,
}

// ---------------------------------------------------------------------------------------------
// Reading lines and words.
// ---------------------------------------------------------------------------------------------

/// Joins lines that end in a backslash, so a command split across lines is read as one. Each
/// result keeps the number of the line it started on.
fn logical_lines(text: &str) -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = Vec::new();
    let mut open: Option<(usize, String)> = None;
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let (start, acc) = match open.take() {
            Some((start, acc)) => (start, format!("{acc} {}", raw.trim())),
            None => (line_no, raw.to_string()),
        };
        let continued = acc.strip_suffix('\\').map(|s| s.trim_end().to_string());
        match continued {
            Some(rest) => open = Some((start, rest)),
            None => out.push((start, acc)),
        }
    }
    if let Some(rest) = open {
        out.push(rest);
    }
    out
}

/// Strips the list dash and the `run:` key, and in a Dockerfile the `RUN` keyword, so the text
/// that is left is the shell command itself.
fn command_text(line: &str, dockerfile: bool) -> &str {
    let mut text = line.trim_start();
    if let Some(rest) = text.strip_prefix("- ") {
        text = rest.trim_start();
    }
    if let Some(rest) = text.strip_prefix("run:") {
        text = rest.trim_start();
    }
    if dockerfile {
        if let Some(rest) = text.strip_prefix("RUN ") {
            text = rest.trim_start();
        }
    }
    text
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| w.trim_matches(|c: char| c == '"' || c == '\'').to_string())
        .collect()
}

/// One command between two separators (`&&`, `||`, `;`, `|`, `(`, `)`). `after_pipe` is true when
/// the separator before it was a single pipe, so its input is the previous command's output.
#[derive(Debug, PartialEq, Eq)]
struct Segment {
    after_pipe: bool,
    words: Vec<String>,
}

/// Splits a line on shell separators that are not inside quotes.
fn segments(line: &str) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut after_pipe = false;
    let mut quote: Option<char> = None;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            cur.push(c);
            continue;
        }
        match c {
            '\'' | '"' => {
                quote = Some(c);
                cur.push(c);
            }
            '&' | '|' | ';' | '(' | ')' => {
                let doubled = (c == '&' || c == '|') && chars.peek() == Some(&c);
                if doubled {
                    chars.next();
                }
                let finished = std::mem::take(&mut cur);
                out.push(Segment {
                    after_pipe,
                    words: words(&finished),
                });
                after_pipe = c == '|' && !doubled;
            }
            _ => cur.push(c),
        }
    }
    out.push(Segment {
        after_pipe,
        words: words(&cur),
    });
    out
}

fn command_words(words: &[String]) -> &[String] {
    let skip = words
        .iter()
        .take_while(|w| LEADING_WORDS.contains(&w.as_str()))
        .count();
    &words[skip..]
}

fn is_fetch(seg: &Segment) -> bool {
    let cmd = command_words(&seg.words);
    let is_fetcher = matches!(cmd.first().map(String::as_str), Some("curl" | "wget"));
    let discards_output = seg.words.iter().any(|w| w.as_str() == "/dev/null");
    is_fetcher && !discards_output
}

fn first_command_word(seg: &Segment) -> Option<&str> {
    command_words(&seg.words)
        .iter()
        .find(|w| !w.starts_with('-'))
        .map(|w| w.as_str().rsplit('/').next().unwrap_or(w.as_str()))
}

fn line_fetches(line: &str) -> bool {
    if line.contains("<(curl") || line.contains("<(wget") {
        return true;
    }
    segments(command_text(line, false)).iter().any(is_fetch)
}

fn pipes_fetch_into_shell(line: &str) -> bool {
    if line.contains("<(curl") || line.contains("<(wget") {
        return true;
    }
    let segs = segments(line);
    let fetched = segs.iter().any(is_fetch);
    let into_interpreter = segs
        .iter()
        .any(|s| s.after_pipe && first_command_word(s).is_some_and(|w| INTERPRETERS.contains(&w)));
    fetched && into_interpreter
}

// ---------------------------------------------------------------------------------------------
// Digests and SHAs.
// ---------------------------------------------------------------------------------------------

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_commit_sha(s: &str) -> bool {
    is_lower_hex(s, 40)
}

fn is_digest_ref(s: &str) -> bool {
    match s.split_once("@sha256:") {
        Some((name, digest)) => !name.is_empty() && is_lower_hex(digest, 64),
        None => false,
    }
}

// ---------------------------------------------------------------------------------------------
// Rule: action-ref.
// ---------------------------------------------------------------------------------------------

fn uses_problem(value: &str) -> Option<String> {
    if value.is_empty() {
        return Some("`uses:` names nothing".to_string());
    }
    if value.starts_with("./") {
        return None;
    }
    if value.contains("${{") {
        return Some(format!(
            "`{value}` is an expression, so the commit it names cannot be checked"
        ));
    }
    if let Some(image) = value.strip_prefix("docker://") {
        return if is_digest_ref(image) {
            None
        } else {
            Some(format!(
                "`{image}` is not pinned by digest (`@sha256:` and 64 hex)"
            ))
        };
    }
    match value.rsplit_once('@') {
        None => Some(format!(
            "`{value}` has no `@<commit>`, so it follows a moving branch"
        )),
        Some((_, reference)) if is_commit_sha(reference) => None,
        Some((_, reference)) => Some(format!(
            "pinned to `{reference}`, which is not a 40 character lowercase commit SHA"
        )),
    }
}

fn check_uses(file: &str, text: &str, out: &mut Vec<Finding>) {
    for (idx, raw) in text.lines().enumerate() {
        let trimmed = raw.trim_start();
        let trimmed = trimmed.strip_prefix("- ").unwrap_or(trimmed).trim_start();
        let Some(rest) = trimmed.strip_prefix("uses:") else {
            continue;
        };
        let value = rest
            .split(" #")
            .next()
            .unwrap_or("")
            .trim()
            .trim_matches(|c: char| c == '"' || c == '\'');
        if let Some(problem) = uses_problem(value) {
            out.push(Finding::new(file, idx + 1, Rule::ActionRef, &problem, raw));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Rule: pull-request-target.
// ---------------------------------------------------------------------------------------------

fn check_pull_request_target(
    file: &str,
    base: &str,
    text: &str,
    allow: &[&str],
    out: &mut Vec<Finding>,
) {
    if allow.contains(&base) {
        return;
    }
    for (idx, raw) in text.lines().enumerate() {
        if raw.trim_start().starts_with('#') {
            continue;
        }
        let names_it = raw
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .any(|w| w == "pull_request_target");
        if names_it {
            out.push(Finding::new(
                file,
                idx + 1,
                Rule::PullRequestTarget,
                "triggers on `pull_request_target`, which runs fork code with the base repository's secrets",
                raw,
            ));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Rule: image-digest.
// ---------------------------------------------------------------------------------------------

/// The first word after `docker run` or `docker pull` that is not a flag or a flag's value.
fn first_image_word(words: &[String]) -> Option<&str> {
    let mut i = 0;
    while let Some(word) = words.get(i) {
        if word.starts_with('-') {
            let takes_value = !word.contains('=') && VALUE_FLAGS.contains(&word.as_str());
            i += if takes_value { 2 } else { 1 };
        } else {
            return Some(word.as_str());
        }
    }
    None
}

/// Image names this file builds itself, by `docker build -t` or by a `tags:` key. An image the
/// repository builds in the same job is not pulled from a registry, so a tag is the right pin.
fn local_image_names(text: &str, logical: &[(usize, String)], dockerfile: bool) -> Vec<String> {
    let mut names = Vec::new();
    for (_, line) in logical {
        for seg in segments(command_text(line, dockerfile)) {
            let cmd = command_words(&seg.words);
            if cmd.len() < 2 || cmd[0].as_str() != "docker" || cmd[1].as_str() != "build" {
                continue;
            }
            for (i, word) in cmd.iter().enumerate() {
                if matches!(word.as_str(), "-t" | "--tag") {
                    if let Some(name) = cmd.get(i + 1) {
                        names.push(name.clone());
                    }
                }
            }
        }
    }
    for raw in text.lines() {
        if let Some(rest) = raw.trim_start().strip_prefix("tags:") {
            names.extend(
                rest.split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.trim_matches(|c: char| c == '"' || c == '\'').to_string()),
            );
        }
    }
    names
}

fn check_docker_commands(
    file: &str,
    text: &str,
    logical: &[(usize, String)],
    dockerfile: bool,
    out: &mut Vec<Finding>,
) {
    let local = local_image_names(text, logical, dockerfile);
    for (line_no, line) in logical {
        for seg in segments(command_text(line, dockerfile)) {
            let cmd = command_words(&seg.words);
            if cmd.len() < 2 || cmd[0].as_str() != "docker" {
                continue;
            }
            if !matches!(cmd[1].as_str(), "run" | "pull") {
                continue;
            }
            let Some(image) = first_image_word(&cmd[2..]) else {
                out.push(Finding::new(
                    file,
                    *line_no,
                    Rule::ImageDigest,
                    "`docker run` or `docker pull` names no image",
                    line,
                ));
                continue;
            };
            if is_digest_ref(image) || local.iter().any(|n| n.as_str() == image) {
                continue;
            }
            let message = if image.contains('$') {
                format!("image `{image}` is a shell variable, so it cannot be checked; write its digest in the file")
            } else {
                format!("image `{image}` is not pinned by digest (`name@sha256:<64 hex>`)")
            };
            out.push(Finding::new(
                file,
                *line_no,
                Rule::ImageDigest,
                &message,
                line,
            ));
        }
    }
}

fn check_from_lines(file: &str, logical: &[(usize, String)], out: &mut Vec<Finding>) {
    let mut stages: Vec<String> = Vec::new();
    for (line_no, line) in logical {
        let words = words(line.trim_start());
        if !matches!(words.first(), Some(w) if w.eq_ignore_ascii_case("FROM")) {
            continue;
        }
        let args: Vec<&String> = words
            .iter()
            .skip(1)
            .filter(|w| !w.starts_with("--"))
            .collect();
        let Some(image) = args.first().map(|w| w.as_str()) else {
            out.push(Finding::new(
                file,
                *line_no,
                Rule::ImageDigest,
                "`FROM` names no image",
                line,
            ));
            continue;
        };
        let known_stage = stages.iter().any(|s| s.eq_ignore_ascii_case(image));
        let ok = image.eq_ignore_ascii_case("scratch") || known_stage || is_digest_ref(image);
        if !ok {
            out.push(Finding::new(
                file,
                *line_no,
                Rule::ImageDigest,
                &format!("`FROM {image}` is not pinned by digest (`name@sha256:<64 hex>`)"),
                line,
            ));
        }
        let alias_at = args.iter().position(|w| w.eq_ignore_ascii_case("AS"));
        if let Some(alias) = alias_at.and_then(|i| args.get(i + 1)) {
            stages.push(alias.to_ascii_lowercase());
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Rule: pipe-to-shell.
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Rule: unverified-download.
// ---------------------------------------------------------------------------------------------

/// Splits a YAML file into its steps. A step starts at a `- ` line and holds every line indented
/// deeper than that dash, so a step's `run:` body stays with its `- name:`. Comments are dropped
/// because a comment that says `sha256sum -c` must not count as a check.
fn yaml_blocks(text: &str) -> Vec<(usize, String)> {
    let mut blocks: Vec<(usize, String)> = Vec::new();
    let mut open: Option<(usize, usize, String)> = None;
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim_start();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = raw.len() - trimmed.len();
        if let Some((dash, _, code)) = open.as_mut() {
            if indent > *dash {
                code.push_str(raw);
                code.push('\n');
                continue;
            }
        }
        if let Some((_, start, code)) = open.take() {
            blocks.push((start, code));
        }
        if trimmed.starts_with("- ") {
            open = Some((indent, line_no, format!("{raw}\n")));
        } else {
            blocks.push((line_no, format!("{raw}\n")));
        }
    }
    if let Some((_, start, code)) = open {
        blocks.push((start, code));
    }
    blocks
}

fn check_downloads(file: &str, text: &str, dockerfile: bool, out: &mut Vec<Finding>) {
    let blocks: Vec<(usize, String)> = if dockerfile {
        logical_lines(text)
            .into_iter()
            .map(|(n, l)| (n, command_text(&l, true).to_string()))
            .collect()
    } else {
        yaml_blocks(text)
    };
    for (start, code) in &blocks {
        let fetch = logical_lines(code)
            .into_iter()
            .find(|(_, l)| line_fetches(l));
        let Some((_, snippet)) = fetch else {
            continue;
        };
        if COMPARE_TOKENS.iter().any(|t| code.contains(*t)) {
            continue;
        }
        out.push(Finding::new(
            file,
            *start,
            Rule::UnverifiedDownload,
            "fetches with curl or wget but never compares the result against a known hash (`sha256sum -c`) in the same step",
            &snippet,
        ));
    }
}

// ---------------------------------------------------------------------------------------------
// Per file, then across the repository.
// ---------------------------------------------------------------------------------------------

/// Every finding in one file, before allowances are applied. `name` is the path shown to the
/// reader; its base name decides whether the file is a Dockerfile.
pub fn check_file(name: &str, text: &str) -> Vec<Finding> {
    let base = name.rsplit('/').next().unwrap_or(name);
    let dockerfile = base.starts_with("Dockerfile");
    let logical = logical_lines(text);
    let mut out = Vec::new();
    if !dockerfile {
        check_uses(name, text, &mut out);
    }
    check_pull_request_target(name, base, text, PULL_REQUEST_TARGET_ALLOW, &mut out);
    check_docker_commands(name, text, &logical, dockerfile, &mut out);
    if dockerfile {
        check_from_lines(name, &logical, &mut out);
    }
    for (line_no, line) in &logical {
        if pipes_fetch_into_shell(command_text(line, dockerfile)) {
            out.push(Finding::new(
                name,
                *line_no,
                Rule::PipeToShell,
                "pipes a download into an interpreter, so the code runs before anyone can check it",
                line,
            ));
        }
    }
    check_downloads(name, text, dockerfile, &mut out);
    out
}

fn allowance_for(allowances: &[Allowance], finding: &Finding) -> Option<usize> {
    allowance_in(allowances, finding)
}

fn allowance_in(allowances: &[Allowance], finding: &Finding) -> Option<usize> {
    let base = finding
        .file
        .rsplit('/')
        .next()
        .unwrap_or(finding.file.as_str());
    allowances
        .iter()
        .position(|a| a.file == base && finding.snippet.contains(a.contains))
}

fn kind_of(path: &Path) -> Result<Option<fs::FileType>, String> {
    match fs::symlink_metadata(path) {
        Ok(meta) => Ok(Some(meta.file_type())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot inspect {}: {e}", path.display())),
    }
}

/// Every file the gate reads. A symlink is refused rather than followed, so a link planted in the
/// tree cannot point the gate at a file outside it.
fn discover(root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    for dir in WORKFLOW_DIRS {
        let path = root.join(dir);
        match kind_of(&path)? {
            None => continue,
            Some(ft) if !ft.is_dir() => {
                return Err(format!("{} exists but is not a directory", path.display()))
            }
            Some(_) => {}
        }
        let entries =
            fs::read_dir(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        for entry in entries {
            let entry =
                entry.map_err(|e| format!("cannot read an entry in {}: {e}", path.display()))?;
            let ft = entry
                .file_type()
                .map_err(|e| format!("cannot inspect {}: {e}", entry.path().display()))?;
            let p = entry.path();
            if ft.is_symlink() {
                return Err(format!(
                    "{} is a symlink, which the gate refuses to follow",
                    p.display()
                ));
            }
            let is_yaml = matches!(p.extension().and_then(|e| e.to_str()), Some("yml" | "yaml"));
            if ft.is_file() && is_yaml {
                found.push(p);
            }
        }
    }
    let entries = fs::read_dir(root).map_err(|e| format!("cannot read {}: {e}", root.display()))?;
    for entry in entries {
        let entry =
            entry.map_err(|e| format!("cannot read an entry in {}: {e}", root.display()))?;
        let name = entry.file_name();
        if !name.to_string_lossy().starts_with("Dockerfile") {
            continue;
        }
        let ft = entry
            .file_type()
            .map_err(|e| format!("cannot inspect {}: {e}", entry.path().display()))?;
        if ft.is_symlink() {
            return Err(format!(
                "{} is a symlink, which the gate refuses to follow",
                entry.path().display()
            ));
        }
        if ft.is_file() {
            found.push(entry.path());
        }
    }
    found.sort();
    Ok(found)
}

/// The path of `path` inside `root`, joined with `/` on every platform. Allowances and the
/// report name files this way, so a backslash from Windows would silently match nothing.
fn repo_name(root: &Path, path: &Path) -> Result<String, String> {
    let relative = path
        .strip_prefix(root)
        .map_err(|e| format!("{} is outside {}: {e}", path.display(), root.display()))?;
    let mut parts = Vec::new();
    for part in relative.components() {
        let text = part.as_os_str().to_str().ok_or_else(|| {
            format!(
                "{} is not valid UTF-8, so it cannot be named",
                path.display()
            )
        })?;
        parts.push(text);
    }
    Ok(parts.join("/"))
}

fn read_text(path: &Path) -> Result<String, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!(
            "{} is {} bytes, over the {} byte limit the gate reads",
            path.display(),
            meta.len(),
            MAX_FILE_BYTES
        ));
    }
    fs::read_to_string(path)
        .map_err(|e| format!("cannot read {} as UTF-8 text: {e}", path.display()))
}

/// Checks every file under `root`. Fails if the root holds no files to check, because a gate that
/// finds nothing and passes is the failure this exists to prevent.
pub fn scan(root: &Path) -> Result<Report, String> {
    scan_with(root, ALLOWANCES)
}

fn scan_with(root: &Path, allowances: &[Allowance]) -> Result<Report, String> {
    let files = discover(root)?;
    if files.is_empty() {
        return Err(format!(
            "found no workflow or Dockerfile under {}; run from the repository root or pass --root",
            root.display()
        ));
    }
    let mut report = Report::default();
    let mut used = vec![false; allowances.len()];
    for path in files {
        let name = repo_name(root, &path)?;
        let text = read_text(&path)?;
        for finding in check_file(&name, &text) {
            match allowance_for(allowances, &finding) {
                Some(i) => {
                    used[i] = true;
                    report.allowed.push((finding, allowances[i].reason));
                }
                None => report.violations.push(finding),
            }
        }
        report.scanned.push(name);
    }
    for (allowance, was_used) in allowances.iter().zip(used) {
        if !was_used {
            report.stale_allowances.push(format!(
                "the allowance for {} matching `{}` matched nothing; delete it",
                allowance.file, allowance.contains
            ));
        }
    }
    report
        .violations
        .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    Ok(report)
}

fn parse_root(args: &[String]) -> Result<PathBuf, String> {
    match args {
        [] => Ok(PathBuf::from(".")),
        [flag, dir] if flag.as_str() == "--root" => Ok(PathBuf::from(dir)),
        _ => Err("usage: check-action-pins [--root <dir>]".to_string()),
    }
}

fn print_report(report: &Report) {
    print!("{}", render_report(report));
}

fn render_report(report: &Report) -> String {
    let mut out = format!("checked {} files:\n", report.scanned.len());
    for name in &report.scanned {
        out.push_str(&format!("  {name}\n"));
    }
    for (finding, reason) in &report.allowed {
        out.push_str(&format!(
            "allowed {}:{} [{}] {}\n",
            finding.file,
            finding.line,
            finding.rule.id(),
            reason
        ));
    }
    for finding in &report.violations {
        out.push_str(&format!(
            "FAIL {}:{} [{}] {}\n",
            finding.file,
            finding.line,
            finding.rule.id(),
            finding.message
        ));
        out.push_str(&format!("     {}\n", finding.snippet));
    }
    for stale in &report.stale_allowances {
        out.push_str(&format!("FAIL {stale}\n"));
    }
    if report.violations.is_empty() && report.stale_allowances.is_empty() {
        out.push_str("PASS: every reference is pinned and every download is checked\n");
    } else {
        out.push_str(&format!(
            "FAIL: {} violation(s), {} stale allowance(s)\n",
            report.violations.len(),
            report.stale_allowances.len()
        ));
    }
    out
}

pub fn run(args: &[String]) -> ExitCode {
    let root = match parse_root(args) {
        Ok(root) => root,
        Err(e) => {
            eprintln!("check-action-pins: {e}");
            return ExitCode::from(2);
        }
    };
    let report = match scan(&root) {
        Ok(report) => report,
        Err(e) => {
            eprintln!("check-action-pins: {e}");
            return ExitCode::from(2);
        }
    };
    print_report(&report);
    if report.violations.is_empty() && report.stale_allowances.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

// ---------------------------------------------------------------------------------------------
// Tests. Each rule has a passing and a failing fixture; the mutation tests change one real file in
// memory and check the gate notices; the last test runs the gate over the repository's real files.
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "3d3c42e5aac5ba805825da76410c181273ba90b1";

    fn rules(findings: &[Finding]) -> Vec<Rule> {
        findings.iter().map(|f| f.rule).collect()
    }

    fn yaml(body: &str) -> String {
        format!(
            "name: t\non:\n  push:\njobs:\n  j:\n    runs-on: ubuntu-latest\n    steps:\n{body}"
        )
    }

    fn real(relative: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(relative);
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
    }

    // action-ref

    #[test]
    fn action_pinned_by_full_sha_passes() {
        let text = yaml(&format!("      - uses: actions/checkout@{SHA}  # v7.0.1\n"));
        assert!(check_file("ci.yml", &text).is_empty());
    }

    #[test]
    fn action_pinned_by_tag_fails() {
        let text = yaml("      - uses: actions/checkout@v7\n");
        assert_eq!(rules(&check_file("ci.yml", &text)), vec![Rule::ActionRef]);
    }

    #[test]
    fn action_pinned_by_branch_fails() {
        let text = yaml("      - uses: actions/checkout@main\n");
        assert_eq!(rules(&check_file("ci.yml", &text)), vec![Rule::ActionRef]);
    }

    #[test]
    fn action_with_no_ref_fails() {
        let text = yaml("      - uses: actions/checkout\n");
        assert_eq!(rules(&check_file("ci.yml", &text)), vec![Rule::ActionRef]);
    }

    #[test]
    fn uppercase_sha_fails_because_git_writes_lowercase() {
        let upper = SHA.to_uppercase();
        let text = yaml(&format!("      - uses: actions/checkout@{upper}\n"));
        assert_eq!(rules(&check_file("ci.yml", &text)), vec![Rule::ActionRef]);
    }

    #[test]
    fn expression_in_uses_fails() {
        let text = yaml("      - uses: actions/checkout@${{ env.REF }}\n");
        assert_eq!(rules(&check_file("ci.yml", &text)), vec![Rule::ActionRef]);
    }

    #[test]
    fn local_action_passes_and_docker_action_needs_a_digest() {
        assert!(check_file("ci.yml", &yaml("      - uses: ./\n")).is_empty());
        let tag = yaml("      - uses: docker://alpine:3\n");
        assert_eq!(rules(&check_file("ci.yml", &tag)), vec![Rule::ActionRef]);
        let digest = format!("sha256:{}", "a".repeat(64));
        let ok = yaml(&format!("      - uses: docker://alpine@{digest}\n"));
        assert!(check_file("ci.yml", &ok).is_empty());
    }

    #[test]
    fn docker_action_with_empty_name_fails() {
        let text = yaml("      - uses: docker://\n");
        assert_eq!(rules(&check_file("ci.yml", &text)), vec![Rule::ActionRef]);
    }

    #[test]
    fn empty_uses_value_fails() {
        let text = yaml("      - uses:\n");
        assert_eq!(rules(&check_file("ci.yml", &text)), vec![Rule::ActionRef]);
    }

    #[test]
    fn commented_out_uses_is_ignored() {
        let text = yaml("      # - uses: actions/checkout@v7\n      - run: echo hi\n");
        assert!(check_file("ci.yml", &text).is_empty());
    }

    // pull-request-target

    #[test]
    fn pull_request_target_fails_and_a_comment_mentioning_it_does_not() {
        let bad = "on:\n  pull_request_target:\n    branches: [main]\n";
        assert_eq!(
            rules(&check_file("ci.yml", bad)),
            vec![Rule::PullRequestTarget]
        );
        let comment = "# we do not use pull_request_target here\non:\n  push:\n";
        assert!(check_file("ci.yml", comment).is_empty());
    }

    #[test]
    fn a_longer_name_containing_the_trigger_is_not_the_trigger() {
        let text = "on:\n  pull_request_target_legacy:\n";
        assert!(check_file("ci.yml", text).is_empty());
    }

    #[test]
    fn pull_request_target_allow_list_is_empty_so_nothing_is_exempt() {
        assert!(PULL_REQUEST_TARGET_ALLOW.is_empty());
    }

    // image-digest, Dockerfile FROM

    #[test]
    fn from_pinned_by_digest_passes_and_a_tag_fails() {
        let digest = "7c61056e61ac89e852de05f3dc6fa51a6dd2181797bceed46aa725dd7cb2cd3b";
        let ok = format!("FROM python:3.13-slim@sha256:{digest} AS builder\n");
        assert!(check_file("Dockerfile", &ok).is_empty());
        let tag = "FROM python:3.13-slim AS builder\n";
        assert_eq!(
            rules(&check_file("Dockerfile", tag)),
            vec![Rule::ImageDigest]
        );
    }

    #[test]
    fn from_a_stage_built_earlier_passes_and_scratch_passes() {
        let digest = "7c61056e61ac89e852de05f3dc6fa51a6dd2181797bceed46aa725dd7cb2cd3b";
        let text = format!(
            "FROM python:3.13-slim@sha256:{digest} AS Builder\nFROM builder\nFROM scratch\n"
        );
        assert!(check_file("Dockerfile", &text).is_empty());
    }

    #[test]
    fn from_flag_is_skipped_before_the_image() {
        let digest = "7c61056e61ac89e852de05f3dc6fa51a6dd2181797bceed46aa725dd7cb2cd3b";
        let text = format!("FROM --platform=linux/amd64 python:3.13-slim@sha256:{digest}\n");
        assert!(check_file("Dockerfile", &text).is_empty());
        let no_image = "FROM --platform=linux/amd64\n";
        assert_eq!(
            rules(&check_file("Dockerfile", no_image)),
            vec![Rule::ImageDigest]
        );
    }

    #[test]
    fn dockerfile_stage_alias_is_not_mistaken_for_an_image() {
        let text = "FROM busybox@sha256:1111111111111111111111111111111111111111111111111111111111111111 AS base\nFROM base\n";
        assert!(check_file("Dockerfile", text).is_empty());
    }

    // image-digest, docker run and docker pull

    #[test]
    fn docker_run_by_digest_passes() {
        let digest = "2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6";
        let text = yaml(&format!(
            "      - run: docker run --rm nvidia/cuda@sha256:{digest} nvidia-smi\n"
        ));
        assert!(check_file("ci.yml", &text).is_empty());
    }

    #[test]
    fn docker_run_of_an_image_built_in_the_same_file_passes() {
        let text = yaml(
            "      - run: docker build -f Dockerfile -t senbonzakura:ci-cpu .\n      - run: docker run --rm senbonzakura:ci-cpu doctor\n",
        );
        assert!(check_file("ci.yml", &text).is_empty());
    }

    #[test]
    fn docker_run_of_a_tag_that_is_not_built_here_fails() {
        let text = yaml("      - run: docker run --rm ghcr.io/example/app:latest doctor\n");
        assert_eq!(rules(&check_file("ci.yml", &text)), vec![Rule::ImageDigest]);
    }

    #[test]
    fn docker_run_with_a_flag_value_does_not_mistake_the_value_for_the_image() {
        let text = yaml(
            "      - run: docker run --rm -v \"$PWD/tools:/check:ro\" --entrypoint python senbonzakura:smoke /check/x.py\n",
        );
        let built = yaml("      - run: docker build -t senbonzakura:smoke .\n");
        let both = format!("{built}{text}");
        assert!(check_file("ci.yml", &both).is_empty());
        assert_eq!(rules(&check_file("ci.yml", &text)), vec![Rule::ImageDigest]);
    }

    #[test]
    fn docker_run_with_a_shell_variable_image_fails_loudly() {
        let text = yaml("      - run: docker run --rm \"$IMAGE\" doctor\n");
        let found = check_file("ci.yml", &text);
        assert_eq!(rules(&found), vec![Rule::ImageDigest]);
        assert!(found[0].message.contains("shell variable"));
    }

    #[test]
    fn docker_run_with_no_image_fails() {
        let text = yaml("      - run: docker run --rm\n");
        assert_eq!(rules(&check_file("ci.yml", &text)), vec![Rule::ImageDigest]);
    }

    #[test]
    fn docker_pull_of_a_tag_fails_and_a_tag_named_in_prose_does_not() {
        let pull = yaml("      - run: docker pull python:3.13\n");
        assert_eq!(rules(&check_file("ci.yml", &pull)), vec![Rule::ImageDigest]);
        let prose = yaml("      - run: echo \"Container: docker run --rm ghcr.io/x:dev\"\n");
        assert!(check_file("ci.yml", &prose).is_empty());
    }

    #[test]
    fn tags_key_names_an_image_the_file_builds() {
        let text = "      - uses: docker/build-push-action@1\n        with:\n          tags: senbonzakura:smoke\n      - run: docker run --rm senbonzakura:smoke doctor\n";
        let found = check_file("distribute.yml", text);
        assert!(
            found.iter().all(|f| f.rule != Rule::ImageDigest),
            "{found:?}"
        );
    }

    // pipe-to-shell

    #[test]
    fn download_into_a_file_passes_the_pipe_rule() {
        let text = yaml("      - run: curl -fsSL -o a.tgz https://example.org/a.tgz\n");
        assert!(!rules(&check_file("ci.yml", &text)).contains(&Rule::PipeToShell));
    }

    #[test]
    fn curl_piped_into_sh_fails() {
        let text = yaml("      - run: curl -fsSL https://example.org/x.sh | sh\n");
        assert!(rules(&check_file("ci.yml", &text)).contains(&Rule::PipeToShell));
    }

    #[test]
    fn wget_piped_into_sudo_bash_fails() {
        let text = yaml("      - run: wget -qO- https://example.org/x.sh | sudo -E bash\n");
        assert!(rules(&check_file("ci.yml", &text)).contains(&Rule::PipeToShell));
    }

    #[test]
    fn curl_into_process_substitution_fails() {
        let text = yaml("      - run: bash <(curl -fsSL https://example.org/x.sh)\n");
        assert!(rules(&check_file("ci.yml", &text)).contains(&Rule::PipeToShell));
    }

    #[test]
    fn curl_piped_into_a_hash_is_not_a_pipe_to_shell() {
        let text = yaml("      - run: x=$(curl -fsSL https://example.org/a | sha256sum)\n");
        assert!(!rules(&check_file("ci.yml", &text)).contains(&Rule::PipeToShell));
    }

    #[test]
    fn shell_piped_from_a_local_command_is_not_a_download() {
        let text = yaml("      - run: echo hi | sh\n");
        assert!(check_file("ci.yml", &text).is_empty());
    }

    #[test]
    fn dockerfile_rustup_pipe_across_a_continuation_fails() {
        let text = "RUN curl --proto '=https' -sSf https://sh.rustup.rs \\\n      | sh -s -- -y \\\n && cargo --version\n";
        let found = check_file("Dockerfile", text);
        assert!(rules(&found).contains(&Rule::PipeToShell), "{found:?}");
        assert!(
            rules(&found).contains(&Rule::UnverifiedDownload),
            "{found:?}"
        );
    }

    // unverified-download

    #[test]
    fn download_compared_in_the_same_step_passes() {
        let text = yaml(
            "      - name: fetch and check\n        run: |\n          curl -fsSL -o a.tgz https://example.org/a.tgz\n          echo \"$H  a.tgz\" | sha256sum -c -\n",
        );
        assert!(check_file("ci.yml", &text).is_empty());
    }

    #[test]
    fn download_with_no_compare_fails() {
        let text = yaml("      - name: fetch\n        run: |\n          curl -fsSL -o a.tgz https://example.org/a.tgz\n");
        assert_eq!(
            rules(&check_file("ci.yml", &text)),
            vec![Rule::UnverifiedDownload]
        );
    }

    #[test]
    fn compare_in_a_different_step_does_not_count() {
        let text = yaml(
            "      - name: fetch\n        run: curl -fsSL -o a.tgz https://example.org/a.tgz\n      - name: check\n        run: sha256sum -c sums.txt\n",
        );
        assert_eq!(
            rules(&check_file("ci.yml", &text)),
            vec![Rule::UnverifiedDownload]
        );
    }

    #[test]
    fn a_comment_saying_sha256sum_does_not_count_as_a_check() {
        let text = yaml(
            "      - name: fetch\n        run: |\n          # we would sha256sum -c this, but do not\n          curl -fsSL -o a.tgz https://example.org/a.tgz\n",
        );
        assert_eq!(
            rules(&check_file("ci.yml", &text)),
            vec![Rule::UnverifiedDownload]
        );
    }

    #[test]
    fn probe_that_discards_its_output_is_exempt() {
        let text = yaml(
            "      - name: probe\n        run: curl -sSL -o /dev/null -w '%{http_code}' https://example.org/\n",
        );
        assert!(check_file("ci.yml", &text).is_empty());
    }

    #[test]
    fn a_command_wrapped_in_if_is_still_a_download() {
        let text = yaml(
            "      - name: fetch\n        run: |\n          if curl -fsSL -o a.tgz https://example.org/a.tgz; then echo ok; fi\n",
        );
        assert_eq!(
            rules(&check_file("ci.yml", &text)),
            vec![Rule::UnverifiedDownload]
        );
    }

    #[test]
    fn dockerfile_download_with_no_compare_fails() {
        let text = "FROM busybox@sha256:1111111111111111111111111111111111111111111111111111111111111111\nRUN curl -fsSL -o /tmp/x https://example.org/x\n";
        assert_eq!(
            rules(&check_file("Dockerfile", text)),
            vec![Rule::UnverifiedDownload]
        );
    }

    // Splitting and words.

    #[test]
    fn segments_split_on_separators_but_not_inside_quotes() {
        let segs = segments("a && b; c | d \"e | f\"");
        let first: Vec<&str> = segs.iter().map(|s| s.words[0].as_str()).collect();
        assert_eq!(first, vec!["a", "b", "c", "d"]);
        assert!(segs[3].after_pipe);
        assert!(!segs[1].after_pipe);
    }

    #[test]
    fn logical_lines_keep_the_start_line_of_a_continued_command() {
        let lines = logical_lines("one \\\n two\nthree\n");
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].0, 1);
        assert_eq!(lines[0].1, "one two");
        assert_eq!(lines[1], (3, "three".to_string()));
    }

    #[test]
    fn logical_lines_flush_an_unterminated_continuation() {
        let lines = logical_lines("only \\");
        assert_eq!(lines, vec![(1, "only".to_string())]);
    }

    #[test]
    fn yaml_blocks_group_each_step_and_drop_comments() {
        let text =
            "steps:\n  - name: a\n    run: echo a\n    # note\n  - name: b\n    run: echo b\n";
        let blocks = yaml_blocks(text);
        assert_eq!(
            blocks.len(),
            3,
            "the key line, then one block per step: {blocks:?}"
        );
        assert_eq!(blocks[1].0, 2);
        assert!(blocks[1].1.contains("echo a"));
        assert!(!blocks[1].1.contains("note"));
        assert!(blocks[2].1.contains("echo b"));
    }

    // Allowances, and the mutation checks that prove each rule bites on the real files.

    #[test]
    fn an_allowance_matches_only_its_own_file_and_text() {
        const SAMPLE: &[Allowance] = &[Allowance {
            file: "Dockerfile",
            contains: "https://sh.rustup.rs",
            reason: "a sample entry, because the real list is empty",
        }];
        let f = Finding::new(
            "Dockerfile",
            3,
            Rule::PipeToShell,
            "m",
            "RUN curl https://sh.rustup.rs | sh",
        );
        assert_eq!(allowance_in(SAMPLE, &f), Some(0));
        let other_file = Finding::new(
            "ci.yml",
            3,
            Rule::PipeToShell,
            "m",
            "RUN curl https://sh.rustup.rs | sh",
        );
        assert_eq!(allowance_in(SAMPLE, &other_file), None);
        let other_text = Finding::new(
            "Dockerfile",
            3,
            Rule::PipeToShell,
            "m",
            "RUN curl https://other | sh",
        );
        assert_eq!(allowance_in(SAMPLE, &other_text), None);
    }

    #[test]
    fn mutation_a_sha_changed_to_a_tag_fails_action_ref() {
        let text = real(".github/workflows/ci.yml").replacen(
            "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            "actions/checkout@v7",
            1,
        );
        assert!(rules(&check_file(".github/workflows/ci.yml", &text)).contains(&Rule::ActionRef));
    }

    #[test]
    fn mutation_pull_request_target_added_fails() {
        let text = real(".github/workflows/ci.yml").replacen(
            "  workflow_dispatch:\n",
            "  pull_request_target:\n  workflow_dispatch:\n",
            1,
        );
        assert!(rules(&check_file(".github/workflows/ci.yml", &text))
            .contains(&Rule::PullRequestTarget));
    }

    #[test]
    fn mutation_pipe_to_shell_added_fails() {
        let text = real(".github/workflows/ci.yml").replacen(
            "set -euo pipefail",
            "set -euo pipefail\n          curl -fsSL https://example.org/x.sh | sh",
            1,
        );
        assert!(rules(&check_file(".github/workflows/ci.yml", &text)).contains(&Rule::PipeToShell));
    }

    #[test]
    fn a_nested_file_is_named_with_forward_slashes_on_every_platform() {
        let root = Path::new("/repo");
        let nested = root.join(".github").join("workflows").join("ci.yml");
        assert_eq!(
            repo_name(root, &nested).unwrap(),
            ".github/workflows/ci.yml"
        );
        assert_eq!(repo_name(root, &root.join("top.yml")).unwrap(), "top.yml");
        assert!(repo_name(root, Path::new("/elsewhere/ci.yml")).is_err());
    }

    #[test]
    fn real_repository_passes_the_gate() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let report = scan(&root).unwrap_or_else(|e| panic!("gate could not run: {e}"));
        assert!(
            report.violations.is_empty(),
            "violations: {:#?}",
            report.violations
        );
        assert!(
            report.stale_allowances.is_empty(),
            "stale: {:?}",
            report.stale_allowances
        );
        for expected in [
            ".github/workflows/ci.yml",
            ".github/workflows/docs.yml",
            ".github/workflows/supply-chain.yml",
        ] {
            assert!(
                report.scanned.iter().any(|s| s.as_str() == expected),
                "{expected} was not scanned; scanned: {:?}",
                report.scanned
            );
        }
    }

    #[test]
    fn a_missing_root_is_an_error_not_a_pass() {
        let result = scan(Path::new("/nonexistent-xtask-root-for-test"));
        assert!(result.is_err());
    }

    #[test]
    fn a_root_with_nothing_to_check_is_an_error_not_a_pass() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let found = discover(&root.join("src"));
        assert!(found.is_ok());
        assert!(found.map(|f| f.is_empty()).unwrap_or(false));
        assert!(scan(&root.join("src")).is_err());
    }

    #[test]
    fn root_argument_is_parsed_strictly() {
        assert_eq!(parse_root(&[]).ok(), Some(PathBuf::from(".")));
        let good = vec!["--root".to_string(), "x".to_string()];
        assert_eq!(parse_root(&good).ok(), Some(PathBuf::from("x")));
        let bad = vec!["--nope".to_string()];
        assert!(parse_root(&bad).is_err());
    }

    // A scratch directory for tests that need a real file tree. Removed on drop, so a failing test
    // does not leave files behind in the temporary directory.

    struct TempTree(PathBuf);

    impl TempTree {
        fn new(name: &str) -> TempTree {
            let dir =
                std::env::temp_dir().join(format!("xtask-pins-{name}-{}", std::process::id()));
            if dir.exists() {
                fs::remove_dir_all(&dir)
                    .unwrap_or_else(|e| panic!("cannot clear {}: {e}", dir.display()));
            }
            fs::create_dir_all(&dir)
                .unwrap_or_else(|e| panic!("cannot create {}: {e}", dir.display()));
            TempTree(dir)
        }

        fn root(&self) -> &Path {
            &self.0
        }

        fn write(&self, relative: &str, body: &str) {
            let path = self.0.join(relative);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)
                    .unwrap_or_else(|e| panic!("cannot create {}: {e}", parent.display()));
            }
            fs::write(&path, body)
                .unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
        }
    }

    impl Drop for TempTree {
        fn drop(&mut self) {
            if let Err(e) = fs::remove_dir_all(&self.0) {
                eprintln!("could not remove {}: {e}", self.0.display());
            }
        }
    }

    fn root_args(root: &Path) -> Vec<String> {
        vec!["--root".to_string(), root.display().to_string()]
    }

    // Rule ids and the pull-request-target allow list.

    #[test]
    fn every_rule_has_its_documented_id() {
        assert_eq!(Rule::ActionRef.id(), "action-ref");
        assert_eq!(Rule::PullRequestTarget.id(), "pull-request-target");
        assert_eq!(Rule::ImageDigest.id(), "image-digest");
        assert_eq!(Rule::PipeToShell.id(), "pipe-to-shell");
        assert_eq!(Rule::UnverifiedDownload.id(), "unverified-download");
    }

    #[test]
    fn pull_request_target_is_exempt_only_for_a_listed_file() {
        let text = "on:\n  pull_request_target:\n";
        let mut out = Vec::new();
        check_pull_request_target("ci.yml", "ci.yml", text, &["ci.yml"], &mut out);
        assert!(out.is_empty(), "{out:?}");
        check_pull_request_target("ci.yml", "ci.yml", text, &["other.yml"], &mut out);
        assert_eq!(rules(&out), vec![Rule::PullRequestTarget]);
    }

    // Allowances.

    #[test]
    fn allowance_for_returns_the_first_matching_entry_or_none() {
        const SAMPLE: &[Allowance] = &[
            Allowance {
                file: "ci.yml",
                contains: "checkout@v7",
                reason: "first",
            },
            Allowance {
                file: "ci.yml",
                contains: "checkout@v7",
                reason: "second",
            },
            Allowance {
                file: "Dockerfile",
                contains: "busybox",
                reason: "third",
            },
        ];
        let hit = Finding::new(
            "workflows/ci.yml",
            4,
            Rule::ActionRef,
            "m",
            "- uses: actions/checkout@v7",
        );
        assert_eq!(allowance_for(SAMPLE, &hit), Some(0));
        let docker = Finding::new("Dockerfile", 1, Rule::ImageDigest, "m", "FROM busybox");
        assert_eq!(allowance_for(SAMPLE, &docker), Some(2));
        let miss = Finding::new(
            "ci.yml",
            4,
            Rule::ActionRef,
            "m",
            "- uses: actions/checkout@v8",
        );
        assert_eq!(allowance_for(SAMPLE, &miss), None);
        assert_eq!(allowance_for(&[], &hit), None);
    }

    // Reading the tree.

    #[test]
    fn kind_of_tells_a_missing_path_from_a_directory_and_an_unusable_one() {
        let tree = TempTree::new("kind-of");
        let missing = kind_of(&tree.root().join("absent"));
        assert!(matches!(missing, Ok(None)), "{missing:?}");
        let dir = kind_of(tree.root());
        assert!(matches!(&dir, Ok(Some(ft)) if ft.is_dir()), "{dir:?}");
        let unusable = kind_of(Path::new("bad\0name"));
        let err = unusable.expect_err("a NUL byte cannot be part of a path");
        assert!(err.contains("cannot inspect"), "{err}");
    }

    #[test]
    fn discover_lists_workflows_and_root_dockerfiles_in_sorted_order() {
        let tree = TempTree::new("discover-order");
        tree.write(".github/workflows/b.yml", "");
        tree.write(".github/workflows/a.yml", "");
        tree.write(".github/workflows/notes.txt", "");
        tree.write(".gitea/workflows/x.yaml", "");
        tree.write("Dockerfile", "");
        tree.write("Dockerfile.dev", "");
        tree.write("README.md", "");
        let found = discover(tree.root()).unwrap_or_else(|e| panic!("{e}"));
        let names: Vec<String> = found
            .iter()
            .map(|p| repo_name(tree.root(), p).unwrap_or_else(|e| panic!("{e}")))
            .collect();
        assert_eq!(
            names,
            vec![
                ".gitea/workflows/x.yaml",
                ".github/workflows/a.yml",
                ".github/workflows/b.yml",
                "Dockerfile",
                "Dockerfile.dev",
            ]
        );
    }

    #[test]
    fn discover_fails_when_a_workflow_path_is_a_file() {
        let tree = TempTree::new("workflow-is-file");
        tree.write(".github/workflows", "not a directory");
        let err = discover(tree.root()).expect_err("a file where a directory belongs");
        assert!(err.contains("is not a directory"), "{err}");
    }

    #[test]
    fn a_missing_root_is_reported_as_unreadable_by_discover_and_scan() {
        let tree = TempTree::new("missing-root");
        let absent = tree.root().join("absent");
        let err = discover(&absent).expect_err("an absent root cannot be read");
        assert!(err.contains("cannot read"), "{err}");
        let err = scan(&absent).expect_err("an absent root cannot be scanned");
        assert!(err.contains("cannot read"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn discover_refuses_a_symlink_inside_a_workflow_directory() {
        let tree = TempTree::new("symlink-workflow");
        tree.write("elsewhere.yml", "name: t\n");
        fs::create_dir_all(tree.root().join(".github/workflows")).unwrap_or_else(|e| panic!("{e}"));
        std::os::unix::fs::symlink(
            tree.root().join("elsewhere.yml"),
            tree.root().join(".github/workflows/link.yml"),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let err = discover(tree.root()).expect_err("a symlink must not be followed");
        assert!(err.contains("is a symlink"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn discover_refuses_a_symlinked_dockerfile_at_the_root() {
        let tree = TempTree::new("symlink-dockerfile");
        tree.write("target", "FROM scratch\n");
        std::os::unix::fs::symlink(tree.root().join("target"), tree.root().join("Dockerfile"))
            .unwrap_or_else(|e| panic!("{e}"));
        let err = discover(tree.root()).expect_err("a symlink must not be followed");
        assert!(err.contains("is a symlink"), "{err}");
    }

    #[test]
    fn read_text_reads_a_small_file_and_names_a_missing_or_binary_one() {
        let tree = TempTree::new("read-text");
        tree.write("ok.yml", "name: t\n");
        assert_eq!(
            read_text(&tree.root().join("ok.yml")).unwrap_or_else(|e| panic!("{e}")),
            "name: t\n"
        );
        let missing =
            read_text(&tree.root().join("absent.yml")).expect_err("a missing file cannot be read");
        assert!(missing.contains("cannot stat"), "{missing}");
        fs::write(tree.root().join("binary.yml"), [0xffu8, 0xfe]).unwrap_or_else(|e| panic!("{e}"));
        let binary = read_text(&tree.root().join("binary.yml"))
            .expect_err("bytes that are not UTF-8 are refused");
        assert!(binary.contains("as UTF-8 text"), "{binary}");
    }

    #[test]
    fn read_text_refuses_a_file_over_the_size_limit() {
        let tree = TempTree::new("oversize");
        let path = tree.root().join("big.yml");
        let file = fs::File::create(&path).unwrap_or_else(|e| panic!("{e}"));
        file.set_len(MAX_FILE_BYTES + 1)
            .unwrap_or_else(|e| panic!("{e}"));
        let err = read_text(&path).expect_err("a file over the limit is refused");
        assert!(err.contains("over the"), "{err}");
        assert!(err.contains(&MAX_FILE_BYTES.to_string()), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn repo_name_refuses_a_path_that_is_not_utf8() {
        use std::os::unix::ffi::OsStrExt;
        let root = Path::new("/repo");
        let bad = root.join(std::ffi::OsStr::from_bytes(b"\xff.yml"));
        let err = repo_name(root, &bad).expect_err("a non-UTF-8 name cannot be reported");
        assert!(err.contains("not valid UTF-8"), "{err}");
    }

    // Scanning a tree.

    #[test]
    fn scan_of_a_clean_tree_passes_and_names_what_it_read() {
        let tree = TempTree::new("scan-clean");
        tree.write(
            ".github/workflows/ci.yml",
            &yaml(&format!("      - uses: actions/checkout@{SHA}\n")),
        );
        let report = scan(tree.root()).unwrap_or_else(|e| panic!("{e}"));
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert!(report.stale_allowances.is_empty());
        assert_eq!(report.scanned, vec![".github/workflows/ci.yml".to_string()]);
    }

    #[test]
    fn scan_of_a_tree_with_nothing_to_check_is_an_error_not_a_pass() {
        let tree = TempTree::new("scan-empty");
        tree.write("README.md", "hello\n");
        let err = scan(tree.root()).expect_err("an empty tree must not pass");
        assert!(err.contains("found no workflow or Dockerfile"), "{err}");
    }

    #[test]
    fn scan_orders_violations_by_file() {
        let tree = TempTree::new("scan-order");
        tree.write(
            ".github/workflows/b.yml",
            &yaml("      - uses: actions/checkout@v7\n"),
        );
        tree.write(
            ".github/workflows/a.yml",
            &yaml("      - uses: actions/checkout@v7\n"),
        );
        let report = scan(tree.root()).unwrap_or_else(|e| panic!("{e}"));
        let files: Vec<&str> = report.violations.iter().map(|f| f.file.as_str()).collect();
        assert_eq!(
            files,
            vec![".github/workflows/a.yml", ".github/workflows/b.yml"]
        );
        assert!(report.violations.iter().all(|f| f.rule == Rule::ActionRef));
    }

    #[test]
    fn scan_with_allowances_accepts_a_matched_finding_and_flags_a_stale_one() {
        const ALLOW: &[Allowance] = &[
            Allowance {
                file: "ci.yml",
                contains: "actions/checkout@v7",
                reason: "kept until the next bump",
            },
            Allowance {
                file: "ci.yml",
                contains: "no-such-text",
                reason: "stale on purpose",
            },
        ];
        let tree = TempTree::new("scan-allow");
        tree.write(
            ".github/workflows/ci.yml",
            &yaml("      - uses: actions/checkout@v7\n"),
        );
        let report = scan_with(tree.root(), ALLOW).unwrap_or_else(|e| panic!("{e}"));
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert_eq!(report.allowed.len(), 1);
        assert_eq!(report.allowed[0].1, "kept until the next bump");
        assert_eq!(report.stale_allowances.len(), 1);
        assert!(
            report.stale_allowances[0].contains("no-such-text"),
            "{:?}",
            report.stale_allowances
        );
    }

    // The report text and the exit codes.

    #[test]
    fn render_report_for_an_empty_report_says_pass() {
        assert_eq!(
            render_report(&Report::default()),
            "checked 0 files:\nPASS: every reference is pinned and every download is checked\n"
        );
    }

    #[test]
    fn render_report_lists_files_allowed_findings_and_stale_allowances() {
        let report = Report {
            scanned: vec!["ci.yml".to_string()],
            violations: vec![Finding::new(
                "ci.yml",
                8,
                Rule::ActionRef,
                "msg",
                "      - uses: x@v7",
            )],
            allowed: vec![(
                Finding::new("a.yml", 3, Rule::PipeToShell, "m", "s"),
                "reason text",
            )],
            stale_allowances: vec!["stale one".to_string()],
        };
        assert_eq!(
            render_report(&report),
            "checked 1 files:\n  ci.yml\nallowed a.yml:3 [pipe-to-shell] reason text\nFAIL ci.yml:8 [action-ref] msg\n     - uses: x@v7\nFAIL stale one\nFAIL: 1 violation(s), 1 stale allowance(s)\n"
        );
    }

    #[test]
    fn run_exits_two_on_a_bad_argument_and_on_an_unscannable_root() {
        assert_eq!(run(&["--nope".to_string()]), ExitCode::from(2));
        let tree = TempTree::new("run-missing");
        assert_eq!(
            run(&root_args(&tree.root().join("absent"))),
            ExitCode::from(2)
        );
    }

    #[test]
    fn run_exits_zero_on_a_clean_tree_and_one_on_a_violation() {
        let clean = TempTree::new("run-clean");
        clean.write(
            ".github/workflows/ci.yml",
            &yaml(&format!("      - uses: actions/checkout@{SHA}\n")),
        );
        assert_eq!(run(&root_args(clean.root())), ExitCode::SUCCESS);
        let dirty = TempTree::new("run-dirty");
        dirty.write(
            ".github/workflows/ci.yml",
            &yaml("      - uses: actions/checkout@v7\n"),
        );
        assert_eq!(run(&root_args(dirty.root())), ExitCode::from(1));
    }
}
