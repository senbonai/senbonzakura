// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Every in-process pickle parse is either gone or on a reviewed allow list with a reason.
//!
//! A pickle runs the code its author put in it the moment it is opened, so a file a person
//! shares with another person must never reach one. The rules, each with passing and failing
//! fixtures in the tests at the bottom of this file:
//!
//! - `torch-load`: `torch.load(` without a literal `weights_only=True` argument. `weights_only=False`
//!   and a computed value are refused too, because neither can be read as safe from the text.
//! - `pickle-load`: `pickle.load(` or `pickle.loads(`. There is no safe argument to these.
//! - `allow-pickle`: a literal `allow_pickle=True`, numpy's switch for the same parse.
//! - `from-pretrained`: `from_pretrained(` without a literal `use_safetensors=True`. Tokenizer and
//!   config loads read JSON, not pickles, and are kept by allow list entries rather than by a rule
//!   that would have to guess which class a receiver is.
//! - `pickle-import`: `from torch import load`, `import pickle as p` and the other aliasing forms.
//!   An alias hides a call from every rule above, so the import itself is refused.
//! - `file-over-cap`: a source file over `MAX_FILE_BYTES` fails the check rather than being skipped.
//!
//! Scope: `src/` and `tools/` under the root, and the companion package beside it when that checkout is
//! present (a missing companion package is reported as skipped, never silently). Directories named `vendor`
//! and `tests` are skipped, and symbolic links are not followed. Comments and the contents of string literals are blanked before
//! any rule reads the text, so a docstring that mentions `torch.load(` is not a call.
//!
//! A load fails the gate only when it sits in a user supplied model load path,
//! the files a person's own model folder or model id reaches. Every other unlisted load is a warning:
//! printed, and the gate still passes (warn, don't forbid). Two findings fail wherever they
//! are: a call the gate cannot read (`unclosed-call`) and a file over the cap, because a call the gate
//! cannot read may be a load it cannot see.
//!
//! The allow list is `tools/xtask/pickle-loads.allow`, in two sections. `[user-supplied]` holds
//! `path | reason` lines naming the user supplied load paths. `[entries]` holds
//! `path | text the flagged line must contain | reason` lines. An entry with no reason fails. An entry
//! that matches no finding fails too, and so does a user supplied path that names no file the gate read,
//! so the list cannot rot into a silent exception.
//!
//! WHAT THIS CANNOT SEE. It reads text, not the import graph. A call assembled by string
//! concatenation, a builtin reached through `getattr`, and a call that spans a line break inside a
//! string are not seen. A call split across lines outside a string is read, because the argument
//! list is matched by balanced brackets rather than by line.
//!
//! Named files: `check-pickle-loads [--root <dir>] <path>...` checks only the files named. It uses the
//! same rules, the same allow list and the same file discovery as the whole tree run, so a named file
//! gets the verdict the tree run would give it. A named path the tree run would not read (not a Python
//! file, deleted, in a skipped tree, or outside the scanned trees) is counted and ignored. Stale allow
//! list checks then cover only the files that were read, because the rest of the tree was not read.

use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

/// Largest source file the gate reads. The real ones are a few tens of kilobytes; a file this size is
/// not one of ours, and reading it unbounded is the risk. Over the cap is a failure, never a skip.
const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Where the allow list lives, relative to the repository root.
const ALLOW_LIST: &str = "tools/xtask/pickle-loads.allow";

/// Section headers in the allow list. An entry line outside a section is an error.
const SECTION_USER: &str = "[user-supplied]";
const SECTION_ENTRIES: &str = "[entries]";

/// Modules whose `load` and `loads` read pickles. An alias of any of these hides a call.
const PICKLE_MODULES: &[&str] = &[
    "torch",
    "pickle",
    "_pickle",
    "cPickle",
    "dill",
    "cloudpickle",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    TorchLoad,
    PickleLoad,
    AllowPickle,
    FromPretrained,
    PickleImport,
    FileOverCap,
    UnclosedCall,
}

impl Rule {
    fn name(self) -> &'static str {
        match self {
            Rule::TorchLoad => "torch-load",
            Rule::PickleLoad => "pickle-load",
            Rule::AllowPickle => "allow-pickle",
            Rule::FromPretrained => "from-pretrained",
            Rule::PickleImport => "pickle-import",
            Rule::FileOverCap => "file-over-cap",
            Rule::UnclosedCall => "unclosed-call",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub file: String,
    pub line: usize,
    pub rule: Rule,
    pub text: String,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allowance {
    pub file: String,
    pub contains: String,
    pub reason: String,
    pub entry_line: usize,
}

/// One `[user-supplied]` line: a file on a path a person's model load reaches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserPath {
    pub file: String,
    pub reason: String,
    pub entry_line: usize,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct AllowFile {
    pub user_paths: Vec<UserPath>,
    pub allowances: Vec<Allowance>,
}

#[derive(Default)]
pub struct Report {
    pub scanned: Vec<String>,
    pub skipped: Vec<String>,
    pub violations: Vec<Finding>,
    pub warnings: Vec<Finding>,
    pub allowed: Vec<(Finding, String)>,
    pub stale: Vec<String>,
    /// Named paths the gate did not read. `None` for a whole tree run.
    pub ignored: Option<usize>,
}

/// Whether the gate passes. Warnings never fail it; violations and stale entries always do.
pub fn passes(report: &Report) -> bool {
    report.violations.is_empty() && report.stale.is_empty()
}

/// Whether an unlisted finding fails the gate (ruling b). Only a load in a user supplied model load path
/// fails. A call the gate cannot read fails anywhere: it may be a load the rules cannot see, and a
/// warning would hide it.
fn fails_unlisted(item: &Finding, user_paths: &[UserPath]) -> bool {
    item.rule == Rule::UnclosedCall || user_paths.iter().any(|u| u.file == item.file)
}

/// True when an allow list path lives in a tree this checkout does not have. The gate could not match
/// such an entry either way, so it must not call the entry stale.
fn is_skipped(file: &str, skipped_labels: &[&str]) -> bool {
    skipped_labels
        .iter()
        .any(|label| file.starts_with(&format!("{label}/")))
}

/// Blanks comments and the contents of string literals, keeping every newline and every offset, so a
/// position in the result is the same position in the source. Blanked bytes become spaces.
pub fn code_view(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    let mut out = src.to_vec();
    let mut i = 0;
    while i < n {
        let c = src[i];
        if c == b'#' {
            while i < n && src[i] != b'\n' {
                out[i] = b' ';
                i += 1;
            }
        } else if c == b'"' || c == b'\'' {
            let triple = i + 2 < n && src[i + 1] == c && src[i + 2] == c;
            let quote_len = if triple { 3 } else { 1 };
            for k in 0..quote_len {
                out[i + k] = b' ';
            }
            i += quote_len;
            while i < n {
                let d = src[i];
                if d == b'\\' {
                    out[i] = b' ';
                    if i + 1 < n && src[i + 1] != b'\n' {
                        out[i + 1] = b' ';
                    }
                    i += 2;
                    continue;
                }
                let closes =
                    d == c && (!triple || (i + 2 < n && src[i + 1] == c && src[i + 2] == c));
                if closes {
                    for k in 0..quote_len {
                        out[i + k] = b' ';
                    }
                    i += quote_len;
                    break;
                }
                if d == b'\n' && !triple {
                    // An unterminated single-line string ends at the line break; the next line is code.
                    break;
                }
                if d != b'\n' {
                    out[i] = b' ';
                }
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

/// The offset of the bracket that closes the one at `open`, or None when nothing closes it.
fn closing_bracket(code: &[u8], open: usize) -> Option<usize> {
    let mut depth: usize = 0;
    for (offset, &b) in code.iter().enumerate().skip(open) {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(offset);
                }
            }
            _ => {}
        }
    }
    None
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// The argument text with every whitespace byte removed, so `weights_only = True` reads the same as
/// `weights_only=True` in the source.
fn compact_args(code: &[u8], open: usize, close: usize) -> String {
    let bytes: Vec<u8> = code[open + 1..close]
        .iter()
        .copied()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// True when `kw` (for example `weights_only=True`) is a whole keyword argument of the call.
fn has_kwarg(args: &str, kw: &str) -> bool {
    args.match_indices(kw).any(|(at, _)| {
        let before_ok = at == 0 || matches!(args.as_bytes()[at - 1], b',' | b'(');
        let end = at + kw.len();
        let after_ok = end == args.len() || matches!(args.as_bytes()[end], b',' | b')');
        before_ok && after_ok
    })
}

fn line_starts(text: &[u8]) -> Vec<usize> {
    let mut starts = vec![0];
    starts.extend(
        text.iter()
            .enumerate()
            .filter(|(_, b)| **b == b'\n')
            .map(|(i, _)| i + 1),
    );
    starts
}

fn line_of(starts: &[usize], offset: usize) -> usize {
    match starts.binary_search(&offset) {
        Ok(index) => index + 1,
        Err(index) => index,
    }
}

fn finding(
    file: &str,
    text: &str,
    starts: &[usize],
    offset: usize,
    rule: Rule,
    message: &str,
) -> Finding {
    let line = line_of(starts, offset);
    let raw = text.lines().nth(line - 1).unwrap_or("").trim().to_string();
    Finding {
        file: file.to_string(),
        line,
        rule,
        text: raw,
        message: message.to_string(),
    }
}

/// Each call a rule names, found in code only: the name must not be part of a longer identifier.
fn call_sites(code: &[u8], name: &[u8]) -> Vec<usize> {
    let mut found = Vec::new();
    if name.is_empty() || code.len() < name.len() {
        return found;
    }
    for at in 0..=code.len() - name.len() {
        if &code[at..at + name.len()] == name && (at == 0 || !is_ident(code[at - 1])) {
            found.push(at);
        }
    }
    found
}

/// The import forms a rule cannot see through: `from torch import load`, `import pickle as p`.
fn import_problems(code: &[u8], text: &str, starts: &[usize], file: &str, out: &mut Vec<Finding>) {
    let code_text = String::from_utf8_lossy(code);
    let mut offset = 0;
    for line in code_text.split('\n') {
        let at = offset;
        offset += line.len() + 1;
        let trimmed = line.trim_start();
        let indent = line.len() - trimmed.len();
        if let Some(rest) = trimmed.strip_prefix("from ") {
            let mut words = rest.split_whitespace();
            let module = words.next().unwrap_or("");
            if words.next() == Some("import") && PICKLE_MODULES.contains(&module) {
                let names: Vec<&str> = words.flat_map(|w| w.split(',')).collect();
                if names.iter().any(|n| matches!(*n, "load" | "loads")) {
                    out.push(finding(file, text, starts, at + indent, Rule::PickleImport,
                        "a pickle loader imported under another name hides the call from the other rules"));
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("import ") {
            for item in rest.split(',') {
                let parts: Vec<&str> = item.split_whitespace().collect();
                if let [module, "as", alias] = parts.as_slice() {
                    if PICKLE_MODULES.contains(module) && alias != module {
                        out.push(finding(file, text, starts, at + indent, Rule::PickleImport,
                            "a pickle module imported under another name hides the call from the other rules"));
                    }
                }
            }
        }
    }
}

/// Every finding in one source file. `file` is the name the allow list refers to.
pub fn check_source(file: &str, text: &str) -> Vec<Finding> {
    let code = code_view(text.as_bytes());
    let starts = line_starts(text.as_bytes());
    let mut out = Vec::new();

    for (name, rule) in [
        (&b"torch.load("[..], Rule::TorchLoad),
        (&b"pickle.load("[..], Rule::PickleLoad),
        (&b"pickle.loads("[..], Rule::PickleLoad),
        (&b"from_pretrained("[..], Rule::FromPretrained),
    ] {
        for at in call_sites(&code, name) {
            let open = at + name.len() - 1;
            let Some(close) = closing_bracket(&code, open) else {
                out.push(finding(
                    file,
                    text,
                    &starts,
                    at,
                    Rule::UnclosedCall,
                    "this call has no closing bracket in the file, so its arguments cannot be read",
                ));
                continue;
            };
            let args = compact_args(&code, open, close);
            match rule {
                Rule::TorchLoad if has_kwarg(&args, "weights_only=True") => {}
                Rule::TorchLoad if has_kwarg(&args, "weights_only=False") => out.push(finding(
                    file, text, &starts, at, rule,
                    "torch.load with weights_only=False unpickles the file and runs what is in it")),
                Rule::TorchLoad => out.push(finding(
                    file, text, &starts, at, rule,
                    "torch.load without a literal weights_only=True argument")),
                Rule::PickleLoad => out.push(finding(
                    file, text, &starts, at, rule,
                    "pickle.load and pickle.loads run whatever the pickle contains")),
                Rule::FromPretrained if has_kwarg(&args, "use_safetensors=True") => {}
                Rule::FromPretrained => out.push(finding(
                    file, text, &starts, at, rule,
                    "from_pretrained without a literal use_safetensors=True may load a pickle (.bin)")),
                _ => {}
            }
        }
    }

    for at in call_sites(&code, b"allow_pickle") {
        let mut i = at + b"allow_pickle".len();
        while i < code.len() && code[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < code.len() && code[i] == b'=' {
            i += 1;
            while i < code.len() && code[i].is_ascii_whitespace() {
                i += 1;
            }
            let word = &code[i..(i + 4).min(code.len())];
            let after = code.get(i + 4).copied().unwrap_or(b' ');
            if word == b"True" && !is_ident(after) {
                out.push(finding(
                    file,
                    text,
                    &starts,
                    at,
                    Rule::AllowPickle,
                    "allow_pickle=True makes numpy unpickle the file",
                ));
            }
        }
    }

    import_problems(&code, text, &starts, file, &mut out);
    out.sort_by_key(|f| f.line);
    out
}

/// Parses the allow list. A malformed line is an error, not a skipped line: a skipped line would be
/// an exception nobody meant to grant.
pub fn parse_allowances(text: &str) -> Result<AllowFile, String> {
    #[derive(Clone, Copy)]
    enum Section {
        User,
        Entries,
    }
    let mut out = AllowFile::default();
    let mut section = None;
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let entry_line = index + 1;
        if line == SECTION_USER {
            section = Some(Section::User);
            continue;
        }
        if line == SECTION_ENTRIES {
            section = Some(Section::Entries);
            continue;
        }
        match section {
            None => {
                return Err(format!(
                    "{ALLOW_LIST}:{entry_line} is outside a section; put it under {SECTION_USER} or {SECTION_ENTRIES}"
                ));
            }
            Some(Section::User) => {
                let parts: Vec<&str> = line.splitn(2, " | ").collect();
                let [file, reason] = parts.as_slice() else {
                    return Err(format!(
                        "{ALLOW_LIST}:{entry_line} must be `path | reason` with two fields"
                    ));
                };
                let (file, reason) = (file.trim(), reason.trim());
                if file.is_empty() {
                    return Err(format!("{ALLOW_LIST}:{entry_line} has an empty path"));
                }
                if reason.is_empty() {
                    return Err(format!(
                        "{ALLOW_LIST}:{entry_line} has no reason; every user supplied path needs one"
                    ));
                }
                out.user_paths.push(UserPath {
                    file: file.to_string(),
                    reason: reason.to_string(),
                    entry_line,
                });
            }
            Some(Section::Entries) => {
                let parts: Vec<&str> = line.splitn(3, " | ").collect();
                let [file, contains, reason] = parts.as_slice() else {
                    return Err(format!(
                        "{ALLOW_LIST}:{entry_line} must be `path | text | reason` with three fields"
                    ));
                };
                let (file, contains, reason) = (file.trim(), contains.trim(), reason.trim());
                if file.is_empty() || contains.is_empty() {
                    return Err(format!(
                        "{ALLOW_LIST}:{entry_line} has an empty path or match text"
                    ));
                }
                if reason.is_empty() {
                    return Err(format!(
                        "{ALLOW_LIST}:{entry_line} has no reason; every allow list entry needs one"
                    ));
                }
                out.allowances.push(Allowance {
                    file: file.to_string(),
                    contains: contains.to_string(),
                    reason: reason.to_string(),
                    entry_line,
                });
            }
        }
    }
    Ok(out)
}

/// Source files under `dir`, sorted so the report is the same on every run. Symbolic links are not
/// followed, and `vendor` and `tests` trees are skipped by name at every depth.
fn discover(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .map(|entry| {
            entry
                .map(|e| e.path())
                .map_err(|e| format!("cannot list {}: {e}", dir.display()))
        })
        .collect::<Result<_, _>>()?;
    entries.sort();
    for path in entries {
        let kind = fs::symlink_metadata(&path)
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
            .file_type();
        if kind.is_symlink() {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if kind.is_dir() {
            if name != "vendor" && name != "tests" {
                discover(&path, out)?;
            }
        } else if kind.is_file() && path.extension().and_then(|e| e.to_str()) == Some("py") {
            out.push(path);
        }
    }
    Ok(())
}

/// The trees the gate reads: (the name findings report them under, the directory on disk). `src` is
/// required. `tools` and the closed engine beside this checkout are read when present.
fn scan_roots(root: &Path) -> [(&'static str, PathBuf); 3] {
    [
        ("src", root.join("src")),
        ("tools", root.join("tools")),
        (
            "../workbench/src",
            root.join("..").join("workbench").join("src"),
        ),
    ]
}

/// Checks every Python file under the scan roots against the allow list at `root/ALLOW_LIST`.
///
/// Fails, rather than passing, when no file is found: a gate that checks nothing and reports success
/// is the failure this exists to prevent.
pub fn scan(root: &Path) -> Result<Report, String> {
    scan_selected(root, None)
}

/// Checks only the named files, under the same rules as `scan`. See the module notes on named files.
///
/// Finding no Python file among the named paths is not an error: the caller named files that do not
/// need the gate, and the report says how many were ignored.
pub fn scan_paths(root: &Path, paths: &[String]) -> Result<Report, String> {
    scan_selected(root, Some(paths))
}

/// `path` with `.` dropped and each `..` folded into the name before it, without touching the disk.
/// A leading `..` (or one after a root) is kept, because nothing before it can be folded.
fn lexical_normal(path: &Path) -> PathBuf {
    let mut parts: Vec<Component> = Vec::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => match parts.last() {
                Some(Component::Normal(_)) => {
                    parts.pop();
                }
                _ => parts.push(part),
            },
            other => parts.push(other),
        }
    }
    parts.iter().collect()
}

/// Keeps only the discovered files the named paths refer to, and returns how many named paths did not
/// refer to one. Named paths are matched after `lexical_normal`, so spelling variants of one file agree.
fn select_named(files: &mut Vec<(String, PathBuf)>, root: &Path, named: &[String]) -> usize {
    let discovered: HashSet<PathBuf> = files.iter().map(|(_, path)| lexical_normal(path)).collect();
    let mut keep: HashSet<PathBuf> = HashSet::new();
    let mut ignored = 0;
    for name in named {
        let wanted = lexical_normal(&root.join(name));
        if discovered.contains(&wanted) {
            keep.insert(wanted);
        } else {
            ignored += 1;
        }
    }
    files.retain(|(_, path)| keep.contains(&lexical_normal(path)));
    ignored
}

fn scan_selected(root: &Path, named: Option<&[String]>) -> Result<Report, String> {
    let allow_path = root.join(ALLOW_LIST);
    let allow_text = fs::read_to_string(&allow_path)
        .map_err(|e| format!("cannot read the allow list {}: {e}", allow_path.display()))?;
    let AllowFile {
        user_paths,
        allowances,
    } = parse_allowances(&allow_text)?;

    let mut report = Report::default();
    let mut skipped_labels: Vec<&'static str> = Vec::new();
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for (label, dir) in scan_roots(root) {
        if !dir.is_dir() {
            if label == "src" {
                return Err(format!(
                    "found no Python source under {}/src; run from the repository root or pass --root",
                    root.display()
                ));
            }
            report.skipped.push(format!(
                "{label} is not checked out at {}, so it was not read",
                dir.display()
            ));
            skipped_labels.push(label);
            continue;
        }
        let mut found = Vec::new();
        discover(&dir, &mut found)?;
        for path in found {
            let relative = path
                .strip_prefix(&dir)
                .map_err(|e| format!("{} is outside {}: {e}", path.display(), dir.display()))?
                .to_string_lossy()
                .replace('\\', "/");
            files.push((format!("{label}/{relative}"), path));
        }
    }
    if files.is_empty() && named.is_none() {
        return Err(format!(
            "found no Python source under {}; run from the repository root",
            root.display()
        ));
    }
    if let Some(named) = named {
        report.ignored = Some(select_named(&mut files, root, named));
    }

    let mut used = vec![false; allowances.len()];
    for (name, path) in files {
        let size = fs::metadata(&path)
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
            .len();
        if size > MAX_FILE_BYTES {
            report.violations.push(Finding {
                file: name.clone(),
                line: 1,
                rule: Rule::FileOverCap,
                text: String::new(),
                message: format!(
                    "{size} bytes, over the {MAX_FILE_BYTES} byte limit the gate reads"
                ),
            });
            report.scanned.push(name);
            continue;
        }
        let bytes = fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let text =
            String::from_utf8(bytes).map_err(|e| format!("{name} is not UTF-8 text: {e}"))?;
        for item in check_source(&name, &text) {
            let hit = allowances
                .iter()
                .position(|a| a.file == item.file && item.text.contains(&a.contains));
            match hit {
                Some(index) => {
                    used[index] = true;
                    let reason = allowances[index].reason.clone();
                    report.allowed.push((item, reason));
                }
                None if fails_unlisted(&item, &user_paths) => report.violations.push(item),
                None => report.warnings.push(item),
            }
        }
        report.scanned.push(name);
    }
    let whole_tree = named.is_none();
    for user in &user_paths {
        if whole_tree
            && !report.scanned.contains(&user.file)
            && !is_skipped(&user.file, &skipped_labels)
        {
            report.stale.push(format!(
                "{ALLOW_LIST}:{} names {}, which the gate did not read; fix the path or delete the entry",
                user.entry_line, user.file
            ));
        }
    }
    for (allowance, was_used) in allowances.iter().zip(used) {
        let judged = whole_tree || report.scanned.contains(&allowance.file);
        if judged && !was_used && !is_skipped(&allowance.file, &skipped_labels) {
            report.stale.push(format!(
                "{ALLOW_LIST}:{} matches no flagged line in {} (`{}`); delete the entry",
                allowance.entry_line, allowance.file, allowance.contains
            ));
        }
    }
    report
        .violations
        .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    report
        .warnings
        .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    Ok(report)
}

const USAGE: &str = "usage: check-pickle-loads [--root <dir>] [<path>...]";

/// What the command line asked for: the repository root, and the named files when there were any.
#[derive(Debug, PartialEq, Eq)]
struct Invocation {
    root: PathBuf,
    paths: Option<Vec<String>>,
}

/// Parses `[--root <dir>] [<path>...]`. A path that starts with `-` is refused rather than read as an
/// option, so a file whose name begins with a dash is named as `./-name.py`.
fn parse_args(args: &[String]) -> Result<Invocation, String> {
    let mut root: Option<PathBuf> = None;
    let mut paths = Vec::new();
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        if arg == "--root" {
            let dir = rest.next().ok_or_else(|| USAGE.to_string())?;
            if root.replace(PathBuf::from(dir)).is_some() {
                return Err(format!("--root was given twice; {USAGE}"));
            }
        } else if arg.starts_with('-') {
            return Err(format!("unknown option {arg}; {USAGE}"));
        } else {
            paths.push(arg.clone());
        }
    }
    Ok(Invocation {
        root: root.unwrap_or_else(|| PathBuf::from(".")),
        paths: if paths.is_empty() { None } else { Some(paths) },
    })
}

fn print_report(report: &Report) {
    println!("checked {} files:", report.scanned.len());
    for name in &report.scanned {
        println!("  {name}");
    }
    for line in &report.skipped {
        println!("SKIPPED {line}");
    }
    if let Some(ignored) = report.ignored {
        println!(
            "ignored {ignored} named paths the gate does not read (not Python, deleted, in a skipped tree, or outside the scanned trees)"
        );
        println!("stale allow list checks cover only the files checked");
    }
    for (finding, reason) in &report.allowed {
        println!(
            "allowed {}:{} [{}] {}",
            finding.file,
            finding.line,
            finding.rule.name(),
            reason
        );
    }
    for item in &report.warnings {
        println!(
            "WARNING {}:{} [{}] {}",
            item.file,
            item.line,
            item.rule.name(),
            item.message
        );
        if !item.text.is_empty() {
            println!("  {}", item.text);
        }
    }
    for item in &report.violations {
        println!(
            "VIOLATION {}:{} [{}] {}",
            item.file,
            item.line,
            item.rule.name(),
            item.message
        );
        if !item.text.is_empty() {
            println!("  {}", item.text);
        }
    }
    for line in &report.stale {
        println!("STALE {line}");
    }
    println!(
        "{} allowed, {} warnings, {} violations, {} stale allow list entries",
        report.allowed.len(),
        report.warnings.len(),
        report.violations.len(),
        report.stale.len()
    );
}

pub fn run(args: &[String]) -> ExitCode {
    let invocation = match parse_args(args) {
        Ok(invocation) => invocation,
        Err(e) => {
            eprintln!("check-pickle-loads: {e}");
            return ExitCode::from(2);
        }
    };
    let scanned = match &invocation.paths {
        Some(paths) => scan_paths(&invocation.root, paths),
        None => scan(&invocation.root),
    };
    let report = match scanned {
        Ok(report) => report,
        Err(e) => {
            eprintln!("check-pickle-loads: {e}");
            return ExitCode::from(2);
        }
    };
    print_report(&report);
    if passes(&report) {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules(src: &str) -> Vec<Rule> {
        check_source("t.py", src)
            .into_iter()
            .map(|f| f.rule)
            .collect()
    }

    #[test]
    fn flags_torch_load_without_literal_weights_only_true() {
        assert_eq!(rules("torch.load(path)\n"), vec![Rule::TorchLoad]);
        assert_eq!(
            rules("torch.load(path, weights_only=flag)\n"),
            vec![Rule::TorchLoad]
        );
        assert!(rules("torch.load(path, map_location='cpu', weights_only=True)\n").is_empty());
        assert!(rules("torch.load(path, weights_only = True)\n").is_empty());
    }

    #[test]
    fn flags_torch_load_weights_only_false() {
        let found = check_source("t.py", "x = torch.load(p, weights_only=False)\n");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].rule, Rule::TorchLoad);
        assert!(found[0].message.contains("runs what is in it"));
    }

    #[test]
    fn flags_pickle_load_and_allow_pickle_true() {
        assert_eq!(rules("pickle.load(f)\n"), vec![Rule::PickleLoad]);
        assert_eq!(rules("pickle.loads(b)\n"), vec![Rule::PickleLoad]);
        assert_eq!(
            rules("np.load(p, allow_pickle=True)\n"),
            vec![Rule::AllowPickle]
        );
        assert_eq!(
            rules("np.load(p, allow_pickle = True)\n"),
            vec![Rule::AllowPickle]
        );
        assert!(rules("np.load(p, allow_pickle=False)\n").is_empty());
        assert!(rules("np.load(p, allow_pickle=True_value)\n").is_empty());
    }

    #[test]
    fn flags_from_pretrained_without_use_safetensors() {
        assert_eq!(
            rules("m = Auto.from_pretrained('org/m')\n"),
            vec![Rule::FromPretrained]
        );
        assert_eq!(
            rules("m = Auto.from_pretrained(p, use_safetensors=False)\n"),
            vec![Rule::FromPretrained]
        );
        assert!(rules("m = Auto.from_pretrained(p, use_safetensors=True)\n").is_empty());
        assert_eq!(
            rules("m = Auto.from_pretrained(p, my_use_safetensors=True)\n"),
            vec![Rule::FromPretrained]
        );
    }

    #[test]
    fn multi_line_call_is_read() {
        let src = "x = torch.load(\n    path,\n    weights_only=False,\n)\n";
        let found = check_source("t.py", src);
        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].line, 1,
            "the finding points at the line the call starts on"
        );
        assert!(
            rules("m = Auto.from_pretrained(\n    p,\n    use_safetensors=True,\n)\n").is_empty()
        );
        assert_eq!(
            rules("m = Auto.from_pretrained(\n    p,\n)\n"),
            vec![Rule::FromPretrained]
        );
    }

    #[test]
    fn strings_and_comments_are_not_calls() {
        let src = "\"\"\"docs: torch.load(x) and pickle.load(y)\"\"\"\n# pickle.load(z)\ns = 'torch.load(q)'\n";
        assert!(rules(src).is_empty());
    }

    #[test]
    fn an_unclosed_call_is_a_finding_not_a_pass() {
        assert_eq!(rules("torch.load(path\n"), vec![Rule::UnclosedCall]);
    }

    #[test]
    fn a_renamed_import_is_refused_before_it_can_hide_a_call() {
        assert_eq!(
            rules("from torch import load as L\n"),
            vec![Rule::PickleImport]
        );
        assert_eq!(
            rules("from pickle import load, dumps\n"),
            vec![Rule::PickleImport]
        );
        assert_eq!(rules("import pickle as pk\n"), vec![Rule::PickleImport]);
        assert!(rules("import pickle\nfrom torch import save\nimport torch\n").is_empty());
        assert!(rules("from numpy import load\n").is_empty());
    }

    #[test]
    fn allow_list_entry_without_reason_fails() {
        assert!(parse_allowances("[entries]\nsrc/a.py | torch.load( | \n").is_err());
        assert!(parse_allowances("[entries]\nsrc/a.py | torch.load(\n").is_err());
        assert!(parse_allowances("[entries]\nsrc/a.py |  | a reason\n").is_err());
        let ok = parse_allowances(
            "# comment\n\n[entries]\nsrc/a.py | AutoTokenizer.from_pretrained( | tokenizer JSON\n",
        )
        .expect("a well formed entry parses");
        assert_eq!(ok.allowances.len(), 1);
        assert_eq!(ok.allowances[0].contains, "AutoTokenizer.from_pretrained(");
        assert_eq!(ok.allowances[0].reason, "tokenizer JSON");
    }

    #[test]
    fn allow_list_entry_outside_a_section_fails() {
        assert!(parse_allowances("src/a.py | torch.load( | a reason\n").is_err());
        assert!(parse_allowances("src/a.py | a reason\n").is_err());
    }

    #[test]
    fn user_supplied_path_without_reason_fails() {
        assert!(parse_allowances("[user-supplied]\nsrc/a.py |\n").is_err());
        assert!(parse_allowances("[user-supplied]\nsrc/a.py | \n").is_err());
        assert!(parse_allowances("[user-supplied]\n | a reason\n").is_err());
        assert!(parse_allowances("[user-supplied]\nsrc/a.py\n").is_err());
        let ok = parse_allowances("[user-supplied]\nsrc/a.py | a person's model path\n")
            .expect("a well formed user supplied path parses");
        assert_eq!(ok.user_paths.len(), 1);
        assert_eq!(ok.user_paths[0].reason, "a person's model path");
        assert!(ok.allowances.is_empty());
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("xtask-pickle-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).expect("scratch dir");
        fs::create_dir_all(dir.join("tools/xtask")).expect("scratch dir");
        dir
    }

    #[test]
    fn a_missing_workbench_is_reported_as_skipped() {
        let root = scratch("no-workbench");
        fs::write(root.join("src/ok.py"), "x = 1\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan(&root).expect("scan runs");
        assert_eq!(report.skipped.len(), 1);
        assert!(report.skipped[0].starts_with("../workbench/src is not checked out"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn reads_tools_and_the_workbench_engine_beside_the_checkout() {
        let parent =
            std::env::temp_dir().join(format!("xtask-pickle-{}-beside", std::process::id()));
        let _ = fs::remove_dir_all(&parent);
        let root = parent.join("open");
        fs::create_dir_all(root.join("src")).expect("dir");
        fs::create_dir_all(root.join("tools/xtask")).expect("dir");
        fs::create_dir_all(parent.join("workbench/src")).expect("dir");
        fs::write(root.join("src/ok.py"), "x = 1\n").expect("write");
        fs::write(root.join("tools/t.py"), "x = torch.load(p)\n").expect("write");
        fs::write(parent.join("workbench/src/w.py"), "x = pickle.loads(b)\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan(&root).expect("scan runs");
        assert!(report.skipped.is_empty());
        assert!(report.scanned.contains(&"tools/t.py".to_string()));
        assert!(report
            .scanned
            .contains(&"../workbench/src/w.py".to_string()));
        let files: Vec<&str> = report.warnings.iter().map(|f| f.file.as_str()).collect();
        assert_eq!(files, vec!["../workbench/src/w.py", "tools/t.py"]);
        assert!(report.violations.is_empty());
        let _ = fs::remove_dir_all(&parent);
    }

    #[test]
    fn ignores_vendor_and_tests_trees() {
        let root = scratch("vendor-tests");
        fs::create_dir_all(root.join("src/vendor")).expect("dir");
        fs::create_dir_all(root.join("src/tests")).expect("dir");
        fs::write(root.join("src/vendor/v.py"), "torch.load(p)\n").expect("write");
        fs::write(root.join("src/tests/t.py"), "torch.load(p)\n").expect("write");
        fs::write(root.join("src/ok.py"), "torch.load(p, weights_only=True)\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan(&root).expect("scan runs");
        assert_eq!(report.scanned, vec!["src/ok.py".to_string()]);
        assert!(report.violations.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_allow_list_entry_fails() {
        let root = scratch("stale");
        fs::write(root.join("src/ok.py"), "x = 1\n").expect("write");
        fs::write(
            root.join(ALLOW_LIST),
            "[entries]\nsrc/ok.py | torch.load( | used to be here\n",
        )
        .expect("write");
        let report = scan(&root).expect("scan runs");
        assert_eq!(report.stale.len(), 1);
        assert!(report.violations.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn allowed_finding_is_recorded_with_its_reason() {
        let root = scratch("allowed");
        fs::write(root.join("src/a.py"), "tok = T.from_pretrained('x')\n").expect("write");
        fs::write(
            root.join(ALLOW_LIST),
            "[entries]\nsrc/a.py | T.from_pretrained( | tokenizer JSON\n",
        )
        .expect("write");
        let report = scan(&root).expect("scan runs");
        assert!(report.violations.is_empty() && report.stale.is_empty());
        assert_eq!(report.allowed.len(), 1);
        assert_eq!(report.allowed[0].1, "tokenizer JSON");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn file_over_cap_fails_the_check() {
        let root = scratch("cap");
        let big = fs::File::create(root.join("src/big.py")).expect("create");
        big.set_len(MAX_FILE_BYTES + 1).expect("size");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan(&root).expect("scan runs");
        assert_eq!(report.violations.len(), 1);
        assert_eq!(report.violations[0].rule, Rule::FileOverCap);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_scan_that_finds_no_source_fails() {
        let root = scratch("empty");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        fs::remove_dir_all(root.join("src")).expect("remove");
        assert!(scan(&root).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unlisted_user_path_load_fails() {
        let root = scratch("user-fails");
        fs::write(root.join("src/user.py"), "m = torch.load(p)\n").expect("write");
        fs::write(
            root.join(ALLOW_LIST),
            "[user-supplied]\nsrc/user.py | a person's model path\n[entries]\n",
        )
        .expect("write");
        let report = scan(&root).expect("scan runs");
        assert_eq!(report.violations.len(), 1);
        assert_eq!(report.violations[0].file, "src/user.py");
        assert!(report.warnings.is_empty());
        assert!(!passes(&report));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unlisted_other_load_warns_and_passes() {
        let root = scratch("other-warns");
        fs::write(root.join("src/other.py"), "m = torch.load(p)\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "[user-supplied]\n[entries]\n").expect("write");
        let report = scan(&root).expect("scan runs");
        assert!(report.violations.is_empty());
        assert_eq!(report.warnings.len(), 1);
        assert_eq!(report.warnings[0].file, "src/other.py");
        assert!(report.stale.is_empty());
        assert!(passes(&report));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unreadable_call_fails_even_outside_user_paths() {
        let root = scratch("unclosed");
        fs::write(root.join("src/other.py"), "m = torch.load(p\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "[user-supplied]\n[entries]\n").expect("write");
        let report = scan(&root).expect("scan runs");
        assert_eq!(report.violations.len(), 1);
        assert_eq!(report.violations[0].rule, Rule::UnclosedCall);
        assert!(!passes(&report));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn user_path_naming_no_file_is_stale() {
        let root = scratch("user-stale");
        fs::write(root.join("src/ok.py"), "x = 1\n").expect("write");
        fs::write(
            root.join(ALLOW_LIST),
            "[user-supplied]\nsrc/missing.py | a path that moved\n[entries]\n",
        )
        .expect("write");
        let report = scan(&root).expect("scan runs");
        assert_eq!(report.stale.len(), 1);
        assert!(!passes(&report));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn user_path_in_a_missing_workbench_is_not_stale() {
        let root = scratch("user-skipped");
        fs::write(root.join("src/ok.py"), "x = 1\n").expect("write");
        fs::write(
            root.join(ALLOW_LIST),
            "[user-supplied]\n../workbench/src/x.py | the workbench is not checked out here\n[entries]\n",
        )
        .expect("write");
        let report = scan(&root).expect("scan runs");
        assert_eq!(report.skipped.len(), 1);
        assert!(report.stale.is_empty());
        assert!(passes(&report));
        let _ = fs::remove_dir_all(&root);
    }

    fn named(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn lexical_normal_folds_dots_and_keeps_leading_parents() {
        assert_eq!(
            lexical_normal(Path::new("./src/./a.py")),
            PathBuf::from("src/a.py")
        );
        assert_eq!(
            lexical_normal(Path::new("src/../src/a.py")),
            PathBuf::from("src/a.py")
        );
        assert_eq!(
            lexical_normal(Path::new("src/../../x.py")),
            PathBuf::from("../x.py")
        );
        assert_eq!(
            lexical_normal(Path::new("../../x.py")),
            PathBuf::from("../../x.py")
        );
    }

    #[test]
    fn named_paths_check_only_those_files() {
        let root = scratch("named-only");
        fs::write(root.join("src/a.py"), "m = torch.load(p)\n").expect("write");
        fs::write(root.join("src/b.py"), "m = torch.load(p)\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan_paths(&root, &named(&["src/a.py"])).expect("scan runs");
        assert_eq!(report.scanned, vec!["src/a.py".to_string()]);
        assert_eq!(report.warnings.len(), 1);
        assert_eq!(report.warnings[0].file, "src/a.py");
        assert_eq!(report.ignored, Some(0));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn named_paths_ignore_what_the_tree_run_would_not_read() {
        let root = scratch("named-ignored");
        fs::create_dir_all(root.join("src/vendor")).expect("dir");
        fs::create_dir_all(root.join("src/tests")).expect("dir");
        fs::write(root.join("src/vendor/v.py"), "m = torch.load(p)\n").expect("write");
        fs::write(root.join("src/tests/t.py"), "m = torch.load(p)\n").expect("write");
        fs::write(root.join("src/notes.md"), "torch.load(p)\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan_paths(
            &root,
            &named(&[
                "src/vendor/v.py",
                "src/tests/t.py",
                "src/notes.md",
                "src/gone.py",
            ]),
        )
        .expect("scan runs");
        assert!(report.scanned.is_empty());
        assert!(report.warnings.is_empty() && report.violations.is_empty());
        assert_eq!(report.ignored, Some(4));
        assert!(passes(&report));
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn named_paths_do_not_follow_a_symbolic_link() {
        let root = scratch("named-symlink");
        fs::write(root.join("real.py"), "m = torch.load(p)\n").expect("write");
        std::os::unix::fs::symlink(root.join("real.py"), root.join("src/link.py")).expect("link");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan_paths(&root, &named(&["src/link.py"])).expect("scan runs");
        assert!(report.scanned.is_empty());
        assert!(report.warnings.is_empty());
        assert_eq!(report.ignored, Some(1));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn named_paths_with_no_python_pass_and_check_nothing() {
        let root = scratch("named-none");
        fs::write(root.join("src/a.py"), "m = torch.load(p)\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan_paths(&root, &named(&["README.md"])).expect("scan runs");
        assert!(report.scanned.is_empty());
        assert!(passes(&report));
        assert_eq!(report.ignored, Some(1));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn spelling_variants_of_one_file_name_the_same_file() {
        let root = scratch("named-spelling");
        fs::write(root.join("src/a.py"), "m = torch.load(p)\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let absolute = root.join("src/a.py").to_string_lossy().into_owned();
        for spelling in [
            "./src/a.py",
            "src//a.py",
            "src/../src/a.py",
            absolute.as_str(),
        ] {
            let report = scan_paths(&root, &named(&[spelling])).expect("scan runs");
            assert_eq!(
                report.scanned,
                vec!["src/a.py".to_string()],
                "spelling {spelling}"
            );
            assert_eq!(report.ignored, Some(0), "spelling {spelling}");
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn named_paths_judge_stale_entries_only_in_files_they_read() {
        let root = scratch("named-stale");
        fs::write(root.join("src/a.py"), "x = 1\n").expect("write");
        fs::write(root.join("src/b.py"), "x = 1\n").expect("write");
        fs::write(
            root.join(ALLOW_LIST),
            "[user-supplied]\nsrc/missing.py | a path that moved\n[entries]\nsrc/b.py | torch.load( | used to be here\n",
        )
        .expect("write");
        assert_eq!(scan(&root).expect("scan runs").stale.len(), 2);
        assert!(scan_paths(&root, &named(&["src/a.py"]))
            .expect("scan runs")
            .stale
            .is_empty());
        assert_eq!(
            scan_paths(&root, &named(&["src/b.py"]))
                .expect("scan runs")
                .stale
                .len(),
            1
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn named_paths_give_the_tree_verdict_on_the_same_files() {
        let root = scratch("named-same");
        fs::write(root.join("src/user.py"), "m = torch.load(p)\n").expect("write");
        fs::write(root.join("src/other.py"), "m = torch.load(p)\n").expect("write");
        fs::write(root.join("src/broken.py"), "m = torch.load(p\n").expect("write");
        fs::write(root.join("src/tok.py"), "tok = T.from_pretrained('x')\n").expect("write");
        fs::write(
            root.join(ALLOW_LIST),
            "[user-supplied]\nsrc/user.py | a person's model path\n[entries]\nsrc/tok.py | T.from_pretrained( | tokenizer JSON\n",
        )
        .expect("write");
        let tree = scan(&root).expect("scan runs");
        assert_eq!(tree.violations.len(), 2);
        assert_eq!(tree.warnings.len(), 1);
        assert_eq!(tree.allowed.len(), 1);
        let every_file = tree.scanned.clone();
        let named_run = scan_paths(&root, &every_file).expect("scan runs");
        assert_eq!(named_run.violations, tree.violations);
        assert_eq!(named_run.warnings, tree.warnings);
        assert_eq!(named_run.allowed, tree.allowed);
        assert_eq!(passes(&named_run), passes(&tree));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn arguments_name_a_root_and_optional_paths() {
        let args = |items: &[&str]| named(items);
        assert_eq!(
            parse_args(&args(&[])),
            Ok(Invocation {
                root: PathBuf::from("."),
                paths: None
            })
        );
        assert_eq!(
            parse_args(&args(&["--root", "r", "a.py"])),
            Ok(Invocation {
                root: PathBuf::from("r"),
                paths: Some(vec!["a.py".to_string()])
            })
        );
        assert_eq!(
            parse_args(&args(&["a.py", "--root", "r", "b.py"])),
            Ok(Invocation {
                root: PathBuf::from("r"),
                paths: Some(vec!["a.py".to_string(), "b.py".to_string()]),
            })
        );
        assert!(parse_args(&args(&["--root"])).is_err());
        assert!(parse_args(&args(&["--root", "a", "--root", "b"])).is_err());
        assert!(parse_args(&args(&["--files-from", "-"])).is_err());
        assert!(parse_args(&args(&["-x.py"])).is_err());
    }

    #[test]
    fn the_repository_passes_the_gate() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let report = scan(&root).expect("the gate runs over the repository");
        let shown: Vec<String> = report
            .violations
            .iter()
            .map(|f| format!("{}:{} {}", f.file, f.line, f.message))
            .collect();
        assert!(
            shown.is_empty(),
            "unallowed pickle loads:\n{}",
            shown.join("\n")
        );
        assert!(
            report.stale.is_empty(),
            "stale allow list entries: {:?}",
            report.stale
        );
    }
}
