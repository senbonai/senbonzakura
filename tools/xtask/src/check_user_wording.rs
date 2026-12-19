// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! No user visible text names a mechanism word, and public pages name the sandbox only where allowed.
//!
//! A person must never be shown the words that describe how a model is run.
//! The word list lives in `WORDS` below and nowhere else. A word matches as a whole word, or as a listed
//! stem (`sandbox` matches `sandboxed`, `isolat` matches `isolation`), case insensitively. `jailbreak`
//! is not `jail`, so a model-safety term is not caught by accident.
//!
//! What is read, and how:
//!
//! - Python (`src/` and the companion package): every string literal, except docstrings, comments, and the
//!   arguments of logger calls (`log.info(`, `logger.warning(`, `logging.debug(` and the other levels).
//!   A path written as a string literal is read too.
//! - JavaScript, TypeScript, MJS and JSX (`core/ui`, `core/static`, the front end's `ui` folder and
//!   the front end's resources): every string literal and template text. Comments are skipped. JSX text
//!   nodes are not read.
//! - HTML (the same GUI trees): text nodes, the body of `<script>` (read as JavaScript), and the values of
//!   `title`, `aria-label`, `placeholder`, `alt` and `value`. `<style>` bodies are not read.
//! - Rust (the front end's Rust sources): every string literal, except the arguments of the log macros
//!   (`trace!`, `debug!`, `info!`, `warn!`, `error!`, `log!`, with or without a path) and the body of any item
//!   under `#[cfg(test)]`. That attribute compiles the item only for the test build, so no person can be shown
//!   its strings, and a test's list of banned words is not a violation.
//! - Test files (Python `test_*.py` and `*_test.py`, which pytest collects as tests) are listed in the report
//!   and not read, for the same reason. An out-of-line `#[cfg(test)] mod x;` file is still read: the check cannot
//!   tell from its name alone, and over-reading is the safe error.
//! - Installer strings (the installer script): the quoted strings of the NSIS script. Its `;`
//!   comments are not read, and a backslash does not escape a quote, as NSIS does not.
//! - Public pages: `open/*.md`, `open/docs/**` (`.md`, `.html`, `.txt`), `open/evidence/**`, `open/checker/README.md`,
//!   `open/.github/ISSUE_TEMPLATE/*.md` and the release notes folder. The whole text is read. The
//!   two pages in `PERMITTED_PAGES` are not read at all, because they may use the word there.
//! - Data a person reads (the issue template forms, the checker's check catalogue, and the examples): the
//!   whole file is read as user visible text, including keys and comments. Over-reading is the safe error
//!   here, and an exemption must still give a reason.
//! - The site's VitePress config and theme scripts (`open/docs/.vitepress/*.mjs` and `theme/**/*.js`) are read
//!   as JavaScript. The built bundle under `.vitepress/dist` is not read: it is generated from these sources,
//!   and the built pages are read under `docs/`.
//!
//! The GUI trees and the desktop shell get no page exception. Only the two permitted pages are exempt.
//!
//! Each file is read once and must be under `MAX_FILE_BYTES`. A bigger file fails the check; it is never
//! skipped. A tree that is not checked out (the open repository in CI has no companion package or front end) is
//! reported as skipped, never as passing silently.
//!
//! The exemption file is `tools/xtask/user-wording.allow`, one entry per line: `path | text | reason`.
//! The text is matched against the trimmed source line, and it must not contain `|`. An entry with no
//! reason fails the check, and so does an entry that matches no finding, so the list cannot rot.
//!
//! WHAT THIS CANNOT SEE. A string built at run time from parts is not read. A JavaScript regular
//! expression is recognised from the token before the `/`, so an unusual layout can still be read as a
//! division, and a string that then opens on that line is read as code. The word list is finite: a new
//! mechanism word is caught only once it is added to `WORDS`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Largest file the check reads. Over the cap is a failure, never a skip.
const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Where the exemption list lives, relative to the repository root (the `open/` directory).
const ALLOW_LIST: &str = "tools/xtask/user-wording.allow";

/// The two public pages that may use the sandbox word. Matched by their name at the root.
const PERMITTED_PAGES: &[&str] = &["SECURITY.md", "CHANGELOG.md"];

/// Directories skipped by name at every depth, so vendored and generated trees are not read. `.vitepress`
/// holds the git-ignored site build (`dist`), whose HTML is framework markup; the site's own sources in that
/// folder have a root of their own.
const SKIPPED_DIRS: &[&str] = &["vendor", "tests", "node_modules", "target", ".vitepress"];

const PYTHON_EXTS: &[(&str, Kind)] = &[("py", Kind::Python)];
const GUI_EXTS: &[(&str, Kind)] = &[
    ("js", Kind::Js),
    ("mjs", Kind::Js),
    ("jsx", Kind::Js),
    ("ts", Kind::Js),
    ("tsx", Kind::Js),
    ("html", Kind::Html),
    ("htm", Kind::Html),
];
const RUST_EXTS: &[(&str, Kind)] = &[("rs", Kind::Rust)];
const ROOT_PAGE_EXTS: &[(&str, Kind)] = &[("md", Kind::Text)];
const DOCS_PAGE_EXTS: &[(&str, Kind)] = &[
    ("md", Kind::Text),
    ("html", Kind::Text),
    ("txt", Kind::Text),
];
const NSIS_EXTS: &[(&str, Kind)] = &[("nsh", Kind::Nsis)];
const VITEPRESS_EXTS: &[(&str, Kind)] = &[("mjs", Kind::Js), ("js", Kind::Js)];
const CHECKER_ROOT_EXTS: &[(&str, Kind)] = &[("md", Kind::Text), ("py", Kind::Python)];
const CHECKER_SRC_EXTS: &[(&str, Kind)] = &[("py", Kind::Python), ("json", Kind::Data)];
const ISSUE_TEMPLATE_EXTS: &[(&str, Kind)] = &[
    ("md", Kind::Text),
    ("yml", Kind::Data),
    ("yaml", Kind::Data),
];
const DATA_EXTS: &[(&str, Kind)] = &[
    ("toml", Kind::Data),
    ("json", Kind::Data),
    ("jsonl", Kind::Data),
    ("yml", Kind::Data),
    ("yaml", Kind::Data),
];

const USER_MESSAGE: &str =
    "a user visible string names a mechanism word; reword it in plain words about the model or the file";
const PAGE_MESSAGE: &str =
    "a public page names a mechanism word; only SECURITY.md and CHANGELOG.md may name it";

/// Python logger methods whose string arguments are internal (the receiver must mention a logger).
const PYTHON_LOG_METHODS: &[&str] = &[
    "debug",
    "info",
    "warning",
    "warn",
    "error",
    "exception",
    "critical",
    "log",
];

/// Rust macros whose arguments are internal.
const RUST_LOG_MACROS: &[&str] = &["trace", "debug", "info", "warn", "error", "log"];

/// HTML attributes whose values a person reads.
const HTML_TEXT_ATTRIBUTES: &[&str] = &["title", "aria-label", "placeholder", "alt", "value"];

/// How a word in the list is matched. Matching is always case insensitive.
enum Form {
    /// Any word that starts with this stem (`sandbox` covers `sandboxed` and `sandboxes`).
    Prefix(&'static str),
    /// Exactly one of these words.
    Exact(&'static [&'static str]),
    /// Two words in a row, both matching.
    Phrase(&'static [&'static str]),
}

/// The mechanism words, defined once. A sprint that adds a mechanism adds its word here in the same change.
const WORDS: &[(&str, Form)] = &[
    ("sandbox", Form::Prefix("sandbox")),
    ("cage", Form::Exact(&["cage", "caged", "cages", "caging"])),
    ("jail", Form::Exact(&["jail", "jailed", "jailing"])),
    ("bubblewrap", Form::Exact(&["bubblewrap", "bubblewraps"])),
    ("bwrap", Form::Exact(&["bwrap"])),
    ("seccomp", Form::Exact(&["seccomp"])),
    ("namespace", Form::Exact(&["namespace", "namespaces"])),
    (
        "AppContainer",
        Form::Exact(&["appcontainer", "appcontainers"]),
    ),
    ("Seatbelt", Form::Exact(&["seatbelt"])),
    ("Landlock", Form::Exact(&["landlock"])),
    ("Job Object", Form::Phrase(&["job", "object"])),
    ("Job Object", Form::Phrase(&["job", "objects"])),
    ("chroot", Form::Exact(&["chroot", "chroots"])),
    ("gVisor", Form::Exact(&["gvisor"])),
    ("container", Form::Prefix("container")),
    ("isolat", Form::Prefix("isolat")),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Python,
    Js,
    Html,
    Rust,
    /// An NSIS installer script: the quoted strings, with `;` comments skipped.
    Nsis,
    /// A whole file read as text: the public pages. The check treats a hit here as a public page.
    Text,
    /// A whole file read as user visible text, such as a data file a person reads. Not a public page.
    Data,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub file: String,
    pub line: usize,
    /// The word as listed in `WORDS`. Empty for a file over the cap.
    pub term: &'static str,
    pub text: String,
    pub message: String,
    pub page: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exemption {
    pub file: String,
    pub contains: String,
    pub reason: String,
    pub entry_line: usize,
}

#[derive(Default)]
pub struct Report {
    pub scanned: Vec<String>,
    pub permitted: Vec<String>,
    pub test_only: Vec<String>,
    pub skipped: Vec<String>,
    pub violations: Vec<Finding>,
    pub allowed: Vec<(Finding, String)>,
    pub stale: Vec<String>,
}

/// Whether the check passes. Any violation or stale exemption fails it.
pub fn passes(report: &Report) -> bool {
    report.violations.is_empty() && report.stale.is_empty()
}

/// Appends every mechanism word found in `src[from..to]` to `out`, with its offset in `src`. Words are
/// the ASCII alphanumeric tokens, and a phrase matches across neighbouring tokens.
fn scan_words(src: &[u8], from: usize, to: usize, out: &mut Vec<(usize, &'static str)>) {
    let mut tokens: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut i = from;
    while i < to {
        if !src[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        while i < to && src[i].is_ascii_alphanumeric() {
            i += 1;
        }
        tokens.push((start, src[start..i].to_ascii_lowercase()));
    }
    for (index, (start, token)) in tokens.iter().enumerate() {
        for (term, form) in WORDS {
            let hit = match form {
                Form::Prefix(stem) => token.starts_with(stem.as_bytes()),
                Form::Exact(forms) => forms.iter().any(|f| f.as_bytes() == token.as_slice()),
                Form::Phrase(words) => words.iter().enumerate().all(|(k, w)| {
                    tokens
                        .get(index + k)
                        .is_some_and(|(_, t)| t.as_slice() == w.as_bytes())
                }),
            };
            if hit {
                out.push((*start, *term));
            }
        }
    }
}

/// The result of lexing one source file: where its string literals are, and its code with comments and
/// string contents blanked to spaces (newlines kept), so every offset is the same as in the source.
struct Lexed {
    strings: Vec<(usize, usize)>,
    code: Vec<u8>,
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn blank(code: &mut [u8], from: usize, to: usize) {
    for b in &mut code[from..to] {
        if *b != b'\n' {
            *b = b' ';
        }
    }
}

fn find_seq(src: &[u8], from: usize, pat: &[u8]) -> Option<usize> {
    if src.len() < pat.len() || from > src.len() - pat.len() {
        return None;
    }
    (from..=src.len() - pat.len()).find(|&p| &src[p..p + pat.len()] == pat)
}

fn find_ci(src: &[u8], from: usize, pat: &[u8]) -> Option<usize> {
    if src.len() < pat.len() || from > src.len() - pat.len() {
        return None;
    }
    (from..=src.len() - pat.len()).find(|&p| src[p..p + pat.len()].eq_ignore_ascii_case(pat))
}

/// The end (exclusive) of the quoted string that starts at `start`.
fn quoted_end(kind: Kind, src: &[u8], start: usize) -> usize {
    let n = src.len();
    let q = src[start];
    let triple =
        kind == Kind::Python && src.get(start + 1) == Some(&q) && src.get(start + 2) == Some(&q);
    let quote_len = if triple { 3 } else { 1 };
    let multiline = triple || q == b'`';
    let mut i = start + quote_len;
    while i < n {
        let d = src[i];
        if d == b'\\' && kind != Kind::Nsis {
            i += 2;
            continue;
        }
        if d == q && (!triple || (src.get(i + 1) == Some(&q) && src.get(i + 2) == Some(&q))) {
            return i + quote_len;
        }
        if d == b'\n' && !multiline {
            return i;
        }
        i += 1;
    }
    n
}

/// The end of a Rust raw string (`r"..."`, `r#"..."#`) that starts at `start`, or None if it is not one.
fn raw_string_end(src: &[u8], start: usize) -> Option<usize> {
    let n = src.len();
    let mut j = start + 1;
    let mut hashes = 0;
    while src.get(j) == Some(&b'#') {
        hashes += 1;
        j += 1;
    }
    if src.get(j) != Some(&b'"') {
        return None;
    }
    j += 1;
    while j < n {
        if src[j] == b'"' && (1..=hashes).all(|h| src.get(j + h) == Some(&b'#')) {
            return Some(j + 1 + hashes);
        }
        j += 1;
    }
    Some(n)
}

/// The end of a Rust char literal (`'x'`, `'\n'`, `'é'`) starting at `start`, or None for a lifetime.
fn char_literal_end(src: &[u8], start: usize) -> Option<usize> {
    if src.get(start + 1) == Some(&b'\\') {
        let limit = src.len().min(start + 12);
        return (start + 2..limit).find(|&k| src[k] == b'\'').map(|k| k + 1);
    }
    let lead = *src.get(start + 1)?;
    let width = match lead {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf7 => 4,
        _ => return None,
    };
    if lead == b'\'' || src.get(start + 1 + width) != Some(&b'\'') {
        return None;
    }
    Some(start + 2 + width)
}

fn lex(kind: Kind, src: &[u8]) -> Lexed {
    let n = src.len();
    let mut code = src.to_vec();
    let mut strings = Vec::new();
    let mut i = 0;
    while i < n {
        let c = src[i];
        let next = src.get(i + 1).copied().unwrap_or(0);
        let line_comment = match kind {
            Kind::Python => c == b'#',
            Kind::Nsis => c == b';',
            _ => c == b'/' && next == b'/',
        };
        if line_comment {
            let end = src[i..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(n, |p| i + p);
            blank(&mut code, i, end);
            i = end;
            continue;
        }
        if !matches!(kind, Kind::Python | Kind::Nsis) && c == b'/' && next == b'*' {
            let end = find_seq(src, i + 2, b"*/").map_or(n, |e| e + 2);
            blank(&mut code, i, end);
            i = end;
            continue;
        }
        if kind == Kind::Js && c == b'/' && regex_allowed(src, i) {
            if let Some(end) = regex_end(src, i) {
                blank(&mut code, i, end);
                i = end;
                continue;
            }
        }
        if kind == Kind::Rust && c == b'r' && (i == 0 || !is_ident(src[i - 1])) {
            if let Some(end) = raw_string_end(src, i) {
                strings.push((i, end));
                blank(&mut code, i, end);
                i = end;
                continue;
            }
        }
        if kind == Kind::Rust && c == b'\'' {
            match char_literal_end(src, i) {
                Some(end) => {
                    blank(&mut code, i, end);
                    i = end;
                }
                None => i += 1,
            }
            continue;
        }
        let is_quote = c == b'"'
            || (c == b'\'' && !matches!(kind, Kind::Rust | Kind::Nsis))
            || (c == b'`' && kind == Kind::Js);
        if is_quote {
            let end = quoted_end(kind, src, i);
            strings.push((i, end));
            blank(&mut code, i, end);
            i = end;
            continue;
        }
        i += 1;
    }
    Lexed { strings, code }
}

/// The offset of the bracket that closes the one at `open`, or None when nothing closes it.
fn close_of(code: &[u8], open: usize) -> Option<usize> {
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

/// The argument spans of Python logger calls, as (open bracket, close bracket).
fn python_log_spans(code: &[u8]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    for dot in 0..code.len() {
        if code[dot] != b'.' {
            continue;
        }
        for method in PYTHON_LOG_METHODS {
            let open = dot + 1 + method.len();
            if !code[dot + 1..].starts_with(method.as_bytes()) || code.get(open) != Some(&b'(') {
                continue;
            }
            let mut start = dot;
            while start > 0 && is_ident(code[start - 1]) {
                start -= 1;
            }
            let receiver = code[start..dot].to_ascii_lowercase();
            if receiver.windows(3).any(|w| w.eq_ignore_ascii_case(b"log")) {
                if let Some(close) = close_of(code, open) {
                    spans.push((open, close));
                }
            }
        }
    }
    spans
}

/// The argument spans of Rust log macros, as (open bracket, close bracket).
fn rust_log_spans(code: &[u8]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    for start in 0..code.len() {
        if start > 0 && is_ident(code[start - 1]) {
            continue;
        }
        for name in RUST_LOG_MACROS {
            let bang = start + name.len();
            if !code[start..].starts_with(name.as_bytes())
                || code.get(bang) != Some(&b'!')
                || code.get(bang + 1) != Some(&b'(')
            {
                continue;
            }
            if let Some(close) = close_of(code, bang + 1) {
                spans.push((bang + 1, close));
            }
        }
    }
    spans
}

/// The bodies of the items under `#[cfg(test)]`, as (open brace, close brace). The item is the first `{` or `;`
/// after the attribute: an item with no body (`#[cfg(test)] mod tests;`, a `use`, a `const` with an array type)
/// has no span and is read as usual, which is the safe direction.
fn rust_test_spans(code: &[u8]) -> Vec<(usize, usize)> {
    const ATTRIBUTE: &[u8] = b"#[cfg(test)]";
    let mut spans = Vec::new();
    let mut from = 0;
    while let Some(at) = find_seq(code, from, ATTRIBUTE) {
        from = at + ATTRIBUTE.len();
        let Some(next) = (from..code.len()).find(|&k| code[k] == b'{' || code[k] == b';') else {
            break;
        };
        if code[next] == b'{' {
            if let Some(close) = close_of(code, next) {
                spans.push((next, close));
            }
        }
    }
    spans
}

/// The offset where the line holding `pos` begins.
fn line_start_of(src: &[u8], pos: usize) -> usize {
    src[..pos]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |p| p + 1)
}

/// A Python string that is a docstring: the first statement of a module, or of a `def` or `class` body.
/// The header is the nearest line above the string that is indented less than the string is, so a
/// signature spread over several lines still counts. A string after a colon in a dict, or under an `if`,
/// is not a docstring, and it is read.
fn is_docstring(code: &[u8], src: &[u8], start: usize) -> bool {
    let Some(colon) = (0..start).rev().find(|&k| !code[k].is_ascii_whitespace()) else {
        return true;
    };
    if code[colon] != b':' {
        return false;
    }
    let line_start = line_start_of(src, start);
    if !src[line_start..start]
        .iter()
        .all(|b| b.is_ascii_whitespace())
    {
        return false;
    }
    let body_indent = start - line_start;
    let mut window_from = line_start_of(src, colon);
    for _ in 0..60 {
        if window_from == 0 {
            break;
        }
        window_from = line_start_of(src, window_from - 1);
    }
    let window = String::from_utf8_lossy(&src[window_from..colon]).into_owned();
    for line in window.lines().rev() {
        if line.trim().is_empty() {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if indent < body_indent {
            return starts_definition(line.trim());
        }
    }
    false
}

fn starts_definition(line: &str) -> bool {
    line.starts_with("def ") || line.starts_with("async def ") || line.starts_with("class ")
}

/// True when a `/` at `at` starts a JavaScript regular expression rather than a division. The rule reads
/// the previous token: an operator or an opening bracket, or a keyword such as `return`, means a regex.
fn regex_allowed(src: &[u8], at: usize) -> bool {
    let Some(p) = (0..at).rev().find(|&k| !src[k].is_ascii_whitespace()) else {
        return true;
    };
    let b = src[p];
    if b"(,=:[!&|?{};+-*%<>~^".contains(&b) {
        return true;
    }
    if is_ident(b) {
        let mut s = p;
        while s > 0 && is_ident(src[s - 1]) {
            s -= 1;
        }
        return matches!(
            &src[s..=p],
            b"return"
                | b"typeof"
                | b"case"
                | b"do"
                | b"else"
                | b"in"
                | b"of"
                | b"void"
                | b"delete"
                | b"throw"
                | b"new"
                | b"yield"
                | b"await"
        );
    }
    false
}

/// The end (exclusive) of the regular expression literal that starts at `at`, or None when the line ends
/// before it closes, in which case the `/` is read as a division.
fn regex_end(src: &[u8], at: usize) -> Option<usize> {
    let n = src.len();
    let mut j = at + 1;
    let mut in_class = false;
    while j < n {
        match src[j] {
            b'\n' => return None,
            b'\\' => {
                j += 2;
                continue;
            }
            b'[' => in_class = true,
            b']' => in_class = false,
            b'/' if !in_class => {
                j += 1;
                while j < n && is_ident(src[j]) {
                    j += 1;
                }
                return Some(j);
            }
            _ => {}
        }
        j += 1;
    }
    None
}

/// The text nodes and listed attribute values of an HTML file, as absolute spans. A `<script>` body is
/// read as JavaScript, so its string literals are spans too. A `<style>` body is not read.
fn html_spans(src: &[u8]) -> Vec<(usize, usize)> {
    let n = src.len();
    let mut spans = Vec::new();
    let mut i = 0;
    while i < n {
        if src[i] != b'<' {
            let start = i;
            while i < n && src[i] != b'<' {
                i += 1;
            }
            spans.push((start, i));
            continue;
        }
        if src[i..].starts_with(b"<!--") {
            i = find_seq(src, i + 4, b"-->").map_or(n, |e| e + 3);
            continue;
        }
        let name_start = i + 1;
        let mut j = name_start;
        while j < n && (src[j].is_ascii_alphanumeric() || src[j] == b'-' || src[j] == b'!') {
            j += 1;
        }
        if j == name_start {
            i += 1;
            continue;
        }
        let name = src[name_start..j].to_ascii_lowercase();
        loop {
            while j < n && src[j].is_ascii_whitespace() {
                j += 1;
            }
            if j >= n {
                break;
            }
            if src[j] == b'>' {
                j += 1;
                break;
            }
            if src[j] == b'/' {
                j += 1;
                continue;
            }
            let attr_start = j;
            while j < n && !src[j].is_ascii_whitespace() && !matches!(src[j], b'=' | b'>' | b'/') {
                j += 1;
            }
            if j == attr_start {
                j += 1;
                continue;
            }
            let attr = src[attr_start..j].to_ascii_lowercase();
            let mut k = j;
            while k < n && src[k].is_ascii_whitespace() {
                k += 1;
            }
            if k >= n || src[k] != b'=' {
                continue;
            }
            k += 1;
            while k < n && src[k].is_ascii_whitespace() {
                k += 1;
            }
            let (value_start, value_end, after) = if k < n && (src[k] == b'"' || src[k] == b'\'') {
                let quote = src[k];
                let end = src[k + 1..]
                    .iter()
                    .position(|&b| b == quote)
                    .map_or(n, |p| k + 1 + p);
                (k + 1, end, (end + 1).min(n))
            } else {
                let mut e = k;
                while e < n && !src[e].is_ascii_whitespace() && src[e] != b'>' {
                    e += 1;
                }
                (k, e, e)
            };
            if HTML_TEXT_ATTRIBUTES
                .iter()
                .any(|listed| listed.as_bytes() == attr.as_slice())
            {
                spans.push((value_start, value_end));
            }
            j = after;
        }
        if name.as_slice() == &b"script"[..] {
            let body_end = find_ci(src, j, b"</script").unwrap_or(n);
            for (s, e) in lex(Kind::Js, &src[j..body_end]).strings {
                spans.push((j + s, j + e));
            }
            i = body_end;
            continue;
        }
        if name.as_slice() == &b"style"[..] {
            i = find_ci(src, j, b"</style").unwrap_or(n);
            continue;
        }
        i = j;
    }
    spans
}

fn line_starts(src: &[u8]) -> Vec<usize> {
    let mut starts = vec![0];
    starts.extend(
        src.iter()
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

/// Every mechanism word in the user visible text of one file, as findings. `file` is the name the
/// exemption list refers to. Findings come out in source order.
pub fn scan_text(kind: Kind, file: &str, src: &[u8]) -> Vec<Finding> {
    let mut hits: Vec<(usize, &'static str)> = Vec::new();
    match kind {
        Kind::Python => {
            let lexed = lex(Kind::Python, src);
            let logs = python_log_spans(&lexed.code);
            for &(start, end) in &lexed.strings {
                if logs
                    .iter()
                    .any(|&(open, close)| start > open && start < close)
                {
                    continue;
                }
                if is_docstring(&lexed.code, src, start) {
                    continue;
                }
                scan_words(src, start, end, &mut hits);
            }
        }
        Kind::Js => {
            for (start, end) in lex(Kind::Js, src).strings {
                scan_words(src, start, end, &mut hits);
            }
        }
        Kind::Rust => {
            let lexed = lex(Kind::Rust, src);
            let logs = rust_log_spans(&lexed.code);
            let tests = rust_test_spans(&lexed.code);
            for &(start, end) in &lexed.strings {
                if logs
                    .iter()
                    .chain(tests.iter())
                    .any(|&(open, close)| start > open && start < close)
                {
                    continue;
                }
                scan_words(src, start, end, &mut hits);
            }
        }
        Kind::Html => {
            for (start, end) in html_spans(src) {
                scan_words(src, start, end, &mut hits);
            }
        }
        Kind::Nsis => {
            for (start, end) in lex(Kind::Nsis, src).strings {
                scan_words(src, start, end, &mut hits);
            }
        }
        Kind::Text | Kind::Data => scan_words(src, 0, src.len(), &mut hits),
    }
    hits.sort_by_key(|(offset, _)| *offset);
    let starts = line_starts(src);
    let page = kind == Kind::Text;
    hits.into_iter()
        .map(|(offset, term)| {
            let line = line_of(&starts, offset);
            let line_start = starts[line - 1];
            let line_end = src[line_start..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(src.len(), |p| line_start + p);
            Finding {
                file: file.to_string(),
                line,
                term,
                text: String::from_utf8_lossy(&src[line_start..line_end])
                    .trim()
                    .to_string(),
                message: if page {
                    PAGE_MESSAGE.to_string()
                } else {
                    USER_MESSAGE.to_string()
                },
                page,
            }
        })
        .collect()
}

/// Parses the exemption list. A malformed line is an error, never a skipped line: a skipped line would be
/// an exception nobody meant to grant.
pub fn parse_exemptions(text: &str) -> Result<Vec<Exemption>, String> {
    let mut out = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let entry_line = index + 1;
        let parts: Vec<&str> = line.splitn(3, '|').map(str::trim).collect();
        let [file, contains, reason] = parts.as_slice() else {
            return Err(format!(
                "{ALLOW_LIST}:{entry_line} must be `path | text | reason` with three fields"
            ));
        };
        if file.is_empty() || contains.is_empty() {
            return Err(format!(
                "{ALLOW_LIST}:{entry_line} has an empty path or match text"
            ));
        }
        if reason.is_empty() {
            return Err(format!(
                "{ALLOW_LIST}:{entry_line} has no reason; every exemption needs one"
            ));
        }
        out.push(Exemption {
            file: file.to_string(),
            contains: contains.to_string(),
            reason: reason.to_string(),
            entry_line,
        });
    }
    Ok(out)
}

/// One tree the check reads. `display` is how its files are named in findings (empty for the repository
/// root itself). `required` trees must exist; the others are reported as skipped when absent.
struct Root {
    display: String,
    dir: PathBuf,
    exts: &'static [(&'static str, Kind)],
    recursive: bool,
    required: bool,
}

struct Source {
    name: String,
    path: PathBuf,
    kind: Kind,
    test_only: bool,
}

/// True for a Python file that pytest collects as a test module. Such a file is never shown to a person.
/// Rust test code is not matched by name: it is found by its `#[cfg(test)]` attribute instead (see `rust_test_spans`).
fn is_test_file(kind: Kind, file_name: &str) -> bool {
    kind == Kind::Python
        && file_name.ends_with(".py")
        && (file_name.starts_with("test_") || file_name.ends_with("_test.py"))
}

fn root_at(
    display: &str,
    dir: PathBuf,
    exts: &'static [(&'static str, Kind)],
    recursive: bool,
    required: bool,
) -> Root {
    Root {
        display: display.to_string(),
        dir,
        exts,
        recursive,
        required,
    }
}

fn roots(root: &Path) -> Vec<Root> {
    let workbench = root.join("..").join("workbench").join("src");
    let package = workbench.join("senbonzakura_workbench").join("core");
    let desktop = root.join("..").join("desktop");
    vec![
        root_at("src", root.join("src"), PYTHON_EXTS, true, true),
        root_at("../workbench/src", workbench, PYTHON_EXTS, true, false),
        root_at(
            "../workbench/src/senbonzakura_workbench/core/ui",
            package.join("ui"),
            GUI_EXTS,
            true,
            false,
        ),
        root_at(
            "../workbench/src/senbonzakura_workbench/core/static",
            package.join("static"),
            GUI_EXTS,
            true,
            false,
        ),
        root_at("../desktop/ui", desktop.join("ui"), GUI_EXTS, true, false),
        root_at(
            "../desktop/src-tauri/resources",
            desktop.join("src-tauri").join("resources"),
            GUI_EXTS,
            true,
            false,
        ),
        root_at(
            "../desktop/src-tauri/src",
            desktop.join("src-tauri").join("src"),
            RUST_EXTS,
            true,
            false,
        ),
        root_at("", root.to_path_buf(), ROOT_PAGE_EXTS, false, true),
        root_at("docs", root.join("docs"), DOCS_PAGE_EXTS, true, false),
        root_at(
            "evidence",
            root.join("evidence"),
            ROOT_PAGE_EXTS,
            true,
            false,
        ),
        root_at("examples", root.join("examples"), DATA_EXTS, true, false),
        root_at("recipes", root.join("recipes"), PYTHON_EXTS, false, false),
        root_at(
            "checker",
            root.join("checker"),
            CHECKER_ROOT_EXTS,
            false,
            false,
        ),
        root_at(
            "checker/src",
            root.join("checker").join("src"),
            CHECKER_SRC_EXTS,
            true,
            false,
        ),
        root_at(
            ".github/ISSUE_TEMPLATE",
            root.join(".github").join("ISSUE_TEMPLATE"),
            ISSUE_TEMPLATE_EXTS,
            false,
            false,
        ),
        root_at(
            "docs/.vitepress",
            root.join("docs").join(".vitepress"),
            VITEPRESS_EXTS,
            false,
            false,
        ),
        root_at(
            "docs/.vitepress/theme",
            root.join("docs").join(".vitepress").join("theme"),
            VITEPRESS_EXTS,
            true,
            false,
        ),
        root_at(
            "../desktop/release",
            desktop.join("release"),
            ROOT_PAGE_EXTS,
            false,
            false,
        ),
        root_at(
            "../desktop/src-tauri/windows",
            desktop.join("src-tauri").join("windows"),
            NSIS_EXTS,
            false,
            false,
        ),
    ]
}

/// Source files under `dir`, sorted so the report is the same on every run. Symbolic links are not
/// followed. A name that is not UTF-8 fails the check rather than being guessed at.
fn discover(spec: &Root, dir: &Path, out: &mut Vec<Source>) -> Result<(), String> {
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
        let file_type = fs::symlink_metadata(&path)
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
            .file_type();
        if file_type.is_symlink() {
            continue;
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("{} has a name that is not UTF-8", path.display()))?;
        if file_type.is_dir() {
            if spec.recursive && !SKIPPED_DIRS.contains(&file_name) {
                discover(spec, &path, out)?;
            }
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        let kind = path
            .extension()
            .and_then(|e| e.to_str())
            .and_then(|ext| spec.exts.iter().find(|(e, _)| *e == ext).map(|(_, k)| *k));
        let Some(kind) = kind else { continue };
        let relative = path
            .strip_prefix(&spec.dir)
            .map_err(|e| format!("{} is outside {}: {e}", path.display(), spec.dir.display()))?
            .to_string_lossy()
            .replace('\\', "/");
        let name = if spec.display.is_empty() {
            relative
        } else {
            format!("{}/{relative}", spec.display)
        };
        let test_only = is_test_file(kind, file_name);
        out.push(Source {
            name,
            path,
            kind,
            test_only,
        });
    }
    Ok(())
}

/// True when an exemption's file lives in a tree this checkout does not have. Such an entry cannot be
/// matched either way, so it must not be called stale.
fn is_skipped(file: &str, skipped_labels: &[String]) -> bool {
    skipped_labels
        .iter()
        .any(|label| !label.is_empty() && file.starts_with(&format!("{label}/")))
}

/// Checks every file under the scan roots against the exemption list at `root/ALLOW_LIST`.
///
/// Fails, rather than passing, when no file is found: a check that reads nothing and reports success is
/// the failure this exists to prevent.
pub fn scan(root: &Path) -> Result<Report, String> {
    let allow_path = root.join(ALLOW_LIST);
    let allow_text = fs::read_to_string(&allow_path).map_err(|e| {
        format!(
            "cannot read the exemption list {}: {e}",
            allow_path.display()
        )
    })?;
    let exemptions = parse_exemptions(&allow_text)?;

    let mut report = Report::default();
    let mut skipped_labels: Vec<String> = Vec::new();
    let mut sources: Vec<(Source, bool)> = Vec::new();
    for spec in roots(root) {
        if !spec.dir.is_dir() {
            if spec.required {
                return Err(format!(
                    "found no Python source under {}; run from the repository root or pass --root",
                    spec.dir.display()
                ));
            }
            report.skipped.push(format!(
                "{} is not checked out at {}, so it was not read",
                spec.display,
                spec.dir.display()
            ));
            skipped_labels.push(spec.display.clone());
            continue;
        }
        let mut found = Vec::new();
        discover(&spec, &spec.dir, &mut found)?;
        let permitted_root = spec.display.is_empty();
        sources.extend(found.into_iter().map(|source| {
            let permitted = permitted_root && PERMITTED_PAGES.contains(&source.name.as_str());
            (source, permitted)
        }));
    }
    if sources.is_empty() {
        return Err(format!(
            "found no files to check under {}; run from the repository root",
            root.display()
        ));
    }

    let mut used = vec![false; exemptions.len()];
    for (source, permitted) in sources {
        if source.test_only {
            report.test_only.push(source.name);
            continue;
        }
        if permitted {
            report.permitted.push(source.name);
            continue;
        }
        let size = fs::metadata(&source.path)
            .map_err(|e| format!("cannot stat {}: {e}", source.path.display()))?
            .len();
        if size > MAX_FILE_BYTES {
            report.violations.push(Finding {
                file: source.name.clone(),
                line: 1,
                term: "",
                text: String::new(),
                message: format!(
                    "{size} bytes, over the {MAX_FILE_BYTES} byte limit the check reads"
                ),
                page: false,
            });
            report.scanned.push(source.name);
            continue;
        }
        let bytes = fs::read(&source.path)
            .map_err(|e| format!("cannot read {}: {e}", source.path.display()))?;
        if std::str::from_utf8(&bytes).is_err() {
            return Err(format!(
                "{} is not UTF-8 text, so it cannot be checked",
                source.name
            ));
        }
        for finding in scan_text(source.kind, &source.name, &bytes) {
            let matched = exemptions
                .iter()
                .position(|e| e.file == finding.file && finding.text.contains(&e.contains));
            match matched {
                Some(index) => {
                    used[index] = true;
                    let reason = exemptions[index].reason.clone();
                    report.allowed.push((finding, reason));
                }
                None => report.violations.push(finding),
            }
        }
        report.scanned.push(source.name);
    }
    for (exemption, was_used) in exemptions.iter().zip(used) {
        if !was_used && !is_skipped(&exemption.file, &skipped_labels) {
            report.stale.push(format!(
                "{ALLOW_LIST}:{} matches no finding in {} (`{}`); delete the entry",
                exemption.entry_line, exemption.file, exemption.contains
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
        _ => Err("usage: check-user-wording [--root <dir>]".to_string()),
    }
}

fn print_finding(label: &str, finding: &Finding) {
    if finding.term.is_empty() {
        println!(
            "{label} {} [file-over-cap] {}",
            finding.file, finding.message
        );
    } else {
        println!(
            "{label} {}:{} [{}] {}",
            finding.file, finding.line, finding.term, finding.message
        );
        if !finding.text.is_empty() {
            println!("  {}", finding.text);
        }
    }
}

fn print_report(report: &Report) {
    println!("checked {} files:", report.scanned.len());
    for name in &report.scanned {
        println!("  {name}");
    }
    for name in &report.permitted {
        println!("permitted public page (Q-422 item 4): {name}");
    }
    for name in &report.test_only {
        println!("test file, not read: {name}");
    }
    for line in &report.skipped {
        println!("SKIPPED {line}");
    }
    for (finding, reason) in &report.allowed {
        println!(
            "exempt {}:{} [{}] {}",
            finding.file, finding.line, finding.term, reason
        );
    }
    for finding in &report.violations {
        print_finding("VIOLATION", finding);
    }
    for line in &report.stale {
        println!("STALE {line}");
    }
    println!(
        "{} files, {} hits, {} exempt, {} violations, {} stale exemptions",
        report.scanned.len(),
        report.allowed.len()
            + report
                .violations
                .iter()
                .filter(|f| !f.term.is_empty())
                .count(),
        report.allowed.len(),
        report.violations.len(),
        report.stale.len()
    );
}

pub fn run(args: &[String]) -> ExitCode {
    let root = match parse_root(args) {
        Ok(root) => root,
        Err(e) => {
            eprintln!("check-user-wording: {e}");
            return ExitCode::from(2);
        }
    };
    let report = match scan(&root) {
        Ok(report) => report,
        Err(e) => {
            eprintln!("check-user-wording: {e}");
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

    fn terms(kind: Kind, src: &str) -> Vec<&'static str> {
        scan_text(kind, "t", src.as_bytes())
            .into_iter()
            .map(|f| f.term)
            .collect()
    }

    fn scratch(name: &str) -> PathBuf {
        let parent =
            std::env::temp_dir().join(format!("xtask-wording-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&parent);
        let root = parent.join("open");
        fs::create_dir_all(root.join("src")).expect("scratch dir");
        fs::create_dir_all(root.join("tools/xtask")).expect("scratch dir");
        root
    }

    fn cleanup(root: &Path) {
        if let Some(parent) = root.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn scanner_flags_mechanism_word_in_user_string() {
        assert_eq!(
            terms(Kind::Python, "msg = 'The sandbox failed'\n"),
            vec!["sandbox"]
        );
        assert_eq!(
            terms(Kind::Python, "raise ValueError(\"bwrap is missing\")\n"),
            vec!["bwrap"]
        );
        assert_eq!(
            terms(Kind::Python, "path = 'logs/sandbox.log'\n"),
            vec!["sandbox"]
        );
        assert!(terms(Kind::Python, "msg = 'The model runs its own code'\n").is_empty());
    }

    #[test]
    fn scanner_ignores_comments_and_docstrings() {
        let python = "\"\"\"Runs in a sandbox.\"\"\"\n# the sandbox runs here\ndef f():\n    \"\"\"Starts the sandbox.\"\"\"\n    return 1\n";
        assert!(terms(Kind::Python, python).is_empty());
        assert!(terms(Kind::Js, "// sandbox\n/* jail */\nconst x = 1;\n").is_empty());
        assert!(terms(Kind::Rust, "// sandbox\n/// the sandbox\nfn f() {}\n").is_empty());
        assert_eq!(
            terms(Kind::Python, "d = {'k':\n 'sandbox'}\n"),
            vec!["sandbox"]
        );
        let multiline_def = "def spec_for(a, *,\n             b=None):\n    \"\"\"Uses the sandbox.\"\"\"\n    return a\n";
        assert!(terms(Kind::Python, multiline_def).is_empty());
        assert_eq!(
            terms(Kind::Python, "if x:\n    'sandbox'\n"),
            vec!["sandbox"]
        );
        assert!(terms(Kind::Js, "const r = /'/; const q = 1 / 2; // sandbox\n").is_empty());
        assert_eq!(
            terms(Kind::Js, "const r = /'/; const m = 'sandbox';\n"),
            vec!["sandbox"]
        );
    }

    #[test]
    fn scanner_ignores_logger_calls() {
        let python = "log.info('sandbox %s', x)\nlogger.warning(\"cage\")\nlogging.debug('bwrap')\nself._log.error('seccomp')\n";
        assert!(terms(Kind::Python, python).is_empty());
        assert_eq!(terms(Kind::Python, "print('sandbox')\n"), vec!["sandbox"]);
        assert!(terms(
            Kind::Rust,
            "info!(\"sandbox {}\", x);\nlog::warn!(\"bwrap\");\n"
        )
        .is_empty());
        assert_eq!(terms(Kind::Rust, "let s = \"sandbox\";\n"), vec!["sandbox"]);
    }

    #[test]
    fn scanner_matches_word_forms_case_insensitively() {
        assert_eq!(terms(Kind::Python, "x = 'Sandboxed'\n"), vec!["sandbox"]);
        assert_eq!(terms(Kind::Python, "x = 'SANDBOXING'\n"), vec!["sandbox"]);
        assert_eq!(terms(Kind::Python, "x = 'it was CAGED'\n"), vec!["cage"]);
        assert_eq!(
            terms(Kind::Python, "x = 'AppContainer'\n"),
            vec!["AppContainer"]
        );
        assert_eq!(
            terms(Kind::Python, "x = 'a Job Object'\n"),
            vec!["Job Object"]
        );
        assert_eq!(terms(Kind::Python, "x = 'isolation'\n"), vec!["isolat"]);
        assert_eq!(
            terms(Kind::Python, "x = 'xml namespaces'\n"),
            vec!["namespace"]
        );
        assert_eq!(terms(Kind::Python, "x = 'sandbox_path'\n"), vec!["sandbox"]);
        assert!(terms(Kind::Python, "x = 'jailbreak'\n").is_empty());
        assert!(terms(Kind::Python, "x = 'jailbreaking'\n").is_empty());
        assert_eq!(terms(Kind::Python, "x = 'it is jailed'\n"), vec!["jail"]);
        assert_eq!(terms(Kind::Python, "x = 'jailing'\n"), vec!["jail"]);
        assert!(terms(Kind::Python, "x = 'cagey'\n").is_empty());
    }

    #[test]
    fn scanner_reads_html_text_and_attribute_values() {
        assert_eq!(
            terms(Kind::Html, "<p>Your sandbox is ready</p>"),
            vec!["sandbox"]
        );
        assert_eq!(
            terms(Kind::Html, "<button title=\"Bubblewrap check\">ok</button>"),
            vec!["bubblewrap"]
        );
        assert_eq!(
            terms(Kind::Html, "<input placeholder='seccomp'>"),
            vec!["seccomp"]
        );
        assert_eq!(
            terms(Kind::Html, "<img alt=\"namespace\">"),
            vec!["namespace"]
        );
        assert_eq!(
            terms(Kind::Html, "<input aria-label='chroot'>"),
            vec!["chroot"]
        );
        assert_eq!(terms(Kind::Html, "<input value=gVisor>"), vec!["gVisor"]);
        assert!(terms(Kind::Html, "<div class=\"sandbox-badge\"></div>").is_empty());
        assert!(terms(Kind::Html, "<!-- sandbox -->").is_empty());
        assert!(terms(Kind::Html, "<style>.sandbox { color: red; }</style>").is_empty());
        assert_eq!(
            terms(Kind::Html, "<script>const m = 'landlock';</script>"),
            vec!["Landlock"]
        );
    }

    #[test]
    fn scanner_reads_desktop_and_bundle_strings() {
        assert_eq!(
            terms(Kind::Js, "const s = `sandbox ${x}`;\n"),
            vec!["sandbox"]
        );
        assert_eq!(
            terms(Kind::Js, "export const t = 'container';\n"),
            vec!["container"]
        );
        assert_eq!(
            terms(Kind::Js, "const s = \"it's a sandbox\";\n"),
            vec!["sandbox"]
        );
        assert_eq!(terms(Kind::Rust, "let m = \"cage\";\n"), vec!["cage"]);
        assert_eq!(
            terms(Kind::Rust, "let m = r#\"sandbox\"#;\n"),
            vec!["sandbox"]
        );
        assert!(terms(Kind::Rust, "fn f<'a>(x: &'a str) -> &'a str { x }\n").is_empty());
        assert_eq!(
            terms(Kind::Rust, "let c = '\\n'; let m = \"jail\";\n"),
            vec!["jail"]
        );
    }

    #[test]
    fn scanner_reads_installer_strings_and_data_files() {
        let comment = "; the sandbox is named in this comment\n";
        let line = "LangString a ${LANG_ENGLISH} \"Installing the sandbox\"\n";
        assert_eq!(
            terms(Kind::Nsis, &format!("{comment}{line}")),
            vec!["sandbox"]
        );
        assert!(terms(
            Kind::Nsis,
            "; sandbox\nLangString a ${LANG_ENGLISH} \"Installing\"\n"
        )
        .is_empty());
        let backslash = "LangString a ${LANG_ENGLISH} \"$INSTDIR\\\"\nLangString b ${LANG_ENGLISH} \"sandbox\"\n";
        assert_eq!(terms(Kind::Nsis, backslash), vec!["sandbox"]);
        assert_eq!(
            terms(Kind::Data, "{\"title\": \"A sandbox\"}\n"),
            vec!["sandbox"]
        );
        assert_eq!(
            terms(Kind::Data, "# the sandbox\nkey = 1\n"),
            vec!["sandbox"]
        );
        assert!(terms(Kind::Data, "{\"title\": \"Model\"}\n").is_empty());
        assert!(scan_text(Kind::Text, "t", b"sandbox")
            .iter()
            .all(|f| f.page));
        assert!(scan_text(Kind::Data, "t", b"sandbox")
            .iter()
            .all(|f| !f.page));
    }

    #[test]
    fn scanner_skips_rust_test_modules_but_not_real_code() {
        let module = "pub fn label() -> &'static str { \"sandbox\" }\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn lists() {\n        for word in [\"sandbox\", \"jail\"] {\n            let _ = word;\n        }\n    }\n}\n";
        assert_eq!(terms(Kind::Rust, module), vec!["sandbox"]);
        let test_fn = "#[cfg(test)]\nfn fixture() -> &'static str { \"cage\" }\nconst SHIPPED: &str = \"cage\";\n";
        assert_eq!(terms(Kind::Rust, test_fn), vec!["cage"]);
        let no_body = "#[cfg(test)]\nmod tests;\nconst SHIPPED: &str = \"jail\";\n";
        assert_eq!(terms(Kind::Rust, no_body), vec!["jail"]);
        let after_module = "#[cfg(test)]\nmod tests { fn t() { let _ = \"seccomp\"; } }\nfn shipped() -> &'static str { \"seccomp\" }\n";
        assert_eq!(terms(Kind::Rust, after_module), vec!["seccomp"]);
    }

    #[test]
    fn python_test_files_are_recognised_by_pytest_names() {
        assert!(is_test_file(Kind::Python, "test_guard.py"));
        assert!(is_test_file(Kind::Python, "guard_test.py"));
        assert!(!is_test_file(Kind::Python, "testing.py"));
        assert!(!is_test_file(Kind::Python, "contest.py"));
        assert!(!is_test_file(Kind::Rust, "tests.rs"));
    }

    #[test]
    fn python_test_file_is_listed_not_read() {
        let root = scratch("testfile");
        fs::write(root.join("src/test_guard.py"), "x = 'sandbox'\n").expect("write");
        fs::write(root.join("src/ok.py"), "x = 1\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan(&root).expect("scan runs");
        assert!(report.violations.is_empty());
        assert!(report.test_only.contains(&"src/test_guard.py".to_string()));
        assert!(report.scanned.contains(&"src/ok.py".to_string()));
        cleanup(&root);
    }

    #[test]
    fn seen_roots_are_read_on_the_real_tree() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let report = scan(&root).expect("the check runs over the repository");
        for name in [
            "checker/README.md",
            "checker/pre-commit-entry.py",
            "checker/src/senbonzakura_check/measurement.py",
            ".github/ISSUE_TEMPLATE/config.yml",
            "evidence/README.md",
            "examples/probes/arithmetic-demo/probe.toml",
            "recipes/apply_recipe.py",
            "docs/.vitepress/config.mjs",
            "docs/.vitepress/theme/index.js",
        ] {
            assert!(
                report.scanned.iter().any(|s| s == name),
                "{name} is not read by the check"
            );
        }
        assert!(
            !report
                .scanned
                .iter()
                .any(|s| s.contains(".vitepress/dist/")),
            "the generated site build must not be read"
        );
    }

    #[test]
    fn exemption_without_reason_fails() {
        assert!(parse_exemptions("src/a.py | sandbox |\n").is_err());
        assert!(parse_exemptions("src/a.py | sandbox\n").is_err());
        assert!(parse_exemptions("src/a.py |  | a reason\n").is_err());
        assert!(parse_exemptions(" | sandbox | a reason\n").is_err());
        let ok = parse_exemptions("# note\n\nsrc/a.py | sandbox | the name of a test double\n")
            .expect("parses");
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0].contains, "sandbox");
        assert_eq!(ok[0].reason, "the name of a test double");
    }

    #[test]
    fn stale_exemption_fails() {
        let root = scratch("stale");
        fs::write(
            root.join("src/ok.py"),
            "x = 'The model runs its own code'\n",
        )
        .expect("write");
        fs::write(
            root.join(ALLOW_LIST),
            "src/ok.py | sandbox | used to be here\n",
        )
        .expect("write");
        let report = scan(&root).expect("scan runs");
        assert_eq!(report.stale.len(), 1);
        assert!(!passes(&report));
        cleanup(&root);
    }

    #[test]
    fn file_over_cap_fails_the_check() {
        let root = scratch("cap");
        let big = fs::File::create(root.join("src/big.py")).expect("create");
        big.set_len(MAX_FILE_BYTES + 1).expect("size");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan(&root).expect("scan runs");
        assert_eq!(report.violations.len(), 1);
        assert_eq!(report.violations[0].term, "");
        assert!(!passes(&report));
        cleanup(&root);
    }

    #[test]
    fn gui_strings_get_no_page_exception() {
        let root = scratch("gui");
        let desktop = root
            .parent()
            .map(|p| p.join("desktop").join("ui"))
            .expect("parent");
        fs::create_dir_all(&desktop).expect("dir");
        fs::write(desktop.join("app.js"), "const s = 'sandbox';\n").expect("write");
        fs::write(root.join("src/ok.py"), "x = 1\n").expect("write");
        fs::write(root.join("SECURITY.md"), "The sandbox is described here.\n").expect("write");
        fs::write(root.join(ALLOW_LIST), "").expect("write");
        let report = scan(&root).expect("scan runs");
        assert!(report
            .violations
            .iter()
            .any(|f| f.file == "../desktop/ui/app.js" && f.term == "sandbox"));
        assert!(report.permitted.contains(&"SECURITY.md".to_string()));
        cleanup(&root);
    }

    #[test]
    fn repo_has_no_mechanism_words_in_user_strings() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let report = scan(&root).expect("the check runs over the repository");
        let shown: Vec<String> = report
            .violations
            .iter()
            .filter(|f| !f.page)
            .map(|f| format!("{}:{} [{}] {}", f.file, f.line, f.term, f.text))
            .collect();
        assert!(
            shown.is_empty(),
            "mechanism words in user visible text:\n{}",
            shown.join("\n")
        );
        assert!(
            report.stale.is_empty(),
            "stale exemptions: {:?}",
            report.stale
        );
    }

    #[test]
    fn public_sandbox_mentions_stay_on_allowed_pages() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let report = scan(&root).expect("the check runs over the repository");
        let shown: Vec<String> = report
            .violations
            .iter()
            .filter(|f| f.page)
            .map(|f| format!("{}:{} [{}] {}", f.file, f.line, f.term, f.text))
            .collect();
        assert!(
            shown.is_empty(),
            "public pages naming a mechanism word:\n{}",
            shown.join("\n")
        );
    }
}
