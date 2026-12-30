// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! One versions file, and every other place that states a shared version derived from it.
//!
//! `versions.toml` holds `name = "value"` lines. `versions-targets.in`, at the root and one folder below it, lists
//! the places that repeat those values:
//!
//! - `pin :: FILE :: TEMPLATE`: `apply` rewrites the file, `check` compares it.
//! - `check :: FILE :: TEMPLATE`: a tool writes the file (a lock, a built list), so it is only compared.
//! - `locked :: FILE :: LOCK`: every `name==version` requirement in FILE, quoted or on its own line, for a name
//!   LOCK holds, is a version LOCK holds. A fourth field `skip=a,b` names packages another index decides.
//! - `run :: DIR :: COMMAND`: `apply` runs the tool that rewrites the tool-written files.
//! - `export :: FILE :: COMMAND`: `apply` runs the command at the root and replaces everything below FILE's
//!   leading comments with what it printed.
//! - `copy :: FILE :: SOURCE`: for a package both project files declare, FILE's requirement is SOURCE's. `apply`
//!   rewrites it.
//!
//! A template is the text as it appears in the file, with `{name}` where a version stands, `{name.next-minor}`
//! for the release line after it, `{ws}` for any run of white space and `\n` for a line break. A fourth field
//! `except=name` passes over the places that hold that other value on purpose. A template that matches nowhere
//! is a failure, so a renamed line can't drop out of the check unnoticed.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

pub const VERSIONS_FILE: &str = "versions.toml";
pub const TARGETS_FILE: &str = "versions-targets.in";
const MAX_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CAPTURE: usize = 64;
const RUN_LIMIT: Duration = Duration::from_secs(1800);

pub type Values = BTreeMap<String, String>;
type Result<T> = std::result::Result<T, String>;

fn read(path: &Path) -> Result<String> {
    let size = fs::metadata(path)
        .map_err(|e| format!("could not read {}: {e}", path.display()))?
        .len();
    if size > MAX_BYTES {
        return Err(format!(
            "{} is {size} bytes, over the {MAX_BYTES} byte limit",
            path.display()
        ));
    }
    fs::read_to_string(path).map_err(|e| format!("could not read {}: {e}", path.display()))
}

fn write(path: &Path, body: &str) -> Result<()> {
    let mut name = path.as_os_str().to_owned();
    name.push(".new");
    let staging = PathBuf::from(name);
    let mode = fs::metadata(path).map(|m| m.permissions());
    fs::write(&staging, body)
        .and_then(|()| match mode {
            Ok(mode) => fs::set_permissions(&staging, mode),
            Err(_) => Ok(()),
        })
        .and_then(|()| fs::rename(&staging, path))
        .map_err(|e| {
            let _ = fs::remove_file(&staging);
            format!("could not write {}: {e}", path.display())
        })
}

fn plain_version(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_CAPTURE
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b".-+".contains(&b))
}

fn plain_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// The values in the text of a versions file.
pub fn parse(text: &str) -> Result<Values> {
    let mut values = Values::new();
    for (number, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let at = || format!("{VERSIONS_FILE} line {}", number + 1);
        let (name, rest) = line
            .split_once('=')
            .ok_or_else(|| format!("{}: expected name = \"version\"", at()))?;
        let name = name.trim();
        let value = rest
            .trim()
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .ok_or_else(|| format!("{}: the version of {name} is not in double quotes", at()))?;
        if !plain_name(name) || !plain_version(value) {
            return Err(format!("{}: {line} is not a name and a version", at()));
        }
        if values.insert(name.to_owned(), value.to_owned()).is_some() {
            return Err(format!("{}: {name} is named twice", at()));
        }
    }
    if values.is_empty() {
        return Err(format!("{VERSIONS_FILE} names no version"));
    }
    Ok(values)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    Text(String),
    Hole { name: String, next_minor: bool },
    Space,
}

fn template(source: &str, values: &Values) -> Vec<Part> {
    let source = source.replace("\\n", "\n");
    let mut parts = Vec::new();
    let mut literal = String::new();
    let mut rest = source.as_str();
    while let Some(c) = rest.chars().next() {
        let hole = rest.strip_prefix('{').and_then(|after| {
            let (inner, tail) = after.split_once('}')?;
            let part = if inner == "ws" {
                Part::Space
            } else {
                let (name, next_minor) = match inner.strip_suffix(".next-minor") {
                    Some(name) => (name, true),
                    None => (inner, false),
                };
                values.contains_key(name).then(|| Part::Hole {
                    name: name.to_owned(),
                    next_minor,
                })?
            };
            Some((part, tail))
        });
        match hole {
            Some((part, tail)) => {
                if !literal.is_empty() {
                    parts.push(Part::Text(std::mem::take(&mut literal)));
                }
                parts.push(part);
                rest = tail;
            }
            None => {
                literal.push(c);
                rest = &rest[c.len_utf8()..];
            }
        }
    }
    if !literal.is_empty() {
        parts.push(Part::Text(literal));
    }
    parts
}

/// The release line after `version`: 5.27.1 gives 5.28.
fn next_minor(version: &str) -> Result<String> {
    let mut parts = version.split('.').map(str::parse::<u32>);
    match (parts.next(), parts.next()) {
        (Some(Ok(major)), Some(Ok(minor))) => Ok(format!("{major}.{}", minor + 1)),
        _ => Err(format!("{version} has no next release line")),
    }
}

fn space_length(text: &str) -> usize {
    text.len() - text.trim_start().len()
}

/// The captured spans when `parts` match `text` from `start`, or how far the match got.
fn match_at(text: &str, start: usize, parts: &[Part]) -> Option<Vec<(usize, usize)>> {
    let mut at = start;
    let mut spans = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        match part {
            Part::Text(literal) => {
                text[at..].starts_with(literal.as_str()).then_some(())?;
                at += literal.len();
            }
            Part::Space => {
                let width = space_length(&text[at..]);
                (width > 0).then_some(())?;
                at += width;
            }
            Part::Hole { .. } => {
                let rest = &text[at..];
                let token = rest
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '.'))
                    .unwrap_or(rest.len());
                let length = match parts.get(index + 1) {
                    // A value such as a date holds characters a bare version never does.
                    Some(Part::Text(next)) if !rest[token..].starts_with(next.as_str()) => rest
                        .find(next.as_str())
                        .filter(|n| *n <= MAX_CAPTURE && !rest[..*n].contains('\n'))
                        .unwrap_or(token),
                    _ => token,
                };
                let found = &rest[..length];
                let length = found.trim_end_matches('.').len();
                (length > 0).then_some(())?;
                spans.push((at, at + length));
                at += length;
            }
        }
    }
    Some(spans)
}

/// One place that should repeat the values.
struct Site {
    line: usize,
    /// Each captured span, what it holds and what it should hold.
    spans: Vec<(usize, usize, String, String)>,
}

fn line_of(text: &str, at: usize) -> usize {
    text[..at].matches('\n').count() + 1
}

/// Every place in `text` that starts like the template. A place that starts like it and then stops matching is
/// not one of them when it has no hole yet, so `torch==` does not claim `torch>=`.
fn sites(text: &str, parts: &[Part], values: &Values, except: Option<&str>) -> Result<Vec<Site>> {
    let leading_space = parts.first() == Some(&Part::Space);
    let body = if leading_space { &parts[1..] } else { parts };
    let holes: Vec<(&str, bool)> = parts
        .iter()
        .filter_map(|p| match p {
            Part::Hole { name, next_minor } => Some((name.as_str(), *next_minor)),
            _ => None,
        })
        .collect();
    if holes.is_empty() {
        return Err("the template names no version from the versions file".into());
    }
    let kept = match except {
        Some(name) => Some(
            values
                .get(name)
                .ok_or_else(|| format!("except={name}: the versions file names no {name}"))?,
        ),
        None => None,
    };
    let mut found = Vec::new();
    let mut from = 0;
    while from < text.len() {
        let here = from;
        from += text[here..].chars().next().map_or(1, char::len_utf8);
        if leading_space && !text[..here].ends_with(char::is_whitespace) {
            continue;
        }
        let Some(spans) = match_at(text, here, body) else {
            continue;
        };
        if kept.is_some_and(|kept| spans.iter().all(|(a, b)| &text[*a..*b] == kept.as_str())) {
            continue;
        }
        let spans = spans
            .iter()
            .zip(&holes)
            .map(|((a, b), (name, minor))| {
                let value = &values[*name];
                let wanted = if *minor {
                    next_minor(value)?
                } else {
                    value.clone()
                };
                Ok((*a, *b, text[*a..*b].to_owned(), wanted))
            })
            .collect::<Result<Vec<_>>>()?;
        found.push(Site {
            line: line_of(text, spans[0].0),
            spans,
        });
    }
    Ok(found)
}

#[derive(Debug, PartialEq, Eq)]
pub enum Target {
    Pin {
        file: String,
        template: String,
        except: Option<String>,
        written: bool,
    },
    Locked {
        file: String,
        lock: String,
        skip: BTreeSet<String>,
    },
    Run {
        dir: String,
        command: String,
    },
    Export {
        file: String,
        command: String,
    },
    Copy {
        file: String,
        source: String,
    },
}

fn parse_targets(path: &Path) -> Result<Vec<Target>> {
    let mut targets = Vec::new();
    for (number, raw) in read(path)?.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let at = format!("{} line {}", path.display(), number + 1);
        let fields: Vec<&str> = line.split(" :: ").map(str::trim).collect();
        let except = match fields.get(3).filter(|_| fields.first() != Some(&"locked")) {
            Some(field) => Some(
                field
                    .strip_prefix("except=")
                    .ok_or_else(|| format!("{at}: the fourth field is not except=name"))?
                    .to_owned(),
            ),
            None => None,
        };
        let target = match (fields.first().copied(), fields.len()) {
            (Some(mode @ ("pin" | "check")), 3 | 4) => Target::Pin {
                file: fields[1].to_owned(),
                template: fields[2].to_owned(),
                except,
                written: mode == "pin",
            },
            (Some("locked"), 3 | 4) => Target::Locked {
                file: fields[1].to_owned(),
                lock: fields[2].to_owned(),
                skip: match fields.get(3) {
                    Some(field) => field
                        .strip_prefix("skip=")
                        .ok_or_else(|| format!("{at}: the fourth field is not skip=name,name"))?
                        .split(',')
                        .map(normal)
                        .collect(),
                    None => BTreeSet::new(),
                },
            },
            (Some("copy"), 3) => Target::Copy {
                file: fields[1].to_owned(),
                source: fields[2].to_owned(),
            },
            (Some("export"), 3) => Target::Export {
                file: fields[1].to_owned(),
                command: fields[2].to_owned(),
            },
            (Some("run"), 3) => Target::Run {
                dir: fields[1].to_owned(),
                command: fields[2].to_owned(),
            },
            _ => {
                return Err(format!(
                    "{at}: not a pin, check, locked, copy, export or run line"
                ))
            }
        };
        targets.push(target);
    }
    Ok(targets)
}

/// The targets of `root` and of each folder directly below it, in a stable order.
pub fn targets(root: &Path) -> Result<Vec<Target>> {
    let entries =
        fs::read_dir(root).map_err(|e| format!("could not list {}: {e}", root.display()))?;
    let mut below = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|e| format!("could not list {}: {e}", root.display()))?
            .path()
            .join(TARGETS_FILE);
        if path.is_file() {
            below.push(path);
        }
    }
    below.sort();
    let own = root.join(TARGETS_FILE);
    let mut all = Vec::new();
    for path in own.is_file().then_some(own).into_iter().chain(below) {
        all.extend(parse_targets(&path)?);
    }
    if all.is_empty() {
        return Err(format!(
            "no {TARGETS_FILE} under {} lists anything",
            root.display()
        ));
    }
    Ok(all)
}

fn normal(name: &str) -> String {
    name.to_ascii_lowercase().replace(['_', '.'], "-")
}

fn release(version: &str) -> &str {
    version.split_once('+').map_or(version, |(base, _)| base)
}

/// Every release `uv.lock` holds for each package, without local labels such as `+cpu`.
pub fn locked(lock: &str) -> BTreeMap<String, BTreeSet<String>> {
    let field = |line: Option<&str>, key: &str| {
        line?
            .strip_prefix(key)?
            .strip_prefix(" = \"")?
            .strip_suffix('"')
            .map(str::to_owned)
    };
    let mut found: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut lines = lock.lines();
    while let Some(line) = lines.next() {
        if line != "[[package]]" {
            continue;
        }
        let name = field(lines.next(), "name");
        let version = field(lines.next(), "version");
        if let (Some(name), Some(version)) = (name, version) {
            found
                .entry(normal(&name))
                .or_default()
                .insert(release(&version).to_owned());
        }
    }
    found
}

/// The `name==version` of each quoted string or bare line that starts with a requirement, with its line.
fn requirements(text: &str) -> Vec<(usize, String, String)> {
    let mut found = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let quoted = line.split('"').skip(1).step_by(2);
        let bare = (!line.starts_with([' ', '\t', '#', '"', '{'])).then_some(line);
        for piece in quoted.chain(bare) {
            let Some((name, rest)) = piece.split_once("==") else {
                continue;
            };
            let version = rest.split([' ', ';', ',']).next().unwrap_or_default();
            let named = !name.is_empty()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b));
            if named && plain_version(version) {
                found.push((number + 1, normal(name), release(version).to_owned()));
            }
        }
    }
    found
}

fn locked_problems(
    root: &Path,
    file: &str,
    lock: &str,
    skip: &BTreeSet<String>,
) -> Result<Vec<String>> {
    let held = locked(&read(&root.join(lock))?);
    let wanted = requirements(&read(&root.join(file))?);
    if wanted.is_empty() || held.is_empty() {
        return Err(format!(
            "{file} or {lock} holds no requirement, so nothing was compared"
        ));
    }
    let mut problems = BTreeSet::new();
    for (_, name, version) in wanted {
        if let Some(versions) = held.get(&name).filter(|_| !skip.contains(&name)) {
            if !versions.contains(&version) {
                let pinned: Vec<&str> = versions.iter().map(String::as_str).collect();
                problems.insert(format!(
                    "{file}: installs {name} {version}, and {lock} holds {}",
                    pinned.join(" or ")
                ));
            }
        }
    }
    Ok(problems.into_iter().collect())
}

/// What makes two requirements the same declaration: the name, the comparison and the marker.
fn requirement_key(requirement: &str) -> Option<(String, String, String)> {
    let (body, marker) = requirement.split_once(';').unwrap_or((requirement, ""));
    let at = body.find(['=', '<', '>', '~', '!'])?;
    let name = body[..at].trim();
    let named = !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b));
    let operator: String = body[at..]
        .chars()
        .take_while(|c| "=<>~!".contains(*c))
        .collect();
    named.then(|| (normal(name), operator, marker.trim().replace('\'', "\"")))
}

/// Every quoted requirement in the text of a project file, outside its comments, as its span and text.
fn declared(text: &str) -> Vec<(usize, &str)> {
    let mut found = Vec::new();
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        let bytes = line.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            match bytes[index] {
                b'#' => break,
                quote @ (b'"' | b'\'') => {
                    let Some(end) = line[index + 1..].find(quote as char) else {
                        break;
                    };
                    let inner = &line[index + 1..index + 1 + end];
                    if requirement_key(inner).is_some() {
                        found.push((at + index + 1, inner));
                    }
                    index += end + 1;
                }
                _ => {}
            }
            index += 1;
        }
        at += line.len();
    }
    found
}

/// A requirement with one kind of quote inside it, so the two spellings of a marker compare equal.
fn canonical(requirement: &str) -> String {
    requirement.replace('"', "'")
}

/// Each requirement of `body` that `source` declares otherwise, as its start, its text and the source's text.
fn differing<'a>(body: &'a str, source: &str) -> Result<Vec<(usize, &'a str, Option<String>)>> {
    let wanted: BTreeMap<_, _> = declared(source)
        .into_iter()
        .filter_map(|(_, r)| Some((requirement_key(r)?, canonical(r))))
        .collect();
    let names: BTreeSet<&str> = wanted.keys().map(|k| k.0.as_str()).collect();
    let shared: Vec<_> = declared(body)
        .into_iter()
        .filter_map(|(at, r)| Some((at, r, requirement_key(r)?)))
        .filter(|(_, _, key)| names.contains(key.0.as_str()))
        .collect();
    if shared.is_empty() {
        return Err("the two files share no requirement, so nothing was compared".into());
    }
    Ok(shared
        .into_iter()
        .filter(|(_, r, key)| wanted.get(key) != Some(&canonical(r)))
        .map(|(at, r, key)| (at, r, wanted.get(&key).cloned()))
        .collect())
}

fn copy_problems(root: &Path, file: &str, source: &str) -> Result<Vec<String>> {
    let body = read(&root.join(file))?;
    let original = read(&root.join(source))?;
    let found = differing(&body, &original).map_err(|e| format!("{file}: {e}"))?;
    Ok(found
        .into_iter()
        .map(|(at, has, wanted)| {
            let line = line_of(&body, at);
            match wanted {
                Some(wanted) => format!(
                    "{file} line {line}: declares {has}, and {source} declares {wanted} (run `versions apply`)"
                ),
                None => format!("{file} line {line}: declares {has}, which {source} does not declare that way"),
            }
        })
        .collect())
}

struct Pin<'a> {
    file: &'a str,
    template: &'a str,
    except: Option<&'a str>,
}

fn pin_sites(pin: &Pin<'_>, body: &str, values: &Values) -> Result<Vec<Site>> {
    let parts = template(pin.template, values);
    let found = sites(body, &parts, values, pin.except)
        .map_err(|e| format!("{}: {e}: {}", pin.file, pin.template))?;
    if found.is_empty() {
        return Err(format!(
            "{}: nothing matches {}, so this file is no longer checked",
            pin.file, pin.template
        ));
    }
    Ok(found)
}

fn pin_problems(root: &Path, pin: &Pin<'_>, written: bool, values: &Values) -> Result<Vec<String>> {
    let body = read(&root.join(pin.file))?;
    let how = if written {
        "run `versions apply`"
    } else {
        "a tool writes this file: run `versions apply`, or the builder that owns it"
    };
    let mut problems = BTreeSet::new();
    for site in pin_sites(pin, &body, values)? {
        for (_, _, found, wanted) in site.spans {
            if found != wanted {
                problems.insert(format!(
                    "{} line {}: says {found}, and {VERSIONS_FILE} says {wanted} ({how})",
                    pin.file, site.line
                ));
            }
        }
    }
    Ok(problems.into_iter().collect())
}

/// Every place that disagrees with the versions, one line each. An empty answer means all agree.
pub fn check(root: &Path, values: &Values) -> Result<Vec<String>> {
    let mut problems = Vec::new();
    for target in targets(root)? {
        let found = match &target {
            Target::Pin {
                file,
                template,
                except,
                written,
            } => {
                let pin = Pin {
                    file,
                    template,
                    except: except.as_deref(),
                };
                pin_problems(root, &pin, *written, values)
            }
            Target::Locked { file, lock, skip } => locked_problems(root, file, lock, skip),
            Target::Copy { file, source } => copy_problems(root, file, source),
            Target::Run { .. } | Target::Export { .. } => Ok(Vec::new()),
        };
        match found {
            Ok(lines) => problems.extend(lines),
            Err(why) => problems.push(why),
        }
    }
    Ok(problems)
}

/// Rewrites every `pin` target, and returns the files that changed. Nothing is written for a file that fails.
pub fn write_pins(root: &Path, values: &Values) -> Result<Vec<String>> {
    let mut changed = BTreeSet::new();
    for target in targets(root)? {
        if let Target::Copy { file, source } = &target {
            let path = root.join(file);
            let mut body = read(&path)?;
            let original = read(&root.join(source))?;
            let edits: Vec<(usize, usize, String)> = differing(&body, &original)
                .map_err(|e| format!("{file}: {e}"))?
                .into_iter()
                .filter_map(|(at, has, wanted)| Some((at, has.len(), wanted?)))
                .collect();
            if !edits.is_empty() {
                for (at, length, wanted) in edits.into_iter().rev() {
                    let wanted = match body[..at].ends_with('\'') {
                        true => wanted.replace('\'', "\""),
                        false => wanted,
                    };
                    body.replace_range(at..at + length, &wanted);
                }
                write(&path, &body)?;
                changed.insert(file.clone());
            }
            continue;
        }
        let Target::Pin {
            file,
            template,
            except,
            written: true,
        } = &target
        else {
            continue;
        };
        let pin = Pin {
            file,
            template,
            except: except.as_deref(),
        };
        let path = root.join(file);
        let mut body = read(&path)?;
        let mut spans: Vec<_> = pin_sites(&pin, &body, values)?
            .into_iter()
            .flat_map(|s| s.spans)
            .filter(|(_, _, found, wanted)| found != wanted)
            .collect();
        spans.sort();
        spans.dedup();
        if spans.is_empty() {
            continue;
        }
        for (a, b, _, wanted) in spans.into_iter().rev() {
            body.replace_range(a..b, &wanted);
        }
        write(&path, &body)?;
        changed.insert(file.clone());
    }
    Ok(changed.into_iter().collect())
}

fn expand(command: &str, values: &Values) -> String {
    values
        .iter()
        .fold(command.to_owned(), |all, (name, value)| {
            all.replace(&format!("{{{name}}}"), value)
        })
}

/// Reads what a tool says as it goes, so a full pipe can't stall it, and keeps the last lines.
fn drain(pipe: Option<std::process::ChildStderr>) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut tail: Vec<String> = Vec::new();
        for line in pipe.into_iter().flat_map(|p| BufReader::new(p).lines()) {
            let Ok(line) = line else { break };
            eprintln!("{line}");
            tail.push(line);
            if tail.len() > 15 {
                tail.remove(0);
            }
        }
        tail.join("\n")
    })
}

fn run_one(
    root: &Path,
    dir: &str,
    command: &str,
    limit: Duration,
    output: Option<&Path>,
) -> Result<()> {
    let mut words = command.split_whitespace();
    let program = words.next().ok_or("a run line names no command")?;
    let mut process = Command::new(program);
    process.args(words).current_dir(root.join(dir));
    if let Some(path) = output {
        let file = fs::File::create(path)
            .map_err(|e| format!("could not write {}: {e}", path.display()))?;
        process.stdout(file);
    }
    let mut child = process
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not start `{command}` in {dir}: {e}"))?;
    let said = drain(child.stderr.take());
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => {
                let said = said.join().unwrap_or_default();
                return Err(format!("`{command}` in {dir} failed: {status}\n{said}"));
            }
            Ok(None) if start.elapsed() < limit => {
                std::thread::sleep(Duration::from_millis(50));
            }
            other => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(match other {
                    Err(e) => format!("could not wait for `{command}`: {e}"),
                    _ => format!("`{command}` in {dir} ran past {} seconds", limit.as_secs()),
                });
            }
        }
    }
}

/// Replaces everything below the leading comments of `file` with what `command` prints.
fn export(root: &Path, file: &str, command: &str) -> Result<()> {
    let path = root.join(file);
    let header: String = read(&path)?
        .lines()
        .take_while(|l| l.is_empty() || l.starts_with('#'))
        .map(|l| format!("{l}\n"))
        .collect();
    let mut staging = path.as_os_str().to_owned();
    staging.push(".export");
    let staging = PathBuf::from(staging);
    let done = run_one(root, ".", command, RUN_LIMIT, Some(&staging)).and_then(|()| read(&staging));
    let _ = fs::remove_file(&staging);
    let body: String = done?
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| format!("{l}\n"))
        .collect();
    if body.is_empty() {
        return Err(format!(
            "`{command}` printed nothing, so {file} was left alone"
        ));
    }
    write(&path, &format!("{header}{body}"))
}

/// Runs the tools that rewrite the tool-written files.
pub fn run_tools(root: &Path, values: &Values, programs: &[(&str, &str)]) -> Result<()> {
    let named = |command: &str| {
        let command = expand(command, values);
        programs
            .iter()
            .find_map(|(name, path)| {
                command
                    .strip_prefix(&format!("{name} "))
                    .map(|rest| format!("{path} {rest}"))
            })
            .unwrap_or(command)
    };
    for target in targets(root)? {
        match target {
            Target::Run { dir, command } => {
                run_one(root, &dir, &named(&command), RUN_LIMIT, None)?;
            }
            Target::Export { file, command } => export(root, &file, &named(&command))?,
            Target::Pin { .. } | Target::Locked { .. } | Target::Copy { .. } => {}
        }
    }
    Ok(())
}

/// Gives one name a new value in the text of a versions file, keeping every other line.
pub fn set(text: &str, name: &str, value: &str) -> Result<String> {
    if !parse(text)?.contains_key(name) {
        return Err(format!("{VERSIONS_FILE} names no {name}"));
    }
    if !plain_version(value) {
        return Err(format!("{value:?} is not a version"));
    }
    Ok(text
        .lines()
        .map(|line| match line.split_once('=') {
            Some((key, _)) if key.trim() == name => format!("{name} = \"{value}\"\n"),
            _ => format!("{line}\n"),
        })
        .collect())
}

/// Writes every derived place from the versions, runs the tools, and checks the result.
pub fn apply(root: &Path, values: &Values, tools: bool) -> Result<Vec<String>> {
    let changed = write_pins(root, values)?;
    if tools {
        run_tools(root, values, &[])?;
    }
    let left = check(root, values)?;
    if left.is_empty() {
        Ok(changed)
    } else {
        Err(format!("still out of step:\n  {}", left.join("\n  ")))
    }
}

const USAGE: &str = "usage: versions check | apply [--no-run] | set NAME VALUE [--no-run]   [--root DIR] [--versions FILE]";

fn execute(args: &[String]) -> Result<u8> {
    let mut root = PathBuf::from(".");
    let mut file = None;
    let mut tools = true;
    let mut words = Vec::new();
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--root" => root = rest.next().ok_or("--root needs a folder")?.into(),
            "--versions" => {
                file = Some(PathBuf::from(rest.next().ok_or("--versions needs a file")?))
            }
            "--no-run" => tools = false,
            other => words.push(other),
        }
    }
    let file = file.unwrap_or_else(|| root.join(VERSIONS_FILE));
    match words.as_slice() {
        ["check"] => {
            let problems = check(&root, &parse(&read(&file)?)?)?;
            if problems.is_empty() {
                println!(
                    "versions: every derived file agrees with {}",
                    file.display()
                );
                return Ok(0);
            }
            for problem in &problems {
                println!("::error::{problem}");
            }
            println!(
                "versions: {} disagreement(s) with {}. Change versions there, never in a derived file.",
                problems.len(),
                file.display()
            );
            Ok(1)
        }
        ["apply"] => {
            for changed in apply(&root, &parse(&read(&file)?)?, tools)? {
                println!("rewrote {changed}");
            }
            Ok(0)
        }
        ["set", name, value] => {
            let body = set(&read(&file)?, name, value)?;
            write(&file, &body)?;
            for changed in apply(&root, &parse(&body)?, tools)? {
                println!("rewrote {changed}");
            }
            Ok(0)
        }
        _ => Err(USAGE.to_owned()),
    }
}

/// The `versions` task. Exit 0: all agree. Exit 1: something disagrees. Exit 2: it could not tell.
pub fn run(args: &[String]) -> ExitCode {
    match execute(args) {
        Ok(code) => ExitCode::from(code),
        Err(why) => {
            eprintln!("versions: {why}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Root(PathBuf);

    impl Root {
        fn new(tag: &str) -> Root {
            let dir = std::env::temp_dir().join(format!("versions-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Root(dir)
        }

        fn put(&self, name: &str, body: &str) -> &Root {
            let path = self.0.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, body).unwrap();
            self
        }

        fn get(&self, name: &str) -> String {
            fs::read_to_string(self.0.join(name)).unwrap()
        }

        fn args(&self, words: &[&str]) -> Vec<String> {
            words
                .iter()
                .map(|w| w.to_string())
                .chain(["--root".to_string(), self.0.to_string_lossy().into_owned()])
                .collect()
        }
    }

    impl Drop for Root {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const VERSIONS: &str = "# shared\ntransformers = \"5.27.1\"\ntorch = \"2.15.0\"\ntorch-floor = \"2.7.0\"\ncutoff = \"2026-12-10\"\n";

    const PROJECT: &str = "dependencies = [\"torch>=2.7\", \"transformers>=5.27.1,<5.28\"]\nexclude-newer = \"2026-12-10T00:00:00Z\"\n";
    const CI: &str = "run: uv pip install torch==2.15.0\nrun: uv pip install torch==2.7.0\n  version: \"2.15.0\"\n  python-version: \"3.12\"\n";
    const LOCK: &str = "[[package]]\nname = \"torch\"\nversion = \"2.15.0+cpu\"\n[[package]]\nname = \"Hf_Xet\"\nversion = \"1.8.2\"\n";
    const LIST: &str = "{\"r\": [\"torch==2.15.0+cu132 --hash=sha256:ab\", \"hf-xet==1.8.2\", \"other==9\", \"a == b\"]}\n";

    const TARGETS: &str = "# targets\n\
pin :: project.toml :: \"transformers>={transformers},<{transformers.next-minor}\"\n\
pin :: project.toml :: exclude-newer = \"{cutoff}T00:00:00Z\"\n\
pin :: ci.yml :: torch=={torch} :: except=torch-floor\n\
pin :: ci.yml :: {ws}version: \"{torch}\"\n\
check :: uv.lock :: name = \"torch\"\\nversion = \"{torch}\n\
locked :: list.json :: uv.lock\n";

    fn agreeing(tag: &str) -> Root {
        let root = Root::new(tag);
        root.put(VERSIONS_FILE, VERSIONS)
            .put(TARGETS_FILE, TARGETS)
            .put("project.toml", PROJECT)
            .put("ci.yml", CI)
            .put("uv.lock", LOCK)
            .put("list.json", LIST);
        root
    }

    fn values() -> Values {
        parse(VERSIONS).unwrap()
    }

    fn problems(root: &Root) -> Vec<String> {
        check(&root.0, &values()).unwrap()
    }

    #[test]
    fn files_that_agree_pass_and_the_exit_code_says_so() {
        let root = agreeing("agree");
        assert_eq!(problems(&root), Vec::<String>::new());
        assert_eq!(run(&root.args(&["check"])), ExitCode::from(0));
    }

    #[test]
    fn a_hand_edit_to_any_one_derived_file_fails_and_names_it() {
        for (file, was, now) in [
            ("project.toml", "<5.28", "<5.29"),
            ("project.toml", ">=5.27.1", ">=5.26.0"),
            ("project.toml", "2026-12-10T", "2026-12-20T"),
            ("ci.yml", "torch==2.15.0", "torch==2.14.0"),
            ("ci.yml", "  version: \"2.15.0\"", "  version: \"2.1.0\""),
            ("uv.lock", "2.15.0+cpu", "2.14.0+cpu"),
            ("list.json", "hf-xet==1.8.2", "hf-xet==1.8.0"),
        ] {
            let root = agreeing("edit");
            let body = root.get(file).replacen(was, now, 1);
            root.put(file, &body);
            let found = problems(&root);
            assert!(
                found.iter().any(|p| p.starts_with(file)),
                "{file} {now}: {found:?}"
            );
            assert_eq!(run(&root.args(&["check"])), ExitCode::from(1));
        }
    }

    #[test]
    fn a_line_that_no_longer_matches_is_a_failure_not_a_pass() {
        let root = agreeing("gone");
        root.put("ci.yml", "nothing here\n");
        let found = problems(&root);
        assert!(
            found.iter().any(|p| p.contains("no longer checked")),
            "{found:?}"
        );
        root.put("list.json", "{}\n");
        assert!(problems(&root)
            .iter()
            .any(|p| p.contains("nothing was compared")));
        fs::remove_file(root.0.join("uv.lock")).unwrap();
        assert!(problems(&root).iter().any(|p| p.contains("could not read")));
    }

    #[test]
    fn a_bare_requirement_line_the_lock_no_longer_holds_is_named() {
        let root = agreeing("bare");
        root.put(
            "list.json",
            "# torch==1\ntorch==2.0.0 ; sys_platform == 'darwin'\n",
        );
        assert_eq!(
            problems(&root),
            vec!["list.json: installs torch 2.0.0, and uv.lock holds 2.15.0".to_string()]
        );
    }

    #[test]
    fn a_package_another_index_decides_is_passed_over() {
        let root = agreeing("skip");
        root.put("list.json", &LIST.replace("hf-xet==1.8.2", "hf-xet==1.0.0"))
            .put(
                TARGETS_FILE,
                "locked :: list.json :: uv.lock :: skip=hf_xet,other\n",
            );
        assert!(problems(&root).is_empty());
        root.put(TARGETS_FILE, "locked :: list.json :: uv.lock :: except=x\n");
        assert!(check(&root.0, &values()).unwrap_err().contains("skip="));
    }

    #[test]
    fn set_rewrites_the_versions_file_and_every_pin_and_leaves_the_floor() {
        let root = agreeing("set");
        root.put("uv.lock", &LOCK.replace("2.15.0", "2.16.0"))
            .put("list.json", &LIST.replace("2.15.0", "2.16.0"));
        assert_eq!(
            run(&root.args(&["set", "torch", "2.16.0", "--no-run"])),
            ExitCode::from(0)
        );
        assert!(root.get(VERSIONS_FILE).contains("torch = \"2.16.0\"\n"));
        assert!(root.get(VERSIONS_FILE).starts_with("# shared\n"));
        assert_eq!(root.get("ci.yml"), CI.replace("2.15.0", "2.16.0"));
        assert_eq!(root.get("project.toml"), PROJECT);
    }

    #[test]
    fn apply_runs_the_tools_and_a_tool_written_file_left_behind_is_an_error() {
        let root = agreeing("run");
        root.put("uv.lock", &LOCK.replace("2.15.0", "2.14.0"));
        let error = apply(&root.0, &values(), false).unwrap_err();
        assert!(error.contains("uv.lock"), "{error}");
        root.put("new.lock", LOCK).put(
            TARGETS_FILE,
            &format!("{TARGETS}run :: . :: cp new.lock uv.lock\n"),
        );
        assert_eq!(run(&root.args(&["apply"])), ExitCode::from(0));
        assert_eq!(root.get("uv.lock"), LOCK);
    }

    #[test]
    fn a_requirement_copied_from_another_project_file_is_held_to_it() {
        let root = Root::new("copy");
        let engine = "dependencies = [\n  \"torch>=2.7; python_version < '3.13'\",\n  \"hub>=2.4.0\",\n  \"torch==2.15.0\",\n]\n";
        let copy = "# \"hub>=0\" in a comment\ndependencies = [\"torch>=2.7; python_version < '3.13'\", \"hub>=1.5.0\", \"own==1\", \"torch==2.15.0\"]\n";
        root.put("engine.toml", engine)
            .put("copy.toml", copy)
            .put(TARGETS_FILE, "copy :: copy.toml :: engine.toml\n");
        assert_eq!(
            problems(&root),
            vec!["copy.toml line 2: declares hub>=1.5.0, and engine.toml declares hub>=2.4.0 (run `versions apply`)".to_string()]
        );
        assert_eq!(
            apply(&root.0, &values(), false).unwrap(),
            vec!["copy.toml".to_string()]
        );
        assert_eq!(root.get("copy.toml"), copy.replace("1.5.0", "2.4.0"));
        assert!(apply(&root.0, &values(), false).unwrap().is_empty());
        root.put(
            "copy.toml",
            "d = ['hub>=1', 'torch>=1; python_version < \"3.13\"']\n",
        );
        assert!(apply(&root.0, &values(), false).is_ok());
        assert_eq!(
            root.get("copy.toml"),
            "d = ['hub>=2.4.0', 'torch>=2.7; python_version < \"3.13\"']\n"
        );
        root.put("copy.toml", "d = [\"hub<3\"]\n");
        assert!(problems(&root)[0].contains("does not declare that way"));
        assert!(apply(&root.0, &values(), false).is_err());
        root.put("copy.toml", "d = [\"own==1\", \"unclosed]\n");
        assert!(problems(&root)[0].contains("nothing was compared"));
        assert!(write_pins(&root.0, &values()).is_err());
    }

    #[test]
    fn an_export_replaces_the_body_and_keeps_the_comments() {
        let root = Root::new("export");
        root.put("c.txt", "# why\n\ntorch==1\nold==1\n")
            .put("out", "# generated\ntorch==2\n");
        export(&root.0, "c.txt", "cat out").unwrap();
        assert_eq!(root.get("c.txt"), "# why\n\ntorch==2\n");
        assert!(export(&root.0, "c.txt", "false").is_err());
        assert!(export(&root.0, "c.txt", "true")
            .unwrap_err()
            .contains("printed nothing"));
        assert!(export(&root.0, "missing", "true").is_err());
        assert_eq!(root.get("c.txt"), "# why\n\ntorch==2\n");
        assert!(!root.0.join("c.txt.export").exists());
        root.put(
            TARGETS_FILE,
            "export :: c.txt :: echo torch=={torch}\npin :: c.txt :: torch=={torch}\n",
        );
        assert_eq!(
            apply(&root.0, &values(), true).unwrap(),
            vec!["c.txt".to_string()]
        );
        assert_eq!(root.get("c.txt"), "# why\n\ntorch==2.15.0\n");
        assert!(problems(&root).is_empty());
    }

    #[test]
    fn a_caller_may_name_the_program_a_line_runs() {
        let root = Root::new("program");
        root.put("a", "1\n")
            .put(TARGETS_FILE, "run :: . :: tool a b\n");
        run_tools(&root.0, &values(), &[("tool", "cp")]).unwrap();
        assert_eq!(root.get("b"), "1\n");
    }

    #[test]
    fn a_tool_that_fails_is_missing_or_hangs_is_reported() {
        let root = Root::new("tool");
        let limit = Duration::from_secs(20);
        assert!(run_one(&root.0, ".", "false", limit, None)
            .unwrap_err()
            .contains("failed"));
        assert!(run_one(&root.0, ".", "cat no-such-file", limit, None)
            .unwrap_err()
            .contains("no-such-file"));
        assert!(run_one(&root.0, ".", "no-such-tool-here", limit, None)
            .unwrap_err()
            .contains("could not start"));
        assert!(run_one(&root.0, ".", "", limit, None).is_err());
        assert!(
            run_one(&root.0, ".", "sleep 30", Duration::from_millis(100), None)
                .unwrap_err()
                .contains("ran past")
        );
        assert_eq!(
            expand("uv lock {torch} {x}", &values()),
            "uv lock 2.15.0 {x}"
        );
    }

    #[test]
    fn targets_one_folder_down_are_read_too() {
        let root = agreeing("below");
        root.put(
            "part/versions-targets.in",
            "pin :: part/a.txt :: torch=={torch}\n",
        )
        .put("part/a.txt", "torch==2.0.0\n");
        assert!(problems(&root)
            .iter()
            .any(|p| p.starts_with("part/a.txt line 1")));
    }

    #[test]
    fn a_bad_versions_file_is_refused_with_its_line() {
        for bad in [
            "torch\n",
            "torch = 2\n",
            "Torch = \"2\"\n",
            "torch = \"2 3\"\n",
            "torch = \"2\"\ntorch = \"2\"\n",
            "# nothing\n",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        assert!(set(VERSIONS, "nope", "1").is_err());
        assert!(set(VERSIONS, "torch", "a b").is_err());
    }

    #[test]
    fn bad_targets_and_arguments_exit_two() {
        let root = agreeing("bad");
        for bad in [
            "pin :: a\n",
            "frob :: a :: b\n",
            "pin :: a :: b :: without=x\n",
        ] {
            root.put(TARGETS_FILE, bad);
            assert_eq!(run(&root.args(&["check"])), ExitCode::from(2), "{bad}");
        }
        root.put(TARGETS_FILE, "# empty\n");
        assert_eq!(run(&root.args(&["check"])), ExitCode::from(2));
        for bad in [
            "pin :: ci.yml :: no version here\n",
            "pin :: ci.yml :: torch=={torch} :: except=nope\n",
        ] {
            root.put(TARGETS_FILE, bad);
            assert_eq!(run(&root.args(&["check"])), ExitCode::from(1), "{bad}");
        }
        assert_eq!(run(&[]), ExitCode::from(2));
        assert_eq!(run(&["--root".to_string()]), ExitCode::from(2));
        assert_eq!(run(&["--versions".to_string()]), ExitCode::from(2));
        assert_eq!(
            run(&[
                "check".to_string(),
                "--root".to_string(),
                "/no/such".to_string()
            ]),
            ExitCode::from(2)
        );
    }

    #[test]
    fn another_versions_file_can_be_named() {
        let root = agreeing("elsewhere");
        root.put("other.toml", &VERSIONS.replace("2.15.0", "9.9.9"));
        let mut args = root.args(&["check", "--versions"]);
        args.insert(2, root.0.join("other.toml").to_string_lossy().into_owned());
        assert_eq!(run(&args), ExitCode::from(1));
    }

    #[test]
    fn an_oversized_file_is_refused_and_a_failed_write_leaves_nothing() {
        let root = Root::new("size");
        let big = root.0.join("big");
        fs::File::create(&big)
            .unwrap()
            .set_len(MAX_BYTES + 1)
            .unwrap();
        assert!(read(&big).unwrap_err().contains("limit"));
        fs::create_dir(root.0.join("dir")).unwrap();
        assert!(write(&root.0.join("dir"), "x").is_err());
        assert!(!root.0.join("dir.new").exists());
        assert!(next_minor("abc").is_err());
    }
}
