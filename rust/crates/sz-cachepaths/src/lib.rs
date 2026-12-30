// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The one link rule for model folders. Every reader that opens a file from a model's folder asks this
//! crate first, so the rule lives in one place.
//!
//! A Hugging Face cache is made of links by design: every weight in `snapshots/<rev>/` is a link into
//! `blobs/`. A reader that refuses every link cannot read a normal cache, and a reader that follows every
//! link can be sent anywhere on the disk by a folder someone else shared. The rule:
//!
//! 1. A link is followed only when its resolved target is inside the model's own folder.
//! 2. A shared store keeps many models' blobs in one `blobs/` folder beside the models. A link from a
//!    model into that folder is followed only when the blob's record lists this model's own blob entry
//!    by name. Any other shared blob, including another model's blob, is refused. A missing, unreadable
//!    or oversized record is refused too, so the answer on a doubt is always no.
//! 3. A chain of links is followed hop by hop, every hop must stay inside the model or the shared folder,
//!    and a chain longer than `MAX_LINKS` hops, or one that comes back to a link it has already passed,
//!    is refused.
//! 4. A held link is followed as it stands. A process that opened a model's files can hand a reader a
//!    folder of links to its open handles, `<anywhere>/.senbonzakura-held<real model folder>/<file>`, each
//!    pointing at `/proc/<pid>/fd/<n>`. Only the reading process and its own parents may be named, so a
//!    folder someone else made cannot use the rule to reach a file another program has open. Linux only.
//!
//! This crate answers the question. It does not open files: a reader that needs the bytes opens the path
//! this crate returned and then checks that the path still names the same file, because a check that is
//! not tied to the open is a race the attacker wins. The Python binding does that second step.
//!
//! Every refusal is a `LinkRefused` whose message is one plain sentence naming the file and saying it was
//! not read. Nothing here passes a raw system error on, because a person reads these messages.
#![forbid(unsafe_code)]

pub mod disk;
pub mod pystr;

use std::collections::HashSet;
use std::fmt;

use disk::{real_path, Disk, OsDisk};
use pystr::{basename, dirname, join, sep, splitlines, strip};

/// The most links one chain may pass before it is refused. A real cache is two hops (snapshot to model
/// blob to shared blob).
pub const MAX_LINKS: usize = 8;
/// A record names a model's blobs, one short line each. Anything larger is refused unread past this size.
pub const MAX_RECORD_BYTES: usize = 4096;

/// The path flavour of the build: separators and drive letters follow the platform, as `os.path` does.
/// A parameter of this module changes only the shortcut and junction rule, never the path flavour.
const WINDOWS: bool = cfg!(windows);

const OUTSIDE: &str = "is a link to somewhere outside the model's folder, so it wasn't read.";
const JUNCTION: &str = "is a shortcut or junction, which this doesn't follow, so it wasn't read.";
const NOT_LISTED: &str =
    "is a link to a shared file that this model's own record doesn't list, so it wasn't read.";
const NO_RECORD: &str =
    "is a link to a shared file whose record could not be read, so it wasn't read.";
const LOOP: &str = "links back to itself, so it wasn't read.";
const TOO_LONG: &str = "is linked through too many other files to follow, so it wasn't read.";
const UNCHECKED: &str = "could not be checked, so it wasn't read.";

/// A path that cannot be read because of where its links lead. `message` is the plain reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkRefused {
    message: String,
}

impl LinkRefused {
    fn new(message: String) -> Self {
        Self { message }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for LinkRefused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LinkRefused {}

/// Why the walk stopped. A disk error and a refusal are kept apart so the caller gets the same plain
/// sentence for any disk error, and the refusal text for a link that was judged.
enum Failure {
    Refused(LinkRefused),
    Disk,
}

impl From<std::io::Error> for Failure {
    fn from(_: std::io::Error) -> Self {
        Failure::Disk
    }
}

type Walk<T> = Result<T, Failure>;

/// The model's own folder for a snapshot or model path (`models--org--name`), or `folder` itself for
/// anything else.
pub fn model_folder(folder: &str) -> String {
    model_folder_on(folder)
}

/// The verified real path of `path`, if every link on the way stays inside the model or its shared blobs.
///
/// `root` is the model's folder (a snapshot path is accepted and mapped to its model). Otherwise a
/// `LinkRefused`. Nothing is read as a file here, except a shared blob's record, which is read in full and
/// checked.
pub fn resolve_within(path: &str, root: &str) -> Result<String, LinkRefused> {
    resolve_within_on(&OsDisk, path, root, cfg!(windows))
}

/// True when `path` resolves inside `root`.
pub fn is_within(path: &str, root: &str) -> bool {
    resolve_within(path, root).is_ok()
}

/// `resolve_within` with the disk chosen by the caller. `shortcuts_refused` turns on the Windows rule
/// that a shortcut or junction is refused rather than followed, so that branch can be driven on any
/// machine. The path text is always read with the rules of the build, so a link's target on Linux is
/// still read with `/` separators whatever this flag says.
pub fn resolve_within_on<D: Disk>(
    disk: &D,
    path: &str,
    root: &str,
    shortcuts_refused: bool,
) -> Result<String, LinkRefused> {
    let name = display_name(path);
    if !WINDOWS && is_held(disk, path, root) {
        return Ok(path.to_string());
    }
    match walk(disk, path, root, shortcuts_refused, &name) {
        Ok(real) => Ok(real),
        Err(Failure::Refused(refused)) => Err(refused),
        Err(Failure::Disk) => Err(refuse(&name, UNCHECKED)),
    }
}

/// The folder that marks a set of held files, and how far up the process tree a holder is looked for.
const HELD_MARKER: &str = "/.senbonzakura-held/";
const MAX_ANCESTORS: usize = 64;

/// True for a held link (rule 4) under the model folder of `root`.
fn is_held<D: Disk>(disk: &D, path: &str, root: &str) -> bool {
    if !path.contains(HELD_MARKER)
        || path.split('/').any(|part| part == "..")
        || !inside(path, &model_folder_on(root))
        || !disk.is_symlink(path)
    {
        return false;
    }
    let Ok(target) = disk.read_link(path) else {
        return false;
    };
    holder(&target).is_some_and(|pid| is_ancestor(disk, pid, std::process::id()))
}

/// The process named by a link to an open handle, `/proc/<pid>/fd/<n>`, and nothing else.
fn holder(target: &str) -> Option<u32> {
    let (pid, number) = target.strip_prefix("/proc/")?.split_once("/fd/")?;
    number.parse::<u32>().ok()?;
    pid.parse().ok()
}

/// True when `pid` is `from` or one of the processes that started it.
fn is_ancestor<D: Disk>(disk: &D, pid: u32, from: u32) -> bool {
    let mut current = from;
    for _step in 0..MAX_ANCESTORS {
        if current == pid {
            return true;
        }
        let Ok(stat) = disk.read_capped(&format!("/proc/{current}/stat"), MAX_RECORD_BYTES) else {
            return false;
        };
        // `<pid> (<name>) <state> <parent> ...`, and the name may itself hold spaces and brackets.
        let parent = String::from_utf8_lossy(&stat)
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().nth(1)?.parse::<u32>().ok());
        match parent {
            Some(parent) if parent > 0 => current = parent,
            _ => return false,
        }
    }
    false
}

fn refuse(name: &str, text: &str) -> LinkRefused {
    LinkRefused::new(format!("{name} {text}"))
}

fn refusal(name: &str, text: &str) -> Failure {
    Failure::Refused(refuse(name, text))
}

fn display_name(path: &str) -> String {
    let base = basename(path, WINDOWS);
    if base.is_empty() {
        path.to_string()
    } else {
        base.to_string()
    }
}

fn model_folder_on(folder: &str) -> String {
    let parent = dirname(folder, WINDOWS);
    if basename(folder, WINDOWS).starts_with("models--") {
        return folder.to_string();
    }
    if basename(parent, WINDOWS) == "snapshots"
        && basename(dirname(parent, WINDOWS), WINDOWS).starts_with("models--")
    {
        return dirname(parent, WINDOWS).to_string();
    }
    folder.to_string()
}

/// The hub's shared blob folder when this model sits in a hub that keeps one, else None.
fn shared_blobs<D: Disk>(disk: &D, model: &str) -> Option<String> {
    if !basename(model, WINDOWS).starts_with("models--") {
        return None;
    }
    let blobs = join(dirname(model, WINDOWS), "blobs", WINDOWS);
    if disk.is_dir(&blobs) {
        Some(blobs)
    } else {
        None
    }
}

/// True when `real` is `root` or sits under it, with the separator of the build.
fn inside(real: &str, root: &str) -> bool {
    if real == root {
        return true;
    }
    let separator = sep(WINDOWS);
    let prefix = format!("{}{separator}", root.trim_end_matches(separator));
    real.starts_with(&prefix)
}

fn walk<D: Disk>(
    disk: &D,
    path: &str,
    root: &str,
    shortcuts_refused: bool,
    name: &str,
) -> Walk<String> {
    let model = model_folder_on(root);
    let model_real = real_path(disk, &model, WINDOWS)?;
    let shared = shared_blobs(disk, &model);
    let shared_real = match &shared {
        Some(blobs) => Some(real_path(disk, blobs, WINDOWS)?),
        None => None,
    };
    let own_blobs = real_path(disk, &join(&model, "blobs", WINDOWS), WINDOWS)?;
    let hop_rules = Hop {
        model_real: &model_real,
        shared_real: shared_real.as_deref(),
        shortcuts_refused,
        name,
    };

    let mut current = path.to_string();
    let mut seen: HashSet<String> = HashSet::new();
    let mut entry: Option<String> = None;
    let mut settled = false;
    for _hop in 0..=MAX_LINKS {
        if !disk.is_symlink(&current) {
            settled = true;
            break;
        }
        if seen.contains(&current) {
            return Err(refusal(name, LOOP));
        }
        seen.insert(current.clone());
        if entry.is_none() && real_path(disk, dirname(&current, WINDOWS), WINDOWS)? == own_blobs {
            entry = Some(current.clone());
        }
        let target = disk.read_link(&current)?;
        // The target is joined in plain form: a verbatim root holding `..` cannot be asked about on Windows.
        current = disk::plain_form(&join(dirname(&current, WINDOWS), &target, WINDOWS), WINDOWS);
        hop_rules.check(disk, &current, true)?;
    }
    if !settled {
        return Err(refusal(name, TOO_LONG));
    }

    hop_rules.check(disk, path, false)?;
    let real = real_path(disk, path, WINDOWS)?;
    if !inside(&real, &model_real) {
        check_record(disk, &real, name, &model, entry.as_deref())?;
    }
    Ok(real)
}

/// The rules one hop is judged by, gathered once per walk.
struct Hop<'a> {
    model_real: &'a str,
    shared_real: Option<&'a str>,
    shortcuts_refused: bool,
    name: &'a str,
}

impl Hop<'_> {
    /// `target` is true for a link's target, which may not exist as written (a dangling link, or a verbatim
    /// path that still holds `..`). Such a name has no reparse point, and `real_path` decides where it leads.
    /// Any other name that cannot be read stays unchecked.
    fn check<D: Disk>(&self, disk: &D, current: &str, target: bool) -> Walk<()> {
        if self.shortcuts_refused && !disk.is_file_link(current) {
            let reparse = match disk.has_reparse_attribute(current) {
                Ok(reparse) => reparse,
                Err(err) if target && err.kind() == std::io::ErrorKind::NotFound => false,
                Err(err) => return Err(err.into()),
            };
            if reparse {
                return Err(refusal(self.name, JUNCTION));
            }
        }
        let real = real_path(disk, current, WINDOWS)?;
        if inside(&real, self.model_real)
            || self.shared_real.is_some_and(|shared| inside(&real, shared))
        {
            return Ok(());
        }
        Err(refusal(self.name, OUTSIDE))
    }
}

/// A shared blob is followed only when its record names this model's own blob entry by name. The record
/// is written beside the blob by the hub, not by the model, so a folder cannot name a blob into another
/// model's record by editing its own links. It must list `<model folder>/blobs/<entry>`.
fn check_record<D: Disk>(
    disk: &D,
    real: &str,
    name: &str,
    model: &str,
    entry: Option<&str>,
) -> Walk<()> {
    let Some(entry) = entry else {
        return Err(refusal(name, NOT_LISTED));
    };
    let wanted = format!(
        "{}/blobs/{}",
        basename(model, WINDOWS),
        basename(entry, WINDOWS)
    );
    let record = format!("{real}.refs");
    let data = match disk.read_capped(&record, MAX_RECORD_BYTES) {
        Ok(data) => data,
        Err(_) => return Err(refusal(name, NO_RECORD)),
    };
    if data.len() > MAX_RECORD_BYTES {
        return Err(refusal(name, NO_RECORD));
    }
    let Ok(text) = std::str::from_utf8(&data) else {
        return Err(refusal(name, NO_RECORD));
    };
    if splitlines(text)
        .into_iter()
        .any(|line| strip(line) == wanted)
    {
        Ok(())
    } else {
        Err(refusal(name, NOT_LISTED))
    }
}
