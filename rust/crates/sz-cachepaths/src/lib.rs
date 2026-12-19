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
use pystr::{basename, dirname, join, sep, strip, splitlines};

/// The most links one chain may pass before it is refused. A real cache is two hops (snapshot to model
/// blob to shared blob).
pub const MAX_LINKS: usize = 8;
/// A record names a model's blobs, one short line each. Anything larger is refused unread past this size.
pub const MAX_RECORD_BYTES: usize = 4096;

const OUTSIDE: &str = "is a link to somewhere outside the model's folder, so it wasn't read.";
const JUNCTION: &str = "is a shortcut or junction, which this doesn't follow, so it wasn't read.";
const NOT_LISTED: &str = "is a link to a shared file that this model's own record doesn't list, so it wasn't read.";
const NO_RECORD: &str = "is a link to a shared file whose record could not be read, so it wasn't read.";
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
    model_folder_on(folder, cfg!(windows))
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

/// `resolve_within` with the disk and the platform chosen by the caller. `windows` selects the Windows
/// rules (separators, and a shortcut or junction is refused) so the Windows branch can be driven on any
/// machine. The public functions pass the disk and the platform of the build.
pub fn resolve_within_on<D: Disk>(disk: &D, path: &str, root: &str, windows: bool) -> Result<String, LinkRefused> {
    let name = display_name(path, windows);
    match walk(disk, path, root, windows, &name) {
        Ok(real) => Ok(real),
        Err(Failure::Refused(refused)) => Err(refused),
        Err(Failure::Disk) => Err(refuse(&name, UNCHECKED)),
    }
}

fn refuse(name: &str, text: &str) -> LinkRefused {
    LinkRefused::new(format!("{name} {text}"))
}

fn refusal(name: &str, text: &str) -> Failure {
    Failure::Refused(refuse(name, text))
}

fn display_name(path: &str, windows: bool) -> String {
    let base = basename(path, windows);
    if base.is_empty() {
        path.to_string()
    } else {
        base.to_string()
    }
}

fn model_folder_on(folder: &str, windows: bool) -> String {
    let parent = dirname(folder, windows);
    if basename(folder, windows).starts_with("models--") {
        return folder.to_string();
    }
    if basename(parent, windows) == "snapshots" && basename(dirname(parent, windows), windows).starts_with("models--") {
        return dirname(parent, windows).to_string();
    }
    folder.to_string()
}

/// The hub's shared blob folder when this model sits in a hub that keeps one, else None.
fn shared_blobs<D: Disk>(disk: &D, model: &str, windows: bool) -> Option<String> {
    if !basename(model, windows).starts_with("models--") {
        return None;
    }
    let blobs = join(dirname(model, windows), "blobs", windows);
    if disk.is_dir(&blobs) {
        Some(blobs)
    } else {
        None
    }
}

/// True when `real` is `root` or sits under it. The separator is the platform's, as in the Python rule.
fn inside(real: &str, root: &str, windows: bool) -> bool {
    if real == root {
        return true;
    }
    let sep = sep(windows);
    let prefix = format!("{}{sep}", root.trim_end_matches(sep));
    real.starts_with(&prefix)
}

fn walk<D: Disk>(disk: &D, path: &str, root: &str, windows: bool, name: &str) -> Walk<String> {
    let model = model_folder_on(root, windows);
    let model_real = real_path(disk, &model, windows)?;
    let shared = shared_blobs(disk, &model, windows);
    let shared_real = match &shared {
        Some(blobs) => Some(real_path(disk, blobs, windows)?),
        None => None,
    };
    let own_blobs = real_path(disk, &join(&model, "blobs", windows), windows)?;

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
        if entry.is_none() && real_path(disk, dirname(&current, windows), windows)? == own_blobs {
            entry = Some(current.clone());
        }
        let target = disk.read_link(&current)?;
        current = join(dirname(&current, windows), &target, windows);
        check_hop(disk, &current, name, &model_real, shared_real.as_deref(), windows)?;
    }
    if !settled {
        return Err(refusal(name, TOO_LONG));
    }

    check_hop(disk, path, name, &model_real, shared_real.as_deref(), windows)?;
    let real = real_path(disk, path, windows)?;
    if !inside(&real, &model_real, windows) {
        check_record(disk, &real, name, &model, entry.as_deref(), windows)?;
    }
    Ok(real)
}

fn check_hop<D: Disk>(
    disk: &D,
    current: &str,
    name: &str,
    model_real: &str,
    shared_real: Option<&str>,
    windows: bool,
) -> Walk<()> {
    if windows && (disk.is_symlink(current) || disk.has_reparse_attribute(current)?) {
        return Err(refusal(name, JUNCTION));
    }
    let real = real_path(disk, current, windows)?;
    if inside(&real, model_real, windows) || shared_real.is_some_and(|shared| inside(&real, shared, windows)) {
        return Ok(());
    }
    Err(refusal(name, OUTSIDE))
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
    windows: bool,
) -> Walk<()> {
    let Some(entry) = entry else {
        return Err(refusal(name, NOT_LISTED));
    };
    let wanted = format!("{}/blobs/{}", basename(model, windows), basename(entry, windows));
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
    if splitlines(text).into_iter().any(|line| strip(line) == wanted) {
        Ok(())
    } else {
        Err(refusal(name, NOT_LISTED))
    }
}
