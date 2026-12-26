// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! What one file is, as far as pickles go: the Rust twin of `picklescan._examine` for a file held
//! in memory. It decides from the first bytes whether the file is a candidate at all, then walks
//! it as a bare pickle, unpacks it (gzip, zlib, bzip2, uncompressed tar, zip, NumPy) and examines
//! what is inside, or reports it.
//!
//! A zip member is streamed: its bytes come through the window as they are decoded, and a pickle
//! member is walked without being held whole. A member that is itself an archive (a zip, a tar, or
//! another packing) is spooled whole first, charged to the shared budget, as the Python `_spool`
//! does, because those formats need their bytes to seek in.
//!
//! Still not read here: zstd, 7z, rar and lz4 (named, and refused), and xz, which the Python wrapper
//! decodes for the top level file only (see `container` and `PENDING_NOTE`).

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use crate::caps::{self, Limits};
use crate::container::{
    Budget, Codec, Failure, Prefixed, Pull, PullRead, ReadPull, Shared, Unpacker,
};
use crate::genops::Capped;
use crate::source::{FileSource, SliceSource, Source};
use crate::tar::{self, TarError, WalkError};
use crate::verdict::{combine, is_dotted_name, verdict, Report, IMPORTS};
use crate::walk::{scan_stream, Walk};
use crate::zip::{self, Fault};

/// The note for an xz stream the compiled scanner is handed. The Python wrapper decodes xz for the top
/// level file, so this only appears for xz inside a zip or a tar, which the port cannot decode.
pub const PENDING_NOTE: &str =
    "this kind of file is not read by the compiled scanner yet, so it is not cleared";

/// The import name recorded for a NumPy header too large to read. The Python scanner records the same text.
const OVERSIZED_HEADER: &str = "<an oversized array header>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Packing {
    Gzip,
    Bzip2,
    Xz,
    Zstd,
    SevenZ,
    Rar,
    Lz4,
    Zlib,
}

impl Packing {
    fn label(self) -> &'static str {
        match self {
            Packing::Gzip => "gzip",
            Packing::Bzip2 => "bzip2",
            Packing::Xz => "xz",
            Packing::Zstd => "zstd",
            Packing::SevenZ => "7z",
            Packing::Rar => "rar",
            Packing::Lz4 => "lz4",
            Packing::Zlib => "zlib",
        }
    }
}

/// Which compression the first bytes announce. The zlib case is confirmed by a trial decode of the
/// first bytes, as the Python `_zlib_header` does, so a file that merely has a zlib-shaped header
/// is not taken for a zlib stream.
fn sniff_packing(first: &[u8]) -> Option<Packing> {
    if first.starts_with(b"\x1f\x8b") {
        Some(Packing::Gzip)
    } else if first.starts_with(b"BZh") {
        Some(Packing::Bzip2)
    } else if first.starts_with(b"\xfd7zXZ\x00") {
        Some(Packing::Xz)
    } else if first.starts_with(b"\x28\xb5\x2f\xfd") {
        Some(Packing::Zstd)
    } else if first.starts_with(b"7z\xbc\xaf\x27\x1c") {
        Some(Packing::SevenZ)
    } else if first.starts_with(b"Rar!\x1a\x07") {
        Some(Packing::Rar)
    } else if first.starts_with(b"\x04\x22\x4d\x18") || first.starts_with(b"\x02\x21\x4c\x18") {
        Some(Packing::Lz4)
    } else if zlib_header_ok(first) {
        Some(Packing::Zlib)
    } else {
        None
    }
}

fn zlib_header_ok(first: &[u8]) -> bool {
    let shape = match first {
        [cmf, flg, ..] => {
            (cmf & 0x0F) == 8
                && (cmf >> 4) <= 7
                && (u16::from(*cmf) * 256 + u16::from(*flg)) % 31 == 0
        }
        _ => false,
    };
    shape
        && flate2::Decompress::new(true)
            .decompress(first, &mut [0u8; 16], flate2::FlushDecompress::None)
            .is_ok()
}

/// What the first bytes of a file say it is.
struct Sniff {
    zip: bool,
    npy: bool,
    tar: bool,
    packing: Option<Packing>,
    magic: bool,
}

fn sniff(first: &[u8]) -> Sniff {
    let zip = first.starts_with(b"PK\x03\x04") || first.starts_with(b"PK\x05\x06");
    let npy = first.starts_with(b"\x93NUMPY");
    let tar = first.get(257..262) == Some(b"ustar".as_slice());
    let packing = if zip || npy || tar {
        None
    } else {
        sniff_packing(first)
    };
    let magic = first.len() >= 2 && first[0] == 0x80 && (2..=5).contains(&first[1]);
    Sniff {
        zip,
        npy,
        tar,
        packing,
        magic,
    }
}

/// GGUF and safetensors are weights. A blind guess that brought one of them here is dropped.
fn is_other_known_weights(first: &[u8]) -> bool {
    if first.starts_with(b"GGUF") {
        return true;
    }
    if first.len() >= 9 && first[8] == b'{' {
        let mut header = [0u8; 8];
        header.copy_from_slice(&first[..8]);
        let claimed = u64::from_le_bytes(header);
        return (2..=caps::MAX_KNOWN_WEIGHTS_HEADER).contains(&claimed);
    }
    false
}

/// A candidate by name: the name says pickle, as `_is_candidate_name` decides it.
fn name_says_pickle(name: &str) -> bool {
    let lower = name.to_lowercase();
    caps::PICKLE_EXTENSIONS
        .iter()
        .any(|ext| lower.ends_with(*ext))
}

fn pending(name: &str, kind: &str) -> Report {
    Report::unverified(name, kind, PENDING_NOTE)
}

/// Whether a file can be left unread. True when its first `SNIFF_BYTES` say it is a known weights file and
/// neither its name nor its bytes say pickle, which is the case `inspect_bytes` answers `None` for. Only the
/// head is needed, so a large weights file is never read whole.
pub fn skipped_without_reading(name: &str, head: &[u8]) -> bool {
    let first = &head[..head.len().min(caps::SNIFF_BYTES)];
    let s = sniff(first);
    !(name_says_pickle(name) || s.magic || s.npy || s.zip || s.tar || s.packing.is_some())
        && is_other_known_weights(first)
}

/// What one in-memory file is. `None` when it is not a pickle candidate, which is the answer for
/// most files in a model folder. `name` decides the extension rule and is the report's path.
pub fn inspect_bytes(name: &str, data: &[u8], deadline: Instant, limits: Limits) -> Option<Report> {
    inspect_source(
        name,
        &SliceSource(data),
        deadline,
        limits,
        limits.max_pickle_bytes,
    )
}

/// What one file on disk is. The file is read a window at a time, so its size does not bound what is
/// held in memory. A file that cannot be opened is unverified, never cleared.
pub fn inspect_file(name: &str, path: &Path, deadline: Instant, limits: Limits) -> Option<Report> {
    match FileSource::open(path) {
        Ok(source) => inspect_source(name, &source, deadline, limits, u64::MAX),
        Err(failure) => Some(read_failure(name, failure)),
    }
}

/// The shared scan behind `inspect_bytes` and `inspect_file`, for any `Source`. A caller whose bytes come
/// from somewhere other than memory or one file (a range-backed reader, say) gives the scan that source and
/// gets the same report the other two give for the same bytes. `top_pickle_cap` bounds the top level pickle
/// in bytes: `inspect_bytes` passes `limits.max_pickle_bytes`, and `inspect_file` passes `u64::MAX`, because
/// a file is read a window at a time. A source whose read fails is `unverified`, never cleared.
pub fn inspect_source<'a>(
    name: &str,
    src: &dyn Source<'a>,
    deadline: Instant,
    limits: Limits,
    top_pickle_cap: u64,
) -> Option<Report> {
    let budget: Shared = Rc::new(RefCell::new(Budget {
        deadline,
        remaining: limits.max_unpacked_bytes,
        top_pickle_cap,
    }));
    let head_len = src.len().min(caps::SNIFF_BYTES as u64) as usize;
    let mut head = vec![0u8; head_len];
    if let Err(failure) = src.read_at(0, &mut head) {
        return Some(read_failure(name, failure));
    }
    if sniff(&head).zip {
        return Some(examine_zip(name, src, &budget, limits, 0));
    }
    let input = match src.reader(0, src.len()) {
        Ok(input) => input,
        Err(failure) => return Some(read_failure(name, failure)),
    };
    let stream = Box::new(ReadPull {
        src: input,
        deadline,
    });
    match examine_stream(
        name,
        stream,
        &budget,
        limits,
        0,
        name_says_pickle(name),
        None,
    ) {
        Ok(report) => report,
        Err(failure) => Some(read_failure(name, failure)),
    }
}

/// The report for a candidate that could not be read to its end. The file is unverified, and the note
/// says what stopped the read.
fn read_failure(name: &str, failure: Failure) -> Report {
    match failure {
        Failure::Io => Report::unverified(name, "file", "it couldn't be read from disk"),
        Failure::Expired => {
            Report::unverified(name, "file", "it took too long to check completely")
        }
        Failure::Corrupt => Report::unverified(name, "file", "it couldn't be read to its end"),
        Failure::TooLarge | Failure::OverBudget => packed_failure(name, "file", failure),
    }
}

/// One candidate, read as a stream from its first byte. `known_size` is the declared size of a tar
/// entry, charged to the shared budget up front; a decoder charges as it goes, so it passes `None`.
/// `Err` is a failure of the stream itself, which the caller reports in its own terms.
fn examine_stream<'a>(
    name: &str,
    input: Box<dyn Pull + 'a>,
    budget: &Shared,
    limits: Limits,
    depth: usize,
    ext_hit: bool,
    known_size: Option<u64>,
) -> Result<Option<Report>, Failure> {
    if depth > limits.max_nest {
        return Ok(Some(too_nested(name, limits.max_nest)));
    }
    let mut input = input;
    let head = read_head(&mut *input)?;
    let s = sniff(&head);
    if !(ext_hit || s.magic || s.npy || s.zip || s.tar || s.packing.is_some())
        && is_other_known_weights(&head)
    {
        return Ok(None);
    }
    if head.is_empty() {
        return Ok(ext_hit.then(|| Report::unverified(name, "empty", "it is empty")));
    }
    let mut input: Box<dyn Pull + 'a> = Box::new(Prefixed {
        head,
        pos: 0,
        rest: input,
    });
    if depth > 0 && s.tar {
        if let Some(size) = known_size {
            let mut shared = budget.borrow_mut();
            shared.remaining = shared
                .remaining
                .saturating_sub(i64::try_from(size).unwrap_or(i64::MAX));
            if shared.remaining < 0 {
                return Ok(Some(Report::unverified(name, "nested", OVER_BUDGET_NOTE)));
            }
        }
    }
    if s.zip {
        // A zip is read from its central directory, which sits at the end, so its bytes are collected
        // first. This is the one nested case that is not streamed; it is held to the pickle cap and
        // charged to the shared budget as it arrives.
        let whole = match spool(
            Vec::new(),
            &mut *input,
            limits.max_pickle_bytes,
            budget,
            true,
        ) {
            Ok(whole) => whole,
            Err(failure) => return Ok(Some(nested_failure(name, "zip", failure))),
        };
        return Ok(Some(examine_zip(
            name,
            &SliceSource(&whole),
            budget,
            limits,
            depth,
        )));
    }
    if s.npy {
        let mut capped = Capped::stream(input, u64::MAX);
        let deadline = budget.borrow().deadline;
        let report = npy_report(name, &mut capped, deadline, limits);
        return match capped.finish() {
            Some(failure) => Err(failure),
            None => Ok(Some(report)),
        };
    }
    if s.tar {
        return Ok(Some(examine_tar(name, &mut *input, budget, limits, depth)));
    }
    if let Some(packing) = s.packing {
        return Ok(packed(name, packing, input, budget, limits, depth, ext_hit));
    }
    pickle(name, input, budget, limits, depth, s.magic, ext_hit)
}

fn pickle<'a>(
    name: &str,
    input: Box<dyn Pull + 'a>,
    budget: &Shared,
    limits: Limits,
    depth: usize,
    magic: bool,
    ext_hit: bool,
) -> Result<Option<Report>, Failure> {
    // A top level pickle takes the cap its source sets: a file on disk is streamed with none, so the
    // window bounds memory, and an in-memory buffer keeps the pickle cap. A nested pickle is always
    // bounded by the pickle cap.
    let (deadline, top_cap) = {
        let shared = budget.borrow();
        (shared.deadline, shared.top_pickle_cap)
    };
    let cap = if depth == 0 {
        top_cap
    } else {
        limits.max_pickle_bytes
    };
    let mut capped = Capped::stream(input, cap);
    capped.set_declared_cap(limits.max_pickle_bytes);
    let found = pickle_from(name, &mut capped, deadline, limits, magic, ext_hit);
    match capped.finish() {
        Some(failure) => Err(failure),
        None => Ok(found),
    }
}

/// Walks the pickle that `capped` yields and reports it. For a streamed input the caller must
/// still `finish` the stream before it trusts this report.
fn pickle_from(
    name: &str,
    capped: &mut Capped<'_>,
    deadline: Instant,
    limits: Limits,
    magic: bool,
    ext_hit: bool,
) -> Option<Report> {
    let walk = scan_stream(capped, deadline, caps::LEGACY_STREAMS, limits);
    if magic || ext_hit {
        if !magic && walk.imports.is_empty() && walk.ended == 0 {
            return Some(Report::not_a_pickle(name, "opaque", "not a pickle"));
        }
        return Some(verdict(name, "pickle", &walk));
    }
    blind(name, &walk)
}

fn packed<'a>(
    name: &str,
    packing: Packing,
    input: Box<dyn Pull + 'a>,
    budget: &Shared,
    limits: Limits,
    depth: usize,
    ext_hit: bool,
) -> Option<Report> {
    let codec = match packing {
        Packing::Gzip => Codec::Gzip,
        Packing::Bzip2 => Codec::Bzip2,
        Packing::Zlib => Codec::Zlib,
        Packing::Xz => return Some(pending(name, "packed")),
        other => {
            return Some(Report::unverified(
                name,
                "packed",
                &format!(
                    "it is compressed ({}), so what it imports can't be read",
                    other.label()
                ),
            ))
        }
    };
    let label = packing.label();
    let deadline = budget.borrow().deadline;
    let mut stream = Unpacker::new(
        codec,
        Box::new(PullRead(input)),
        limits.max_pickle_bytes,
        budget.clone(),
    );
    let head = match read_head(&mut stream) {
        Ok(head) => head,
        Err(failure) => return Some(packed_failure(name, label, failure)),
    };
    if is_nested(&head) {
        // A nested archive streams through the decoder: a tar is walked as it arrives, and a zip inside
        // is collected by `examine_stream`, since its directory is at the end.
        let inner: Box<dyn Pull + '_> = Box::new(Prefixed {
            head,
            pos: 0,
            rest: Box::new(stream),
        });
        return match examine_stream(name, inner, budget, limits, depth + 1, ext_hit, None) {
            Ok(Some(mut found)) => {
                found.kind = format!("{label}+{}", found.kind);
                Some(found)
            }
            Ok(None) if ext_hit => Some(Report::not_a_pickle(
                name,
                "packed",
                &format!("compressed ({label}), and what is inside holds no pickle"),
            )),
            Ok(None) => None,
            Err(failure) => Some(packed_failure(name, label, failure)),
        };
    }
    let magic = is_magic(&head);
    let other_weights = !(ext_hit || magic) && is_other_known_weights(&head);
    let mut capped = Capped::stream(
        Box::new(Prefixed {
            head,
            pos: 0,
            rest: Box::new(stream),
        }),
        limits.max_pickle_bytes,
    );
    let found = if depth + 1 > limits.max_nest {
        Some(too_nested(name, limits.max_nest))
    } else if other_weights {
        None
    } else {
        pickle_from(name, &mut capped, deadline, limits, magic, ext_hit)
    };
    if let Some(failure) = capped.finish() {
        return Some(damaged_after(name, label, found, failure));
    }
    match found {
        Some(mut found) => {
            found.kind = format!("{label}+{}", found.kind);
            Some(found)
        }
        None if ext_hit => Some(Report::not_a_pickle(
            name,
            "packed",
            &format!("compressed ({label}), and what is inside holds no pickle"),
        )),
        None => None,
    }
}

/// The first `SNIFF_BYTES` of a stream's output, which is all the sniffing reads.
fn read_head(stream: &mut dyn Pull) -> Result<Vec<u8>, Failure> {
    let mut head = vec![0u8; caps::SNIFF_BYTES];
    let mut got = 0;
    while got < head.len() {
        let read = stream.pull(&mut head[got..])?;
        if read == 0 {
            break;
        }
        got += read;
    }
    head.truncate(got);
    Ok(head)
}

/// Adds `added` bytes to a spool's running total, refusing one past the cap or the shared budget. The
/// budget is spent only when `charge` is set; a member that is spooled only to be unpacked is charged
/// by the unpacker instead.
fn admit(
    total: u64,
    added: usize,
    cap: u64,
    budget: &Shared,
    charge: bool,
) -> Result<u64, Failure> {
    let total = total.checked_add(added as u64).ok_or(Failure::TooLarge)?;
    if total > cap {
        return Err(Failure::TooLarge);
    }
    if charge {
        let mut shared = budget.borrow_mut();
        shared.remaining -= added as i64;
        if shared.remaining < 0 {
            return Err(Failure::OverBudget);
        }
    }
    Ok(total)
}

/// The whole of a stream, from its head on, held to `cap` and, when `charge` is set, to the shared
/// budget. The Python `_spool` does the same, checking the deadline before each read.
fn spool(
    head: Vec<u8>,
    member: &mut dyn Pull,
    cap: u64,
    budget: &Shared,
    charge: bool,
) -> Result<Vec<u8>, Failure> {
    let mut total = admit(0, head.len(), cap, budget, charge)?;
    let mut out = head;
    let mut chunk = vec![0u8; caps::COPY_CHUNK];
    loop {
        if Instant::now() > budget.borrow().deadline {
            return Err(Failure::Expired);
        }
        let read = member.pull(&mut chunk)?;
        if read == 0 {
            return Ok(out);
        }
        total = admit(total, read, cap, budget, charge)?;
        out.extend_from_slice(&chunk[..read]);
    }
}

/// A borrowed pull, so a visitor can hand one member's bytes to a nested examination without giving up
/// the archive they come from.
struct ByRef<'b>(&'b mut dyn Pull);

impl Pull for ByRef<'_> {
    fn pull(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
        self.0.pull(out)
    }
}

fn is_nested(head: &[u8]) -> bool {
    head.is_empty()
        || head.starts_with(b"PK\x03\x04")
        || head.starts_with(b"PK\x05\x06")
        || head.starts_with(b"\x93NUMPY")
        || head.get(257..262) == Some(b"ustar".as_slice())
        || sniff_packing(head).is_some()
}

fn is_magic(head: &[u8]) -> bool {
    head.len() >= 2 && head[0] == 0x80 && (2..=5).contains(&head[1])
}

fn too_nested(name: &str, max_nest: usize) -> Report {
    Report::unverified(
        name,
        "nested",
        &format!("it is nested more than {max_nest} levels deep, which isn't checked"),
    )
}

fn packed_failure(name: &str, label: &str, failure: Failure) -> Report {
    let why = match failure {
        Failure::TooLarge => "it is too large once unpacked to check completely",
        Failure::Expired => "it took too long to unpack",
        Failure::OverBudget => "the archives inside it hold too much to check completely",
        Failure::Corrupt => "couldn't be unpacked",
        Failure::Io => "it couldn't be read from disk",
    };
    Report::unverified(
        name,
        "packed",
        &format!("it is compressed ({label}) and {why}"),
    )
}

/// A packed stream that turned out damaged after its pickle was read. A corrupt stream keeps the imports read
/// before the damage, because a dangerous name read is a dangerous name whatever follows it. Any other failure,
/// or a damaged stream that gave no import first, stays unverified.
fn damaged_after(name: &str, label: &str, found: Option<Report>, failure: Failure) -> Report {
    match (failure, found) {
        (Failure::Corrupt, Some(mut report)) if report.state == IMPORTS => {
            report.kind = format!("{label}+{}", report.kind);
            report
        }
        (failure, _) => packed_failure(name, label, failure),
    }
}

/// A zip member that is an archive, spooled whole, failed. The Python scanner reports the same
/// reasons for a zip or tar member, and a corrupt one as that archive's own read failure.
fn nested_failure(name: &str, kind: &str, failure: Failure) -> Report {
    let why = match failure {
        Failure::TooLarge => "it is too large once unpacked to check completely",
        Failure::Expired => "it took too long to unpack",
        Failure::OverBudget => "the archives inside it hold too much to check completely",
        Failure::Corrupt if kind == "tar" => "its contents couldn't be read",
        Failure::Io => "it couldn't be read from disk",
        Failure::Corrupt => zip::UNREADABLE_NOTE,
    };
    Report::unverified(name, kind, why)
}

const OVER_BUDGET_NOTE: &str = "the archives inside it hold too much to check completely";

/// A zip, read through its source. Each member is examined in turn, and the reports are combined.
fn examine_zip<'a>(
    name: &str,
    src: &dyn Source<'a>,
    budget: &Shared,
    limits: Limits,
    depth: usize,
) -> Report {
    let entries = match zip::read_directory_from(src, &limits) {
        Ok(entries) => entries,
        Err(fault) => return Report::unverified(name, "zip", fault.note()),
    };
    let files: Vec<&zip::Entry> = entries.iter().filter(|entry| !entry.is_dir()).collect();
    let torch = files
        .iter()
        .any(|entry| entry.name == "data.pkl" || entry.name.ends_with("/data.pkl"));
    if files.len() > limits.max_members_looked_at {
        return Report::unverified(
            name,
            "zip",
            &format!(
                "it holds {} files, more than are checked",
                group_thousands(files.len())
            ),
        );
    }
    let mut reports = Vec::new();
    let mut examined = 0usize;
    for entry in files {
        if Instant::now() > budget.borrow().deadline {
            return Report::unverified(name, "zip", "it took too long to check completely");
        }
        if torch && zip::is_torch_storage(&entry.name) {
            continue;
        }
        let member = format!("{name}!{}", entry.name);
        let ext_hit = name_says_pickle(&entry.name);
        let found = match examine_member(&member, src, entry, budget, limits, depth + 1, ext_hit) {
            Ok(found) => found,
            Err(fault) => return Report::unverified(name, "zip", fault.note()),
        };
        let Some(found) = found else { continue };
        examined += 1;
        let not_imports = found.state != IMPORTS;
        reports.push(found);
        if examined > limits.max_zip_pickle_members && not_imports {
            return Report::unverified(
                name,
                "zip",
                &format!(
                    "it holds more than {} pickle members, more than are checked",
                    limits.max_zip_pickle_members
                ),
            );
        }
    }
    let kind = if torch { "torch_zip" } else { "zip" };
    combine(name, kind, &reports, "a zip with no pickle inside")
}

/// One zip member, streamed from the archive. `Err` is a fault in the archive as a whole, which the
/// zip's own report carries; `Ok(None)` is a member that is not a candidate.
fn examine_member<'a>(
    name: &str,
    src: &dyn Source<'a>,
    entry: &zip::Entry,
    budget: &Shared,
    limits: Limits,
    depth: usize,
    ext_hit: bool,
) -> Result<Option<Report>, Fault> {
    let deadline = budget.borrow().deadline;
    let member = zip::open_member_from(src, entry, deadline)?;
    match examine_stream(
        name,
        Box::new(member),
        budget,
        limits,
        depth,
        ext_hit,
        Some(entry.size),
    ) {
        Ok(found) => Ok(found),
        Err(_) => Err(Fault::Unreadable),
    }
}

/// The report for a NumPy file read from `capped`. The header is read with no budget and the pickle
/// after it is walked under the pickle budget, as the Python `_npy_walk` does. A file whose header says
/// its data is plain numbers is not a pickle.
fn npy_report(name: &str, capped: &mut Capped<'_>, deadline: Instant, limits: Limits) -> Report {
    let head = match capped.need(12) {
        Ok(head) => head.to_vec(),
        Err(_) => return npy_plain(name),
    };
    if &head[..6] != b"\x93NUMPY" {
        return npy_plain(name);
    }
    let (hlen, start) = if head[6] == 1 {
        (u64::from(u16::from_le_bytes([head[8], head[9]])), 10usize)
    } else {
        (
            u64::from(u32::from_le_bytes([head[8], head[9], head[10], head[11]])),
            12usize,
        )
    };
    if hlen > limits.max_npy_header {
        let mut walk = Walk::new(deadline, limits);
        walk.imports.insert(OVERSIZED_HEADER.to_string());
        return verdict(name, "numpy_object", &walk);
    }
    let extra = (start as u64 + hlen).saturating_sub(12);
    let mut header: Vec<u8> = head[start..].to_vec();
    header.extend_from_slice(capped.read(extra));
    let text: String = header.iter().map(|&b| char::from(b)).collect();
    if !descr_is_object(&text) && !text.contains("object") {
        return npy_plain(name);
    }
    capped.set_limit(limits.max_pickle_bytes);
    let walk = scan_stream(capped, deadline, 1, limits);
    verdict(name, "numpy_object", &walk)
}

fn npy_plain(name: &str) -> Report {
    Report::not_a_pickle(name, "numpy", "plain numbers, no pickle")
}

/// Whether a NumPy header names an object dtype, as the Python regex
/// `['"]descr['"]\s*:\s*['"][|<>=]?O` does. Whitespace is Python's `\s` over the header's latin-1 text,
/// which includes the C1 and no-break spaces, so the same headers are read as objects.
fn descr_is_object(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let quote = |c: char| c == '\'' || c == '"';
    let word: Vec<char> = "descr".chars().collect();
    let skip_space = |mut at: usize| {
        while at < chars.len() && is_python_space(chars[at]) {
            at += 1;
        }
        at
    };
    for start in 0..chars.len() {
        if !quote(chars[start]) {
            continue;
        }
        let mut at = start + 1;
        if chars.get(at..at + word.len()) != Some(word.as_slice()) {
            continue;
        }
        at += word.len();
        if !chars.get(at).is_some_and(|&c| quote(c)) {
            continue;
        }
        at = skip_space(at + 1);
        if chars.get(at) != Some(&':') {
            continue;
        }
        at = skip_space(at + 1);
        if !chars.get(at).is_some_and(|&c| quote(c)) {
            continue;
        }
        at += 1;
        if chars
            .get(at)
            .is_some_and(|&c| matches!(c, '|' | '<' | '>' | '='))
        {
            at += 1;
        }
        if chars.get(at) == Some(&'O') {
            return true;
        }
    }
    false
}

fn is_python_space(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n' | '\u{0b}' | '\u{0c}' | '\r' | '\u{1c}'..='\u{1f}' | ' ' | '\u{85}' | '\u{a0}'
    )
}

/// A tar, walked as a stream. Each regular member is examined in turn, and the reports are combined.
fn examine_tar(
    name: &str,
    input: &mut dyn Pull,
    budget: &Shared,
    limits: Limits,
    depth: usize,
) -> Report {
    let mut reports = Vec::new();
    let mut looked = 0usize;
    let walked = tar::walk(input, &mut |member_name, regular, size, body| {
        looked += 1;
        if looked > limits.max_members_looked_at {
            return Err(WalkError::Tar(TarError::TooMany));
        }
        if Instant::now() > budget.borrow().deadline {
            return Err(WalkError::Stream(Failure::Expired));
        }
        if !regular {
            return Ok(());
        }
        let member = format!("{name}!{member_name}");
        let ext_hit = name_says_pickle(member_name);
        let found = examine_stream(
            &member,
            Box::new(ByRef(body)),
            budget,
            limits,
            depth + 1,
            ext_hit,
            Some(size),
        )
        .map_err(WalkError::Stream)?;
        reports.extend(found);
        Ok(())
    });
    match walked {
        Ok(()) => combine(name, "tar", &reports, "a tar with no pickle inside"),
        Err(WalkError::Tar(TarError::TooMany)) => Report::unverified(
            name,
            "tar",
            &format!(
                "it holds more than {} entries, more than are checked",
                group_thousands(limits.max_members_looked_at)
            ),
        ),
        Err(WalkError::Stream(Failure::Expired)) => {
            Report::unverified(name, "tar", "it took too long to check completely")
        }
        Err(WalkError::Stream(
            failure @ (Failure::TooLarge | Failure::OverBudget | Failure::Io),
        )) => nested_failure(name, "tar", failure),
        Err(_) => {
            let partial = combine(name, "tar", &reports, "a tar with no pickle inside");
            if partial.state == IMPORTS {
                partial
            } else {
                Report::unverified(name, "tar", "its contents couldn't be read")
            }
        }
    }
}

fn group_thousands(value: usize) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// A file with no marker and no pickle extension. A protocol 0 or 1 pickle has no marker, so it is
/// tried; but a text file can begin with a valid opcode letter too. It is accused only when the
/// parse has the shape of a pickle: it reached its end, or it imported a dotted name, called
/// something, and then ran out of file.
fn blind(name: &str, walk: &Walk) -> Option<Report> {
    if walk.incomplete() {
        return (walk.ops > caps::BLIND_MIN_OPS)
            .then(|| Report::unverified(name, "pickle", crate::verdict::TOO_LARGE_NOTE));
    }
    if walk.ended > 0 && !walk.imports.is_empty() {
        return Some(verdict(name, "pickle", walk));
    }
    let named = walk.imports.iter().any(|import| is_dotted_name(import));
    if named && walk.called && walk.exhausted {
        return Some(verdict(name, "pickle", walk));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spool_total_that_would_overflow_is_refused_as_too_large() {
        let budget: Shared = Rc::new(RefCell::new(Budget {
            deadline: Instant::now() + std::time::Duration::from_secs(60),
            remaining: i64::MAX,
            top_pickle_cap: u64::MAX,
        }));
        assert_eq!(
            admit(u64::MAX, 1, u64::MAX, &budget, false),
            Err(Failure::TooLarge)
        );
        assert_eq!(
            admit(u64::MAX - 1, 1, u64::MAX, &budget, false),
            Ok(u64::MAX)
        );
        assert_eq!(admit(5, 1, 5, &budget, false), Err(Failure::TooLarge));
    }

    #[test]
    fn a_known_weights_header_is_not_a_candidate() {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&[0; 16]);
        assert!(is_other_known_weights(&gguf));
        assert!(!is_other_known_weights(b"plain text"));
        let mut claimed = 10u64.to_le_bytes().to_vec();
        claimed.push(b'{');
        assert!(is_other_known_weights(&claimed));
        let mut over = (caps::MAX_KNOWN_WEIGHTS_HEADER + 1).to_le_bytes().to_vec();
        over.push(b'{');
        assert!(!is_other_known_weights(&over));
    }

    #[test]
    fn a_zlib_header_is_confirmed_by_a_trial_decode() {
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, b"x").unwrap();
        let packed = encoder.finish().unwrap();
        assert!(zlib_header_ok(&packed));
        assert!(!zlib_header_ok(&[0x78, 0x9C, 0xFF, 0xFF, 0xFF, 0xFF]));
        assert!(!zlib_header_ok(&[0x78, 0x9D]));
        assert!(!zlib_header_ok(&[0x78]));
    }

    #[test]
    fn the_packing_sniffer_names_each_magic() {
        assert_eq!(sniff_packing(b"\x1f\x8b\x08"), Some(Packing::Gzip));
        assert_eq!(sniff_packing(b"BZh9"), Some(Packing::Bzip2));
        assert_eq!(sniff_packing(b"\xfd7zXZ\x00"), Some(Packing::Xz));
        assert_eq!(sniff_packing(b"\x28\xb5\x2f\xfd"), Some(Packing::Zstd));
        assert_eq!(sniff_packing(b"Rar!\x1a\x07\x00"), Some(Packing::Rar));
        assert_eq!(sniff_packing(b"\x02\x21\x4c\x18"), Some(Packing::Lz4));
        assert_eq!(sniff_packing(b"hello"), None);
    }

    #[test]
    fn a_compressed_pickle_is_streamed_and_an_import_past_40_mib_is_still_found() {
        let mut pickle = vec![0x80u8, 0x03, b'B'];
        pickle.extend_from_slice(&(40u32 * 1024 * 1024).to_le_bytes());
        pickle.resize(pickle.len() + 40 * 1024 * 1024, 0);
        pickle.extend_from_slice(b"cos\nsystem\n(tR.");
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        std::io::Write::write_all(&mut encoder, &pickle).unwrap();
        let packed = encoder.finish().unwrap();
        let deadline = Instant::now() + std::time::Duration::from_secs(120);
        let report = inspect_bytes("m.pkl", &packed, deadline, Limits::default())
            .expect("a gzipped pickle is a candidate");
        assert_eq!(report.kind, "gzip+pickle");
        assert!(report.imports.iter().any(|name| name == "os.system"));
    }

    #[test]
    fn a_raw_xz_stream_is_pending_because_the_wrapper_decodes_it() {
        let report = inspect_bytes("m.pkl", b"\xfd7zXZ\x00rest", later(), Limits::default());
        let report = report.expect("an xz file is always a candidate here");
        assert_eq!(report.state, crate::verdict::UNVERIFIED);
        assert_eq!(report.note.as_deref(), Some(PENDING_NOTE));
    }

    #[test]
    fn group_thousands_puts_commas_in_the_right_places() {
        assert_eq!(group_thousands(4096), "4,096");
        assert_eq!(group_thousands(100), "100");
        assert_eq!(group_thousands(1_000_000), "1,000,000");
    }

    #[test]
    fn a_weights_file_is_skipped_from_its_head_alone_and_a_pickle_name_is_not() {
        let mut safetensors = 10u64.to_le_bytes().to_vec();
        safetensors.extend_from_slice(b"{\"a\":1}");
        assert!(skipped_without_reading("model.safetensors", &safetensors));
        assert!(!skipped_without_reading("model.pkl", &safetensors));
        assert!(!skipped_without_reading(
            "model.safetensors",
            b"PK\x03\x04rest"
        ));
    }

    #[test]
    fn the_object_dtype_is_read_the_way_the_python_regex_reads_it() {
        assert!(descr_is_object("{'descr': '|O', 'fortran_order': False}"));
        assert!(descr_is_object("{\"descr\":\"<O\"}"));
        assert!(descr_is_object("{'descr':\t'>O'}"));
        assert!(descr_is_object("{'descr':\u{a0}'=O'}"));
        assert!(!descr_is_object("{'descr': '<f4'}"));
        assert!(
            descr_is_object("{'descr': '|OO'}"),
            "the Python pattern has no end anchor, so a longer code still matches"
        );
        assert!(!descr_is_object("{'descr': '|!O'}"));
        assert!(!descr_is_object("{descr: 'O'}"));
    }

    use crate::verdict::{NOT_A_PICKLE, TENSOR_ONLY, UNVERIFIED};
    use crate::zip::testing::{build, crc_of, spec, Spec};
    use std::io::Write;
    use std::time::Duration;

    const HOSTILE: &[u8] =
        b"\x80\x04\x8c\x05posix\x94\x8c\x06system\x94\x93\x94\x8c\x0aecho pwned\x94\x85\x94R.";
    const TENSOR_ONLY_PICKLE: &[u8] = b"\x80\x02}q\x00(X\x01\x00\x00\x00aq\x01K\x01u.";

    fn later() -> Instant {
        Instant::now() + Duration::from_secs(120)
    }

    fn npy(descr: &str, payload: &[u8]) -> Vec<u8> {
        let header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (1,), }}");
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn a_zip_with_a_hostile_member_is_flagged_by_its_member_path_stored_or_deflated() {
        for method in [0u16, 8] {
            let zip = build(&[spec("model/head.pkl", method, HOSTILE)]);
            let report = inspect_bytes("model.zip", &zip, later(), Limits::default())
                .expect("a zip is a candidate");
            assert_eq!(report.state, IMPORTS, "method {method}");
            assert_eq!(report.kind, "zip");
            assert_eq!(
                report.note.as_deref(),
                Some("found in model.zip!model/head.pkl")
            );
            assert!(report.imports.iter().any(|name| name == "posix.system"));
            assert!(report
                .fingerprint
                .as_deref()
                .is_some_and(|f| f.starts_with("v2:")));
        }
    }

    #[test]
    fn a_torch_zip_reads_data_pkl_and_skips_its_storage_members() {
        let zip = build(&[
            spec("arc/data.pkl", 0, TENSOR_ONLY_PICKLE),
            spec("arc/data/0", 0, HOSTILE),
        ]);
        let report = inspect_bytes("arc.pt", &zip, later(), Limits::default()).unwrap();
        assert_eq!(report.kind, "torch_zip");
        assert_eq!(report.state, TENSOR_ONLY);
    }

    #[test]
    fn a_zip_member_with_no_pickle_name_or_bytes_is_not_a_pickle() {
        let zip = build(&[spec("readme.txt", 8, b"just prose, nothing to see here\n")]);
        let report = inspect_bytes("model.zip", &zip, later(), Limits::default()).unwrap();
        assert_eq!(report.state, NOT_A_PICKLE);
        assert_eq!(report.note.as_deref(), Some("a zip with no pickle inside"));
    }

    #[test]
    fn a_bzip2_member_is_read_and_an_lzma_member_fails_the_whole_zip() {
        let mut enc = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::default());
        enc.write_all(HOSTILE).unwrap();
        let stored = enc.finish().unwrap();
        let bz = Spec {
            name: "m.pkl",
            method: 12,
            flags: 0,
            size: HOSTILE.len() as u32,
            crc: crc_of(HOSTILE),
            stored,
        };
        let zip = build(&[bz]);
        let report = inspect_bytes("m.zip", &zip, later(), Limits::default()).unwrap();
        assert_eq!(report.state, IMPORTS);
        let lzma = build(&[spec("m.pkl", 14, HOSTILE)]);
        let report = inspect_bytes("m.zip", &lzma, later(), Limits::default()).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(report.note.as_deref(), Some(zip::UNREADABLE_NOTE));
    }

    #[test]
    fn a_zip_inside_a_zip_is_examined_and_its_import_reaches_the_outer_report() {
        let inner = build(&[spec("deep/x.pkl", 8, HOSTILE)]);
        let outer = build(&[spec("inner.zip", 0, &inner)]);
        let report = inspect_bytes("outer.zip", &outer, later(), Limits::default()).unwrap();
        assert_eq!(report.state, IMPORTS);
        assert!(report.imports.iter().any(|name| name == "posix.system"));
    }

    #[test]
    fn a_zip_inside_a_zip_over_the_shared_budget_is_unverified_with_the_plain_reason() {
        let inner = build(&[spec("deep/x.pkl", 8, HOSTILE)]);
        let outer = build(&[spec("inner.zip", 0, &inner)]);
        let limits = Limits {
            max_unpacked_bytes: 16,
            ..Limits::default()
        };
        let report = inspect_bytes("outer.zip", &outer, later(), limits).unwrap();
        assert_eq!(report.state, "unverified");
        assert_eq!(
            report.note.as_deref(),
            Some("outer.zip!inner.zip: the archives inside it hold too much to check completely")
        );
    }

    #[test]
    fn a_pickle_member_longer_than_one_window_is_streamed_and_its_import_is_found() {
        let mut pickle = b"\x80\x03B".to_vec();
        pickle.extend_from_slice(&(3u32 * 1024 * 1024).to_le_bytes());
        pickle.resize(pickle.len() + 3 * 1024 * 1024, 0);
        pickle.extend_from_slice(b"cposix\nsystem\n(S'x'\ntR.");
        let zip = build(&[spec("big.pkl", 8, &pickle)]);
        let report = inspect_bytes("big.zip", &zip, later(), Limits::default()).unwrap();
        assert_eq!(report.state, IMPORTS);
        assert!(report.imports.iter().any(|name| name == "posix.system"));
    }

    #[test]
    fn a_numpy_object_array_is_read_and_a_plain_one_is_not() {
        let object =
            inspect_bytes("arr.npy", &npy("|O", HOSTILE), later(), Limits::default()).unwrap();
        assert_eq!(object.kind, "numpy_object");
        assert_eq!(object.state, IMPORTS);
        assert!(object.imports.iter().any(|name| name == "posix.system"));
        let plain = inspect_bytes(
            "arr.npy",
            &npy("<f4", &[0u8; 16]),
            later(),
            Limits::default(),
        )
        .unwrap();
        assert_eq!(plain.kind, "numpy");
        assert_eq!(plain.state, NOT_A_PICKLE);
        assert_eq!(plain.note.as_deref(), Some("plain numbers, no pickle"));
    }

    #[test]
    fn an_object_array_whose_payload_is_not_a_pickle_is_not_a_pickle() {
        let report = inspect_bytes(
            "arr.npy",
            &npy("|O", b"\xff\xff\xff"),
            later(),
            Limits::default(),
        )
        .unwrap();
        assert_eq!(report.kind, "numpy_object");
        assert_eq!(report.state, NOT_A_PICKLE);
    }

    #[test]
    fn an_oversized_numpy_header_is_flagged_by_name_and_never_read() {
        let limits = Limits::default();
        let mut oversized = b"\x93NUMPY\x02\x00".to_vec();
        oversized.extend_from_slice(&(limits.max_npy_header as u32 + 1).to_le_bytes());
        let report = inspect_bytes("arr.npy", &oversized, later(), limits).unwrap();
        assert_eq!(report.state, IMPORTS);
        assert_eq!(
            report.imports,
            vec!["<an oversized array header>".to_string()]
        );
    }

    #[test]
    fn a_numpy_object_array_inside_a_zip_is_streamed_from_the_member() {
        let zip = build(&[spec("weights.npy", 8, &npy("|O", HOSTILE))]);
        let report = inspect_bytes("w.npz", &zip, later(), Limits::default()).unwrap();
        assert_eq!(report.state, IMPORTS);
        assert!(report.imports.iter().any(|name| name == "posix.system"));
    }

    fn gzip_of(data: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(data).unwrap();
        encoder.finish().unwrap()
    }

    fn zlib_of(data: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(data).unwrap();
        encoder.finish().unwrap()
    }

    fn bzip2_of(data: &[u8]) -> Vec<u8> {
        let mut encoder = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::fast());
        encoder.write_all(data).unwrap();
        encoder.finish().unwrap()
    }

    /// One tar entry: a 512 byte header, then the body padded to a block.
    fn tar_entry(name: &str, typeflag: u8, body: &[u8]) -> Vec<u8> {
        let mut block = vec![0u8; 512];
        block[..name.len()].copy_from_slice(name.as_bytes());
        block[100..107].copy_from_slice(b"0000644");
        block[124..135].copy_from_slice(format!("{:011o}", body.len()).as_bytes());
        block[156] = typeflag;
        block[257..265].copy_from_slice(b"ustar\x0000");
        block[148..156].copy_from_slice(b"        ");
        let sum: u32 = block.iter().map(|&b| u32::from(b)).sum();
        block[148..154].copy_from_slice(format!("{sum:06o}").as_bytes());
        block[154] = 0;
        block[155] = b' ';
        block.extend_from_slice(body);
        block.resize(block.len().div_ceil(512) * 512, 0);
        block
    }

    fn tar_of(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut out = entries.concat();
        out.extend_from_slice(&[0u8; 1024]);
        out
    }

    fn scan(name: &str, data: &[u8]) -> Option<Report> {
        inspect_bytes(name, data, later(), Limits::default())
    }

    fn scan_with(name: &str, data: &[u8], limits: Limits) -> Option<Report> {
        inspect_bytes(name, data, later(), limits)
    }

    #[test]
    fn a_gzip_zlib_or_bzip2_pickle_is_unpacked_and_its_import_found() {
        for (label, packed) in [
            ("gzip", gzip_of(HOSTILE)),
            ("zlib", zlib_of(HOSTILE)),
            ("bzip2", bzip2_of(HOSTILE)),
        ] {
            for name in ["m.pkl", "m.dat"] {
                let report = scan(name, &packed).expect("a packed pickle is a candidate");
                assert_eq!(report.state, IMPORTS, "{label} {name}");
                assert_eq!(report.kind, format!("{label}+pickle"), "{label} {name}");
                assert!(report.imports.iter().any(|n| n == "posix.system"));
            }
        }
    }

    #[test]
    fn a_compression_the_port_cannot_read_is_unverified_and_named() {
        let cases: [(&[u8], &str); 5] = [
            (b"\x28\xb5\x2f\xfdrest", "zstd"),
            (b"7z\xbc\xaf\x27\x1crest", "7z"),
            (b"Rar!\x1a\x07rest", "rar"),
            (b"\x04\x22\x4d\x18rest", "lz4"),
            (b"\x02\x21\x4c\x18rest", "lz4"),
        ];
        for (bytes, label) in cases {
            let report = scan("m.dat", bytes).expect("a packed file is a candidate");
            assert_eq!(report.state, UNVERIFIED, "{label}");
            assert_eq!(report.kind, "packed");
            assert_eq!(
                report.note.as_deref(),
                Some(
                    format!("it is compressed ({label}), so what it imports can't be read")
                        .as_str()
                )
            );
        }
    }

    #[test]
    fn a_packed_file_holding_weights_is_ignored_unless_its_name_says_pickle() {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&[0u8; 64]);
        let packed = gzip_of(&gguf);
        assert!(scan("model.gz", &packed).is_none());
        let named = scan("model.pkl", &packed).expect("a pickle name makes it a candidate");
        assert_eq!(named.state, NOT_A_PICKLE);
        assert_eq!(named.kind, "gzip+opaque");
    }

    #[test]
    fn a_gzip_stream_that_is_cut_short_is_unverified_not_cleared() {
        let packed = gzip_of(&vec![7u8; 100_000]);
        let report = scan("m.pkl", &packed[..packed.len() - 20]).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some("it is compressed (gzip) and couldn't be unpacked")
        );
    }

    #[test]
    fn a_packed_pickle_over_the_cap_or_the_budget_is_unverified_with_its_own_reason() {
        let packed = gzip_of(&vec![0u8; 50_000]);
        let small_cap = Limits {
            max_pickle_bytes: 1000,
            ..Limits::default()
        };
        let report = scan_with("m.pkl", &packed, small_cap).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some("it is compressed (gzip) and it is too large once unpacked to check completely")
        );
        let small_budget = Limits {
            max_unpacked_bytes: 1000,
            ..Limits::default()
        };
        let report = scan_with("m.pkl", &packed, small_budget).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some(
                "it is compressed (gzip) and the archives inside it hold too much to check completely"
            )
        );
    }

    #[test]
    fn a_packed_stream_inside_a_packed_stream_is_followed_and_the_depth_is_bounded() {
        let twice = gzip_of(&zlib_of(HOSTILE));
        let report = scan("m.pkl", &twice).unwrap();
        assert_eq!(report.state, IMPORTS);
        assert_eq!(report.kind, "gzip+zlib+pickle");
        let shallow = Limits {
            max_nest: 1,
            ..Limits::default()
        };
        let report = scan_with("m.pkl", &twice, shallow).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(report.kind, "gzip+zlib+nested");
        let report = scan_with(
            "m.pkl",
            &gzip_of(HOSTILE),
            Limits {
                max_nest: 0,
                ..Limits::default()
            },
        )
        .unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(report.kind, "gzip+nested");
        assert_eq!(
            report.note.as_deref(),
            Some("it is nested more than 0 levels deep, which isn't checked")
        );
    }

    #[test]
    fn a_tar_is_walked_and_a_hostile_member_is_flagged_by_its_path() {
        let data = tar_of(&[
            tar_entry("docs/", b'5', b""),
            tar_entry("readme.txt", b'0', b"prose, nothing to see\n"),
            tar_entry("weights/head.pkl", b'0', HOSTILE),
        ]);
        let report = scan("model.tar", &data).expect("a tar is a candidate");
        assert_eq!(report.state, IMPORTS);
        assert_eq!(report.kind, "tar");
        assert_eq!(
            report.note.as_deref(),
            Some("found in model.tar!weights/head.pkl")
        );
        assert!(report.imports.iter().any(|n| n == "posix.system"));
    }

    #[test]
    fn a_tar_with_nothing_pickle_shaped_says_so() {
        let data = tar_of(&[
            tar_entry("docs/", b'5', b""),
            tar_entry("readme.txt", b'0', b"prose, nothing to see\n"),
        ]);
        let report = scan("model.tar", &data).unwrap();
        assert_eq!(report.state, NOT_A_PICKLE);
        assert_eq!(report.note.as_deref(), Some("a tar with no pickle inside"));
    }

    #[test]
    fn a_tar_with_more_entries_than_are_looked_at_is_unverified() {
        let data = tar_of(&[
            tar_entry("a.txt", b'0', b"a"),
            tar_entry("b.txt", b'0', b"b"),
        ]);
        let limits = Limits {
            max_members_looked_at: 1,
            ..Limits::default()
        };
        let report = scan_with("model.tar", &data, limits).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some("it holds more than 1 entries, more than are checked")
        );
    }

    #[test]
    fn a_tar_cut_inside_a_member_is_unverified_not_cleared() {
        let data = tar_of(&[tar_entry("big.bin", b'0', &[1u8; 5000])]);
        let report = scan("model.tar", &data[..1024]).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some("its contents couldn't be read")
        );
    }

    #[test]
    fn a_tar_inside_a_gzip_is_walked_as_it_is_unpacked() {
        let data = gzip_of(&tar_of(&[tar_entry("head.pkl", b'0', HOSTILE)]));
        let report = scan("model.tgz", &data).unwrap();
        assert_eq!(report.state, IMPORTS);
        assert_eq!(report.kind, "gzip+tar");
    }

    #[test]
    fn a_tar_inside_a_tar_is_charged_to_the_budget_by_its_declared_size() {
        let inner = tar_of(&[tar_entry("head.pkl", b'0', HOSTILE)]);
        let outer = tar_of(&[tar_entry("inner.tar", b'0', &inner)]);
        let report = scan("outer.tar", &outer).unwrap();
        assert_eq!(report.state, IMPORTS);
        let tight = Limits {
            max_unpacked_bytes: 100,
            ..Limits::default()
        };
        let report = scan_with("outer.tar", &outer, tight).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert!(report.note.as_deref().is_some_and(
            |note| note.ends_with("the archives inside it hold too much to check completely")
        ));
    }

    #[test]
    fn a_zip_inside_a_tar_is_spooled_and_examined() {
        let inner = build(&[spec("deep/x.pkl", 8, HOSTILE)]);
        let outer = tar_of(&[tar_entry("inner.zip", b'0', &inner)]);
        let report = scan("outer.tar", &outer).unwrap();
        assert_eq!(report.state, IMPORTS);
    }

    #[test]
    fn a_nested_zip_over_the_cap_or_the_budget_is_unverified_with_its_own_reason() {
        let inner = build(&[spec("deep/x.pkl", 0, &vec![0u8; 4000])]);
        let outer = build(&[spec("inner.zip", 0, &inner)]);
        let small_cap = Limits {
            max_pickle_bytes: 1000,
            ..Limits::default()
        };
        let report = scan_with("outer.zip", &outer, small_cap).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert!(report.note.as_deref().is_some_and(
            |note| note.ends_with("it is too large once unpacked to check completely")
        ));
        let small_budget = Limits {
            max_unpacked_bytes: 1000,
            ..Limits::default()
        };
        let report = scan_with("outer.zip", &outer, small_budget).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert!(report.note.as_deref().is_some_and(
            |note| note.ends_with("the archives inside it hold too much to check completely")
        ));
    }

    #[test]
    fn a_zip_with_more_files_than_are_looked_at_is_unverified() {
        let zip = build(&[
            spec("a.txt", 0, b"a"),
            spec("b.txt", 0, b"b"),
            spec("c.txt", 0, b"c"),
        ]);
        let limits = Limits {
            max_members_looked_at: 2,
            ..Limits::default()
        };
        let report = scan_with("m.zip", &zip, limits).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some("it holds 3 files, more than are checked")
        );
    }

    #[test]
    fn a_zip_with_too_many_clean_pickle_members_is_unverified() {
        let zip = build(&[
            spec("a.pkl", 0, TENSOR_ONLY_PICKLE),
            spec("b.pkl", 0, TENSOR_ONLY_PICKLE),
        ]);
        let limits = Limits {
            max_zip_pickle_members: 1,
            ..Limits::default()
        };
        let report = scan_with("m.zip", &zip, limits).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some("it holds more than 1 pickle members, more than are checked")
        );
        let report = scan("m.zip", &zip).unwrap();
        assert_eq!(report.state, TENSOR_ONLY);
    }

    #[test]
    fn a_zip_whose_directory_is_unreadable_is_unverified() {
        let report = scan(
            "m.zip",
            b"PK\x03\x04 and then nothing a directory could use",
        )
        .unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(report.kind, "zip");
    }

    #[test]
    fn a_tar_in_a_zip_over_the_budget_is_unverified() {
        let inner = tar_of(&[tar_entry("head.pkl", b'0', HOSTILE)]);
        let zip = build(&[spec("inner.tar", 0, &inner)]);
        let report = scan("m.zip", &zip).unwrap();
        assert_eq!(report.state, IMPORTS);
        let tight = Limits {
            max_unpacked_bytes: 100,
            ..Limits::default()
        };
        let report = scan_with("m.zip", &zip, tight).unwrap();
        assert_eq!(report.state, UNVERIFIED);
    }

    #[test]
    fn a_short_numpy_file_is_plain_and_a_second_version_header_is_read() {
        let report = scan("a.npy", b"\x93NUMPY\x01").unwrap();
        assert_eq!(report.state, NOT_A_PICKLE);
        assert_eq!(report.kind, "numpy");
        let header = "{'descr': '|O', 'fortran_order': False, 'shape': (1,), }";
        let mut v2 = b"\x93NUMPY\x02\x00".to_vec();
        v2.extend_from_slice(&(header.len() as u32).to_le_bytes());
        v2.extend_from_slice(header.as_bytes());
        v2.extend_from_slice(HOSTILE);
        let report = scan("a.npy", &v2).unwrap();
        assert_eq!(report.state, IMPORTS);
        assert_eq!(report.kind, "numpy_object");
    }

    #[test]
    fn a_numpy_header_that_mentions_object_outside_its_dtype_is_still_read() {
        let header = "{'descr': '<f4', 'note': 'object', 'fortran_order': False, 'shape': (1,), }";
        let mut data = b"\x93NUMPY\x01\x00".to_vec();
        data.extend_from_slice(&(header.len() as u16).to_le_bytes());
        data.extend_from_slice(header.as_bytes());
        data.extend_from_slice(HOSTILE);
        let report = scan("a.npy", &data).unwrap();
        assert_eq!(report.kind, "numpy_object");
        assert_eq!(report.state, IMPORTS);
    }

    #[test]
    fn a_dtype_is_an_object_only_when_the_whole_pattern_matches() {
        for text in [
            "{'descr' '|O'}",
            "{'desc': '|O'}",
            "{'descr': |O}",
            "{'descr': '<f4'}",
            "{'descr':",
            "{'descr': '",
            "{'descr'",
            "descr",
            "",
        ] {
            assert!(!descr_is_object(text), "{text:?}");
        }
        assert!(descr_is_object("{'descr':'O'}"));
        assert!(descr_is_object("{'descr' \u{0b}:\u{1c}'O'}"));
        assert!(descr_is_object("x'y{\"descr\": \"|O\"}"));
    }

    #[test]
    fn a_file_that_cannot_be_opened_is_unverified_as_unreadable() {
        let missing = std::path::Path::new("/nonexistent-sz-scan-test-folder/model.pkl");
        let report = inspect_file("model.pkl", missing, later(), Limits::default()).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some("it couldn't be read from disk")
        );
    }

    #[test]
    fn a_scan_already_past_its_deadline_is_unverified_as_too_slow() {
        let past = Instant::now() - Duration::from_secs(1);
        let report = inspect_bytes("m.pkl", HOSTILE, past, Limits::default()).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some("it took too long to check completely")
        );
    }

    #[test]
    fn a_head_that_names_a_container_is_never_skipped_unread() {
        let mut gguf_after = b"GGUF".to_vec();
        gguf_after.extend_from_slice(&[0u8; 8]);
        assert!(skipped_without_reading("model.gguf", &gguf_after));
        let mut tar_head = vec![0u8; 300];
        tar_head[257..262].copy_from_slice(b"ustar");
        let heads: [&[u8]; 5] = [
            b"\x80\x04 pickle magic",
            b"\x93NUMPY plus bytes",
            b"\x1f\x8b gzip magic",
            b"PK\x03\x04 a zip",
            &tar_head,
        ];
        for head in heads {
            assert!(!skipped_without_reading("model.gguf", head));
        }
        assert!(!skipped_without_reading("model.bin", &gguf_after));
        assert!(!skipped_without_reading(
            "model.gguf",
            b"plain text, not weights"
        ));
    }

    #[test]
    fn a_blind_parse_that_runs_out_of_budget_is_reported_only_past_the_opcode_floor() {
        let long = vec![b'N'; 3000];
        let limits = Limits {
            max_ops: 1500,
            ..Limits::default()
        };
        let report = scan_with("m.dat", &long, limits).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(report.kind, "pickle");
        assert_eq!(report.note.as_deref(), Some(crate::verdict::TOO_LARGE_NOTE));
        let few = Limits {
            max_ops: 500,
            ..Limits::default()
        };
        assert!(scan_with("m.dat", &long, few).is_none());
        let short = vec![b'N'; 20];
        assert!(scan_with("m.dat", &short, limits).is_none());
    }

    /// A source whose reads fail where asked, to prove a read failure is reported and never cleared.
    struct Failing {
        fail_head: bool,
    }

    impl<'a> Source<'a> for Failing {
        fn len(&self) -> u64 {
            64
        }

        fn read_at(&self, _at: u64, buf: &mut [u8]) -> Result<(), Failure> {
            if self.fail_head {
                return Err(Failure::Io);
            }
            buf.fill(0);
            Ok(())
        }

        fn reader(&self, _at: u64, _len: u64) -> Result<Box<dyn std::io::Read + 'a>, Failure> {
            Err(Failure::Corrupt)
        }
    }

    #[test]
    fn a_source_that_fails_to_read_is_unverified_with_the_reason() {
        let head = inspect_source(
            "m.pkl",
            &Failing { fail_head: true },
            later(),
            Limits::default(),
            u64::MAX,
        )
        .unwrap();
        assert_eq!(head.state, UNVERIFIED);
        assert_eq!(head.note.as_deref(), Some("it couldn't be read from disk"));
        let body = inspect_source(
            "m.pkl",
            &Failing { fail_head: false },
            later(),
            Limits::default(),
            u64::MAX,
        )
        .unwrap();
        assert_eq!(body.state, UNVERIFIED);
        assert_eq!(body.note.as_deref(), Some("it couldn't be read to its end"));
    }

    #[test]
    fn a_zlib_header_with_a_window_larger_than_allowed_is_not_zlib() {
        assert!(!zlib_header_ok(&[0x88, 0x1C]));
        assert!(zlib_header_ok(&zlib_of(b"x")));
    }

    #[test]
    fn nesting_past_the_limit_is_refused_where_a_packed_stream_holds_another() {
        let limits = Limits {
            max_nest: 0,
            ..Limits::default()
        };
        let report = scan_with("m.pkl", &gzip_of(&zlib_of(HOSTILE)), limits).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(report.kind, "gzip+nested");
    }

    #[test]
    fn a_packed_stream_holding_nothing_is_empty_when_named_a_pickle_and_ignored_otherwise() {
        let report = scan("m.pkl", &gzip_of(b"")).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(report.kind, "gzip+empty");
        assert_eq!(report.note.as_deref(), Some("it is empty"));
        assert!(scan("m.dat", &gzip_of(b"")).is_none());
    }

    #[test]
    fn a_weights_file_inside_a_tar_is_not_a_candidate() {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend_from_slice(&[0u8; 64]);
        let data = tar_of(&[tar_entry("w.gguf", b'0', &gguf)]);
        let report = scan("model.tar", &data).unwrap();
        assert_eq!(report.state, NOT_A_PICKLE);
        assert_eq!(report.note.as_deref(), Some("a tar with no pickle inside"));
    }

    #[test]
    fn a_tar_damaged_after_a_dangerous_entry_keeps_the_import() {
        let mut garbage = vec![0x41u8; 512];
        garbage.extend_from_slice(&[0u8; 512]);
        let tar = [tar_entry("a.pkl", b'0', HOSTILE), garbage].concat();
        let report = scan("m.tar", &tar).expect("a tar is a candidate");
        assert_eq!(report.state, IMPORTS);
        assert!(report.imports.iter().any(|n| n == "posix.system"));
        assert_eq!(report.note.as_deref(), Some("found in m.tar!a.pkl"));
    }

    #[test]
    fn a_tar_damaged_before_any_entry_stays_unverified() {
        let mut damaged = tar_entry("a.pkl", b'0', HOSTILE);
        damaged[148] = b'9';
        let tar = [damaged, tar_entry("b.pkl", b'0', HOSTILE)].concat();
        let report = scan("m.tar", &tar).expect("a tar is a candidate");
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some("its contents couldn't be read")
        );
    }

    #[test]
    fn a_zlib_stream_truncated_after_a_dangerous_import_keeps_the_import() {
        let mut pickle = HOSTILE[..HOSTILE.len() - 1].to_vec();
        pickle.push(b'X');
        pickle.extend_from_slice(&60_000u32.to_le_bytes());
        pickle.extend(std::iter::repeat_n(b'a', 60_000));
        pickle.push(b'.');
        let packed = zlib_of(&pickle);
        let cut = &packed[..packed.len() - 4];
        let report = scan("model", cut).expect("a packed pickle is a candidate");
        assert_eq!(report.state, IMPORTS);
        assert_eq!(report.kind, "zlib+pickle");
        assert!(report.imports.iter().any(|n| n == "posix.system"));
        assert_eq!(report.note, None);
    }

    #[test]
    fn a_zlib_stream_truncated_before_any_import_is_not_reported_as_imports() {
        let packed = zlib_of(TENSOR_ONLY_PICKLE);
        let cut = &packed[..packed.len() - 4];
        let report = scan("model", cut).expect("a packed pickle is a candidate");
        assert_ne!(report.state, IMPORTS);
    }

    #[test]
    fn a_zip_inside_a_zip_with_a_damaged_member_is_unverified_as_unreadable() {
        let inner = build(&[spec("deep/x.pkl", 0, HOSTILE)]);
        let mut damaged = spec("inner.zip", 0, &inner);
        damaged.crc ^= 1;
        let outer = build(&[damaged]);
        let report = scan("outer.zip", &outer).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(report.kind, "zip");
        assert_eq!(report.note.as_deref(), Some(zip::UNREADABLE_NOTE));
    }

    #[test]
    fn a_zip_scanned_past_its_deadline_is_unverified_as_too_slow() {
        let zip = build(&[spec("a.pkl", 0, HOSTILE)]);
        let past = Instant::now() - Duration::from_secs(1);
        let report = inspect_bytes("m.zip", &zip, past, Limits::default()).unwrap();
        assert_eq!(report.state, UNVERIFIED);
        assert_eq!(
            report.note.as_deref(),
            Some("it took too long to check completely")
        );
    }

    #[test]
    fn a_data_pkl_at_the_top_of_a_zip_makes_it_a_torch_archive() {
        let zip = build(&[
            spec("data.pkl", 0, TENSOR_ONLY_PICKLE),
            spec("data/0", 0, HOSTILE),
        ]);
        let report = scan("m.pt", &zip).unwrap();
        assert_eq!(report.kind, "torch_zip");
        assert_eq!(report.state, TENSOR_ONLY);
    }

    #[test]
    fn a_zip_with_more_flagged_pickles_than_the_member_cap_is_still_flagged() {
        let zip = build(&[spec("a.pkl", 0, HOSTILE), spec("b.pkl", 0, HOSTILE)]);
        let limits = Limits {
            max_zip_pickle_members: 1,
            ..Limits::default()
        };
        let report = scan_with("m.zip", &zip, limits).unwrap();
        assert_eq!(report.state, IMPORTS);
    }

    #[test]
    fn an_unmarked_protocol_zero_pickle_is_flagged_whether_or_not_it_reaches_its_stop() {
        let finished = b"cos\nsystem\n(S'x'\ntR.";
        let report = scan("m.dat", finished).unwrap();
        assert_eq!(report.state, IMPORTS);
        assert!(report.imports.iter().any(|n| n == "os.system"));
        let cut = b"cos\nsystem\n(S'x'\ntR";
        let report = scan("m.dat", cut).unwrap();
        assert_eq!(report.state, IMPORTS);
    }
}
