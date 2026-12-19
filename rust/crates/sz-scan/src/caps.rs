// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Every hard bound the scanner enforces, as a named constant. The names match the Python scanner
//! (`picklescan.py`), so the parity test can compare the two sets. `MAX_DISTINCT_IMPORTS` is new in
//! the port: the Python scanner keeps every distinct import name it sees, and the port will not let
//! that set grow without bound.

pub const MAX_PICKLE_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_OPS: u64 = 20_000_000;
pub const MAX_SCAN_SECONDS: u64 = 20;
pub const MAX_STRINGS: usize = 256;
pub const MAX_STRING_CHARS: usize = 1024;
pub const MAX_REPORTED_IMPORTS: usize = 20;
pub const LEGACY_STREAMS: usize = 5;
pub const SNIFF_BYTES: usize = 4096;
/// A blind (unmarked) parse that hits a limit is reported only when it ran this many opcodes.
pub const BLIND_MIN_OPS: u64 = 1000;
/// The deadline is checked once per this many opcodes, as the Python scanner does.
pub const DEADLINE_EVERY_OPS: u64 = 10_000;
pub const MAX_DISTINCT_IMPORTS: usize = 100_000;
pub const MAX_KNOWN_WEIGHTS_HEADER: u64 = 100 * 1024 * 1024;
/// Entries a zip directory may hold, and the bytes its directory may take. Checked before the directory is parsed.
pub const MAX_ZIP_ENTRIES: usize = 100_000;
pub const MAX_ZIP_DIRECTORY_BYTES: u64 = 16 * 1024 * 1024;
/// Pickle members of one zip that are examined in full. A zip with more pickles than this, all unflagged, is unverified.
pub const MAX_ZIP_PICKLE_MEMBERS: usize = 16;
/// The largest NumPy header read. A larger one is flagged, not read.
pub const MAX_NPY_HEADER: u64 = 64 * 1024;
/// The opcode names kept to fingerprint a payload's shape. Shared by every stream of one payload.
pub const MAX_SHAPE_OPS: usize = 4096;
/// How many levels of container may be unpacked inside one top level file.
pub const MAX_NEST: usize = 4;
/// Entries of one tar that are looked at. Every header counts, directories and links included.
pub const MAX_MEMBERS_LOOKED_AT: usize = 4096;
/// Bytes copied out of containers for one top level file, across every level of nesting.
pub const MAX_UNPACKED_BYTES: i64 = 1024 * 1024 * 1024;
/// The size of one read while a container is unpacked. It is also the window the pickle reader holds
/// at once, and the largest single value or line it decodes (see `genops::WINDOW`).
pub const COPY_CHUNK: usize = 1024 * 1024;
/// Memo slots kept. A pickle that memoises more is flagged incomplete rather than held in full.
pub const MAX_MEMO_ENTRIES: usize = 262_144;
/// Text bytes the memo keeps. Past this, a memoised text is dropped and the walk is flagged.
pub const MAX_MEMO_TEXT_BYTES: usize = 16 * 1024 * 1024;
/// Bytes of distinct import names kept in one stream. Past this the walk stops, as with the count cap.
pub const MAX_IMPORT_BYTES: usize = 16 * 1024 * 1024;

pub const PICKLE_EXTENSIONS: [&str; 9] = [
    ".pt", ".pth", ".bin", ".ckpt", ".pkl", ".pickle", ".joblib", ".npy", ".npz",
];

/// The limits one scan runs under. `Default` is the production set, and the Python wrapper passes its
/// own module constants on every call, so the bounds it reads (and the ones a test overrides) are the
/// bounds that are enforced. Tests shrink them to prove a bound is exact: one byte under passes, one byte
/// over is refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    pub max_pickle_bytes: u64,
    pub max_ops: u64,
    pub max_distinct_imports: usize,
    /// Wall clock for one top level file, across everything nested inside it. Negative means already expired.
    pub max_scan_seconds: f64,
    pub max_nest: usize,
    pub max_unpacked_bytes: i64,
    pub max_members_looked_at: usize,
    pub max_zip_entries: usize,
    pub max_zip_directory_bytes: u64,
    pub max_zip_pickle_members: usize,
    pub max_npy_header: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_pickle_bytes: MAX_PICKLE_BYTES,
            max_ops: MAX_OPS,
            max_distinct_imports: MAX_DISTINCT_IMPORTS,
            max_scan_seconds: MAX_SCAN_SECONDS as f64,
            max_nest: MAX_NEST,
            max_unpacked_bytes: MAX_UNPACKED_BYTES,
            max_members_looked_at: MAX_MEMBERS_LOOKED_AT,
            max_zip_entries: MAX_ZIP_ENTRIES,
            max_zip_directory_bytes: MAX_ZIP_DIRECTORY_BYTES,
            max_zip_pickle_members: MAX_ZIP_PICKLE_MEMBERS,
            max_npy_header: MAX_NPY_HEADER,
        }
    }
}
