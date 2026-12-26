// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! `inspect_source` is the public door for a caller's own `Source`. These tests drive it from outside the
//! crate with a source the caller defines, and hold it to the report `inspect_bytes` gives for the same bytes.

use std::cell::Cell;
use std::io::Read;
use std::time::{Duration, Instant};

use sz_scan::caps::Limits;
use sz_scan::container::Failure;
use sz_scan::inspect::inspect_source;
use sz_scan::inspect_bytes;
use sz_scan::source::Source;
use sz_scan::verdict::{IMPORTS, UNVERIFIED};

/// A caller's source over borrowed bytes. It counts the reads it serves and can be made to fail.
struct Borrowed<'a> {
    data: &'a [u8],
    reads: Cell<u64>,
    fail: bool,
}

impl<'a> Source<'a> for Borrowed<'a> {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_at(&self, at: u64, buf: &mut [u8]) -> Result<(), Failure> {
        if self.fail {
            return Err(Failure::Io);
        }
        self.reads.set(self.reads.get() + 1);
        let start = usize::try_from(at).map_err(|_| Failure::Corrupt)?;
        let end = start.checked_add(buf.len()).ok_or(Failure::Corrupt)?;
        let bytes = self.data.get(start..end).ok_or(Failure::Corrupt)?;
        buf.copy_from_slice(bytes);
        Ok(())
    }

    fn reader(&self, at: u64, len: u64) -> Result<Box<dyn Read + 'a>, Failure> {
        if self.fail {
            return Err(Failure::Io);
        }
        self.reads.set(self.reads.get() + 1);
        let start = usize::try_from(at).map_err(|_| Failure::Corrupt)?;
        let end = start
            .checked_add(usize::try_from(len).map_err(|_| Failure::Corrupt)?)
            .ok_or(Failure::Corrupt)?;
        let bytes: &'a [u8] = self.data.get(start..end).ok_or(Failure::Corrupt)?;
        Ok(Box::new(bytes))
    }
}

fn later() -> Instant {
    Instant::now() + Duration::from_secs(60)
}

/// A pickle that imports `posix.system`, which the scan must name.
const HOSTILE: &[u8] =
    b"\x80\x04\x8c\x05posix\x94\x8c\x06system\x94\x93\x94\x8c\x0aecho pwned\x94\x85\x94R.";

#[test]
fn a_caller_source_gives_the_same_report_as_the_bytes_it_serves() {
    let source = Borrowed {
        data: HOSTILE,
        reads: Cell::new(0),
        fail: false,
    };
    let through_source = inspect_source("m.pkl", &source, later(), Limits::default(), u64::MAX)
        .expect("a pickle candidate is reported");
    let from_bytes = inspect_bytes("m.pkl", HOSTILE, later(), Limits::default())
        .expect("a pickle candidate is reported");
    assert_eq!(through_source, from_bytes);
    assert_eq!(through_source.state, IMPORTS);
    assert!(through_source.imports.iter().any(|i| i == "posix.system"));
    assert!(
        source.reads.get() > 0,
        "the scan read through the caller's source"
    );
}

#[test]
fn a_source_that_cannot_be_read_is_unverified_and_never_cleared() {
    let source = Borrowed {
        data: HOSTILE,
        reads: Cell::new(0),
        fail: true,
    };
    let report = inspect_source("m.pkl", &source, later(), Limits::default(), u64::MAX)
        .expect("an unreadable candidate is still reported");
    assert_eq!(report.state, UNVERIFIED);
    assert_eq!(
        report.note.as_deref(),
        Some("it couldn't be read from disk")
    );
}

#[test]
fn a_file_that_is_not_a_pickle_candidate_is_none_through_a_caller_source() {
    let plain = b"plain text, not a pickle at all";
    let source = Borrowed {
        data: plain,
        reads: Cell::new(0),
        fail: false,
    };
    let through_source = inspect_source("notes.txt", &source, later(), Limits::default(), u64::MAX);
    assert_eq!(
        through_source,
        inspect_bytes("notes.txt", plain, later(), Limits::default())
    );
    assert!(through_source.is_none());
}
