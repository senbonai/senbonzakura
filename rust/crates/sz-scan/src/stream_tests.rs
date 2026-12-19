// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The streamed paths, held to the bytes paths. A file on disk must read exactly as the same bytes do,
//! a tar inside a compressed stream must be walked, and the fail-closed wording of the cases that are
//! still refused must not drift.

use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::caps::Limits;
use crate::inspect::{inspect_bytes, inspect_file, PENDING_NOTE};
use crate::source::FileSource;
use crate::verdict::IMPORTS;
use crate::zip::{
    self,
    testing::{build, spec},
};

/// Reads a pickle that imports `posix.system`, so its report is an import report.
const PICKLE: &[u8] = b"\x80\x02cposix\nsystem\nq\x00.";

fn later() -> Instant {
    Instant::now() + Duration::from_secs(60)
}

/// A file in the temp directory, removed when the guard is dropped. Each test uses its own tag.
struct TempFile(PathBuf);

impl TempFile {
    fn with(tag: &str, bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!("sz-scan-{}-{tag}", std::process::id()));
        std::fs::write(&path, bytes).expect("the temp file is writable");
        Self(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A tar of regular members, ustar headers, each padded to its block.
fn tar_of(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, body) in members {
        let mut header = [0u8; 512];
        header[..name.len()].copy_from_slice(name.as_bytes());
        header[100..107].copy_from_slice(b"0000644");
        header[124..135].copy_from_slice(format!("{:011o}", body.len()).as_bytes());
        header[156] = b'0';
        header[257..265].copy_from_slice(b"ustar\x0000");
        header[148..156].copy_from_slice(b"        ");
        let sum: u32 = header.iter().map(|&b| u32::from(b)).sum();
        header[148..154].copy_from_slice(format!("{sum:06o}").as_bytes());
        header[154] = 0;
        header[155] = b' ';
        out.extend_from_slice(&header);
        out.extend_from_slice(body);
        out.resize(out.len().div_ceil(512) * 512, 0);
    }
    out.extend_from_slice(&[0u8; 1024]);
    out
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(bytes).expect("gzip writes to memory");
    encoder.finish().expect("gzip finishes in memory")
}

/// A zip with its zip64 end record and locator just before the classic end record, as `torch.save`
/// writes one. The directory offset is only right once those 76 bytes are taken off.
fn zip64_layout(classic: &[u8]) -> Vec<u8> {
    let eocd = classic
        .windows(4)
        .rposition(|window| window == b"PK\x05\x06")
        .expect("the classic zip has an end record");
    let size = u32::from_le_bytes(classic[eocd + 12..eocd + 16].try_into().unwrap());
    let offset = u32::from_le_bytes(classic[eocd + 16..eocd + 20].try_into().unwrap());
    let mut record = b"PK\x06\x06".to_vec();
    record.extend_from_slice(&44u64.to_le_bytes());
    record.extend_from_slice(&[0u8; 12]);
    record.extend_from_slice(&1u64.to_le_bytes());
    record.extend_from_slice(&1u64.to_le_bytes());
    record.extend_from_slice(&u64::from(size).to_le_bytes());
    record.extend_from_slice(&u64::from(offset).to_le_bytes());
    let mut locator = b"PK\x06\x07".to_vec();
    locator.extend_from_slice(&[0u8; 4]);
    locator.extend_from_slice(&(eocd as u64).to_le_bytes());
    locator.extend_from_slice(&1u32.to_le_bytes());
    let mut out = classic[..eocd].to_vec();
    out.extend_from_slice(&record);
    out.extend_from_slice(&locator);
    out.extend_from_slice(&classic[eocd..]);
    out
}

#[test]
fn a_pickle_file_reads_exactly_as_its_bytes_do() {
    let file = TempFile::with("pickle-file", PICKLE);
    let from_file = inspect_file("p.pkl", &file.0, later(), Limits::default());
    let from_bytes = inspect_bytes("p.pkl", PICKLE, later(), Limits::default());
    assert_eq!(from_file, from_bytes);
    assert_eq!(from_file.expect("a pickle is a candidate").state, IMPORTS);
}

#[test]
fn a_zip_file_reads_exactly_as_its_bytes_do() {
    for method in [0u16, 8] {
        let bytes = build(&[spec("archive/data.pkl", method, PICKLE)]);
        let file = TempFile::with(&format!("zip-file-{method}"), &bytes);
        let from_file = inspect_file("m.zip", &file.0, later(), Limits::default());
        assert_eq!(
            from_file,
            inspect_bytes("m.zip", &bytes, later(), Limits::default()),
            "method {method}"
        );
        assert_eq!(
            from_file.expect("a zip is a candidate").state,
            IMPORTS,
            "method {method}"
        );
    }
}

#[test]
fn a_zip64_file_is_read_through_its_directory_as_the_bytes_are() {
    let bytes = zip64_layout(&build(&[spec("arc/data.pkl", 0, PICKLE)]));
    let file = TempFile::with("zip64-file", &bytes);
    let source = FileSource::open(&file.0).expect("the temp file opens");
    let names: Vec<String> = zip::read_directory_from(&source, &Limits::default())
        .expect("the zip64 directory reads from a file")
        .into_iter()
        .map(|entry| entry.name)
        .collect();
    assert_eq!(names, ["arc/data.pkl"]);
    let from_file = inspect_file("m.zip", &file.0, later(), Limits::default());
    assert_eq!(
        from_file,
        inspect_bytes("m.zip", &bytes, later(), Limits::default())
    );
    assert_eq!(from_file.expect("a zip is a candidate").state, IMPORTS);
}

#[test]
fn a_top_level_pickle_is_not_cut_at_the_nested_cap() {
    // The nested cap bounds what is spooled inside an archive. A file on disk is streamed, so the cap
    // must not cut it: this pickle is longer than the cap and still walks to its import.
    let limits = Limits {
        max_pickle_bytes: 8,
        ..Limits::default()
    };
    let file = TempFile::with("capped-pickle", PICKLE);
    let report = inspect_file("p.pkl", &file.0, later(), limits).expect("a pickle is a candidate");
    assert_eq!(report.state, IMPORTS);
}

#[test]
fn a_tar_inside_gzip_is_walked_as_it_streams_and_its_pickle_is_found() {
    let tar = tar_of(&[
        ("model/readme.txt", b"prose"),
        ("model/weights.pkl", PICKLE),
    ]);
    let report = inspect_bytes("m.tar.gz", &gzip(&tar), later(), Limits::default())
        .expect("a tar inside gzip is a candidate");
    assert_eq!(report.state, IMPORTS);
    assert!(report.kind.ends_with("tar"), "kind was {}", report.kind);
}

#[test]
fn an_xz_member_inside_a_zip_keeps_the_pending_wording() {
    let bytes = build(&[spec("m.xz", 0, b"\xfd7zXZ\x00\x00\x04rest")]);
    let report =
        inspect_bytes("m.zip", &bytes, later(), Limits::default()).expect("a zip is a candidate");
    assert_eq!(report.state, "unverified");
    assert!(
        report
            .note
            .as_deref()
            .unwrap_or_default()
            .contains(PENDING_NOTE),
        "note was {:?}",
        report.note
    );
}

#[test]
fn an_lzma_member_fails_the_whole_zip_closed_with_the_unreadable_wording() {
    let bytes = build(&[spec("m.pkl", 14, PICKLE)]);
    let report =
        inspect_bytes("m.zip", &bytes, later(), Limits::default()).expect("a zip is a candidate");
    assert_eq!(report.state, "unverified");
    assert_eq!(report.note.as_deref(), Some(zip::UNREADABLE_NOTE));
}

#[test]
fn a_name_that_is_neither_ascii_nor_utf8_fails_the_zip_closed_with_the_unreadable_wording() {
    let bytes = build(&[spec("caf\u{e9}.pkl", 0, PICKLE)]);
    let report =
        inspect_bytes("m.zip", &bytes, later(), Limits::default()).expect("a zip is a candidate");
    assert_eq!(report.state, "unverified");
    assert_eq!(report.note.as_deref(), Some(zip::UNREADABLE_NOTE));
}
