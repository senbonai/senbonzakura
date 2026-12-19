// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The zip directory and member reader: the part of Python's `zipfile` that `picklescan._inspect_zip`
//! uses. The directory is read by hand, after the same end-of-directory checks the Python scanner makes
//! before `zipfile` is let near it, so a hostile directory is refused before anything is decoded.
//!
//! Refused, and so fail-closed for the whole archive, as an exception does in the Python scanner: a
//! member stored with any method other than stored, deflate or bzip2 (lzma has no approved decoder here,
//! ruling D19); an encrypted member; a local header that does not match its directory entry; a file name
//! that is neither ASCII nor UTF-8 (Python decodes those as cp437, which this port does not carry).

use std::time::Instant;

use crate::caps::Limits;
use crate::container::{Member, MemberCodec};
use crate::source::{SliceSource, Source};

const EOCD_SIG: &[u8] = b"PK\x05\x06";
const CENTRAL_SIG: &[u8] = b"PK\x01\x02";
const LOCAL_SIG: &[u8] = b"PK\x03\x04";
/// The end record is 22 bytes, and a comment can make it up to 65,535 bytes further from the end.
const EOCD_SEARCH: usize = 22 + 65_535;
const EOCD_LEN: usize = 22;
const ZIP64_RECORD_SIG: &[u8] = b"PK\x06\x06";
const ZIP64_LOCATOR_SIG: &[u8] = b"PK\x06\x07";
const ZIP64_RECORD_LEN: usize = 56;
const ZIP64_LOCATOR_LEN: usize = 20;
const CENTRAL_LEN: usize = 46;
const LOCAL_LEN: usize = 30;
const MARK16: u16 = 0xFFFF;
const MARK32: u32 = 0xFFFF_FFFF;
const FLAG_ENCRYPTED: u16 = 0x0001;
const FLAG_UTF8: u16 = 0x0800;
const ZIP64_EXTRA: u16 = 0x0001;

pub const UNREADABLE_NOTE: &str = "its zip contents couldn't be read";

/// Why a zip is refused. `Directory` carries the note the Python scanner gives for the same refusal;
/// `Unreadable` is the note it gives for any other failure to read the archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    Directory(&'static str),
    Unreadable,
}

impl Fault {
    pub fn note(self) -> &'static str {
        match self {
            Fault::Directory(note) => note,
            Fault::Unreadable => UNREADABLE_NOTE,
        }
    }
}

/// One directory entry, with the offsets already adjusted for any data that comes before the archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The name, cut at the first NUL as `zipfile` cuts it.
    pub name: String,
    raw_name: Vec<u8>,
    flags: u16,
    method: u16,
    pub crc: u32,
    pub compressed: u64,
    pub size: u64,
    header_offset: u64,
}

impl Entry {
    /// A directory entry (a name ending in a slash) is not examined.
    pub fn is_dir(&self) -> bool {
        self.name.ends_with('/')
    }
}

/// True for the members of a PyTorch zip that hold raw tensor numbers, which the loader never unpickles:
/// `data/<digits>` as the last two path parts, at the root of the name or under a folder.
pub fn is_torch_storage(name: &str) -> bool {
    let mut parts = name.rsplit('/');
    let last = parts.next().unwrap_or("");
    let before = parts.next();
    !last.is_empty() && last.bytes().all(|b| b.is_ascii_digit()) && before == Some("data")
}

fn rfind(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .rposition(|window| window == needle)
}

fn field(data: &[u8], at: usize, len: usize) -> Result<&[u8], Fault> {
    let end = at.checked_add(len).ok_or(Fault::Unreadable)?;
    data.get(at..end).ok_or(Fault::Unreadable)
}

fn le16(data: &[u8], at: usize) -> Result<u16, Fault> {
    let b = field(data, at, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn le32(data: &[u8], at: usize) -> Result<u32, Fault> {
    let b = field(data, at, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn le64(data: &[u8], at: usize) -> Result<u64, Fault> {
    let b = field(data, at, 8)?;
    let mut word = [0u8; 8];
    word.copy_from_slice(b);
    Ok(u64::from_le_bytes(word))
}

/// Reads the directory of a zip held in memory. Every check the Python scanner makes before it hands
/// the archive to `zipfile` is made here first, with the same notes.
pub fn read_directory(data: &[u8], limits: &Limits) -> Result<Vec<Entry>, Fault> {
    read_directory_from(&SliceSource(data), limits)
}

/// The directory of a zip, read through a source. Only the end record's search window, the
/// directory itself (capped before it is read) and the few bytes of each header are read, so the
/// archive is never held whole.
pub fn read_directory_from<'a>(src: &dyn Source<'a>, limits: &Limits) -> Result<Vec<Entry>, Fault> {
    let tail_len = src.len().min(EOCD_SEARCH as u64);
    let tail_start = src.len() - tail_len;
    let tail = bytes_at(src, tail_start, tail_len)?;
    let eocd = match rfind(&tail, EOCD_SIG) {
        Some(at) if tail.len() - at >= EOCD_LEN => tail_start + at as u64,
        _ => return Err(Fault::Directory("its zip directory is missing or damaged")),
    };
    let (entries, dir_size, offset_cd, before_end) = directory_counts(src, eocd)?;
    if entries > limits.max_zip_entries as u64 || dir_size > limits.max_zip_directory_bytes {
        return Err(Fault::Directory("its zip directory is unreasonably large"));
    }
    let cd_start = eocd
        .checked_sub(before_end)
        .and_then(|end| end.checked_sub(dir_size))
        .ok_or(Fault::Unreadable)?;
    let concat = cd_start.checked_sub(offset_cd).ok_or(Fault::Unreadable)?;
    let cd = bytes_at(src, cd_start, dir_size)?;

    let mut out = Vec::with_capacity(to_index(entries)?);
    let mut at = 0usize;
    for _ in 0..entries {
        let fixed = field(&cd, at, CENTRAL_LEN)?;
        if &fixed[..4] != CENTRAL_SIG {
            return Err(Fault::Unreadable);
        }
        let flags = le16(fixed, 8)?;
        let method = le16(fixed, 10)?;
        let crc = le32(fixed, 16)?;
        let compressed = le32(fixed, 20)?;
        let size = le32(fixed, 24)?;
        let name_len = usize::from(le16(fixed, 28)?);
        let extra_len = usize::from(le16(fixed, 30)?);
        let comment_len = usize::from(le16(fixed, 32)?);
        let local_offset = le32(fixed, 42)?;
        let name_at = at + CENTRAL_LEN;
        let raw_name = field(&cd, name_at, name_len)?;
        let extra = field(&cd, name_at + name_len, extra_len)?;
        field(&cd, name_at + name_len + extra_len, comment_len)?;
        at = name_at + name_len + extra_len + comment_len;

        let (size, compressed, local_offset) = zip64_fields(extra, size, compressed, local_offset)?;
        let header_offset = concat.checked_add(local_offset).ok_or(Fault::Unreadable)?;
        out.push(Entry {
            name: decode_name(raw_name, flags)?,
            raw_name: raw_name.to_vec(),
            flags,
            method,
            crc,
            compressed,
            size,
            header_offset,
        });
    }
    Ok(out)
}

/// The entry count, directory size and directory offset, and how many bytes the zip64 end record and
/// its locator take up just before the classic end record. A PyTorch file always carries both, so the
/// directory offset is only right once those bytes are subtracted, as `zipfile` subtracts them.
fn directory_counts<'a>(src: &dyn Source<'a>, eocd: u64) -> Result<(u64, u64, u64, u64), Fault> {
    if eocd >= ZIP64_LOCATOR_LEN as u64 {
        let locator = bytes_at(
            src,
            eocd - ZIP64_LOCATOR_LEN as u64,
            ZIP64_LOCATOR_LEN as u64,
        )?;
        if field(&locator, 0, 4)? == ZIP64_LOCATOR_SIG {
            let fixed = bytes_at(src, le64(&locator, 8)?, ZIP64_RECORD_LEN as u64)?;
            if &fixed[..4] != ZIP64_RECORD_SIG {
                return Err(Fault::Unreadable);
            }
            let before_end = (ZIP64_RECORD_LEN + ZIP64_LOCATOR_LEN) as u64;
            return Ok((
                le64(&fixed, 32)?,
                le64(&fixed, 40)?,
                le64(&fixed, 48)?,
                before_end,
            ));
        }
    }
    let classic = bytes_at(src, eocd, EOCD_LEN as u64)?;
    let entries = le16(&classic, 10)?;
    let dir_size = le32(&classic, 12)?;
    let offset_cd = le32(&classic, 16)?;
    if entries == MARK16 || dir_size == MARK32 {
        return Err(Fault::Directory(
            "its zip directory uses the extended format, which isn't read here",
        ));
    }
    Ok((
        u64::from(entries),
        u64::from(dir_size),
        u64::from(offset_cd),
        0,
    ))
}

fn to_index(value: u64) -> Result<usize, Fault> {
    usize::try_from(value).map_err(|_| Fault::Unreadable)
}

/// `len` bytes at `at`, copied out of the source. Every caller sizes `len` against a cap first, so the
/// copy is bounded.
fn bytes_at<'a>(src: &dyn Source<'a>, at: u64, len: u64) -> Result<Vec<u8>, Fault> {
    let mut buf = vec![0u8; to_index(len)?];
    src.read_at(at, &mut buf).map_err(|_| Fault::Unreadable)?;
    Ok(buf)
}

/// The three sizes and offsets, with any that the 32-bit field marks as overflowing taken from the zip64
/// extra record, in the order `zipfile` reads them: size, compressed size, offset.
fn zip64_fields(
    extra: &[u8],
    size: u32,
    compressed: u32,
    offset: u32,
) -> Result<(u64, u64, u64), Fault> {
    let needed = [size == MARK32, compressed == MARK32, offset == MARK32];
    if !needed.iter().any(|&n| n) {
        return Ok((u64::from(size), u64::from(compressed), u64::from(offset)));
    }
    let mut at = 0usize;
    while at + 4 <= extra.len() {
        let tag = le16(extra, at)?;
        let len = usize::from(le16(extra, at + 2)?);
        let body = field(extra, at + 4, len)?;
        if tag == ZIP64_EXTRA {
            let mut values = [u64::from(size), u64::from(compressed), u64::from(offset)];
            let mut p = 0usize;
            for (value, overflow) in values.iter_mut().zip(needed) {
                if overflow {
                    let mut eight = [0u8; 8];
                    eight.copy_from_slice(field(body, p, 8)?);
                    *value = u64::from_le_bytes(eight);
                    p += 8;
                }
            }
            return Ok((values[0], values[1], values[2]));
        }
        at += 4 + len;
    }
    Err(Fault::Unreadable)
}

fn decode_name(raw: &[u8], flags: u16) -> Result<String, Fault> {
    let text = std::str::from_utf8(raw).map_err(|_| Fault::Unreadable)?;
    if flags & FLAG_UTF8 == 0 && !raw.is_ascii() {
        return Err(Fault::Unreadable);
    }
    let cut = text.find('\0').unwrap_or(text.len());
    Ok(text[..cut].to_string())
}

/// The bytes of one member, as a stream that checks its length and CRC-32 at the end. Refuses a member
/// that is encrypted, uses an unsupported method, or whose local header does not match its entry.
pub fn open_member<'a>(
    data: &'a [u8],
    entry: &Entry,
    deadline: Instant,
) -> Result<Member<'a>, Fault> {
    open_member_from(&SliceSource(data), entry, deadline)
}

/// The same member, read through a source. Only the local header is read ahead; the body is streamed.
pub fn open_member_from<'a>(
    src: &dyn Source<'a>,
    entry: &Entry,
    deadline: Instant,
) -> Result<Member<'a>, Fault> {
    if entry.flags & FLAG_ENCRYPTED != 0 {
        return Err(Fault::Unreadable);
    }
    let codec = match entry.method {
        0 => MemberCodec::Stored,
        8 => MemberCodec::Deflate,
        12 => MemberCodec::Bzip2,
        _ => return Err(Fault::Unreadable),
    };
    let at = entry.header_offset;
    let local = bytes_at(src, at, LOCAL_LEN as u64)?;
    if &local[..4] != LOCAL_SIG {
        return Err(Fault::Unreadable);
    }
    let name_len = usize::from(le16(&local, 26)?);
    let extra_len = usize::from(le16(&local, 28)?);
    let name_at = at.checked_add(LOCAL_LEN as u64).ok_or(Fault::Unreadable)?;
    let name = bytes_at(src, name_at, name_len as u64)?;
    if name != entry.raw_name {
        return Err(Fault::Unreadable);
    }
    let body_at = name_at
        .checked_add((name_len + extra_len) as u64)
        .ok_or(Fault::Unreadable)?;
    let body = src
        .reader(body_at, entry.compressed)
        .map_err(|_| Fault::Unreadable)?;
    Ok(Member::new(codec, body, entry.size, entry.crc, deadline))
}

/// Zip archives built in memory, shared by the tests of this crate.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::io::Write;
    use std::time::Duration;

    use crate::container::Pull;

    pub(crate) struct Spec<'a> {
        pub(crate) name: &'a str,
        pub(crate) method: u16,
        pub(crate) flags: u16,
        pub(crate) stored: Vec<u8>,
        pub(crate) size: u32,
        pub(crate) crc: u32,
    }

    pub(crate) fn crc_of(data: &[u8]) -> u32 {
        let mut crc = flate2::Crc::new();
        crc.update(data);
        crc.sum()
    }

    pub(crate) fn spec<'a>(name: &'a str, method: u16, data: &[u8]) -> Spec<'a> {
        let stored = match method {
            8 => {
                let mut enc =
                    flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
                enc.write_all(data).unwrap();
                enc.finish().unwrap()
            }
            _ => data.to_vec(),
        };
        Spec {
            name,
            method,
            flags: 0,
            stored,
            size: data.len() as u32,
            crc: crc_of(data),
        }
    }

    pub(crate) fn push16(out: &mut Vec<u8>, v: u16) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn push32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn build(specs: &[Spec<'_>]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for s in specs {
            let offset = out.len() as u32;
            out.extend_from_slice(LOCAL_SIG);
            push16(&mut out, 20);
            push16(&mut out, s.flags);
            push16(&mut out, s.method);
            push16(&mut out, 0);
            push16(&mut out, 0);
            push32(&mut out, s.crc);
            push32(&mut out, s.stored.len() as u32);
            push32(&mut out, s.size);
            push16(&mut out, s.name.len() as u16);
            push16(&mut out, 0);
            out.extend_from_slice(s.name.as_bytes());
            out.extend_from_slice(&s.stored);

            central.extend_from_slice(CENTRAL_SIG);
            push16(&mut central, 20);
            push16(&mut central, 20);
            push16(&mut central, s.flags);
            push16(&mut central, s.method);
            push16(&mut central, 0);
            push16(&mut central, 0);
            push32(&mut central, s.crc);
            push32(&mut central, s.stored.len() as u32);
            push32(&mut central, s.size);
            push16(&mut central, s.name.len() as u16);
            push16(&mut central, 0);
            push16(&mut central, 0);
            push16(&mut central, 0);
            push16(&mut central, 0);
            push32(&mut central, 0);
            push32(&mut central, offset);
            central.extend_from_slice(s.name.as_bytes());
        }
        let cd_offset = out.len() as u32;
        let cd_size = central.len() as u32;
        out.extend_from_slice(&central);
        out.extend_from_slice(EOCD_SIG);
        push16(&mut out, 0);
        push16(&mut out, 0);
        push16(&mut out, specs.len() as u16);
        push16(&mut out, specs.len() as u16);
        push32(&mut out, cd_size);
        push32(&mut out, cd_offset);
        push16(&mut out, 0);
        out
    }

    pub(crate) fn drain(mut member: Member<'_>) -> Result<Vec<u8>, crate::container::Failure> {
        let mut out = Vec::new();
        let mut chunk = [0u8; 64];
        loop {
            let read = member.pull(&mut chunk)?;
            if read == 0 {
                return Ok(out);
            }
            out.extend_from_slice(&chunk[..read]);
        }
    }

    pub(crate) fn deadline() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;
    use crate::caps;
    use std::time::Duration;

    #[test]
    fn stored_and_deflated_members_round_trip_through_the_directory() {
        let zip = build(&[
            spec("a.pkl", 0, b"stored body"),
            spec("b.pkl", 8, b"deflated body"),
        ]);
        let entries = read_directory(&zip, &Limits::default()).expect("a well formed zip reads");
        assert_eq!(entries.len(), 2);
        let got_a = drain(open_member(&zip, &entries[0], deadline()).unwrap());
        assert_eq!(got_a.unwrap(), b"stored body");
        let got_b = drain(open_member(&zip, &entries[1], deadline()).unwrap());
        assert_eq!(got_b.unwrap(), b"deflated body");
    }

    #[test]
    fn a_member_with_a_wrong_crc_is_corrupt_at_its_end() {
        let mut s = spec("a.pkl", 0, b"payload");
        s.crc ^= 1;
        let zip = build(&[s]);
        let entries = read_directory(&zip, &Limits::default()).unwrap();
        let member = open_member(&zip, &entries[0], deadline()).unwrap();
        assert_eq!(drain(member), Err(crate::container::Failure::Corrupt));
    }

    #[test]
    fn a_member_longer_than_its_declared_size_is_corrupt_before_it_is_read_past() {
        let mut s = spec("a.pkl", 8, &[7u8; 4096]);
        s.size = 100;
        let zip = build(&[s]);
        let entries = read_directory(&zip, &Limits::default()).unwrap();
        let member = open_member(&zip, &entries[0], deadline()).unwrap();
        assert_eq!(drain(member), Err(crate::container::Failure::Corrupt));
    }

    #[test]
    fn a_member_past_its_deadline_stops_before_it_reads() {
        let zip = build(&[spec("a.pkl", 0, b"x")]);
        let entries = read_directory(&zip, &Limits::default()).unwrap();
        let late = Instant::now() - Duration::from_secs(1);
        let member = open_member(&zip, &entries[0], late).unwrap();
        assert_eq!(drain(member), Err(crate::container::Failure::Expired));
    }

    #[test]
    fn an_unsupported_method_and_an_encrypted_member_are_unreadable() {
        let zip = build(&[spec("a.pkl", 14, b"lzma")]);
        let entries = read_directory(&zip, &Limits::default()).unwrap();
        assert!(matches!(
            open_member(&zip, &entries[0], deadline()),
            Err(Fault::Unreadable)
        ));
        let mut enc = spec("b.pkl", 0, b"secret");
        enc.flags = FLAG_ENCRYPTED;
        let zip = build(&[enc]);
        let entries = read_directory(&zip, &Limits::default()).unwrap();
        assert!(matches!(
            open_member(&zip, &entries[0], deadline()),
            Err(Fault::Unreadable)
        ));
    }

    #[test]
    fn a_local_header_that_disagrees_with_the_directory_is_unreadable() {
        let mut zip = build(&[spec("a.pkl", 0, b"payload")]);
        zip[30] ^= 0x20;
        let entries = read_directory(&zip, &Limits::default()).unwrap();
        assert!(matches!(
            open_member(&zip, &entries[0], deadline()),
            Err(Fault::Unreadable)
        ));
    }

    #[test]
    fn a_missing_or_extended_directory_is_named_as_python_names_it() {
        assert_eq!(
            read_directory(b"PK\x03\x04 no end record here", &Limits::default()),
            Err(Fault::Directory("its zip directory is missing or damaged"))
        );
        let mut zip = build(&[spec("a.pkl", 0, b"x")]);
        let eocd = rfind(&zip, EOCD_SIG).unwrap();
        zip[eocd + 10] = 0xFF;
        zip[eocd + 11] = 0xFF;
        assert_eq!(
            read_directory(&zip, &Limits::default()),
            Err(Fault::Directory(
                "its zip directory uses the extended format, which isn't read here"
            ))
        );
    }

    #[test]
    fn an_oversized_directory_is_refused_before_it_is_read() {
        let mut zip = build(&[spec("a.pkl", 0, b"x")]);
        let eocd = rfind(&zip, EOCD_SIG).unwrap();
        let huge = (caps::MAX_ZIP_DIRECTORY_BYTES + 1) as u32;
        zip[eocd + 12..eocd + 16].copy_from_slice(&huge.to_le_bytes());
        assert_eq!(
            read_directory(&zip, &Limits::default()),
            Err(Fault::Directory("its zip directory is unreasonably large"))
        );
    }

    #[test]
    fn a_zip64_end_record_before_the_classic_end_is_read_as_zipfile_reads_it() {
        // torch.save writes a zip64 end record and its locator just before the classic end record. The
        // directory offset is only right once those 76 bytes are taken off, so this is the layout to read.
        let classic = build(&[spec("a.pkl", 0, b"x")]);
        let eocd = rfind(&classic, EOCD_SIG).unwrap();
        let size = le32(&classic, eocd + 12).unwrap();
        let offset = le32(&classic, eocd + 16).unwrap();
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
        let mut zip = classic[..eocd].to_vec();
        zip.extend_from_slice(&record);
        zip.extend_from_slice(&locator);
        zip.extend_from_slice(&classic[eocd..]);
        let entries = read_directory(&zip, &Limits::default()).expect("a zip64 end record reads");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "a.pkl");
        assert_eq!(entries[0].header_offset, 0);
    }

    #[test]
    fn a_name_that_is_neither_ascii_nor_utf8_is_refused_and_utf8_is_kept() {
        assert_eq!(decode_name("dïr.pkl".as_bytes(), 0), Err(Fault::Unreadable));
        assert_eq!(
            decode_name("dïr.pkl".as_bytes(), FLAG_UTF8).unwrap(),
            "dïr.pkl"
        );
        assert_eq!(decode_name(b"\xff\xfe", FLAG_UTF8), Err(Fault::Unreadable));
        assert_eq!(decode_name(b"a.pkl\0junk", 0).unwrap(), "a.pkl");
    }

    #[test]
    fn a_zip64_extra_record_supplies_the_overflowing_sizes_in_order() {
        let mut extra = Vec::new();
        push16(&mut extra, ZIP64_EXTRA);
        push16(&mut extra, 16);
        extra.extend_from_slice(&(5000u64).to_le_bytes());
        extra.extend_from_slice(&(3000u64).to_le_bytes());
        assert_eq!(
            zip64_fields(&extra, MARK32, MARK32, 17).unwrap(),
            (5000, 3000, 17)
        );
        assert!(zip64_fields(&[], MARK32, 0, 0).is_err());
    }

    #[test]
    fn torch_storage_names_are_data_then_digits_only() {
        assert!(is_torch_storage("data/0"));
        assert!(is_torch_storage("archive/data/12"));
        assert!(!is_torch_storage("data/abc"));
        assert!(!is_torch_storage("data3/3"));
        assert!(!is_torch_storage("data/3/x"));
        assert!(!is_torch_storage("data"));
    }
}
