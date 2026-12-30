// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! A reader for uncompressed tar archives, the part of Python's `tarfile.open(mode="r:")` the
//! pickle scanner uses: 512-byte headers, the header checksum, octal sizes, the ustar name prefix,
//! GNU long names and PAX `path` and `size` records.
//!
//! The archive is read as a stream of bytes, one header and one member body at a time, so a tar
//! inside a compressed stream is walked without being held whole. A member's body is handed to the
//! visitor as a bounded stream of its own bytes; whatever the visitor leaves unread is skipped.
//!
//! Anything this reader does not understand, or any header after the first that does not check out,
//! is an error, and the caller fails closed. `tarfile` stops at a bad header after the first entry
//! without saying so; that is an intended divergence. Base-256 numbers, sparse members and PAX
//! global records that name a path or a size are refused for the same reason.

use crate::caps::COPY_CHUNK;
use crate::container::{Failure, Pull};

pub const BLOCK: usize = 512;
const POSIX_MAGIC: &[u8] = b"ustar\x0000";

/// The most bytes a GNU long name, PAX header or other metadata member may hold. Longer metadata is
/// refused as unsupported: real names are far shorter, and this keeps the reader's memory fixed.
const MAX_METADATA: u64 = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TarError {
    /// A header failed its checksum, its number fields, or its record format.
    BadHeader,
    /// The archive ends inside a header or inside a member's data.
    Truncated,
    /// The archive uses a feature this reader refuses to guess at.
    Unsupported,
    /// The archive holds more entries than the scan checks. Raised by the visitor, not the reader.
    TooMany,
}

/// Why a walk stopped: the archive itself is wrong, or the bytes under it could not be unpacked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkError {
    Tar(TarError),
    Stream(Failure),
}

#[derive(Default)]
struct Pax {
    path: Option<String>,
    link: Option<String>,
    size: Option<u64>,
}

/// The body of one member, as a stream of exactly its bytes. A body the archive cuts short is
/// `Truncated`, and the walk reports that rather than the stream error.
struct Body<'a> {
    inner: &'a mut dyn Pull,
    left: u64,
    cut: bool,
}

impl Pull for Body<'_> {
    fn pull(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
        if self.left == 0 {
            return Ok(0);
        }
        let want = (out.len() as u64).min(self.left) as usize;
        let read = self.inner.pull(&mut out[..want])?;
        if read == 0 {
            self.cut = true;
            return Err(Failure::Corrupt);
        }
        self.left -= read as u64;
        Ok(read)
    }
}

impl Body<'_> {
    /// Skips what the visitor left unread, so the next header is found where it should be.
    fn drain(&mut self, scratch: &mut [u8]) -> Result<(), WalkError> {
        if self.left > 0 {
            let skipped = self
                .inner
                .skip(self.left, scratch)
                .map_err(WalkError::Stream)?;
            self.left -= skipped;
            if self.left > 0 {
                self.cut = true;
                return Err(WalkError::Tar(TarError::Truncated));
            }
        }
        if self.cut {
            return Err(WalkError::Tar(TarError::Truncated));
        }
        Ok(())
    }
}

/// The callback `walk` makes for each member: its name, whether it is a regular file, its size, and a
/// stream of its bytes.
pub type MemberVisitor<'v> =
    dyn FnMut(&str, bool, u64, &mut dyn Pull) -> Result<(), WalkError> + 'v;

/// One member's header, as `walk_entries` gives it.
#[derive(Debug, PartialEq, Eq)]
pub struct TarEntry<'a> {
    /// The name as `tarfile` lists it: the header's prefix joined whatever the magic says, and no
    /// trailing slash on a directory.
    pub name: &'a str,
    /// The name as `walk` gives it: the prefix joined only for the POSIX magic.
    pub stored_name: &'a str,
    /// The target of a hard or symbolic link, and `None` for every other member.
    pub link: Option<&'a str>,
    pub regular: bool,
    /// The size the header declares. A link, device, directory or pipe has no data whatever it says.
    pub size: u64,
}

/// The callback `walk_entries` makes for each member.
pub type EntryVisitor<'v> = dyn FnMut(&TarEntry<'_>, &mut dyn Pull) -> Result<(), WalkError> + 'v;

/// Walks the archive `input` yields, calling `visit` for every member with its name, whether it is a
/// regular file, its size, and a stream of its bytes. The visitor's error ends the walk.
pub fn walk(input: &mut dyn Pull, visit: &mut MemberVisitor<'_>) -> Result<(), WalkError> {
    walk_entries(input, &mut |entry, body| {
        visit(entry.stored_name, entry.regular, entry.size, body)
    })
}

/// `walk`, with each member's link target as well.
pub fn walk_entries(input: &mut dyn Pull, visit: &mut EntryVisitor<'_>) -> Result<(), WalkError> {
    let mut long_name: Option<String> = None;
    let mut long_link: Option<String> = None;
    let mut pax = Pax::default();
    let mut scratch = vec![0u8; COPY_CHUNK];
    loop {
        let mut header = [0u8; BLOCK];
        match read_full(input, &mut header).map_err(WalkError::Stream)? {
            0 => return Ok(()),
            BLOCK => {}
            _ => return Err(WalkError::Tar(TarError::Truncated)),
        }
        if header.iter().all(|&b| b == 0) {
            return Ok(());
        }
        check_checksum(&header).map_err(WalkError::Tar)?;
        let typeflag = header[156];
        let size = pax
            .size
            .take()
            .map_or_else(|| number(&header[124..136]), Ok)
            .map_err(WalkError::Tar)?;
        match typeflag {
            b'L' => {
                long_name = Some(text(&metadata(input, size)?));
                continue;
            }
            b'x' => {
                let body = metadata(input, size)?;
                apply_pax(&mut pax, &body).map_err(WalkError::Tar)?;
                continue;
            }
            b'g' => {
                let body = metadata(input, size)?;
                let names_path_or_size = pax_records(&body)
                    .map_err(WalkError::Tar)?
                    .iter()
                    .any(|(key, _)| key == "path" || key == "size" || key == "linkpath");
                if names_path_or_size {
                    return Err(WalkError::Tar(TarError::Unsupported));
                }
                continue;
            }
            b'K' => {
                long_link = Some(text(&metadata(input, size)?));
                continue;
            }
            b'S' => return Err(WalkError::Tar(TarError::Unsupported)),
            _ => {}
        }
        let long = long_name.is_some() || pax.path.is_some();
        let from_pax = long_name.is_none() && pax.path.is_some();
        let name = long_name
            .take()
            .or_else(|| pax.path.take())
            .unwrap_or_else(|| header_name(&header));
        // `tarfile` calls a member a directory by its header name only for the old type 0; a type '0'
        // member whose name ends in a slash is still a file.
        let old_directory = typeflag == 0 && text(&header[0..100]).ends_with('/');
        let regular = matches!(typeflag, b'0' | 0 | b'7') && !old_directory;
        let link_name = long_link.take().or_else(|| pax.link.take());
        let link = matches!(typeflag, b'1' | b'2')
            .then(|| link_name.unwrap_or_else(|| text(&header[157..257])));
        // `tarfile` reads no data after a link, device, directory or pipe, whatever size its header
        // declares, so the next block is the next header. Skipping the declared size would hide it.
        let data = if matches!(typeflag, b'1'..=b'6') || old_directory {
            0
        } else {
            size
        };
        {
            let mut body = Body {
                inner: &mut *input,
                left: data,
                cut: false,
            };
            // `tarfile` also drops the trailing slash of any name a PAX record gave.
            let bare = typeflag == b'5' || old_directory || from_pax;
            let listed = listed_name(&header, &name, bare, long);
            let entry = TarEntry {
                name: &listed,
                stored_name: &name,
                link: link.as_deref(),
                regular,
                size,
            };
            visit(&entry, &mut body)?;
            body.drain(&mut scratch)?;
        }
        skip_padding(input, data, &mut scratch).map_err(WalkError::Stream)?;
    }
}

/// The data of a metadata member (long name, PAX, global PAX), read whole because it is small by
/// construction; a larger one is refused.
fn metadata(input: &mut dyn Pull, size: u64) -> Result<Vec<u8>, WalkError> {
    if size > MAX_METADATA {
        return Err(WalkError::Tar(TarError::Unsupported));
    }
    let mut body = vec![0u8; size as usize];
    if read_full(input, &mut body).map_err(WalkError::Stream)? != body.len() {
        return Err(WalkError::Tar(TarError::Truncated));
    }
    skip_padding(input, size, &mut [0u8; BLOCK]).map_err(WalkError::Stream)?;
    Ok(body)
}

/// The padding that rounds a member's data up to the next block. The last member of an archive may
/// lack it, so the end of the input here is not an error.
fn skip_padding(input: &mut dyn Pull, size: u64, scratch: &mut [u8]) -> Result<(), Failure> {
    let mut left = (BLOCK as u64 - size % BLOCK as u64) % BLOCK as u64;
    while left > 0 {
        let want = (scratch.len() as u64).min(left) as usize;
        match input.pull(&mut scratch[..want])? {
            0 => return Ok(()),
            read => left -= read as u64,
        }
    }
    Ok(())
}

/// Fills `buf` as far as the input goes, returning how many bytes it got.
fn read_full(input: &mut dyn Pull, buf: &mut [u8]) -> Result<usize, Failure> {
    let mut got = 0;
    while got < buf.len() {
        let read = input.pull(&mut buf[got..])?;
        if read == 0 {
            break;
        }
        got += read;
    }
    Ok(got)
}

fn apply_pax(pax: &mut Pax, body: &[u8]) -> Result<(), TarError> {
    for (key, value) in pax_records(body)? {
        match key.as_str() {
            "path" => pax.path = Some(value),
            "linkpath" => pax.link = Some(value),
            "size" => {
                pax.size = Some(value.parse::<u64>().map_err(|_| TarError::BadHeader)?);
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_checksum(header: &[u8]) -> Result<(), TarError> {
    let stored = number(&header[148..156])?;
    let unsigned: u64 = header
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            if (148..156).contains(&i) {
                32
            } else {
                u64::from(b)
            }
        })
        .sum();
    let signed: i64 = header
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            if (148..156).contains(&i) {
                32
            } else {
                i64::from(b as i8)
            }
        })
        .sum();
    if stored == unsigned || i64::try_from(stored).is_ok_and(|s| s == signed) {
        Ok(())
    } else {
        Err(TarError::BadHeader)
    }
}

/// An octal number field, as `tarfile.nti` reads it: up to the first NUL, surrounding whitespace
/// stripped, an empty field is zero. The base-256 form is refused.
fn number(field: &[u8]) -> Result<u64, TarError> {
    if matches!(field.first(), Some(0x80 | 0xFF)) {
        return Err(TarError::Unsupported);
    }
    let until_nul = field.split(|&b| b == 0).next().unwrap_or(&[]);
    let trimmed = std::str::from_utf8(until_nul)
        .map_err(|_| TarError::BadHeader)?
        .trim_matches(|c: char| c.is_ascii_whitespace());
    if trimmed.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(trimmed, 8).map_err(|_| TarError::BadHeader)
}

fn text(field: &[u8]) -> String {
    let until_nul = field.split(|&b| b == 0).next().unwrap_or(&[]);
    String::from_utf8_lossy(until_nul).into_owned()
}

fn header_name(header: &[u8]) -> String {
    let name = text(&header[0..100]);
    if &header[257..265] == POSIX_MAGIC {
        let prefix = text(&header[345..500]);
        if !prefix.is_empty() {
            return format!("{prefix}/{name}");
        }
    }
    name
}

/// `TarEntry::name`. `long` says the name came from a long name or PAX record, which no prefix joins.
fn listed_name(header: &[u8], name: &str, bare: bool, long: bool) -> String {
    let prefix = text(&header[345..500]);
    let joined = if long || &header[257..265] == POSIX_MAGIC || prefix.is_empty() {
        name.to_owned()
    } else {
        format!("{prefix}/{name}")
    };
    if bare {
        joined.trim_end_matches('/').to_owned()
    } else {
        joined
    }
}

/// PAX records: `"<length> <key>=<value>\n"`, where the length counts the whole record.
fn pax_records(body: &[u8]) -> Result<Vec<(String, String)>, TarError> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < body.len() {
        let space = body[at..]
            .iter()
            .position(|&b| b == b' ')
            .ok_or(TarError::BadHeader)?;
        let length_text =
            std::str::from_utf8(&body[at..at + space]).map_err(|_| TarError::BadHeader)?;
        let length: usize = length_text.parse().map_err(|_| TarError::BadHeader)?;
        let end = at.checked_add(length).ok_or(TarError::BadHeader)?;
        if length <= space + 1 || end > body.len() || body[end - 1] != b'\n' {
            return Err(TarError::BadHeader);
        }
        let record = &body[at + space + 1..end - 1];
        let eq = record
            .iter()
            .position(|&b| b == b'=')
            .ok_or(TarError::BadHeader)?;
        out.push((text_of(&record[..eq]), text_of(&record[eq + 1..])));
        at = end;
    }
    Ok(out)
}

fn text_of(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::ReadPull;
    use std::time::{Duration, Instant};

    fn header(name: &str, typeflag: u8, size: usize) -> Vec<u8> {
        let mut block = vec![0u8; BLOCK];
        block[..name.len()].copy_from_slice(name.as_bytes());
        block[100..107].copy_from_slice(b"0000644");
        block[124..135].copy_from_slice(format!("{size:011o}").as_bytes());
        block[156] = typeflag;
        block[257..265].copy_from_slice(POSIX_MAGIC);
        set_checksum(&mut block);
        block
    }

    fn set_checksum(block: &mut [u8]) {
        block[148..156].copy_from_slice(b"        ");
        let sum: u32 = block.iter().map(|&b| u32::from(b)).sum();
        block[148..154].copy_from_slice(format!("{sum:06o}").as_bytes());
        block[154] = 0;
        block[155] = b' ';
    }

    fn member(name: &str, body: &[u8]) -> Vec<u8> {
        let mut out = header(name, b'0', body.len());
        out.extend_from_slice(body);
        out.resize(out.len().div_ceil(BLOCK) * BLOCK, 0);
        out
    }

    fn archive(members: &[Vec<u8>]) -> Vec<u8> {
        let mut out: Vec<u8> = members.concat();
        out.extend_from_slice(&[0u8; 2 * BLOCK]);
        out
    }

    /// Every member of `data`, read as the scanner reads them. A cut body or header is `Truncated`.
    fn all(data: &[u8]) -> Result<Vec<(String, bool, Vec<u8>)>, TarError> {
        let mut input = ReadPull {
            src: Box::new(data),
            deadline: Instant::now() + Duration::from_secs(60),
        };
        let mut out = Vec::new();
        walk(&mut input, &mut |name, regular, _size, body| {
            let mut bytes = Vec::new();
            let mut buf = [0u8; 64];
            loop {
                let read = body.pull(&mut buf).map_err(WalkError::Stream)?;
                if read == 0 {
                    break;
                }
                bytes.extend_from_slice(&buf[..read]);
            }
            out.push((name.to_string(), regular, bytes));
            Ok(())
        })
        .map_err(|error| match error {
            WalkError::Tar(tar) => tar,
            WalkError::Stream(_) => TarError::Truncated,
        })?;
        Ok(out)
    }

    /// A header of `typeflag` with a link target, declaring `size` bytes of data.
    fn linked(name: &str, typeflag: u8, target: &str, size: usize) -> Vec<u8> {
        let mut block = header(name, typeflag, size);
        block[157..157 + target.len()].copy_from_slice(target.as_bytes());
        set_checksum(&mut block);
        block
    }

    fn entries(data: &[u8]) -> Vec<(String, Option<String>, u64)> {
        let mut input = ReadPull {
            src: Box::new(data),
            deadline: Instant::now() + Duration::from_secs(60),
        };
        let mut out = Vec::new();
        walk_entries(&mut input, &mut |entry, _| {
            let link = entry.link.map(str::to_owned);
            out.push((entry.name.to_owned(), link, entry.size));
            Ok(())
        })
        .unwrap();
        out
    }

    #[test]
    fn a_link_or_directory_that_declares_a_size_does_not_hide_the_member_after_it() {
        for typeflag in *b"123456" {
            let data = archive(&[linked("l", typeflag, "t", 512), member("hidden", b"x")]);
            let names: Vec<_> = entries(&data).into_iter().map(|e| e.0).collect();
            assert_eq!(names, ["l", "hidden"], "type {}", char::from(typeflag));
        }
        let data = archive(&[linked("old/", 0, "", 512), member("hidden", b"x")]);
        assert_eq!(entries(&data)[1].0, "hidden");
    }

    #[test]
    fn a_link_gives_its_target_from_the_header_the_long_record_or_the_pax_record() {
        let long = "../".repeat(50);
        let mut gnu = header("././@LongLink", b'K', long.len());
        gnu.extend_from_slice(long.as_bytes());
        gnu.resize(gnu.len().div_ceil(BLOCK) * BLOCK, 0);
        let mut pax = header("pax", b'x', 17);
        pax.extend_from_slice(b"17 linkpath=/etc\n");
        pax.resize(pax.len().div_ceil(BLOCK) * BLOCK, 0);
        let data = archive(&[
            linked("a", b'2', "../up", 0),
            gnu,
            linked("b", b'1', "short", 0),
            pax,
            linked("c", b'2', "short", 0),
            linked("d", b'0', "ignored", 0),
        ]);
        let links: Vec<_> = entries(&data).into_iter().map(|e| e.1).collect();
        let want = [Some("../up"), Some(long.as_str()), Some("/etc"), None];
        assert_eq!(links, want.map(|l| l.map(str::to_owned)));
    }

    #[test]
    fn a_listed_name_follows_tarfile_and_the_walked_name_is_left_as_it_was() {
        let mut gnu = header("n", b'0', 0);
        gnu[257..265].copy_from_slice(b"ustar  \0");
        gnu[345..347].copy_from_slice(b"..");
        set_checksum(&mut gnu);
        let data = archive(&[
            gnu,
            member("file/", b""),
            linked("d/", b'5', "", 0),
            linked("old/", 0, "", 0),
        ]);
        let mut input = ReadPull {
            src: Box::new(&data[..]),
            deadline: Instant::now() + Duration::from_secs(60),
        };
        let mut seen = Vec::new();
        walk_entries(&mut input, &mut |e, _| {
            seen.push((e.name.to_owned(), e.stored_name.to_owned(), e.regular));
            Ok(())
        })
        .unwrap();
        let want = [
            ("../n", "n", true),
            ("file/", "file/", true),
            ("d", "d/", false),
            ("old", "old/", false),
        ];
        assert_eq!(seen, want.map(|(a, b, r)| (a.to_owned(), b.to_owned(), r)));
        assert_eq!(
            listed_name(&header("n", b'0', 0), "long", false, true),
            "long"
        );
    }

    #[test]
    fn a_pax_path_loses_its_trailing_slash_and_a_long_name_keeps_it_on_a_file() {
        let mut pax = header("pax", b'x', 11);
        pax.extend_from_slice(b"11 path=p/\n");
        pax.resize(pax.len().div_ceil(BLOCK) * BLOCK, 0);
        let mut gnu = header("././@LongLink", b'L', 3);
        gnu.extend_from_slice(b"g/\0");
        gnu.resize(gnu.len().div_ceil(BLOCK) * BLOCK, 0);
        let data = archive(&[pax, member("x", b""), gnu, member("y", b"")]);
        let names: Vec<_> = entries(&data).into_iter().map(|e| e.0).collect();
        assert_eq!(names, ["p", "g/"]);
    }

    #[test]
    fn a_global_link_path_is_unsupported() {
        let mut data = header("g", b'g', 17);
        data.extend_from_slice(b"17 linkpath=/etc\n");
        data.resize(data.len().div_ceil(BLOCK) * BLOCK, 0);
        assert_eq!(all(&archive(&[data])), Err(TarError::Unsupported));
    }

    #[test]
    fn a_long_name_takes_no_prefix() {
        let mut block = header("n", b'0', 0);
        block[257..265].copy_from_slice(b"ustar  \0");
        block[345..347].copy_from_slice(b"..");
        set_checksum(&mut block);
        assert_eq!(listed_name(&block, "long", false, true), "long");
        assert_eq!(listed_name(&block, "n", false, false), "../n");
    }

    #[test]
    fn a_member_one_byte_short_is_truncated() {
        let data = header("a", b'0', 1);
        let mut input = ReadPull {
            src: Box::new(&data[..]),
            deadline: Instant::now() + Duration::from_secs(60),
        };
        assert_eq!(
            walk(&mut input, &mut |_, _, _, _| Ok(())),
            Err(WalkError::Tar(TarError::Truncated))
        );
    }

    #[test]
    fn a_skip_past_the_end_says_how_far_it_got() {
        let mut input = ReadPull {
            src: Box::new(&[0u8; 10][..]),
            deadline: Instant::now() + Duration::from_secs(60),
        };
        assert_eq!(input.skip(4, &mut [0u8; 3]), Ok(4));
        assert_eq!(input.skip(40, &mut [0u8; 3]), Ok(6));
    }

    #[test]
    fn padding_for_a_size_near_the_top_of_the_range_does_not_overflow() {
        for size in [u64::MAX, u64::MAX - 511, u64::MAX - 1, (1u64 << 63) + 1] {
            let mut input = ReadPull {
                src: Box::new(&b""[..]),
                deadline: Instant::now() + Duration::from_secs(60),
            };
            assert_eq!(skip_padding(&mut input, size, &mut [0u8; BLOCK]), Ok(()));
        }
    }

    #[test]
    fn padding_reads_exactly_the_bytes_to_the_next_block() {
        let data = [7u8; 600];
        for (size, used) in [(0u64, 0usize), (1, 511), (512, 0), (513, 511), (1000, 24)] {
            let mut input = ReadPull {
                src: Box::new(&data[..]),
                deadline: Instant::now() + Duration::from_secs(60),
            };
            skip_padding(&mut input, size, &mut [0u8; BLOCK]).unwrap();
            let mut rest = Vec::new();
            let mut buf = [0u8; 1024];
            loop {
                let read = input.pull(&mut buf).unwrap();
                if read == 0 {
                    break;
                }
                rest.extend_from_slice(&buf[..read]);
            }
            assert_eq!(rest.len(), data.len() - used, "size {size}");
        }
    }

    #[test]
    fn a_pax_size_of_the_largest_value_is_a_cut_member_not_a_panic() {
        let record = b"29 size=18446744073709551615\n";
        let mut pax = header("PaxHeader", b'x', record.len());
        pax.extend_from_slice(record);
        pax.resize(pax.len().div_ceil(BLOCK) * BLOCK, 0);
        let mut data = pax;
        data.extend(member("big.bin", b"abc"));
        assert!(all(&data).is_err());
    }

    #[test]
    fn regular_members_come_back_with_their_names_and_data() {
        let data = archive(&[member("a.pkl", b"\x80\x02}"), member("dir/b.bin", b"xyz")]);
        assert_eq!(
            all(&data),
            Ok(vec![
                ("a.pkl".to_string(), true, b"\x80\x02}".to_vec()),
                ("dir/b.bin".to_string(), true, b"xyz".to_vec()),
            ])
        );
    }

    #[test]
    fn a_directory_is_not_regular() {
        let entries = archive(&[header("sub/", b'5', 0)]);
        assert_eq!(
            all(&entries),
            Ok(vec![("sub/".to_string(), false, Vec::new())])
        );
    }

    #[test]
    fn a_gnu_long_name_applies_to_the_next_entry() {
        let long = format!("{}.pkl", "d/".repeat(80));
        let mut name_block = header("././@LongLink", b'L', long.len() + 1);
        name_block.extend_from_slice(long.as_bytes());
        name_block.push(0);
        name_block.resize(name_block.len().div_ceil(BLOCK) * BLOCK, 0);
        let mut data = name_block;
        data.extend(member("short", b"ok"));
        data.extend_from_slice(&[0u8; 2 * BLOCK]);
        let entries = all(&data).unwrap();
        assert_eq!(
            entries.len(),
            1,
            "the long name is consumed by the entry it labels"
        );
        assert_eq!(entries[0].0, long);
        assert_eq!(entries[0].2, b"ok".to_vec());
    }

    #[test]
    fn a_pax_path_record_renames_the_next_entry() {
        let record = "20 path=renamed.pkl\n";
        let mut pax = header("PaxHeader", b'x', record.len());
        pax.extend_from_slice(record.as_bytes());
        pax.resize(pax.len().div_ceil(BLOCK) * BLOCK, 0);
        let mut data = pax;
        data.extend(member("ignored", b"x"));
        data.extend_from_slice(&[0u8; 2 * BLOCK]);
        assert_eq!(all(&data).unwrap()[0].0, "renamed.pkl");
    }

    #[test]
    fn a_bad_checksum_is_refused() {
        let mut block = header("a", b'0', 0);
        block[0] = b'b';
        let mut data = block;
        data.extend_from_slice(&[0u8; 2 * BLOCK]);
        assert_eq!(all(&data), Err(TarError::BadHeader));
    }

    #[test]
    fn a_cut_header_is_refused_and_a_cut_body_too() {
        let whole = archive(&[member("a", &[1u8; 700])]);
        assert_eq!(all(&whole[..BLOCK + 10]), Err(TarError::Truncated));
        assert_eq!(all(&whole[..BLOCK + 512]), Err(TarError::Truncated));
    }

    #[test]
    fn a_body_the_visitor_leaves_unread_is_skipped_to_the_next_header() {
        let data = archive(&[member("a", &[7u8; 1500]), member("b", b"kept")]);
        let mut input = ReadPull {
            src: Box::new(data.as_slice()),
            deadline: Instant::now() + Duration::from_secs(60),
        };
        let mut names = Vec::new();
        walk(&mut input, &mut |name, _, _, _| {
            names.push(name.to_string());
            Ok(())
        })
        .unwrap();
        assert_eq!(names, ["a", "b"]);
    }

    #[test]
    fn a_metadata_member_over_the_cap_is_refused() {
        let oversized = header("././@LongLink", b'L', (MAX_METADATA + 1) as usize);
        let mut data = oversized;
        data.extend_from_slice(&[0u8; 2 * BLOCK]);
        assert_eq!(all(&data), Err(TarError::Unsupported));
    }

    #[test]
    fn a_sparse_member_and_base_256_sizes_are_refused() {
        let sparse = archive(&[header("s", b'S', 0)]);
        assert_eq!(all(&sparse), Err(TarError::Unsupported));
        let mut size = header("b", b'0', 0);
        size[124] = 0x80;
        set_checksum(&mut size);
        let mut data = size;
        data.extend_from_slice(&[0u8; 2 * BLOCK]);
        assert_eq!(all(&data), Err(TarError::Unsupported));
    }

    #[test]
    fn the_end_of_the_data_on_a_block_boundary_is_the_end_of_the_archive() {
        assert_eq!(all(&[]), Ok(Vec::new()));
        assert_eq!(
            all(&member("a", b"x")),
            Ok(vec![("a".to_string(), true, b"x".to_vec())])
        );
    }

    #[test]
    fn a_pax_record_with_a_bad_length_is_refused() {
        assert_eq!(pax_records(b"99 path=x\n"), Err(TarError::BadHeader));
        assert_eq!(pax_records(b"nine path=x\n"), Err(TarError::BadHeader));
    }

    /// A metadata member (`x`, `g`, `L`, `K`) holding `body`, padded to a block.
    fn metadata_member(typeflag: u8, body: &[u8]) -> Vec<u8> {
        let mut out = header("meta", typeflag, body.len());
        out.extend_from_slice(body);
        out.resize(out.len().div_ceil(BLOCK) * BLOCK, 0);
        out
    }

    /// An archive of one metadata member followed by a plain member, ended properly.
    fn after_metadata(typeflag: u8, body: &[u8]) -> Vec<u8> {
        archive(&[metadata_member(typeflag, body), member("next", b"ok")])
    }

    #[test]
    fn a_global_pax_header_naming_a_path_or_a_size_is_unsupported() {
        for record in ["20 path=renamed.pkl\n", "12 size=100\n"] {
            let data = after_metadata(b'g', record.as_bytes());
            assert_eq!(all(&data), Err(TarError::Unsupported), "{record}");
        }
    }

    #[test]
    fn a_global_pax_header_with_other_keys_is_skipped() {
        let data = after_metadata(b'g', b"18 mtime=12345.67\n");
        assert_eq!(
            all(&data),
            Ok(vec![("next".to_string(), true, b"ok".to_vec())])
        );
    }

    #[test]
    fn a_global_pax_header_that_is_not_a_record_is_a_bad_header() {
        let data = after_metadata(b'g', b"not a record at all");
        assert_eq!(all(&data), Err(TarError::BadHeader));
    }

    #[test]
    fn a_gnu_long_link_member_is_skipped() {
        let data = after_metadata(b'K', b"some/link/target\0");
        assert_eq!(
            all(&data),
            Ok(vec![("next".to_string(), true, b"ok".to_vec())])
        );
    }

    #[test]
    fn a_sparse_member_is_unsupported() {
        let data = archive(&[header("sparse", b'S', 0)]);
        assert_eq!(all(&data), Err(TarError::Unsupported));
    }

    #[test]
    fn metadata_larger_than_the_cap_is_unsupported() {
        let data = archive(&[header("meta", b'L', MAX_METADATA as usize + 1)]);
        assert_eq!(all(&data), Err(TarError::Unsupported));
    }

    #[test]
    fn metadata_the_archive_cuts_short_is_truncated() {
        let mut data = header("meta", b'L', 400);
        data.extend_from_slice(&[b'a'; 10]);
        assert_eq!(all(&data), Err(TarError::Truncated));
    }

    #[test]
    fn pax_records_with_a_bad_length_or_no_newline_are_bad_headers() {
        for record in [
            "2 x\n",
            "99 path=x\n",
            "12 path=abc?",
            "ab path=x\n",
            "11 path=abc\n",
        ] {
            let data = after_metadata(b'x', record.as_bytes());
            assert_eq!(all(&data), Err(TarError::BadHeader), "{record:?}");
        }
    }

    #[test]
    fn a_pax_record_with_no_equals_sign_is_a_bad_header() {
        let data = after_metadata(b'x', b"9 nokeys\n");
        assert_eq!(all(&data), Err(TarError::BadHeader));
    }

    #[test]
    fn a_pax_size_that_is_not_a_number_is_a_bad_header() {
        let data = after_metadata(b'x', b"11 size=xy\n");
        assert_eq!(all(&data), Err(TarError::BadHeader));
    }

    #[test]
    fn a_pax_size_overrides_the_size_in_the_next_header() {
        let mut entry = header("big", b'0', 0);
        entry.extend_from_slice(b"abcd");
        entry.resize(entry.len().div_ceil(BLOCK) * BLOCK, 0);
        let data = archive(&[metadata_member(b'x', b"10 size=4\n"), entry]);
        assert_eq!(
            all(&data),
            Ok(vec![("big".to_string(), true, b"abcd".to_vec())])
        );
    }

    #[test]
    fn a_header_checksum_computed_over_signed_bytes_is_accepted() {
        let mut block = header("caf\u{e9}", b'0', 0);
        block[3] = 0xE9;
        block[148..156].copy_from_slice(b"        ");
        let signed: i64 = block.iter().map(|&b| i64::from(b as i8)).sum();
        let unsigned: i64 = block.iter().map(|&b| i64::from(b)).sum();
        block[148..154].copy_from_slice(format!("{signed:06o}").as_bytes());
        block[154] = 0;
        block[155] = b' ';
        assert_ne!(
            signed, unsigned,
            "the test is only meaningful if the two sums differ"
        );
        let data = archive(&[block]);
        let entries = all(&data).unwrap();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].0.starts_with("caf"));
    }

    #[test]
    fn a_blank_size_field_reads_as_zero() {
        let mut block = header("empty", b'0', 0);
        block[124..136].fill(0);
        set_checksum(&mut block);
        let data = archive(&[block]);
        assert_eq!(
            all(&data),
            Ok(vec![("empty".to_string(), true, Vec::new())])
        );
    }

    #[test]
    fn a_size_field_in_base_256_form_is_unsupported() {
        let mut block = header("huge", b'0', 0);
        block[124] = 0x80;
        set_checksum(&mut block);
        let data = archive(&[block]);
        assert_eq!(all(&data), Err(TarError::Unsupported));
    }

    #[test]
    fn a_size_field_that_is_not_octal_is_a_bad_header() {
        let mut block = header("odd", b'0', 0);
        block[124..135].copy_from_slice(b"0000000089 ");
        set_checksum(&mut block);
        let data = archive(&[block]);
        assert_eq!(all(&data), Err(TarError::BadHeader));
    }

    #[test]
    fn a_ustar_prefix_is_joined_to_the_name() {
        let mut block = header("model.pkl", b'0', 0);
        block[345..352].copy_from_slice(b"pre/dir");
        set_checksum(&mut block);
        let data = archive(&[block]);
        assert_eq!(all(&data).unwrap()[0].0, "pre/dir/model.pkl");
    }

    #[test]
    fn a_header_without_the_ustar_magic_keeps_its_bare_name() {
        let mut block = header("model.pkl", b'0', 0);
        block[257..265].fill(0);
        block[345..352].copy_from_slice(b"pre/dir");
        set_checksum(&mut block);
        let data = archive(&[block]);
        assert_eq!(all(&data).unwrap()[0].0, "model.pkl");
    }
}
