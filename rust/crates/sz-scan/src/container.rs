// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Unpacking gzip, zlib and bzip2 streams, bounded the way the Python scanner's `_spool` bounds
//! them: a hard cap on the bytes produced, a deadline, and a budget shared by every level of
//! nesting inside one top level file. The output is read in chunks, so the cap is checked as the
//! bytes arrive and a stream that is too large is refused after at most one chunk past the cap.
//!
//! The cap is checked after each read, against the total so far, as `_spool` does: an output of
//! exactly the cap passes, and one byte more is refused.
//!
//! xz is not decoded here. It is decoded by the Python wrapper, which applies the same cap
//! (`picklescan_native.py`), because no xz decoder is approved for this crate yet (ruling D19).

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use bzip2::{Decompress as BzDecompress, Status as BzStatus};
use flate2::read::MultiGzDecoder;
use flate2::{Crc, Decompress, FlushDecompress, Status};
use std::io::Read;

use crate::caps::COPY_CHUNK;

/// A failure carried through a `Read` as its error, so a stream that fails inside a decoder still
/// reports the failure it stopped on (a deadline, a budget, a cut stream) and not a generic read error.
#[derive(Debug)]
struct Carried(Failure);

impl std::fmt::Display for Carried {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "scan stopped: {:?}", self.0)
    }
}

impl std::error::Error for Carried {}

/// The failure an error from a `Read` stands for. The carried one if the error came from a `Pull`.
/// An error with an OS code is a read that the disk or pipe refused, so `Io`. Everything else is a
/// decoder rejecting the bytes (bad header, cut stream, unexpected end), which is a corrupt stream.
pub fn io_failure(error: std::io::Error) -> Failure {
    if let Some(carried) = error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<Carried>())
    {
        return carried.0;
    }
    if error.raw_os_error().is_some() {
        return Failure::Io;
    }
    Failure::Corrupt
}

/// A `Pull` as a `Read`, so a decoder can take it as its input. The failure it stops on is carried.
pub struct PullRead<'a>(pub Box<dyn Pull + 'a>);

impl Read for PullRead<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.0
            .pull(buf)
            .map_err(|failure| std::io::Error::other(Carried(failure)))
    }
}

/// Reads a decoder's input one chunk at a time, so no compressed stream is held whole. The chunk is
/// refilled from the source only when the last one is used up, and an empty chunk means the source
/// has ended.
pub struct Input<'a> {
    src: Box<dyn Read + 'a>,
    buf: Vec<u8>,
    pos: usize,
    end: usize,
}

impl<'a> Input<'a> {
    pub fn new(src: Box<dyn Read + 'a>) -> Self {
        Self {
            src,
            buf: vec![0u8; COPY_CHUNK],
            pos: 0,
            end: 0,
        }
    }

    /// The unread input. Empty only once the source has ended, or after a read error, which is
    /// reported as `Io` so the caller can say the bytes could not be read.
    fn fill(&mut self) -> Result<&[u8], Failure> {
        if self.pos == self.end {
            self.pos = 0;
            self.end = 0;
            loop {
                match self.src.read(&mut self.buf) {
                    Ok(read) => {
                        self.end = read;
                        break;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) => return Err(io_failure(error)),
                }
            }
        }
        Ok(&self.buf[self.pos..self.end])
    }

    fn consume(&mut self, n: usize) {
        self.pos += n;
    }
}

/// A `Read` as a `Pull`: each read is bounded by the deadline, which a file read does not check.
pub struct ReadPull<'a> {
    pub src: Box<dyn Read + 'a>,
    pub deadline: Instant,
}

impl Pull for ReadPull<'_> {
    fn pull(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
        if Instant::now() > self.deadline {
            return Err(Failure::Expired);
        }
        loop {
            match self.src.read(out) {
                Ok(read) => return Ok(read),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(io_failure(error)),
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Gzip,
    Bzip2,
    Zlib,
}

/// Why an unpack stopped. The variant decides the note the report gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    TooLarge,
    Expired,
    OverBudget,
    Corrupt,
    /// The bytes could not be read from the file. Kept apart from `Corrupt`, because the file may be
    /// fine and the read may have failed.
    Io,
}

/// What one top level file may still spend. Shared by every level of nesting inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub deadline: Instant,
    pub remaining: i64,
    /// The byte cap on a top level pickle. An in-memory buffer is capped, since it is already held
    /// whole; a file on disk is streamed, so it is not.
    pub top_pickle_cap: u64,
}

/// A source of decoded bytes, pulled a chunk at a time. `Ok(0)` means the output has ended; a
/// failure is an `Err`, and the source must not be pulled again after one.
pub trait Pull {
    fn pull(&mut self, out: &mut [u8]) -> Result<usize, Failure>;

    /// Moves past up to `count` bytes and says how many it moved. Fewer means the output ended. A source
    /// that can seek overrides this, so a member nobody reads costs nothing.
    fn skip(&mut self, count: u64, scratch: &mut [u8]) -> Result<u64, Failure> {
        let mut left = count;
        while left > 0 {
            let want = (scratch.len() as u64).min(left) as usize;
            match self.pull(&mut scratch[..want])? {
                0 => break,
                read => left -= read as u64,
            }
        }
        Ok(count - left)
    }
}

/// One compressed stream, decoded as it is pulled. The cap and the shared budget are checked on
/// every chunk, so a stream is refused as soon as it is too large, however the caller reads it.
pub struct Unpacker<'a> {
    stream: Stream<'a>,
    cap: u64,
    total: u64,
    budget: Shared,
    done: bool,
}

/// The budget every level of nesting in one top level file spends. Shared, because a decoder keeps
/// spending it while the stream it feeds is examined, and that examination may spend it too.
pub type Shared = Rc<RefCell<Budget>>;

enum Stream<'a> {
    Gzip(MultiGzDecoder<Box<dyn Read + 'a>>),
    Zlib(ZlibStream<'a>),
    Bzip2(BzStream<'a>),
}

impl<'a> Unpacker<'a> {
    pub fn new(codec: Codec, input: Box<dyn Read + 'a>, cap: u64, budget: Shared) -> Self {
        let stream = match codec {
            Codec::Gzip => Stream::Gzip(MultiGzDecoder::new(input)),
            Codec::Zlib => Stream::Zlib(ZlibStream::new(Input::new(input), true)),
            Codec::Bzip2 => Stream::Bzip2(BzStream::new(Input::new(input))),
        };
        Self {
            stream,
            cap,
            total: 0,
            budget,
            done: false,
        }
    }

    fn produce(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
        match &mut self.stream {
            Stream::Gzip(reader) => reader.read(out).map_err(io_failure),
            Stream::Zlib(stream) => stream.produce(out),
            Stream::Bzip2(stream) => stream.produce(out),
        }
    }
}

impl Pull for Unpacker<'_> {
    fn pull(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
        if self.done {
            return Ok(0);
        }
        let deadline = self.budget.borrow().deadline;
        if Instant::now() > deadline {
            return Err(Failure::Expired);
        }
        let room = self
            .cap
            .saturating_sub(self.total)
            .saturating_add(1)
            .min(COPY_CHUNK as u64) as usize;
        let want = room.min(out.len());
        let read = self.produce(&mut out[..want])?;
        if read == 0 {
            self.done = true;
            return Ok(0);
        }
        self.total += read as u64;
        if self.total > self.cap {
            self.done = true;
            return Err(Failure::TooLarge);
        }
        let mut budget = self.budget.borrow_mut();
        budget.remaining -= read as i64;
        if budget.remaining < 0 {
            self.done = true;
            return Err(Failure::OverBudget);
        }
        Ok(read)
    }
}

/// A head that was already decoded for sniffing, followed by the rest of the stream.
pub struct Prefixed<'a> {
    pub head: Vec<u8>,
    pub pos: usize,
    pub rest: Box<dyn Pull + 'a>,
}

impl Pull for Prefixed<'_> {
    fn pull(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
        if self.pos < self.head.len() {
            let take = (self.head.len() - self.pos).min(out.len());
            out[..take].copy_from_slice(&self.head[self.pos..self.pos + take]);
            self.pos += take;
            return Ok(take);
        }
        self.rest.pull(out)
    }
}

/// How one zip member's bytes are stored. Only the three methods the Python `zipfile` reads without a
/// codec the port lacks are here; any other method is refused before a member is opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberCodec {
    Stored,
    Deflate,
    Bzip2,
}

enum MemberKind<'a> {
    Stored(Box<dyn Read + 'a>),
    Deflate(ZlibStream<'a>),
    Bzip2(BzStream<'a>),
}

/// One zip member's bytes, decoded as they are pulled. The output is never longer than the size the
/// directory declares, and at its end the length and the CRC-32 are checked against the directory; a
/// mismatch is `Corrupt`, so a damaged member is never read as clean.
///
/// Unlike `Unpacker` this does not spend the shared budget. The Python scanner charges a member's
/// bytes only when it unpacks the member whole, and the caller does that charge itself.
pub struct Member<'a> {
    kind: MemberKind<'a>,
    crc: Crc,
    expected_crc: u32,
    expected_size: u64,
    produced: u64,
    deadline: Instant,
}

impl<'a> Member<'a> {
    /// `body` yields exactly the member's stored bytes, and nothing after them.
    pub fn new(
        codec: MemberCodec,
        body: Box<dyn Read + 'a>,
        expected_size: u64,
        expected_crc: u32,
        deadline: Instant,
    ) -> Self {
        let kind = match codec {
            MemberCodec::Stored => MemberKind::Stored(body),
            MemberCodec::Deflate => MemberKind::Deflate(ZlibStream::new(Input::new(body), false)),
            MemberCodec::Bzip2 => MemberKind::Bzip2(BzStream::new(Input::new(body))),
        };
        Self {
            kind,
            crc: Crc::new(),
            expected_crc,
            expected_size,
            produced: 0,
            deadline,
        }
    }
}

impl Pull for Member<'_> {
    fn pull(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
        if Instant::now() > self.deadline {
            return Err(Failure::Expired);
        }
        let read = match &mut self.kind {
            MemberKind::Stored(body) => body.read(out).map_err(io_failure)?,
            MemberKind::Deflate(stream) => stream.produce(out)?,
            MemberKind::Bzip2(stream) => stream.produce(out)?,
        };
        if read == 0 {
            if self.produced != self.expected_size || self.crc.sum() != self.expected_crc {
                return Err(Failure::Corrupt);
            }
            return Ok(0);
        }
        self.produced += read as u64;
        if self.produced > self.expected_size {
            return Err(Failure::Corrupt);
        }
        self.crc.update(&out[..read]);
        Ok(read)
    }
}

/// The whole decoded output of one stream, or the reason it could not be produced. Holds the whole
/// output in memory, so it is for nested containers only; a top level pickle is streamed.
pub fn unpack(
    codec: Codec,
    input: &[u8],
    cap: u64,
    budget: &mut Budget,
) -> Result<Vec<u8>, Failure> {
    let shared: Shared = Rc::new(RefCell::new(*budget));
    let result = unpack_shared(codec, input, cap, shared.clone());
    *budget = *shared.borrow();
    result
}

fn unpack_shared(codec: Codec, input: &[u8], cap: u64, budget: Shared) -> Result<Vec<u8>, Failure> {
    let mut stream = Unpacker::new(codec, Box::new(input), cap, budget);
    let mut out = Vec::new();
    let mut chunk = vec![0u8; COPY_CHUNK];
    loop {
        let read = stream.pull(&mut chunk)?;
        if read == 0 {
            return Ok(out);
        }
        out.extend_from_slice(&chunk[..read]);
    }
}

/// A zlib stream, or a raw deflate stream when `zlib` is false (the form a zip member is stored in).
/// Bytes after its end are ignored, as `zlib.decompressobj` ignores them. A stream that runs out of
/// input before its end is refused: the Python `_ZlibReader` would scan the partial output instead,
/// which is an intended divergence.
struct ZlibStream<'a> {
    input: Input<'a>,
    decoder: Decompress,
    ended: bool,
}

impl<'a> ZlibStream<'a> {
    fn new(input: Input<'a>, zlib: bool) -> Self {
        Self {
            input,
            decoder: Decompress::new(zlib),
            ended: false,
        }
    }

    fn produce(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
        loop {
            if self.ended {
                return Ok(0);
            }
            let chunk = self.input.fill()?;
            let before_in = self.decoder.total_in();
            let before_out = self.decoder.total_out();
            let status = self
                .decoder
                .decompress(chunk, out, FlushDecompress::None)
                .map_err(|_| Failure::Corrupt)?;
            let consumed = (self.decoder.total_in() - before_in) as usize;
            let produced = (self.decoder.total_out() - before_out) as usize;
            self.input.consume(consumed);
            if matches!(status, Status::StreamEnd) {
                self.ended = true;
                return Ok(produced);
            }
            if produced > 0 {
                return Ok(produced);
            }
            if consumed == 0 {
                return Err(Failure::Corrupt);
            }
        }
    }
}

/// A bzip2 stream, which may be followed by more streams. A trailing stream that does not decode
/// ends the output without an error, as the Python `BZ2File` does; a stream that stops short
/// before its end is refused.
struct BzStream<'a> {
    input: Input<'a>,
    decoder: BzDecompress,
    ended: bool,
    trailing: bool,
}

impl<'a> BzStream<'a> {
    fn new(input: Input<'a>) -> Self {
        Self {
            input,
            decoder: BzDecompress::new(false),
            ended: false,
            trailing: false,
        }
    }

    fn produce(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
        loop {
            if self.ended {
                return Ok(0);
            }
            let chunk = self.input.fill()?;
            let before_in = self.decoder.total_in();
            let before_out = self.decoder.total_out();
            let status = match self.decoder.decompress(chunk, out) {
                Ok(status) => status,
                Err(_) if self.trailing => {
                    self.ended = true;
                    return Ok(0);
                }
                Err(_) => return Err(Failure::Corrupt),
            };
            let consumed = (self.decoder.total_in() - before_in) as usize;
            let produced = (self.decoder.total_out() - before_out) as usize;
            self.input.consume(consumed);
            if matches!(status, BzStatus::StreamEnd) {
                if self.input.fill()?.is_empty() {
                    self.ended = true;
                    return Ok(produced);
                }
                self.trailing = true;
                self.decoder = BzDecompress::new(false);
                if produced > 0 {
                    return Ok(produced);
                }
                continue;
            }
            if produced > 0 {
                return Ok(produced);
            }
            if consumed == 0 {
                return Err(Failure::Corrupt);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn budget() -> Budget {
        Budget {
            deadline: Instant::now() + Duration::from_secs(60),
            remaining: 1 << 30,
            top_pickle_cap: u64::MAX,
        }
    }

    #[test]
    fn a_zlib_stream_round_trips_and_ignores_trailing_bytes() {
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, b"hello world").unwrap();
        let mut packed = encoder.finish().unwrap();
        packed.extend_from_slice(b"trailing");
        assert_eq!(
            unpack(Codec::Zlib, &packed, 1024, &mut budget()),
            Ok(b"hello world".to_vec())
        );
    }

    #[test]
    fn a_zlib_stream_cut_short_is_refused() {
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, &vec![7u8; 4096]).unwrap();
        let packed = encoder.finish().unwrap();
        let cut = &packed[..packed.len() - 8];
        assert_eq!(
            unpack(Codec::Zlib, cut, 1 << 20, &mut budget()),
            Err(Failure::Corrupt)
        );
    }

    #[test]
    fn a_zlib_stream_with_a_corrupt_body_is_refused() {
        let mut bad = vec![0x78, 0x9C, 0xFF, 0xFF, 0xFF, 0xFF];
        bad.extend_from_slice(&[0xAA; 8]);
        assert_eq!(
            unpack(Codec::Zlib, &bad, 1 << 20, &mut budget()),
            Err(Failure::Corrupt)
        );
    }

    #[test]
    fn an_unbounded_cap_does_not_overflow_the_read_size() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, b"gzipped").unwrap();
        let packed = encoder.finish().unwrap();
        assert_eq!(
            unpack(Codec::Gzip, &packed, u64::MAX, &mut budget()),
            Ok(b"gzipped".to_vec())
        );
    }

    #[test]
    fn a_gzip_stream_round_trips() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, b"gzipped").unwrap();
        let packed = encoder.finish().unwrap();
        assert_eq!(
            unpack(Codec::Gzip, &packed, 1024, &mut budget()),
            Ok(b"gzipped".to_vec())
        );
    }

    #[test]
    fn a_gzip_stream_cut_short_is_refused() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, &vec![3u8; 8192]).unwrap();
        let packed = encoder.finish().unwrap();
        let cut = &packed[..packed.len() - 9];
        assert_eq!(
            unpack(Codec::Gzip, cut, 1 << 20, &mut budget()),
            Err(Failure::Corrupt)
        );
    }

    #[test]
    fn a_bzip2_stream_round_trips_and_a_second_stream_follows() {
        let mut encoder = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::default());
        std::io::Write::write_all(&mut encoder, b"first ").unwrap();
        let mut packed = encoder.finish().unwrap();
        let mut second = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::default());
        std::io::Write::write_all(&mut second, b"second").unwrap();
        packed.extend(second.finish().unwrap());
        assert_eq!(
            unpack(Codec::Bzip2, &packed, 1024, &mut budget()),
            Ok(b"first second".to_vec())
        );
    }

    #[test]
    fn a_bzip2_stream_cut_short_is_refused() {
        let mut encoder = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::default());
        std::io::Write::write_all(&mut encoder, &vec![9u8; 8192]).unwrap();
        let packed = encoder.finish().unwrap();
        let cut = &packed[..packed.len() - 12];
        assert_eq!(
            unpack(Codec::Bzip2, cut, 1 << 20, &mut budget()),
            Err(Failure::Corrupt)
        );
    }

    #[test]
    fn output_of_exactly_the_cap_passes_and_one_byte_more_is_refused() {
        let payload = vec![0u8; 5000];
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, &payload).unwrap();
        let packed = encoder.finish().unwrap();
        assert!(unpack(Codec::Gzip, &packed, 5000, &mut budget()).is_ok());
        assert_eq!(
            unpack(Codec::Gzip, &packed, 4999, &mut budget()),
            Err(Failure::TooLarge)
        );
    }

    #[test]
    fn the_shared_budget_is_spent_by_what_is_produced() {
        let payload = vec![0u8; 5000];
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, &payload).unwrap();
        let packed = encoder.finish().unwrap();
        let mut tight = Budget {
            deadline: budget().deadline,
            remaining: 4999,
            top_pickle_cap: u64::MAX,
        };
        assert_eq!(
            unpack(Codec::Gzip, &packed, 1 << 20, &mut tight),
            Err(Failure::OverBudget)
        );
    }

    #[test]
    fn an_expired_deadline_stops_the_unpack_before_it_reads() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, b"late").unwrap();
        let packed = encoder.finish().unwrap();
        let mut late = Budget {
            deadline: Instant::now() - Duration::from_secs(1),
            remaining: 1 << 30,
            top_pickle_cap: u64::MAX,
        };
        assert_eq!(
            unpack(Codec::Gzip, &packed, 1024, &mut late),
            Err(Failure::Expired)
        );
    }

    /// Hands out one byte per read, so a decoder sees its input in the smallest pieces.
    struct Trickle(std::io::Cursor<Vec<u8>>);

    impl Read for Trickle {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let limit = buf.len().min(1);
            self.0.read(&mut buf[..limit])
        }
    }

    /// Reports `Interrupted` on its first read, then behaves as the cursor underneath.
    struct Interrupts {
        inner: std::io::Cursor<Vec<u8>>,
        tripped: bool,
    }

    impl Read for Interrupts {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if !self.tripped {
                self.tripped = true;
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
            }
            self.inner.read(buf)
        }
    }

    /// A read the disk refused: the error carries an OS code.
    struct Refuses;

    impl Read for Refuses {
        fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::from_raw_os_error(5))
        }
    }

    fn zlib_of(payload: &[u8]) -> Vec<u8> {
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, payload).unwrap();
        encoder.finish().unwrap()
    }

    fn raw_deflate_of(payload: &[u8]) -> Vec<u8> {
        let mut encoder =
            flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, payload).unwrap();
        encoder.finish().unwrap()
    }

    fn bzip2_of(payload: &[u8]) -> Vec<u8> {
        let mut encoder = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::default());
        std::io::Write::write_all(&mut encoder, payload).unwrap();
        encoder.finish().unwrap()
    }

    fn crc_of(payload: &[u8]) -> u32 {
        let mut crc = Crc::new();
        crc.update(payload);
        crc.sum()
    }

    fn drain(stream: &mut dyn Pull) -> Result<Vec<u8>, Failure> {
        let mut out = Vec::new();
        let mut chunk = vec![0u8; 64];
        loop {
            let read = stream.pull(&mut chunk)?;
            if read == 0 {
                return Ok(out);
            }
            out.extend_from_slice(&chunk[..read]);
        }
    }

    fn shared() -> Shared {
        Rc::new(RefCell::new(budget()))
    }

    #[test]
    fn an_error_that_carries_a_failure_reports_that_failure() {
        let carried = std::io::Error::other(Carried(Failure::Expired));
        assert_eq!(io_failure(carried), Failure::Expired);
    }

    #[test]
    fn an_error_with_an_os_code_is_an_io_failure_and_any_other_is_corrupt() {
        assert_eq!(
            io_failure(std::io::Error::from_raw_os_error(5)),
            Failure::Io
        );
        assert_eq!(
            io_failure(std::io::Error::other("bad header")),
            Failure::Corrupt
        );
    }

    #[test]
    fn a_read_pull_past_its_deadline_is_expired_and_reads_nothing() {
        let mut pull = ReadPull {
            src: Box::new(&b"data"[..]),
            deadline: Instant::now() - Duration::from_secs(1),
        };
        let mut out = [0u8; 8];
        assert_eq!(pull.pull(&mut out), Err(Failure::Expired));
    }

    #[test]
    fn a_read_pull_retries_an_interrupted_read() {
        let mut pull = ReadPull {
            src: Box::new(Interrupts {
                inner: std::io::Cursor::new(b"data".to_vec()),
                tripped: false,
            }),
            deadline: Instant::now() + Duration::from_secs(60),
        };
        let mut out = [0u8; 8];
        assert_eq!(pull.pull(&mut out), Ok(4));
        assert_eq!(&out[..4], b"data");
    }

    #[test]
    fn a_read_pull_reports_a_refused_read_as_io() {
        let mut pull = ReadPull {
            src: Box::new(Refuses),
            deadline: Instant::now() + Duration::from_secs(60),
        };
        let mut out = [0u8; 8];
        assert_eq!(pull.pull(&mut out), Err(Failure::Io));
    }

    #[test]
    fn a_pull_read_carries_the_failure_of_the_pull_it_wraps() {
        let pull = ReadPull {
            src: Box::new(Refuses),
            deadline: Instant::now() + Duration::from_secs(60),
        };
        let mut read = PullRead(Box::new(pull));
        let error = read.read(&mut [0u8; 4]).unwrap_err();
        assert_eq!(io_failure(error), Failure::Io);
    }

    #[test]
    fn a_decoder_input_retries_an_interrupted_read() {
        let packed = zlib_of(b"after an interruption");
        let input: Box<dyn Read> = Box::new(Interrupts {
            inner: std::io::Cursor::new(packed),
            tripped: false,
        });
        let mut stream = Unpacker::new(Codec::Zlib, input, 1024, shared());
        assert_eq!(drain(&mut stream), Ok(b"after an interruption".to_vec()));
    }

    #[test]
    fn a_decoder_input_that_cannot_be_read_is_an_io_failure() {
        let mut stream = Unpacker::new(Codec::Zlib, Box::new(Refuses), 1024, shared());
        assert_eq!(drain(&mut stream), Err(Failure::Io));
        let mut stream = Unpacker::new(Codec::Bzip2, Box::new(Refuses), 1024, shared());
        assert_eq!(drain(&mut stream), Err(Failure::Io));
    }

    #[test]
    fn a_zlib_stream_fed_one_byte_at_a_time_decodes_whole() {
        let payload: Vec<u8> = (0..2000u32).map(|n| (n % 251) as u8).collect();
        let input: Box<dyn Read> = Box::new(Trickle(std::io::Cursor::new(zlib_of(&payload))));
        let mut stream = Unpacker::new(Codec::Zlib, input, 1 << 20, shared());
        assert_eq!(drain(&mut stream), Ok(payload));
    }

    #[test]
    fn a_bzip2_stream_fed_one_byte_at_a_time_decodes_whole() {
        let payload: Vec<u8> = (0..2000u32).map(|n| (n % 241) as u8).collect();
        let input: Box<dyn Read> = Box::new(Trickle(std::io::Cursor::new(bzip2_of(&payload))));
        let mut stream = Unpacker::new(Codec::Bzip2, input, 1 << 20, shared());
        assert_eq!(drain(&mut stream), Ok(payload));
    }

    #[test]
    fn an_empty_bzip2_stream_before_a_second_one_does_not_end_the_output() {
        let mut packed = bzip2_of(b"");
        packed.extend(bzip2_of(b"after the empty one"));
        assert_eq!(
            unpack(Codec::Bzip2, &packed, 1024, &mut budget()),
            Ok(b"after the empty one".to_vec())
        );
    }

    #[test]
    fn bytes_after_a_bzip2_stream_that_are_not_a_stream_end_the_output_cleanly() {
        let mut packed = bzip2_of(b"kept");
        packed.extend_from_slice(b"this is not a bzip2 stream at all");
        assert_eq!(
            unpack(Codec::Bzip2, &packed, 1024, &mut budget()),
            Ok(b"kept".to_vec())
        );
    }

    #[test]
    fn a_member_with_the_right_length_and_crc_reads_clean() {
        let payload = b"a stored member".to_vec();
        let mut member = Member::new(
            MemberCodec::Stored,
            Box::new(std::io::Cursor::new(payload.clone())),
            payload.len() as u64,
            crc_of(&payload),
            budget().deadline,
        );
        assert_eq!(drain(&mut member), Ok(payload));
    }

    #[test]
    fn a_member_shorter_than_its_directory_size_is_corrupt() {
        let payload = b"short".to_vec();
        let mut member = Member::new(
            MemberCodec::Stored,
            Box::new(std::io::Cursor::new(payload.clone())),
            payload.len() as u64 + 10,
            crc_of(&payload),
            budget().deadline,
        );
        assert_eq!(drain(&mut member), Err(Failure::Corrupt));
    }

    #[test]
    fn a_member_with_the_wrong_crc_is_corrupt() {
        let payload = b"right length, wrong checksum".to_vec();
        let mut member = Member::new(
            MemberCodec::Stored,
            Box::new(std::io::Cursor::new(payload.clone())),
            payload.len() as u64,
            crc_of(&payload) ^ 1,
            budget().deadline,
        );
        assert_eq!(drain(&mut member), Err(Failure::Corrupt));
    }

    #[test]
    fn a_member_longer_than_its_directory_size_is_corrupt() {
        let payload = b"more bytes than declared".to_vec();
        let mut member = Member::new(
            MemberCodec::Stored,
            Box::new(std::io::Cursor::new(payload.clone())),
            4,
            crc_of(&payload),
            budget().deadline,
        );
        assert_eq!(drain(&mut member), Err(Failure::Corrupt));
    }

    #[test]
    fn a_member_past_its_deadline_is_expired() {
        let mut member = Member::new(
            MemberCodec::Stored,
            Box::new(std::io::Cursor::new(b"late".to_vec())),
            4,
            crc_of(b"late"),
            Instant::now() - Duration::from_secs(1),
        );
        assert_eq!(drain(&mut member), Err(Failure::Expired));
    }

    #[test]
    fn a_stored_member_that_cannot_be_read_is_an_io_failure() {
        let mut member = Member::new(
            MemberCodec::Stored,
            Box::new(Refuses),
            4,
            0,
            budget().deadline,
        );
        assert_eq!(drain(&mut member), Err(Failure::Io));
    }

    #[test]
    fn a_deflate_and_a_bzip2_member_fed_one_byte_at_a_time_read_clean() {
        let payload: Vec<u8> = (0..1500u32).map(|n| (n % 199) as u8).collect();
        let crc = crc_of(&payload);
        let mut deflated = Member::new(
            MemberCodec::Deflate,
            Box::new(Trickle(std::io::Cursor::new(raw_deflate_of(&payload)))),
            payload.len() as u64,
            crc,
            budget().deadline,
        );
        assert_eq!(drain(&mut deflated), Ok(payload.clone()));
        let mut bzipped = Member::new(
            MemberCodec::Bzip2,
            Box::new(Trickle(std::io::Cursor::new(bzip2_of(&payload)))),
            payload.len() as u64,
            crc,
            budget().deadline,
        );
        assert_eq!(drain(&mut bzipped), Ok(payload));
    }

    #[test]
    fn a_prefixed_stream_gives_its_head_before_the_rest() {
        let rest = Unpacker::new(
            Codec::Zlib,
            Box::new(std::io::Cursor::new(zlib_of(b"-tail"))),
            1024,
            shared(),
        );
        let mut stream = Prefixed {
            head: b"head".to_vec(),
            pos: 0,
            rest: Box::new(rest),
        };
        assert_eq!(drain(&mut stream), Ok(b"head-tail".to_vec()));
    }
}
