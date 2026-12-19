// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Reads a pickle one opcode at a time, the way `pickletools.genops` does, with each argument
//! decoded by the reader the Python table names for it. Nothing is executed: a `REDUCE` is only
//! recorded as a call, and a `GLOBAL` only as the name it would import.

use std::rc::Rc;

use crate::caps::{COPY_CHUNK, MAX_STRING_CHARS};
use crate::container::{Failure, Pull};
use crate::decode::{self, Malformed};

/// The most bytes one read holds at once, and the largest single value or line the reader decodes.
/// A longer value or line is skipped and flagged (`Capped::oversize`), so memory stays at this size
/// however large the pickle is.
pub const WINDOW: usize = COPY_CHUNK;

/// A view of the pickle bytes that ends, as if at end of file, once its byte budget is spent. This is
/// the Rust twin of the Python `_Capped` class, including the rule for when it records a cut. The
/// bytes come from a pull source (a slice, or a decoder's output) through one window buffer.
pub struct Capped<'a> {
    window: Window<'a>,
    left: u64,
    /// The largest length a value may declare and still be treated as a truncated file. A declared
    /// length above this that the data cannot supply is a cut (`hit_cap`), not a malformed pickle. It
    /// matters where `left` is unbounded (a file streamed from disk), so a bogus huge length cannot
    /// read as "not a pickle" there while it reads as unverified for an in-memory buffer.
    declared_cap: u64,
    pub hit_cap: bool,
    pub oversize: bool,
}

struct Window<'a> {
    pull: Box<dyn Pull + 'a>,
    buf: Vec<u8>,
    pos: usize,
    end: usize,
    eof: bool,
    failure: Option<Failure>,
    high_water: usize,
}

impl<'a> Window<'a> {
    fn new(pull: Box<dyn Pull + 'a>) -> Self {
        Self {
            pull,
            buf: vec![0u8; WINDOW],
            pos: 0,
            end: 0,
            eof: false,
            failure: None,
            high_water: 0,
        }
    }

    fn available(&self) -> usize {
        self.end - self.pos
    }

    fn buffered(&self) -> &[u8] {
        &self.buf[self.pos..self.end]
    }

    fn consume(&mut self, n: usize) {
        self.pos += n;
    }

    fn take(&mut self, n: usize) -> &[u8] {
        let start = self.pos;
        self.pos += n;
        &self.buf[start..start + n]
    }

    /// Pulls until `n` bytes are buffered or the output ends. `n` is capped at the window.
    fn fill(&mut self, n: usize) {
        let n = n.min(WINDOW);
        while self.available() < n && !self.eof {
            if self.pos > 0 {
                self.buf.copy_within(self.pos..self.end, 0);
                self.end -= self.pos;
                self.pos = 0;
            }
            match self.pull.pull(&mut self.buf[self.end..]) {
                Ok(0) => self.eof = true,
                Ok(read) => self.end += read,
                Err(failure) => {
                    self.failure = Some(failure);
                    self.eof = true;
                }
            }
        }
        self.high_water = self.high_water.max(self.end - self.pos);
    }

    /// Discards up to `n` bytes without holding them, and reports how many went.
    fn discard(&mut self, n: u64) -> u64 {
        let mut gone = 0u64;
        while gone < n {
            self.fill(1);
            let take = (self.available() as u64).min(n - gone) as usize;
            if take == 0 {
                break;
            }
            self.consume(take);
            gone += take as u64;
        }
        gone
    }
}

/// Serves a byte slice through the window, so slices and decoded streams read the same way.
struct SlicePull<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Pull for SlicePull<'_> {
    fn pull(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
        let take = out.len().min(self.data.len() - self.pos);
        out[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
        self.pos += take;
        Ok(take)
    }
}

impl<'a> Capped<'a> {
    pub fn new(data: &'a [u8], limit: u64) -> Self {
        Self::from_pull(Box::new(SlicePull { data, pos: 0 }), limit)
    }

    /// A view over a decoder's output, read a window at a time. The output is never held whole.
    pub fn stream(pull: Box<dyn Pull + 'a>, limit: u64) -> Self {
        Self::from_pull(pull, limit)
    }

    fn from_pull(pull: Box<dyn Pull + 'a>, limit: u64) -> Self {
        Self {
            window: Window::new(pull),
            left: limit,
            declared_cap: u64::MAX,
            hit_cap: false,
            oversize: false,
        }
    }

    /// Sets the length above which an unsatisfiable declared length counts as a cut. See `declared_cap`.
    pub fn set_declared_cap(&mut self, cap: u64) {
        self.declared_cap = cap;
    }

    /// Marks a declared length of `n` bytes that the data could not supply. A length past the budget
    /// is already flagged by the read that came up short; one past `declared_cap` is flagged here. A
    /// shorter one is a truncated pickle, which the Python reader calls "not a pickle".
    fn short(&mut self, n: u64) -> Malformed {
        if n > self.declared_cap {
            self.hit_cap = true;
        }
        Malformed
    }

    /// Refuses a declared length no reader can hold. It reads as a cut, never as a clean parse failure,
    /// so the file is not cleared.
    pub fn refuse_length(&mut self) -> Malformed {
        self.hit_cap = true;
        Malformed
    }

    /// Sets the bytes that may still be read from here on. Used where a header is read with no budget and
    /// the pickle after it gets the pickle budget, as the Python NumPy reader does.
    pub fn set_limit(&mut self, limit: u64) {
        self.left = limit;
        self.hit_cap = false;
    }

    /// Up to `n` bytes, fewer at the budget, the end of the data, or the window.
    pub fn read(&mut self, n: u64) -> &[u8] {
        let take = self.advance(n);
        self.window.take(take)
    }

    /// The work of `read` short of handing the bytes out: fills the window, spends the budget and
    /// returns how many bytes `read` would give. The caller must take or consume exactly that many.
    fn advance(&mut self, n: u64) -> usize {
        if n > self.left {
            self.hit_cap = true;
        }
        let want = n.min(self.left).min(WINDOW as u64) as usize;
        self.window.fill(want);
        let take = want.min(self.window.available());
        self.left -= take as u64;
        take
    }

    /// Up to and including the next newline, within the budget. A line longer than the window is
    /// skipped through its newline and flagged; the caller gets an empty line, which it refuses.
    pub fn readline(&mut self) -> &[u8] {
        let limit = self.left.min(WINDOW as u64) as usize;
        self.window.fill(limit);
        let buffered = self.window.available().min(limit);
        let found = self.window.buffered()[..buffered]
            .iter()
            .position(|&b| b == b'\n');
        if found.is_none() && buffered == WINDOW && self.left > WINDOW as u64 {
            self.oversize = true;
            self.skip_line();
            return &[];
        }
        let take = found.map_or(buffered, |at| at + 1);
        self.left -= take as u64;
        let out = self.window.take(take);
        if self.left == 0 && !out.ends_with(b"\n") {
            self.hit_cap = true;
        }
        out
    }

    /// Discards through the next newline, streaming, within the budget.
    fn skip_line(&mut self) {
        loop {
            if self.left == 0 {
                self.hit_cap = true;
                return;
            }
            self.window.fill(1);
            let avail = (self.window.available() as u64).min(self.left) as usize;
            if avail == 0 {
                return;
            }
            let at = self.window.buffered()[..avail]
                .iter()
                .position(|&b| b == b'\n');
            let used = at.map_or(avail, |i| i + 1);
            self.window.consume(used);
            self.left -= used as u64;
            if at.is_some() {
                return;
            }
        }
    }

    /// Exactly `n` bytes, or an error when the data or the budget runs out first.
    pub fn need(&mut self, n: u64) -> Result<&[u8], Malformed> {
        let take = self.advance(n);
        if take as u64 != n {
            self.window.consume(take);
            return Err(self.short(n));
        }
        Ok(self.window.take(take))
    }

    /// Skips exactly `n` bytes without holding them, or fails when the data or the budget runs out.
    pub fn skip(&mut self, n: u64) -> Result<(), Malformed> {
        if n > self.left {
            self.hit_cap = true;
        }
        let want = n.min(self.left);
        let gone = self.window.discard(want);
        self.left -= gone;
        if gone == n {
            Ok(())
        } else {
            Err(self.short(n))
        }
    }

    /// A value of `n` bytes that the reader decodes. A value longer than the window is skipped and
    /// flagged, and comes back as `None`; either way the stream stays in step.
    pub fn value(&mut self, n: u64) -> Result<Option<&[u8]>, Malformed> {
        if n > WINDOW as u64 {
            self.skip(n)?;
            self.oversize = true;
            return Ok(None);
        }
        Ok(Some(self.need(n)?))
    }

    /// The first `keep` bytes of an `n`-byte value, with the rest skipped. Exact when the caller
    /// keeps no more than `keep` bytes of it, as the blob reader does.
    pub fn prefix(&mut self, n: u64, keep: usize) -> Result<Vec<u8>, Malformed> {
        if n > self.left {
            self.hit_cap = true;
        }
        let k = n.min(keep as u64);
        let head = match self.need(k) {
            Ok(head) => head.to_vec(),
            Err(_) => return Err(self.short(n)),
        };
        self.skip(n - k).map_err(|_| self.short(n))?;
        Ok(head)
    }

    /// Reads the rest of the output, so the whole stream is validated as the Python spool does.
    /// Returns the failure the stream stopped on, if any.
    pub fn finish(&mut self) -> Option<Failure> {
        loop {
            let avail = self.window.available();
            self.window.consume(avail);
            self.window.fill(WINDOW);
            if self.window.available() == 0 {
                break;
            }
        }
        self.window.failure
    }

    /// The failure the stream stopped on, if any. A stream that failed reads as ended.
    pub fn failure(&self) -> Option<Failure> {
        self.window.failure
    }

    /// The most bytes the window has held at once. Never more than `WINDOW`.
    pub fn peak_buffered(&self) -> usize {
        self.window.high_water
    }
}

/// What an opcode does to the scanner's bookkeeping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cat {
    Plain,
    Stop,
    /// PROTO and FRAME: read, and change nothing.
    Neutral,
    Memoize,
    Put,
    Get,
    /// A string push (STRING, UNICODE and their kin).
    Text,
    /// A bytes push. Only a Latin-1 prefix of the payload is kept.
    Bytes,
    Global,
    Inst,
    StackGlobal,
    Ext,
}

/// How an opcode's argument is read. Mirrors the `arg=` reader of each entry in `pickletools.opcodes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Nothing,
    Uint1,
    Uint2,
    Uint4,
    Uint8,
    Int4,
    /// `decimalnl_short`: a decimal line, read as an integer key.
    Decimal,
    /// `decimalnl_long`: a decimal line that may end in `L`.
    DecimalLong,
    /// `stringnl`: a quoted, escaped, newline-terminated string.
    StringNl,
    /// `stringnl_noescape`: an escaped UTF-8 line with no quotes.
    StringNlNoescape,
    /// `stringnl_noescape_pair`: two such lines, joined by one space.
    NlPair,
    /// `unicodestringnl`: a raw-unicode-escape line.
    UnicodeNl,
    String1,
    String4,
    Unicode1,
    Unicode4,
    Unicode8,
    Bytes1,
    Bytes4,
    Bytes8,
    Bytearray8,
    Long1,
    Long4,
    FloatNl,
    Float8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Op {
    pub cat: Cat,
    pub kind: Kind,
    /// True for the opcodes that call or construct something (REDUCE, BUILD, INST, OBJ, NEWOBJ, NEWOBJ_EX).
    pub calls: bool,
}

/// The decoded argument. Only the shapes the scanner looks at are kept.
#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    Nothing,
    Text(Rc<str>),
    /// The Latin-1 text of the first `MAX_STRING_CHARS` bytes of a bytes payload.
    Blob(String),
    /// A decimal integer as its canonical text, which is the key a memo lookup uses.
    Key(String),
    /// Read and checked, then not needed.
    Number,
}

/// The opcode's name as `pickletools.opcodes` spells it. The shape fingerprint is built from these
/// names, so they must match the Python table exactly; the parity test checks the whole table.
pub fn name_of(code: u8) -> Option<&'static str> {
    Some(match code {
        73 => "INT",
        74 => "BININT",
        75 => "BININT1",
        77 => "BININT2",
        76 => "LONG",
        138 => "LONG1",
        139 => "LONG4",
        83 => "STRING",
        84 => "BINSTRING",
        85 => "SHORT_BINSTRING",
        66 => "BINBYTES",
        67 => "SHORT_BINBYTES",
        142 => "BINBYTES8",
        150 => "BYTEARRAY8",
        151 => "NEXT_BUFFER",
        152 => "READONLY_BUFFER",
        78 => "NONE",
        136 => "NEWTRUE",
        137 => "NEWFALSE",
        86 => "UNICODE",
        140 => "SHORT_BINUNICODE",
        88 => "BINUNICODE",
        141 => "BINUNICODE8",
        70 => "FLOAT",
        71 => "BINFLOAT",
        93 => "EMPTY_LIST",
        97 => "APPEND",
        101 => "APPENDS",
        108 => "LIST",
        41 => "EMPTY_TUPLE",
        116 => "TUPLE",
        133 => "TUPLE1",
        134 => "TUPLE2",
        135 => "TUPLE3",
        125 => "EMPTY_DICT",
        100 => "DICT",
        115 => "SETITEM",
        117 => "SETITEMS",
        143 => "EMPTY_SET",
        144 => "ADDITEMS",
        145 => "FROZENSET",
        48 => "POP",
        50 => "DUP",
        40 => "MARK",
        49 => "POP_MARK",
        103 => "GET",
        104 => "BINGET",
        106 => "LONG_BINGET",
        112 => "PUT",
        113 => "BINPUT",
        114 => "LONG_BINPUT",
        148 => "MEMOIZE",
        130 => "EXT1",
        131 => "EXT2",
        132 => "EXT4",
        99 => "GLOBAL",
        147 => "STACK_GLOBAL",
        82 => "REDUCE",
        98 => "BUILD",
        105 => "INST",
        111 => "OBJ",
        129 => "NEWOBJ",
        146 => "NEWOBJ_EX",
        128 => "PROTO",
        46 => "STOP",
        149 => "FRAME",
        80 => "PERSID",
        81 => "BINPERSID",
        _ => return None,
    })
}

/// The table, keyed by the one-byte opcode. `None` is an unknown opcode, which the Python reader
/// refuses too.
pub fn lookup(code: u8) -> Option<Op> {
    use Cat::*;
    use Kind::*;
    let (cat, kind, calls) = match code {
        b'(' => (Plain, Nothing, false),
        b'.' => (Stop, Nothing, false),
        b'0' | b'1' | b'2' => (Plain, Nothing, false),
        b'I' => (Plain, Decimal, false),
        b'J' => (Plain, Int4, false),
        b'K' => (Plain, Uint1, false),
        b'M' => (Plain, Uint2, false),
        b'L' => (Plain, DecimalLong, false),
        0x8a => (Plain, Long1, false),
        0x8b => (Plain, Long4, false),
        b'S' => (Text, StringNl, false),
        b'T' => (Text, String4, false),
        b'U' => (Text, String1, false),
        b'B' => (Bytes, Bytes4, false),
        b'C' => (Bytes, Bytes1, false),
        0x8e => (Bytes, Bytes8, false),
        0x96 => (Bytes, Bytearray8, false),
        0x97 | 0x98 => (Plain, Nothing, false),
        b'N' | 0x88 | 0x89 => (Plain, Nothing, false),
        b'V' => (Text, UnicodeNl, false),
        0x8c => (Text, Unicode1, false),
        b'X' => (Text, Unicode4, false),
        0x8d => (Text, Unicode8, false),
        b'F' => (Plain, FloatNl, false),
        b'G' => (Plain, Float8, false),
        b']'
        | b'a'
        | b'e'
        | b'l'
        | b')'
        | b't'
        | 0x85..=0x87
        | b'}'
        | b'd'
        | b's'
        | b'u'
        | 0x8f
        | 0x90
        | 0x91 => (Plain, Nothing, false),
        b'g' => (Get, Decimal, false),
        b'h' => (Get, Uint1, false),
        b'j' => (Get, Uint4, false),
        b'p' => (Put, Decimal, false),
        b'q' => (Put, Uint1, false),
        b'r' => (Put, Uint4, false),
        0x94 => (Memoize, Nothing, false),
        0x82 => (Ext, Uint1, false),
        0x83 => (Ext, Uint2, false),
        0x84 => (Ext, Int4, false),
        b'c' => (Global, NlPair, false),
        0x93 => (StackGlobal, Nothing, false),
        b'R' | b'b' | b'o' => (Plain, Nothing, true),
        b'i' => (Inst, NlPair, true),
        0x81 | 0x92 => (Plain, Nothing, true),
        0x80 => (Neutral, Uint1, false),
        0x95 => (Neutral, Uint8, false),
        b'P' => (Plain, StringNlNoescape, false),
        b'Q' => (Plain, Nothing, false),
        _ => return None,
    };
    Some(Op { cat, kind, calls })
}

fn read_uint(s: &mut Capped<'_>, width: u64) -> Result<u64, Malformed> {
    let bytes = s.need(width)?;
    Ok(bytes
        .iter()
        .rev()
        .fold(0u64, |acc, &b| (acc << 8) | u64::from(b)))
}

fn read_int4(s: &mut Capped<'_>) -> Result<i64, Malformed> {
    let raw = read_uint(s, 4)? as u32;
    Ok(i64::from(raw as i32))
}

/// A byte count that Python's reader refuses as larger than `sys.maxsize`. Python reports that file as
/// not a pickle; here it is flagged as a cut instead, so a length no reader can hold never clears a file.
fn checked_size(s: &mut Capped<'_>, n: u64) -> Result<u64, Malformed> {
    if n > i64::MAX as u64 {
        Err(s.refuse_length())
    } else {
        Ok(n)
    }
}

/// One newline-terminated line, without the newline. A line that the budget or the data cut short
/// is refused, as `read_stringnl` refuses it.
fn line<'s>(s: &'s mut Capped<'_>) -> Result<&'s [u8], Malformed> {
    s.readline().strip_suffix(b"\n").ok_or(Malformed)
}

/// Decodes a value the reader keeps, or stands in `Number` for one too large to decode (already
/// flagged on the stream), so the walk carries on in step with the bytes.
fn decoded(
    value: Option<&[u8]>,
    decode_one: impl FnOnce(&[u8]) -> Result<String, Malformed>,
) -> Result<Arg, Malformed> {
    match value {
        Some(raw) => Ok(Arg::Text(decode_one(raw)?.into())),
        None => Ok(Arg::Number),
    }
}

fn strip_quotes(data: &[u8]) -> Result<&[u8], Malformed> {
    for quote in *b"\"'" {
        if data.first() == Some(&quote) {
            if data.last() != Some(&quote) {
                return Err(Malformed);
            }
            return Ok(if data.len() >= 2 {
                &data[1..data.len() - 1]
            } else {
                &data[..0]
            });
        }
    }
    Err(Malformed)
}

/// `read_stringnl_noescape`: the Python code escape-decodes these lines too, then decodes UTF-8.
fn escaped_utf8_line(s: &mut Capped<'_>) -> Result<String, Malformed> {
    let decoded = decode::escape_decode(line(s)?)?;
    decode::utf8_strict(&decoded)
}

fn blob(data: &[u8]) -> Arg {
    let take = data.len().min(MAX_STRING_CHARS);
    Arg::Blob(decode::latin1(&data[..take]))
}

/// Reads the argument for `kind`. An `Err` stops the walk with the reason the Python reader would
/// raise; the caller treats every `Err` the same way, as evidence that the stream does not parse.
pub fn read_arg(kind: Kind, s: &mut Capped<'_>) -> Result<Arg, Malformed> {
    Ok(match kind {
        Kind::Nothing => Arg::Nothing,
        Kind::Uint1 => Arg::Key(read_uint(s, 1)?.to_string()),
        Kind::Uint2 => {
            read_uint(s, 2)?;
            Arg::Number
        }
        Kind::Uint4 => Arg::Key(read_uint(s, 4)?.to_string()),
        Kind::Uint8 => {
            read_uint(s, 8)?;
            Arg::Number
        }
        Kind::Int4 => {
            read_int4(s)?;
            Arg::Number
        }
        Kind::Decimal => Arg::Key(decode::python_int(line(s)?).ok_or(Malformed)?),
        Kind::DecimalLong => {
            let raw = line(s)?;
            let digits = raw.strip_suffix(b"L").unwrap_or(raw);
            Arg::Key(decode::python_int(digits).ok_or(Malformed)?)
        }
        Kind::StringNl => {
            let inner = strip_quotes(line(s)?)?;
            let decoded = decode::escape_decode(inner)?;
            Arg::Text(decode::latin1(&decoded).into())
        }
        Kind::StringNlNoescape => Arg::Text(escaped_utf8_line(s)?.into()),
        Kind::NlPair => {
            let first = escaped_utf8_line(s)?;
            let second = escaped_utf8_line(s)?;
            Arg::Text(format!("{first} {second}").into())
        }
        Kind::UnicodeNl => Arg::Text(decode::raw_unicode_escape(line(s)?)?.into()),
        Kind::String1 => {
            let n = read_uint(s, 1)?;
            decoded(s.value(n)?, |raw| Ok(decode::latin1(raw)))?
        }
        Kind::String4 => {
            let n = read_int4(s)?;
            let n = u64::try_from(n).map_err(|_| Malformed)?;
            decoded(s.value(n)?, |raw| Ok(decode::latin1(raw)))?
        }
        Kind::Unicode1 => {
            let n = read_uint(s, 1)?;
            decoded(s.value(n)?, decode::utf8_surrogatepass)?
        }
        Kind::Unicode4 => {
            let n = read_uint(s, 4)?;
            decoded(s.value(n)?, decode::utf8_surrogatepass)?
        }
        Kind::Unicode8 => {
            let n = read_uint(s, 8)?;
            let n = checked_size(s, n)?;
            decoded(s.value(n)?, decode::utf8_surrogatepass)?
        }
        Kind::Bytes1 => {
            let n = read_uint(s, 1)?;
            blob(&s.prefix(n, MAX_STRING_CHARS)?)
        }
        Kind::Bytes4 => {
            let n = read_uint(s, 4)?;
            blob(&s.prefix(n, MAX_STRING_CHARS)?)
        }
        Kind::Bytes8 | Kind::Bytearray8 => {
            let n = read_uint(s, 8)?;
            let n = checked_size(s, n)?;
            blob(&s.prefix(n, MAX_STRING_CHARS)?)
        }
        Kind::Long1 => {
            let n = read_uint(s, 1)?;
            s.skip(n)?;
            Arg::Number
        }
        Kind::Long4 => {
            let n = read_int4(s)?;
            let n = u64::try_from(n).map_err(|_| Malformed)?;
            s.skip(n)?;
            Arg::Number
        }
        Kind::FloatNl => {
            if !decode::python_float_ok(line(s)?) {
                return Err(Malformed);
            }
            Arg::Number
        }
        Kind::Float8 => {
            s.need(8)?;
            Arg::Number
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capped_read_stops_at_the_budget_and_says_so() {
        let mut s = Capped::new(b"abcdef", 3);
        assert_eq!(s.read(2), b"ab");
        assert!(!s.hit_cap);
        assert_eq!(s.read(5), b"c");
        assert!(s.hit_cap);
    }

    #[test]
    fn capped_readline_without_a_newline_at_the_budget_is_a_cut() {
        let mut s = Capped::new(b"ab\ncd", 4);
        assert_eq!(s.readline(), b"ab\n");
        assert_eq!(s.readline(), b"c");
        assert!(s.hit_cap);
    }

    #[test]
    fn capped_need_refuses_a_short_read() {
        let mut s = Capped::new(b"ab", 10);
        assert_eq!(s.need(3), Err(Malformed));
    }

    #[test]
    fn every_opcode_the_table_names_resolves_and_unknown_codes_do_not() {
        assert_eq!(lookup(b'.').unwrap().cat, Cat::Stop);
        assert_eq!(lookup(0x94).unwrap().cat, Cat::Memoize);
        assert_eq!(lookup(0x93).unwrap().cat, Cat::StackGlobal);
        assert!(lookup(b'R').unwrap().calls);
        assert!(lookup(b'i').unwrap().calls);
        assert!(lookup(b'c').is_some());
        assert_eq!(lookup(b'x'), None);
        assert_eq!(lookup(0xFF), None);
    }

    #[test]
    fn a_global_line_is_escape_decoded_and_joined() {
        let mut s = Capped::new(b"\\x6f\\x73\nsystem\n", 100);
        assert_eq!(
            read_arg(Kind::NlPair, &mut s),
            Ok(Arg::Text("os system".into()))
        );
    }

    #[test]
    fn a_stringnl_must_be_quoted_on_both_ends() {
        let mut s = Capped::new(b"'abc\n", 100);
        assert_eq!(read_arg(Kind::StringNl, &mut s), Err(Malformed));
        let mut s = Capped::new(b"'\n", 100);
        assert_eq!(read_arg(Kind::StringNl, &mut s), Ok(Arg::Text("".into())));
    }

    #[test]
    fn a_prefix_longer_than_the_budget_is_a_cut_even_when_the_data_is_short() {
        let mut s = Capped::new(b"abc", 100);
        assert_eq!(s.prefix(1 << 40, 1024), Err(Malformed));
        assert!(s.hit_cap);
    }

    #[test]
    fn a_prefix_that_fits_the_budget_but_not_the_data_is_a_clean_failure() {
        let mut s = Capped::new(b"abc", 100);
        assert_eq!(s.prefix(50, 1024), Err(Malformed));
        assert!(!s.hit_cap);
    }

    #[test]
    fn a_prefix_skips_the_rest_and_keeps_the_head() {
        let mut s = Capped::new(b"abcdef.", 100);
        assert_eq!(s.prefix(6, 2), Ok(b"ab".to_vec()));
        assert_eq!(s.read(1), b".");
        assert!(!s.hit_cap);
    }

    #[test]
    fn a_prefix_whose_skip_runs_dry_past_the_declared_cap_is_a_cut() {
        let mut s = Capped::new(b"abcdef", u64::MAX);
        s.set_declared_cap(4);
        assert_eq!(s.prefix(10, 2), Err(Malformed));
        assert!(s.hit_cap);
    }

    #[test]
    fn a_short_read_is_a_cut_only_past_the_declared_cap() {
        let mut s = Capped::new(b"abc", u64::MAX);
        s.set_declared_cap(10);
        assert_eq!(s.need(5), Err(Malformed));
        assert!(!s.hit_cap);
        let mut s = Capped::new(b"abc", u64::MAX);
        s.set_declared_cap(10);
        assert_eq!(s.need(11), Err(Malformed));
        assert!(s.hit_cap);
        let mut s = Capped::new(b"abc", u64::MAX);
        s.set_declared_cap(10);
        assert_eq!(s.skip(11), Err(Malformed));
        assert!(s.hit_cap);
    }

    #[test]
    fn a_length_no_reader_can_hold_is_a_cut() {
        let mut s = Capped::new(b"", u64::MAX);
        assert_eq!(checked_size(&mut s, i64::MAX as u64), Ok(i64::MAX as u64));
        assert!(!s.hit_cap);
        assert_eq!(checked_size(&mut s, i64::MAX as u64 + 1), Err(Malformed));
        assert!(s.hit_cap);
    }

    #[test]
    fn a_line_longer_than_the_window_is_skipped_and_flagged() {
        let mut data = vec![b'a'; WINDOW + 10];
        data.extend_from_slice(b"\nrest");
        let mut s = Capped::new(&data, u64::MAX);
        assert_eq!(s.readline(), b"");
        assert!(s.oversize);
        assert_eq!(s.read(4), b"rest");
    }

    #[test]
    fn a_line_longer_than_the_window_with_no_end_is_flagged_at_the_end_of_data() {
        let data = vec![b'a'; WINDOW + 10];
        let mut s = Capped::new(&data, u64::MAX);
        assert_eq!(s.readline(), b"");
        assert!(s.oversize);
    }

    #[test]
    fn a_line_longer_than_the_window_is_a_cut_when_the_budget_ends_inside_it() {
        let data = vec![b'a'; WINDOW * 3];
        let mut s = Capped::new(&data, WINDOW as u64 + 5);
        assert_eq!(s.readline(), b"");
        assert!(s.oversize);
        assert!(s.hit_cap);
    }

    struct Zeros(u64);

    impl Pull for Zeros {
        fn pull(&mut self, out: &mut [u8]) -> Result<usize, Failure> {
            let take = (out.len() as u64).min(self.0) as usize;
            out[..take].fill(0);
            self.0 -= take as u64;
            Ok(take)
        }
    }

    #[test]
    fn a_stream_far_larger_than_the_window_is_read_through_one_window() {
        let total = 64 * 1024 * 1024u64;
        let mut s = Capped::stream(Box::new(Zeros(total)), total);
        assert!(s.skip(total).is_ok());
        assert_eq!(s.finish(), None);
        assert!(s.peak_buffered() > 0 && s.peak_buffered() <= WINDOW);
        assert!(!s.oversize);
    }

    #[test]
    fn a_value_within_the_window_is_decoded_as_before() {
        let mut s = Capped::new(b"abc", 100);
        assert_eq!(s.value(3), Ok(Some(&b"abc"[..])));
        assert!(!s.oversize);
    }

    #[test]
    fn a_value_wider_than_the_window_is_skipped_flagged_and_the_stream_stays_in_step() {
        let mut data = vec![b'a'; WINDOW + 10];
        data.extend_from_slice(b"tail");
        let mut s = Capped::new(&data, 1 << 30);
        assert_eq!(s.value(WINDOW as u64 + 10), Ok(None));
        assert!(s.oversize);
        assert_eq!(s.read(4), b"tail");
    }

    #[test]
    fn a_line_wider_than_the_window_is_skipped_through_its_newline() {
        let mut data = vec![b'a'; WINDOW + 5];
        data.extend_from_slice(b"\nnext\n");
        let mut s = Capped::new(&data, 1 << 30);
        assert_eq!(s.readline(), b"");
        assert!(s.oversize);
        assert_eq!(s.readline(), b"next\n");
    }

    #[test]
    fn a_prefix_keeps_its_head_and_skips_the_rest() {
        let mut s = Capped::new(b"abcdefghij", 100);
        assert_eq!(s.prefix(10, 4), Ok(b"abcd".to_vec()));
        assert_eq!(s.read(1), b"");
    }

    #[test]
    fn a_decimal_key_is_canonical() {
        let mut s = Capped::new(b"01\n", 100);
        assert_eq!(read_arg(Kind::Decimal, &mut s), Ok(Arg::Key("1".into())));
    }
}
