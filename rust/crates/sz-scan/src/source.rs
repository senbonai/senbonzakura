// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Where the bytes of one file come from. A top level file is read from disk a piece at a time, so a
//! large model file is never held whole; a nested archive is held in memory, as it always was, and is
//! wrapped in the same trait so the zip reader serves both. Every read is bounded by what the caller
//! asks for, and a read past the end of the source is `Corrupt`, never a short read.

use std::cell::RefCell;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::container::Failure;

pub trait Source<'a> {
    fn len(&self) -> u64;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fills `buf` with the bytes starting at `at`. Reads past the end are `Corrupt`.
    fn read_at(&self, at: u64, buf: &mut [u8]) -> Result<(), Failure>;

    /// A reader over exactly `len` bytes starting at `at`, which the caller reads to its end.
    fn reader(&self, at: u64, len: u64) -> Result<Box<dyn Read + 'a>, Failure>;
}

/// Bytes already in memory. Used for nested archives and for the tests.
pub struct SliceSource<'a>(pub &'a [u8]);

impl<'a> Source<'a> for SliceSource<'a> {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_at(&self, at: u64, buf: &mut [u8]) -> Result<(), Failure> {
        let start = usize::try_from(at).map_err(|_| Failure::Corrupt)?;
        let end = start.checked_add(buf.len()).ok_or(Failure::Corrupt)?;
        let bytes = self.0.get(start..end).ok_or(Failure::Corrupt)?;
        buf.copy_from_slice(bytes);
        Ok(())
    }

    fn reader(&self, at: u64, len: u64) -> Result<Box<dyn Read + 'a>, Failure> {
        let data: &'a [u8] = self.0;
        let start = usize::try_from(at).map_err(|_| Failure::Corrupt)?;
        let end = start
            .checked_add(usize::try_from(len).map_err(|_| Failure::Corrupt)?)
            .ok_or(Failure::Corrupt)?;
        let bytes = data.get(start..end).ok_or(Failure::Corrupt)?;
        Ok(Box::new(bytes))
    }
}

/// A file on disk, read with seeks. Its length is taken when it is opened, so a file that grows
/// afterwards is read only as far as the length the scan started with.
pub struct FileSource {
    path: PathBuf,
    len: u64,
    file: RefCell<File>,
}

impl FileSource {
    pub fn open(path: &Path) -> Result<Self, Failure> {
        let file = File::open(path).map_err(|_| Failure::Io)?;
        let len = file.metadata().map_err(|_| Failure::Io)?.len();
        Ok(Self {
            path: path.to_path_buf(),
            len,
            file: RefCell::new(file),
        })
    }
}

impl<'a> Source<'a> for FileSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, at: u64, buf: &mut [u8]) -> Result<(), Failure> {
        let end = at.checked_add(buf.len() as u64).ok_or(Failure::Corrupt)?;
        if end > self.len {
            return Err(Failure::Corrupt);
        }
        let mut file = self.file.borrow_mut();
        file.seek(SeekFrom::Start(at)).map_err(|_| Failure::Io)?;
        file.read_exact(buf).map_err(|_| Failure::Io)
    }

    /// Each reader opens its own handle, so readers of different members can be alive at once.
    fn reader(&self, at: u64, len: u64) -> Result<Box<dyn Read + 'a>, Failure> {
        let end = at.checked_add(len).ok_or(Failure::Corrupt)?;
        if end > self.len {
            return Err(Failure::Corrupt);
        }
        let mut file = File::open(&self.path).map_err(|_| Failure::Io)?;
        file.seek(SeekFrom::Start(at)).map_err(|_| Failure::Io)?;
        Ok(Box::new(file.take(len)))
    }
}
