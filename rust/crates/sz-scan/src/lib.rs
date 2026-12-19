// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The pure core of the pickle scanner. It reads bytes and says which imports a pickle would run,
//! without running anything. It has no Python. Its dependencies are three exact pins in `Cargo.toml`.
//!
//! The Python original lives in the companion package. This port
//! covers a bare pickle, a gzip, zlib or bzip2 stream, an uncompressed tar, a zip (PyTorch's format
//! included) and a NumPy `.npy` file. xz is decoded by the Python wrapper, so a raw xz stream handed
//! to this crate is `unverified` too. Every kind not ported fails closed.
#![forbid(unsafe_code)]

pub mod caps;
pub mod container;
pub mod decode;
pub mod digest;
pub mod genops;
pub mod inspect;
pub mod source;
pub mod tar;
pub mod verdict;
pub mod walk;
pub mod zip;

#[cfg(test)]
mod stream_tests;

pub use caps::Limits;
pub use inspect::{inspect_bytes, inspect_file, skipped_without_reading};
pub use verdict::{is_safe_import, Report};
