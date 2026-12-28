// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The hash check a set file must pass before it is kept: the SHA-256 of the bytes, in lowercase hex,
//! compared to the hash the catalogue or the record states. The comparison is exact text, as the Python
//! `got != want` is, so an uppercase or padded hash in a record does not match.

use crate::sha256;

/// True when the bytes hash to `want`.
pub fn sha256_matches(data: &[u8], want: &str) -> bool {
    sha256::hex(data) == want
}
