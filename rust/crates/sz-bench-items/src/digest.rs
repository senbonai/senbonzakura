// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! `items_digest`: the first 16 hex characters of a SHA-256 over each item id followed by a newline.
//! The id text is what the Python caller passes (`str(item["id"])`), so the bytes match.

use crate::sha256;

/// The 16-character fingerprint of a list of item ids, in order.
pub fn items_digest<S: AsRef<str>>(ids: &[S]) -> String {
    let mut bytes = Vec::new();
    for id in ids {
        bytes.extend_from_slice(id.as_ref().as_bytes());
        bytes.push(b'\n');
    }
    sha256::hex(&bytes)[..16].to_string()
}
