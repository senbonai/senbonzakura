// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The fingerprint of a payload: a digest that ties its sorted unsafe import names to its opcode
//! skeleton, so a re-upload under a new name keeps the same key. It is never a verdict.
//!
//! The Python scanner (`picklescan._payload_fingerprint`) writes bare hex digests, which this port
//! calls version 1. Version 1 never hashed the opcode skeleton, because the Python walk did not
//! carry it across streams, so every v1 fingerprint carried the digest of the empty skeleton. That
//! is fixed here, and the fingerprint is versioned so a v1 value is recognised as old and never
//! compared against a v2 one. Every v2 value starts with `FINGERPRINT_PREFIX`.

use sha2::{Digest, Sha256};

use crate::caps::MAX_SHAPE_OPS;

pub const FINGERPRINT_PREFIX: &str = "v2:";

const SHAPE_CAPPED_MARKER: &str = "\u{1f}>";
const FIELD_SEPARATOR: &str = "\u{1f}";
const NAME_SEPARATOR: &str = "\u{0}";

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push(char::from(b"0123456789abcdef"[usize::from(byte >> 4)]));
        out.push(char::from(b"0123456789abcdef"[usize::from(byte & 0x0F)]));
    }
    out
}

/// The digest of the opcode names, joined by newlines. A skeleton that reached the cap carries a
/// marker, so a truncated shape can never equal a complete shorter one.
pub fn shape_digest(ops: &[&str]) -> String {
    let mut body = ops.join("\n");
    if ops.len() >= MAX_SHAPE_OPS {
        body.push_str(SHAPE_CAPPED_MARKER);
    }
    sha256_hex(body.as_bytes())
}

/// The v2 fingerprint of one payload. `unsafe_names` must be the whole sorted list, not the first
/// twenty that a report shows.
pub fn payload_fingerprint(unsafe_names: &[&str], shape: &str) -> String {
    let mut body = unsafe_names.join(NAME_SEPARATOR);
    body.push_str(FIELD_SEPARATOR);
    body.push_str(shape);
    format!("{FINGERPRINT_PREFIX}{}", sha256_hex(body.as_bytes()))
}

/// The fingerprint of a container, folded from its members' fingerprints. The members are sorted,
/// so the order the archive lists them in cannot change it.
pub fn combined_fingerprint(members: &[&str]) -> String {
    let mut sorted: Vec<&str> = members.to_vec();
    sorted.sort_unstable();
    format!(
        "{FINGERPRINT_PREFIX}{}",
        sha256_hex(sorted.join("\n").as_bytes())
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_hex_matches_the_known_digest_of_empty_input() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn a_capped_shape_never_equals_a_complete_shorter_one() {
        let full: Vec<&str> = vec!["STOP"; MAX_SHAPE_OPS];
        let short: Vec<&str> = vec!["STOP"; MAX_SHAPE_OPS - 1];
        assert_ne!(shape_digest(&full), shape_digest(&short));
        assert_eq!(
            shape_digest(&short),
            sha256_hex(short.join("\n").as_bytes())
        );
        assert_eq!(
            shape_digest(&full),
            sha256_hex(format!("{}{SHAPE_CAPPED_MARKER}", full.join("\n")).as_bytes())
        );
    }

    #[test]
    fn the_payload_fingerprint_hashes_names_then_the_shape_with_the_documented_separators() {
        let expected = format!(
            "v2:{}",
            sha256_hex("posix.system\u{0}os.x\u{1f}abc".as_bytes())
        );
        assert_eq!(
            payload_fingerprint(&["posix.system", "os.x"], "abc"),
            expected
        );
    }

    #[test]
    fn the_payload_fingerprint_is_versioned_and_depends_on_every_field() {
        let base = payload_fingerprint(&["posix.system"], "abc");
        assert!(base.starts_with(FINGERPRINT_PREFIX));
        assert_ne!(base, payload_fingerprint(&["posix.system", "os.x"], "abc"));
        assert_ne!(base, payload_fingerprint(&["posix.system"], "abd"));
    }

    #[test]
    fn the_combined_fingerprint_ignores_member_order() {
        assert_eq!(
            combined_fingerprint(&["v2:b", "v2:a"]),
            combined_fingerprint(&["v2:a", "v2:b"])
        );
    }
}
