// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

use sz_bench_items::check::sha256_matches;

#[test]
fn the_right_hash_matches_and_any_other_does_not() {
    assert!(sha256_matches(
        b"abc",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    ));
    assert!(!sha256_matches(
        b"abd",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    ));
}

#[test]
fn an_uppercase_or_padded_hash_is_not_the_same_text() {
    let good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert!(!sha256_matches(b"abc", &good.to_uppercase()));
    assert!(!sha256_matches(b"abc", &format!(" {good}")));
}
