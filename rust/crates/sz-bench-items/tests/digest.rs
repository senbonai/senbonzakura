// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

use sz_bench_items::digest::items_digest;
use sz_bench_items::sha256::hex;

#[test]
fn digest_is_the_first_sixteen_hex_of_the_newline_joined_ids() {
    let ids = ["a", "b"];
    assert_eq!(items_digest(&ids), hex(b"a\nb\n")[..16].to_string());
}

#[test]
fn empty_list_hashes_nothing() {
    let none: [&str; 0] = [];
    assert_eq!(items_digest(&none), hex(b"")[..16].to_string());
}

#[test]
fn order_matters() {
    assert_ne!(items_digest(&["x", "y"]), items_digest(&["y", "x"]));
}
