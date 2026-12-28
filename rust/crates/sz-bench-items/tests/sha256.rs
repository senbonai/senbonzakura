// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

use sz_bench_items::sha256::{digest, hex};

#[test]
fn empty_message_matches_the_published_vector() {
    assert_eq!(
        hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

#[test]
fn abc_matches_the_published_vector() {
    assert_eq!(
        hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn fifty_five_bytes_fit_one_padded_block() {
    // 55 bytes plus the 0x80 marker and the 8-byte length is exactly 64: one block.
    let msg = vec![b'a'; 55];
    assert_eq!(
        hex(&msg),
        "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
    );
}

#[test]
fn fifty_six_bytes_need_a_second_block() {
    let msg = vec![b'a'; 56];
    assert_eq!(
        hex(&msg),
        "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
    );
}

#[test]
fn a_million_a_spans_many_blocks() {
    let msg = vec![b'a'; 1_000_000];
    assert_eq!(
        hex(&msg),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

#[test]
fn digest_is_thirty_two_bytes_and_hex_agrees() {
    let d = digest(b"abc");
    assert_eq!(d.len(), 32);
    let back: String = d.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(back, hex(b"abc"));
}
