// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

use sz_bench_items::mt::Mt;

#[test]
fn reference_init_by_array_stream_matches_the_published_outputs() {
    // The reference mt19937ar.out vector for the key {0x123, 0x234, 0x345, 0x456}.
    let mut mt = Mt::from_key(&[0x123, 0x234, 0x345, 0x456]);
    let first: Vec<u32> = (0..3).map(|_| mt.next_u32()).collect();
    assert_eq!(first, vec![1_067_595_299, 955_945_823, 477_289_528]);
}

#[test]
fn integer_seed_splits_into_little_endian_words() {
    // seed 2^32 + 5 has key [5, 1]; it must equal the explicit key.
    let mut a = Mt::from_int_seed((1i128 << 32) + 5);
    let mut b = Mt::from_key(&[5, 1]);
    for _ in 0..4 {
        assert_eq!(a.next_u32(), b.next_u32());
    }
}

#[test]
fn zero_seed_is_the_single_word_key_zero() {
    let mut a = Mt::from_int_seed(0);
    let mut b = Mt::from_key(&[0]);
    assert_eq!(a.next_u32(), b.next_u32());
}

#[test]
fn negative_seed_uses_its_absolute_value_as_cpython_does() {
    let mut a = Mt::from_int_seed(-42);
    let mut b = Mt::from_int_seed(42);
    assert_eq!(a.next_u32(), b.next_u32());
}

#[test]
fn regeneration_continues_past_the_first_block_of_624() {
    let mut a = Mt::from_key(&[7]);
    let mut seen = Vec::new();
    for _ in 0..1300 {
        seen.push(a.next_u32());
    }
    // Two fresh generators with the same key agree across the regeneration boundary.
    let mut b = Mt::from_key(&[7]);
    let again: Vec<u32> = (0..1300).map(|_| b.next_u32()).collect();
    assert_eq!(seen, again);
}

#[test]
fn getrandbits_returns_the_top_bits_of_one_output() {
    let mut a = Mt::from_key(&[9]);
    let mut b = Mt::from_key(&[9]);
    let word = b.next_u32();
    assert_eq!(a.getrandbits(32), word);
    let mut c = Mt::from_key(&[9]);
    assert_eq!(c.getrandbits(5), word >> 27);
}

#[test]
fn randbelow_stays_below_the_bound() {
    let mut mt = Mt::from_key(&[3]);
    for n in [1usize, 2, 3, 7, 100, 1000] {
        for _ in 0..200 {
            assert!(mt.randbelow(n) < n);
        }
    }
}
