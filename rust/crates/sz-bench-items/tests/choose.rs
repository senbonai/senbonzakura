// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

use sz_bench_items::choose::{choose, sample, ChooseError};
use sz_bench_items::mt::Mt;

#[test]
fn no_count_keeps_everything_after_skip() {
    assert_eq!(choose(5, 0, 0, 0), Ok(vec![0, 1, 2, 3, 4]));
    assert_eq!(choose(5, 2, 0, 0), Ok(vec![2, 3, 4]));
}

#[test]
fn count_at_least_the_rest_keeps_everything() {
    assert_eq!(choose(4, 1, 3, 0), Ok(vec![1, 2, 3]));
    assert_eq!(choose(4, 0, 9, 0), Ok(vec![0, 1, 2, 3]));
}

#[test]
fn negative_skip_slices_from_the_end_as_python_does() {
    assert_eq!(choose(5, -2, 0, 0), Ok(vec![3, 4]));
    // More than the length: the slice starts at the front.
    assert_eq!(choose(3, -10, 0, 0), Ok(vec![0, 1, 2]));
}

#[test]
fn skip_past_the_end_leaves_nothing() {
    assert_eq!(choose(3, 3, 0, 0), Err(ChooseError::SkipLeavesNothing(3)));
    assert_eq!(choose(3, 9, 0, 0), Err(ChooseError::SkipLeavesNothing(9)));
    assert_eq!(choose(0, 0, 0, 0), Err(ChooseError::SkipLeavesNothing(0)));
}

#[test]
fn negative_count_is_refused() {
    assert_eq!(choose(10, 0, -1, 0), Err(ChooseError::NegativeCount(-1)));
}

#[test]
fn a_draw_returns_sorted_indices_offset_by_skip() {
    let got = choose(100, 10, 5, 1).unwrap();
    assert_eq!(got.len(), 5);
    assert!(got.windows(2).all(|w| w[0] < w[1]));
    assert!(got.iter().all(|&i| (10..100).contains(&i)));
}

#[test]
fn error_messages_are_plain() {
    assert_eq!(
        ChooseError::SkipLeavesNothing(4).message(),
        "--skip 4 leaves nothing."
    );
    assert_eq!(
        ChooseError::NegativeCount(-2).message(),
        "Sample larger than population or is negative"
    );
}

#[test]
fn small_population_uses_the_pool_path() {
    // population 10 is within the 21 setsize, so the pool path runs for every k.
    let mut rng = Mt::from_key(&[1]);
    let got = sample(&mut rng, 10, 4);
    assert_eq!(got.len(), 4);
    let mut sorted = got.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), 4);
}

#[test]
fn large_population_uses_the_set_path_and_large_k_setsize() {
    // population 500 exceeds setsize for k 3 (21 + 0) and for k 6 (21 + 64).
    for k in [3usize, 6, 40] {
        let mut rng = Mt::from_key(&[2]);
        let got = sample(&mut rng, 500, k);
        let mut sorted = got.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), k);
        assert!(got.iter().all(|&i| i < 500));
    }
}

#[test]
fn sample_of_the_whole_population_is_a_permutation() {
    let mut rng = Mt::from_key(&[5]);
    let mut got = sample(&mut rng, 30, 30);
    got.sort_unstable();
    assert_eq!(got, (0..30).collect::<Vec<_>>());
}
