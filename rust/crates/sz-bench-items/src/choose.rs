// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! `choose`: the seeded subset a benchmark run scores, as the same indices the Python draw picks.
//!
//! The Python function slices off `skip` items, then, unless `n` is 0 or at least the count left, keeps
//! `random.Random(seed).sample(range(count), n)` in file order. Negative `skip` slices from the end, as
//! Python does. This module returns indices into the original list, so the caller can take the same items.

use crate::mt::Mt;

/// Why a selection was refused. The message is the plain sentence the Python caller shows.
#[derive(Debug, PartialEq, Eq)]
pub enum ChooseError {
    /// `skip` leaves no items to choose from.
    SkipLeavesNothing(i64),
    /// `n` is negative, which CPython's `sample` refuses.
    NegativeCount(i64),
}

impl ChooseError {
    /// The plain reason, as the Python benchmark code words it.
    pub fn message(&self) -> String {
        match self {
            ChooseError::SkipLeavesNothing(skip) => format!("--skip {skip} leaves nothing."),
            // The text CPython's `random.Random.sample` raises, so the Rust path refuses with the same
            // ValueError the Python path does.
            ChooseError::NegativeCount(_) => {
                "Sample larger than population or is negative".to_string()
            }
        }
    }
}

/// CPython's `random.Random.sample(range(population), k)`, for `0 <= k <= population`.
///
/// This is the algorithm of CPython 3.11 and later: a pool with swaps when the population is small
/// (at most 21 plus a table size for large `k`), and rejection on a set otherwise.
pub fn sample(rng: &mut Mt, population: usize, k: usize) -> Vec<usize> {
    let mut result = Vec::with_capacity(k);
    let mut setsize: usize = 21;
    if k > 5 {
        // CPython: `setsize += 4 ** _ceil(_log(k * 3, 4))`, where `_log` is `math.log(x, base)`.
        let exponent = ((k * 3) as f64).ln() / 4f64.ln();
        setsize += 4usize.pow(exponent.ceil() as u32);
    }
    if population <= setsize {
        let mut pool: Vec<usize> = (0..population).collect();
        for i in 0..k {
            let j = rng.randbelow(population - i);
            result.push(pool[j]);
            pool[j] = pool[population - i - 1];
        }
    } else {
        let mut selected = std::collections::HashSet::with_capacity(k);
        for _ in 0..k {
            let mut j = rng.randbelow(population);
            while selected.contains(&j) {
                j = rng.randbelow(population);
            }
            selected.insert(j);
            result.push(j);
        }
    }
    result
}

/// The indices of the items a run keeps, in file order, for a list of `len` items.
///
/// `n == 0`, or an `n` at least as large as what is left after `skip`, keeps everything after `skip`.
pub fn choose(len: usize, skip: i64, n: i64, seed: i128) -> Result<Vec<usize>, ChooseError> {
    let start = if skip < 0 {
        len.saturating_sub(skip.unsigned_abs() as usize)
    } else {
        (skip as u64).min(len as u64) as usize
    };
    let count = len - start;
    if count == 0 {
        return Err(ChooseError::SkipLeavesNothing(skip));
    }
    if n == 0 || n >= count as i64 {
        return Ok((start..len).collect());
    }
    if n < 0 {
        return Err(ChooseError::NegativeCount(n));
    }
    let mut rng = Mt::from_int_seed(seed);
    let mut keep = sample(&mut rng, count, n as usize);
    keep.sort_unstable();
    Ok(keep.into_iter().map(|i| start + i).collect())
}
