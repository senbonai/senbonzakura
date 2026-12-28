// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The questions a benchmark run asks, and the fingerprint that names them.
//!
//! `choose` must draw exactly the questions CPython's `random.Random(seed).sample` draws, or a `--n`
//! run scores different questions and its published figure moves. So this crate reproduces CPython's
//! Mersenne Twister seeding for an integer seed, and CPython's `sample` algorithm, including its
//! choice between a pool and a set once the population is large. Nothing is approximated: the parity
//! tests run both paths over many seeds and sizes and demand the same indices.
#![forbid(unsafe_code)]

pub mod choose;
pub mod digest;
pub mod mt;
pub mod sha256;
