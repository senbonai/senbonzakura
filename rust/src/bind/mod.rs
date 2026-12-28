// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Python bindings for the pure crates under `crates/`. Each module here wraps one crate: it turns
//! Python arguments into plain Rust values, runs the pure function behind `catch_unwind`, and turns
//! a panic into a `ValueError` that names the module, so a bug in a parser never unwinds into the
//! interpreter.

pub mod benchchecks;
pub mod benchitems;
pub mod cachepaths;
pub mod openwithin;
pub mod scan;
pub mod wall;

use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    benchchecks::register(m)?;
    benchitems::register(m)?;
    cachepaths::register(m)?;
    scan::register(m)
}
