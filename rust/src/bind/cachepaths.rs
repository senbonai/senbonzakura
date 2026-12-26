// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The Python face of `sz-cachepaths`, bound as `senbonzakura._native`. Callers import the `link_*` functions
//! and `LinkRefusedError` from there. A refusal crosses the boundary as `LinkRefusedError`, whose message is
//! the same plain sentence the Rust crate wrote.

use std::panic::{catch_unwind, AssertUnwindSafe};

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sz_cachepaths::{is_within, model_folder, resolve_within, MAX_LINKS, MAX_RECORD_BYTES};

create_exception!(
    _native,
    LinkRefusedError,
    PyValueError,
    "A path cannot be read because of where its links lead. The message is the plain reason."
);

/// Runs one link check behind `catch_unwind`, so a bug in the walk surfaces as a `ValueError` that
/// names the check and never unwinds into the interpreter.
pub(super) fn guarded<T>(what: &str, check: impl FnOnce() -> T) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(check)).map_err(|_| {
        PyValueError::new_err(format!(
            "the link check {what} could not finish, so nothing was read"
        ))
    })
}

/// A refusal as the Python exception, with its plain sentence as the message.
pub(super) fn refusal_error(text: &str) -> PyErr {
    LinkRefusedError::new_err(text.to_string())
}

/// The text of a path argument. Any path-like object is taken, through `os.fspath`, as the Python
/// module always took them, so a `pathlib.Path` and a `str` reach the walk the same way. Anything else
/// is the `TypeError` `os.fspath` raises.
pub(super) fn fspath(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    obj.py()
        .import("os")?
        .call_method1("fspath", (obj,))?
        .extract()
}

#[pyfunction]
fn link_model_folder(folder: &Bound<'_, PyAny>) -> PyResult<String> {
    let folder = fspath(folder)?;
    guarded("model_folder", || model_folder(&folder))
}

#[pyfunction]
fn link_resolve_within(path: &Bound<'_, PyAny>, root: &Bound<'_, PyAny>) -> PyResult<String> {
    let (path, root) = (fspath(path)?, fspath(root)?);
    match guarded("resolve_within", || resolve_within(&path, &root))? {
        Ok(real) => Ok(real),
        Err(refused) => Err(refusal_error(refused.message())),
    }
}

#[pyfunction]
fn link_is_within(path: &Bound<'_, PyAny>, root: &Bound<'_, PyAny>) -> PyResult<bool> {
    let (path, root) = (fspath(path)?, fspath(root)?);
    guarded("is_within", || is_within(&path, &root))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("LinkRefusedError", m.py().get_type::<LinkRefusedError>())?;
    m.add("LINK_MAX_LINKS", MAX_LINKS)?;
    m.add("LINK_MAX_RECORD_BYTES", MAX_RECORD_BYTES)?;
    m.add_function(wrap_pyfunction!(link_model_folder, m)?)?;
    m.add_function(wrap_pyfunction!(link_resolve_within, m)?)?;
    m.add_function(wrap_pyfunction!(link_is_within, m)?)?;
    m.add_function(wrap_pyfunction!(super::openwithin::link_open_within, m)?)?;
    Ok(())
}
