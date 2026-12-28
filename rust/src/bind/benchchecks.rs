// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The Python face of `sz-bench-checks`: the IFEval marking, and the character and language
//! predicates the parity tests compare against CPython.
//!
//! The Python caller validates the arguments first and clamps every integer to the range the counts
//! can be compared with, so a value that reaches here is already the right kind. A kind that is not
//! one of the three IFEval kinds (integer, text, list of text) is refused as a `TypeError`. A pattern
//! the Rust scans cannot reproduce returns `None`, and the Python scorer marks that item instead.

use std::panic::{catch_unwind, AssertUnwindSafe};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList, PyString, PyTuple};
use sz_bench_checks::pyunicode::{
    self, ALNUM, ALPHA, BAD_LOWER, BAD_UPPER, DECIMAL, LOWER, SPACE, UPPER,
};
use sz_bench_checks::tables::UNICODE_VERSION;
use sz_bench_checks::{lang, score, Arg, Refusal};

/// One argument value, converted to the Rust kind it is. Bools are refused even though Python counts
/// them as integers, because no IFEval argument is a bool.
fn arg_from(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Arg> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "the argument {name} is a bool, which IFEval does not take"
        )));
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(Arg::Int(value.extract::<i64>()?));
    }
    if value.is_instance_of::<PyString>() {
        return Ok(Arg::Text(value.extract::<String>()?));
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        return Ok(Arg::List(value.extract::<Vec<String>>()?));
    }
    Err(PyTypeError::new_err(format!(
        "the argument {name} is not an integer, text or a list of text"
    )))
}

/// One instruction's arguments as the `(name, value)` pairs the Rust checks read.
fn args_from(kwargs: &Bound<'_, PyDict>) -> PyResult<Vec<(String, Arg)>> {
    let mut out = Vec::new();
    for (key, value) in kwargs.iter() {
        let name: String = key.extract()?;
        let arg = arg_from(&name, &value)?;
        out.push((name, arg));
    }
    Ok(out)
}

/// Marks one reply. Returns `None` when the Rust path cannot take the item, and a dict otherwise with
/// `strict` and `loose` (one bool per instruction), `empty` (the reply is blank), and `language`
/// (`None`, or a pair of the detected code and its basis).
#[pyfunction]
#[pyo3(signature = (text, instruction_ids, kwargs))]
fn bench_checks_score(
    py: Python<'_>,
    text: &str,
    instruction_ids: Vec<String>,
    kwargs: Vec<Bound<'_, PyDict>>,
) -> PyResult<Option<Py<PyDict>>> {
    let args: Vec<Vec<(String, Arg)>> = kwargs.iter().map(args_from).collect::<PyResult<_>>()?;
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        score::score(text, &instruction_ids, &args)
    }));
    let outcome = match outcome {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(Refusal::Unsupported(_))) => return Ok(None),
        Ok(Err(Refusal::Malformed(why))) => {
            return Err(PyValueError::new_err(format!(
                "the IFEval checkers refused the arguments: {why}"
            )))
        }
        Err(_) => {
            return Err(PyValueError::new_err(
                "the IFEval checkers could not finish this reply, so it is not marked",
            ))
        }
    };
    let d = PyDict::new(py);
    d.set_item("strict", PyList::new(py, &outcome.strict)?)?;
    d.set_item("loose", PyList::new(py, &outcome.loose)?)?;
    d.set_item("empty", outcome.empty)?;
    match outcome.language {
        None => d.set_item("language", py.None())?,
        Some(found) => d.set_item("language", (found.code, found.basis.as_str()))?,
    }
    Ok(Some(d.unbind()))
}

/// The class flags of each character of `text`, one byte per character, in the order of
/// `pyunicode`: space, alpha, decimal, alnum, upper, lower, bad upper, bad lower.
#[pyfunction]
#[pyo3(signature = (text))]
fn bench_checks_char_flags<'py>(py: Python<'py>, text: &str) -> Bound<'py, PyBytes> {
    let flags: Vec<u8> = text.chars().map(pyunicode::flags).collect();
    PyBytes::new(py, &flags)
}

/// `str.lower()` of the text, as the IFEval rules apply it.
#[pyfunction]
#[pyo3(signature = (text))]
fn bench_checks_lower(text: &str) -> String {
    pyunicode::str_lower(text)
}

/// The language guess for a text: the code (or `None`) and the basis word.
#[pyfunction]
#[pyo3(signature = (text))]
fn bench_checks_detect(text: &str) -> (Option<String>, String) {
    let found = lang::detect(text);
    (
        found.code.map(str::to_string),
        found.basis.as_str().to_string(),
    )
}

/// The Python names of the flag bits, so the parity test reads them by name.
#[pyfunction]
fn bench_checks_flag_bits(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    for (name, bit) in [
        ("space", SPACE),
        ("alpha", ALPHA),
        ("decimal", DECIMAL),
        ("alnum", ALNUM),
        ("upper", UPPER),
        ("lower", LOWER),
        ("bad_upper", BAD_UPPER),
        ("bad_lower", BAD_LOWER),
    ] {
        d.set_item(name, bit)?;
    }
    Ok(d.unbind())
}

/// The Unicode version the character tables describe.
#[pyfunction]
fn bench_checks_unicode_version() -> &'static str {
    UNICODE_VERSION
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bench_checks_score, m)?)?;
    m.add_function(wrap_pyfunction!(bench_checks_char_flags, m)?)?;
    m.add_function(wrap_pyfunction!(bench_checks_lower, m)?)?;
    m.add_function(wrap_pyfunction!(bench_checks_detect, m)?)?;
    m.add_function(wrap_pyfunction!(bench_checks_flag_bits, m)?)?;
    m.add_function(wrap_pyfunction!(bench_checks_unicode_version, m)?)?;
    Ok(())
}
