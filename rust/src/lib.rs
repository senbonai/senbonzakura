// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The compiled half of senbonzakura.
//!
//! WHAT BELONGS HERE, AND WHAT DOES NOT. Rust is here for two things and should not spread past
//! them. The first is parsers over input an attacker chose, where a bounded, memory-safe reader is
//! the requirement rather than the optimisation: section 2.1 asks for hard caps on recursion,
//! decompressed size and per-item memory, and those are cheaper to state and keep in a type system
//! that enforces them. The second is hot walks over large files, where Python's per-item overhead
//! is the cost rather than the I/O.
//!
//! It is NOT here for network code, for orchestration, or for anything whose time is spent waiting.
//! The rented-pod driver is Python for that reason: it is HTTP and JSON, and a compiled extension
//! would add build complexity to a path that spends its life blocked on a socket.
//!
//! WHY THE EXTENSION IS REQUIRED RATHER THAN OPTIONAL. Operator decision, 2026-10-09: senbonzakura
//! is one package that a user installs once and then has everything on their own machine, with
//! paid tiers gating ACCESS rather than gating code. A fallback implementation in Python would
//! mean two copies of one logic, and three copies of prompt rendering once drifted far enough to
//! put the compass's reading on the wrong token. One implementation, compiled, is the safer shape
//! even though it costs a wheel per platform.
//!
//! `abi3-py310` is what keeps that cost flat: one wheel per platform covers 3.10 and everything
//! after, which is the same cardinality `setup.py` already produces for the vendored binaries.

#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub mod bind;
pub mod cage;
pub mod hostmem;
pub mod loopstop;
pub mod modeldiff;
pub mod timeline;

/// A plain message for the Python caller. The text is the one `DiffError` already wrote, so a
/// refusal reads the same whichever side of the boundary noticed it first.
fn diff_error(err: modeldiff::DiffError) -> PyErr {
    PyValueError::new_err(err.message())
}

fn dtype_named(name: &str) -> PyResult<modeldiff::Dtype> {
    modeldiff::Dtype::parse(name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "this command cannot decode {name}, so the magnitude of a tensor of that dtype is \
             not measured"
        ))
    })
}

/// Folds one chunk of a candidate and a base onto a running `(num, base, peak)` state, element by
/// element and in order, and returns the new state. The Python caller threads the state through
/// its chunks, so the result is the same bits as one call over the whole tensor.
/// The bytes of a Python buffer, read in place. A `bytes`, a `bytearray` or a `memoryview` over
/// either works, and a view over a slice of a larger buffer reads only its own bytes, so the caller
/// never has to copy a chunk out first.
///
/// Refused unless the buffer is C-contiguous: a strided view has no single run of bytes to hand
/// the kernel, and reading it as one would fold the wrong bytes into the sums.
fn buffer_bytes(buf: &PyBuffer<u8>) -> PyResult<&[u8]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "the buffer is not C-contiguous, so its bytes cannot be read in place; pass a contiguous view",
        ));
    }
    // SAFETY: `buf` holds a live Python buffer export for its whole lifetime, and it is C-contiguous
    // (checked above), so `len_bytes` bytes starting at `buf_ptr` are readable. The GIL is held for
    // this whole call, so no Python code can resize or reuse the exporter while the slice is in use.
    Ok(unsafe { std::slice::from_raw_parts(buf.buf_ptr().cast::<u8>(), buf.len_bytes()) })
}

/// Folds one chunk of a candidate and a base onto a running `(num, base, peak)` state, element by
/// element and in order, and returns the new state. The Python caller threads the state through
/// its chunks, so the result is the same bits as one call over the whole tensor.
#[pyfunction]
#[pyo3(signature = (candidate, base, dtype, state))]
fn diff_accumulate(
    candidate: PyBuffer<u8>,
    base: PyBuffer<u8>,
    dtype: &str,
    state: (f64, f64, f64),
) -> PyResult<(f64, f64, f64)> {
    let dtype = dtype_named(dtype)?;
    let start = modeldiff::Sums {
        num: state.0,
        base: state.1,
        peak: state.2,
    };
    let s = modeldiff::accumulate(
        buffer_bytes(&candidate)?,
        buffer_bytes(&base)?,
        dtype,
        start,
    )
    .map_err(diff_error)?;
    Ok((s.num, s.base, s.peak))
}

/// True when a buffer holds a NaN or an infinity, for the Python caller to say which side it was.
#[pyfunction]
#[pyo3(signature = (raw, dtype))]
fn diff_has_non_finite(raw: PyBuffer<u8>, dtype: &str) -> PyResult<bool> {
    let dtype = dtype_named(dtype)?;
    modeldiff::any_non_finite(buffer_bytes(&raw)?, dtype).map_err(diff_error)
}

/// The signature catalogue, as a list of dicts. Callable without evaluating anything, so a caller
/// can show what is checked for without having a model in hand.
#[pyfunction]
fn signatures(py: Python<'_>) -> PyResult<Py<PyList>> {
    let out = PyList::empty(py);
    for (id, severity, description) in timeline::signatures() {
        let d = PyDict::new(py);
        d.set_item("id", id)?;
        d.set_item("severity", severity.as_str())?;
        d.set_item("description", description)?;
        out.append(d)?;
    }
    Ok(out.unbind())
}

/// Free physical memory in bytes on Windows and macOS, or None where it cannot be read. Linux
/// never reaches this: the Python probe reads `/proc/meminfo` there and only calls out for the
/// other two platforms, so None here is either "not this platform" or "the OS call failed".
#[pyfunction]
fn host_available_bytes() -> Option<u64> {
    hostmem::available_bytes()
}

/// The period of the loop the tokens end in, or None. See `loopstop::repeating_period`.
#[pyfunction]
fn repeating_period(
    tokens: Vec<i64>,
    max_period: usize,
    min_repeats: usize,
    min_span: usize,
) -> Option<usize> {
    loopstop::repeating_period(&tokens, max_period, min_repeats, min_span)
}

/// RFC 3339 to seconds since the epoch, or None. Exposed because the Python side needs the same
/// answer the signatures were computed with, and two parsers would be two answers.
#[pyfunction]
fn parse_timestamp(text: &str) -> Option<i64> {
    timeline::parse_rfc3339(text)
}

/// Every hijacking signature that fires on a namespace's commit timeline.
///
/// `commits` is a list of dicts, oldest first, each with `date` (RFC 3339), optional `author`, and
/// `extensions` (a list of file extensions present in the tree at that commit, without the dot).
/// `truncated` says whether the list is a bounded slice of a longer history, and it is REQUIRED
/// rather than defaulted: a caller who does not know whether their view is complete must say so,
/// because every "first ever" claim depends on the answer and defaulting it to false would turn an
/// unknown into a confident assertion.
#[pyfunction]
#[pyo3(signature = (namespace, commits, truncated))]
fn evaluate_timeline(
    py: Python<'_>,
    namespace: &str,
    commits: &Bound<'_, PyList>,
    truncated: bool,
) -> PyResult<Py<PyList>> {
    let mut parsed = Vec::with_capacity(commits.len());
    for (i, item) in commits.iter().enumerate() {
        let d = item.cast::<PyDict>().map_err(|_| {
            PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                "commits[{i}] is not a dict. Each commit is {{'date': ..., 'author': ..., \
                 'extensions': [...]}}"
            ))
        })?;
        let date: String = match d.get_item("date")? {
            Some(v) => v.extract()?,
            None => {
                return Err(PyErr::new::<pyo3::exceptions::PyKeyError, _>(format!(
                    "commits[{i}] has no 'date'. A commit with no date cannot be placed in the \
                     timeline, and guessing one would invent a dormancy gap or hide one"
                )))
            }
        };
        let author: Option<String> = match d.get_item("author")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let extensions: Vec<String> = match d.get_item("extensions")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        parsed.push(timeline::Commit {
            date,
            author,
            extensions,
        });
    }

    let snap = timeline::Snapshot {
        namespace: namespace.to_string(),
        commits: parsed,
        truncated,
    };
    let out = PyList::empty(py);
    for obs in timeline::evaluate(&snap) {
        let d = PyDict::new(py);
        d.set_item("signature", obs.signature)?;
        d.set_item("severity", obs.severity.as_str())?;
        d.set_item("observed_at", obs.observed_at)?;
        d.set_item("basis", obs.basis)?;
        d.set_item("namespace", &snap.namespace)?;
        out.append(d)?;
    }
    Ok(out.unbind())
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Private by name and by statement. A Python-facing wrapper is where the refusals and the
    // plain-language errors belong; until it exists this says so rather than naming a module that
    // is not there, because a docstring pointing at nothing is worse than one pointing at itself.
    m.add(
        "__doc__",
        "The compiled half of senbonzakura. Private: the leading underscore is the \
                      interface statement, and nothing outside the package should import it \
                      directly.",
    )?;
    m.add_function(wrap_pyfunction!(signatures, m)?)?;
    m.add_function(wrap_pyfunction!(parse_timestamp, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_timeline, m)?)?;
    m.add_function(wrap_pyfunction!(diff_accumulate, m)?)?;
    m.add_function(wrap_pyfunction!(diff_has_non_finite, m)?)?;
    m.add_function(wrap_pyfunction!(host_available_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(repeating_period, m)?)?;
    m.add_function(wrap_pyfunction!(cage::python::cage_plan, m)?)?;
    m.add_function(wrap_pyfunction!(cage::python::cage_spawn, m)?)?;
    m.add_function(wrap_pyfunction!(cage::python::cage_check_wall, m)?)?;
    m.add_function(wrap_pyfunction!(cage::python::cage_check_spec, m)?)?;
    m.add_function(wrap_pyfunction!(cage::python::cage_inside_wall, m)?)?;
    m.add_function(wrap_pyfunction!(cage::python::cage_task_limit, m)?)?;
    m.add_function(wrap_pyfunction!(cage::python::cage_bwrap_path, m)?)?;
    m.add_function(wrap_pyfunction!(cage::python::cage_bundled_bwrap, m)?)?;
    m.add_function(wrap_pyfunction!(bind::wall::wall_argv, m)?)?;
    m.add_function(wrap_pyfunction!(bind::wall::wall_ipc_parse, m)?)?;
    m.add_function(wrap_pyfunction!(bind::wall::wall_egress_validate, m)?)?;
    m.add_class::<cage::python::PyCageChild>()?;
    m.add(
        "CageRefused",
        m.py().get_type::<cage::python::CageRefused>(),
    )?;
    bind::register(m)?;
    Ok(())
}
