// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The Python face of `sz-scan`. The report comes back as the dict the Python scanner builds, so a
//! caller can switch between the two without changing its code. `fingerprint` is the v2 digest of
//! `sz_scan::digest` (it starts with `v2:`) for an `imports` report and `None` otherwise. A stored
//! value without that prefix is a v1 fingerprint from the Python scanner and must not be compared.
//!
//! The bounds come from the caller, as a dict of the names the Python module uses. Every key the
//! caller sends must be one this build knows; an unknown key is refused rather than ignored, so a
//! misspelt bound can never fall back silently to a default.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::path::Path;
use sz_scan::caps;

use sz_scan::{
    inspect_bytes, inspect_file, is_safe_import, skipped_without_reading, Limits, Report,
};

fn report_dict(py: Python<'_>, report: &Report) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("path", &report.path)?;
    d.set_item("kind", &report.kind)?;
    d.set_item("state", report.state)?;
    d.set_item("note", report.note.as_deref())?;
    d.set_item("imports", PyList::new(py, &report.imports)?)?;
    d.set_item("more_imports", report.more_imports)?;
    d.set_item("safe_imports", report.safe_imports)?;
    d.set_item("strings", PyList::new(py, &report.strings)?)?;
    d.set_item("fingerprint", report.fingerprint.as_deref())?;
    Ok(d.unbind())
}

/// The limits a caller asked for, over the build's defaults. An unknown key or a value of the wrong
/// type is a `ValueError` that names the key.
fn limits_from(bounds: Option<&Bound<'_, PyDict>>) -> PyResult<Limits> {
    let mut limits = Limits::default();
    let Some(bounds) = bounds else {
        return Ok(limits);
    };
    for (key, value) in bounds.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "max_pickle_bytes" => limits.max_pickle_bytes = value.extract()?,
            "max_ops" => limits.max_ops = value.extract()?,
            "max_scan_seconds" => limits.max_scan_seconds = value.extract()?,
            "max_nest" => limits.max_nest = value.extract()?,
            "max_unpacked_bytes" => limits.max_unpacked_bytes = value.extract()?,
            "max_members_looked_at" => limits.max_members_looked_at = value.extract()?,
            "max_zip_entries" => limits.max_zip_entries = value.extract()?,
            "max_zip_directory_bytes" => limits.max_zip_directory_bytes = value.extract()?,
            "max_zip_pickle_members" => limits.max_zip_pickle_members = value.extract()?,
            "max_npy_header" => limits.max_npy_header = value.extract()?,
            other => {
                return Err(PyValueError::new_err(format!(
                    "the pickle scanner has no bound called {other}"
                )))
            }
        }
    }
    Ok(limits)
}

/// The instant `seconds` from now, for a clock bound. A negative value is an instant already in the
/// past, so the bound has run out before the scan starts, as the Python scanner's clock does.
fn deadline_after(seconds: f64) -> Instant {
    let now = Instant::now();
    if seconds.is_nan() {
        return now;
    }
    let span = Duration::from_secs_f64(seconds.abs().min(1.0e9));
    if seconds >= 0.0 {
        now + span
    } else {
        now.checked_sub(span).unwrap_or(now)
    }
}

/// The report for one in-memory file, as the Python `inspect_file` returns it, or `None` when the
/// file is not a pickle candidate. `bounds` is the optional dict of limits (see `limits_from`).
/// Panics inside the scanner surface as a `ValueError`.
#[pyfunction]
#[pyo3(signature = (data, name, bounds=None))]
fn scan_pickle_bytes(
    py: Python<'_>,
    data: &[u8],
    name: &str,
    bounds: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<Py<PyDict>>> {
    let limits = limits_from(bounds)?;
    let deadline = deadline_after(limits.max_scan_seconds);
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        inspect_bytes(name, data, deadline, limits)
    }));
    match outcome {
        Ok(Some(report)) => Ok(Some(report_dict(py, &report)?)),
        Ok(None) => Ok(None),
        Err(_) => Err(PyValueError::new_err(format!(
            "the pickle scanner could not finish {name}, so it is not cleared"
        ))),
    }
}

/// The same report as `scan_pickle_bytes`, for a file on disk, read a window at a time so a file of
/// any size is never held whole. `path` is opened here; a file that cannot be opened is unverified.
#[pyfunction]
#[pyo3(signature = (path, name, bounds=None))]
fn scan_pickle_path(
    py: Python<'_>,
    path: &str,
    name: &str,
    bounds: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<Py<PyDict>>> {
    let limits = limits_from(bounds)?;
    let deadline = deadline_after(limits.max_scan_seconds);
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        inspect_file(name, Path::new(path), deadline, limits)
    }));
    match outcome {
        Ok(Some(report)) => Ok(Some(report_dict(py, &report)?)),
        Ok(None) => Ok(None),
        Err(_) => Err(PyValueError::new_err(format!(
            "the pickle scanner could not finish {name}, so it is not cleared"
        ))),
    }
}

/// True when a file can be left unread: its first bytes say it is a known weights file and nothing
/// about it says pickle. `head` is the file's first bytes (at least `SNIFF_BYTES` of them when it has them).
#[pyfunction]
fn scan_skips_head(head: &[u8], name: &str) -> bool {
    skipped_without_reading(name, head)
}

/// True for the names PyTorch's weights-only loader accepts.
#[pyfunction]
fn scan_is_safe_import(qualified: &str) -> bool {
    is_safe_import(qualified)
}

/// The bounds this build enforces, under the names the Python scanner uses, so a parity check can
/// prove the two sets agree.
#[pyfunction]
fn scan_limits(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("MAX_OPS", caps::MAX_OPS)?;
    d.set_item("MAX_PICKLE_BYTES", caps::MAX_PICKLE_BYTES)?;
    d.set_item("MAX_STRINGS", caps::MAX_STRINGS)?;
    d.set_item("MAX_STRING_CHARS", caps::MAX_STRING_CHARS)?;
    d.set_item("MAX_REPORTED_IMPORTS", caps::MAX_REPORTED_IMPORTS)?;
    d.set_item("LEGACY_STREAMS", caps::LEGACY_STREAMS)?;
    d.set_item("SNIFF_BYTES", caps::SNIFF_BYTES)?;
    d.set_item("MAX_SCAN_SECONDS", caps::MAX_SCAN_SECONDS)?;
    d.set_item("MAX_DISTINCT_IMPORTS", caps::MAX_DISTINCT_IMPORTS)?;
    d.set_item("MAX_SHAPE_OPS", caps::MAX_SHAPE_OPS)?;
    d.set_item("MAX_NEST", caps::MAX_NEST)?;
    d.set_item("MAX_MEMBERS_LOOKED_AT", caps::MAX_MEMBERS_LOOKED_AT)?;
    d.set_item("MAX_UNPACKED_BYTES", caps::MAX_UNPACKED_BYTES)?;
    d.set_item("COPY_CHUNK", caps::COPY_CHUNK)?;
    d.set_item("MAX_MEMO_ENTRIES", caps::MAX_MEMO_ENTRIES)?;
    d.set_item("MAX_MEMO_TEXT_BYTES", caps::MAX_MEMO_TEXT_BYTES)?;
    d.set_item("MAX_IMPORT_BYTES", caps::MAX_IMPORT_BYTES)?;
    d.set_item("MAX_ZIP_ENTRIES", caps::MAX_ZIP_ENTRIES)?;
    d.set_item("MAX_ZIP_DIRECTORY_BYTES", caps::MAX_ZIP_DIRECTORY_BYTES)?;
    d.set_item("MAX_ZIP_PICKLE_MEMBERS", caps::MAX_ZIP_PICKLE_MEMBERS)?;
    d.set_item("MAX_NPY_HEADER", caps::MAX_NPY_HEADER)?;
    Ok(d.unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scan_skips_head, m)?)?;
    m.add_function(wrap_pyfunction!(scan_pickle_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(scan_pickle_path, m)?)?;
    m.add_function(wrap_pyfunction!(scan_is_safe_import, m)?)?;
    m.add_function(wrap_pyfunction!(scan_limits, m)?)?;
    Ok(())
}
