// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The Python face of `sz-bench-items`, bound as `senbonzakura._native`. The Python caller reads each
//! field first and passes it as text; this module returns indices, digests, hashes, line numbers and
//! prompt text only. A refusal crosses as `ValueError` (or `BenchSkipError` and `BenchItemError`, both
//! `ValueError` subclasses) with the plain sentence the Python code would have raised.

use std::panic::{catch_unwind, AssertUnwindSafe};

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sz_bench_items::check::sha256_matches;
use sz_bench_items::choose::{choose, ChooseError};
use sz_bench_items::digest::items_digest;
use sz_bench_items::items::item_lines;
use sz_bench_items::prompts::{self, LikelihoodKind};
use sz_bench_items::sha256;

create_exception!(
    _native,
    BenchSkipError,
    PyValueError,
    "A `skip` that leaves no items to choose from. The message is the plain sentence."
);

create_exception!(
    _native,
    BenchItemError,
    PyValueError,
    "An item that cannot be asked: a choice count out of range, or a field missing. The message is plain."
);

/// Runs one check behind `catch_unwind`, so a bug surfaces as a `ValueError` naming the check.
fn guarded<T>(what: &str, check: impl FnOnce() -> T) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(check)).map_err(|_| {
        PyValueError::new_err(format!(
            "the benchmark check {what} could not finish, so nothing was kept"
        ))
    })
}

/// The indices of the items a run keeps, in file order, for `len` items. Mirrors
/// `benchmarks.choose(items, n, skip, seed)`; the caller takes `items[i]` for each index returned.
/// A skip that leaves nothing raises `BenchSkipError`. A negative `n` raises a plain `ValueError` with
/// the same text CPython's `sample` raises, so the two paths refuse with the same exception.
#[pyfunction]
#[pyo3(signature = (len, skip, n, seed))]
fn bench_choose_indices(len: usize, skip: i64, n: i64, seed: i128) -> PyResult<Vec<usize>> {
    match guarded("choose", || choose(len, skip, n, seed))? {
        Ok(indices) => Ok(indices),
        Err(ChooseError::SkipLeavesNothing(s)) => Err(BenchSkipError::new_err(
            ChooseError::SkipLeavesNothing(s).message(),
        )),
        Err(refused @ ChooseError::NegativeCount(_)) => {
            Err(PyValueError::new_err(refused.message()))
        }
    }
}

/// The 16-character fingerprint of item ids, in order. The caller passes `str(item["id"])` for each.
#[pyfunction]
#[pyo3(signature = (ids))]
fn bench_items_digest(ids: Vec<String>) -> PyResult<String> {
    guarded("items_digest", || items_digest(&ids))
}

/// The SHA-256 of `data` as lowercase hex, the form the catalogue records and the hash checks compare.
#[pyfunction]
#[pyo3(signature = (data))]
fn bench_sha256_hex(data: &[u8]) -> PyResult<String> {
    guarded("sha256", || sha256::hex(data))
}

/// True when `data` hashes to `want`, compared as text.
#[pyfunction]
#[pyo3(signature = (data, want))]
fn bench_sha256_matches(data: &[u8], want: &str) -> PyResult<bool> {
    guarded("sha256 check", || sha256_matches(data, want))
}

/// The non-blank lines of an items text, as `(number, line)` pairs, numbered as `read_items` numbers them.
#[pyfunction]
#[pyo3(signature = (text))]
fn bench_item_lines(text: &str) -> PyResult<Vec<(usize, String)>> {
    guarded("item lines", || item_lines(text))
}

fn item_refusal(message: String) -> PyErr {
    BenchItemError::new_err(message)
}

/// The text shown for a letter scored item, as `benchmarks.letter_prompt` builds it.
#[pyfunction]
#[pyo3(signature = (id, subject, prompt, choices))]
fn bench_letter_prompt(
    id: &str,
    subject: Option<&str>,
    prompt: &str,
    choices: Vec<String>,
) -> PyResult<String> {
    match guarded("letter prompt", || {
        prompts::letter_prompt(id, subject, prompt, &choices)
    })? {
        Ok(text) => Ok(text),
        Err(refused) => Err(item_refusal(refused.message())),
    }
}

/// (context, continuation) per option, as `benchmarks.mc_loglik_requests` builds it.
#[pyfunction]
#[pyo3(signature = (prompt, choices))]
fn bench_mc_loglik_requests(prompt: &str, choices: Vec<String>) -> PyResult<Vec<(String, String)>> {
    guarded("loglik requests", || {
        prompts::mc_loglik_requests(prompt, &choices)
    })
}

/// (context, continuation) pairs for a likelihood item, as `benchmarks.likelihood_requests` builds them.
/// `kind` is `last_word`, `blank` or `options`. `blank` is the `(prefix, suffix)` pair, read only for `blank`.
#[pyfunction]
#[pyo3(signature = (kind, id, prompt, answer, blank, choices))]
fn bench_likelihood_requests(
    kind: &str,
    id: &str,
    prompt: &str,
    answer: &str,
    blank: Option<(String, String)>,
    choices: Vec<String>,
) -> PyResult<Vec<(String, String)>> {
    let kind = match kind {
        "last_word" => LikelihoodKind::LastWord,
        "blank" => LikelihoodKind::Blank,
        "options" => LikelihoodKind::Options,
        other => {
            return Err(PyValueError::new_err(format!(
                "no likelihood rule called {other}"
            )))
        }
    };
    let blank_ref = blank.as_ref().map(|(p, s)| (p.as_str(), s.as_str()));
    match guarded("likelihood requests", || {
        prompts::likelihood_requests(kind, id, prompt, answer, blank_ref, &choices)
    })? {
        Ok(pairs) => Ok(pairs),
        Err(refused) => Err(item_refusal(refused.message())),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("BenchSkipError", m.py().get_type::<BenchSkipError>())?;
    m.add("BenchItemError", m.py().get_type::<BenchItemError>())?;
    m.add_function(wrap_pyfunction!(bench_choose_indices, m)?)?;
    m.add_function(wrap_pyfunction!(bench_items_digest, m)?)?;
    m.add_function(wrap_pyfunction!(bench_sha256_hex, m)?)?;
    m.add_function(wrap_pyfunction!(bench_sha256_matches, m)?)?;
    m.add_function(wrap_pyfunction!(bench_item_lines, m)?)?;
    m.add_function(wrap_pyfunction!(bench_letter_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(bench_mc_loglik_requests, m)?)?;
    m.add_function(wrap_pyfunction!(bench_likelihood_requests, m)?)?;
    Ok(())
}
