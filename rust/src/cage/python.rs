// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The Python binding for the cage. Thin on purpose: it parses the JSON spec, calls the Rust launcher,
//! and turns the result into Python values. No decision is made here.
//!
//! `cage_plan(spec_json)` returns the argument list the Linux launcher would run, as a JSON array. It
//! starts nothing; the only folders it reads are the `pythonpath` entries, checked as a launch checks them.
//! It serves the parity tests and a person checking what a spec means. The first element is the bare name `bwrap`, because the real path is found at
//! spawn time.
//!
//! `cage_spawn(spec_json)` starts the child and returns a `CageChild` handle, or raises `CageRefused`
//! with the plain reason. The GIL is released while the launcher probes the kernel and starts the
//! child, because that can take up to the probe timeout.

use std::io::{Read, Write};
use std::time::Duration;

use pyo3::exceptions::{PyOSError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::argv::linux_argv;
use super::json::{spec_from_json, string_array};
use super::supervise::lock;
use super::{
    check_launch, platform_backend, spawn, with_resolved_pythonpath, CageChild, CageRefusal,
};

/// The most a single `recv` returns. Bounded so a child cannot make the app allocate without limit.
pub const MAX_RECV_BYTES: usize = 64 * 1024;

pyo3::create_exception!(
    _native,
    CageRefused,
    pyo3::exceptions::PyException,
    "The model cannot be opened on this computer. The message is the plain reason to show the person."
);

/// The exception for a refusal. `str(exc)` is the person-facing sentence and is the only text to show.
/// The diagnostic detail rides along as `exc.detail` for the caller to log, and is never in the message.
fn refused(py: Python<'_>, refusal: CageRefusal) -> PyErr {
    let err = CageRefused::new_err(refusal.reason);
    match err.value(py).setattr("detail", refusal.detail.as_str()) {
        Ok(()) => err,
        Err(attach) => attach,
    }
}

/// The argument list for a spec, as a JSON array. It starts nothing, but it reads the folders named in
/// `pythonpath` so it refuses exactly what a launch would refuse.
#[pyfunction]
pub fn cage_plan(spec_json: &str) -> PyResult<String> {
    let spec = spec_from_json(spec_json).map_err(PyValueError::new_err)?;
    spec.validate().map_err(PyValueError::new_err)?;
    let spec = with_resolved_pythonpath(&spec).map_err(PyValueError::new_err)?;
    Ok(string_array(&linux_argv("bwrap", &spec, &[])))
}

/// The fixed path a native package installs the bundled bubblewrap to. The Python argv builder compares the
/// resolved bubblewrap against it, so the hide that keeps the permission from the model is decided in one place.
#[pyfunction]
pub fn cage_bundled_bwrap() -> &'static str {
    super::BUNDLED_BWRAP
}

/// The bubblewrap the wall starts: the bundled copy when it is installed, otherwise the first on the PATH,
/// or `None` when there is neither. Raises `CageRefused` when the bundled copy is present but cannot run.
/// The Python sandbox asks here rather than searching itself, so both paths start the same program.
#[pyfunction]
pub fn cage_bwrap_path(py: Python<'_>) -> PyResult<Option<String>> {
    #[cfg(target_os = "linux")]
    let found = super::linux::bwrap_or_none().map_err(|refusal| refused(py, refusal))?;
    #[cfg(not(target_os = "linux"))]
    let found: Option<std::path::PathBuf> = {
        let _ = py;
        None
    };
    match found {
        None => Ok(None),
        Some(path) => path
            .into_os_string()
            .into_string()
            .map(Some)
            .map_err(|_| PyValueError::new_err("the bubblewrap path is not valid UTF-8")),
    }
}

/// The task limit for this host, the figure the launcher gives every child's scope. The Python sandbox
/// reads it from here so both paths share one formula.
#[pyfunction]
pub fn cage_task_limit() -> u64 {
    crate::cage::host_task_limit()
}

/// Confirms this computer can run the wall right now, or raises `CageRefused` with the plain reason. On
/// Windows it makes a throwaway profile and a job and removes them again, so nothing is left behind. It
/// starts no child.
#[pyfunction]
pub fn cage_check_wall(py: Python<'_>) -> PyResult<()> {
    py.detach(|| platform_backend().check_wall())
        .map_err(|refusal| refused(py, refusal))
}

/// Raises `CageRefused` when a launch of this spec would be refused for the spec itself. Starts nothing.
#[pyfunction]
pub fn cage_check_spec(py: Python<'_>, spec_json: &str) -> PyResult<()> {
    let spec = spec_from_json(spec_json).map_err(PyValueError::new_err)?;
    check_launch(&spec).map_err(|refusal| refused(py, refusal))
}

/// True only in a process the Windows wall started. Always false elsewhere: the Linux wall is recognised
/// by the marker it binds, which Python reads itself.
#[pyfunction]
pub fn cage_inside_wall() -> bool {
    #[cfg(windows)]
    {
        crate::cage::windows::inside_wall()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Starts the child inside the wall, or raises `CageRefused` with the plain reason.
#[pyfunction]
pub fn cage_spawn(py: Python<'_>, spec_json: &str) -> PyResult<PyCageChild> {
    let spec = spec_from_json(spec_json).map_err(PyValueError::new_err)?;
    let child = py
        .detach(move || spawn(&spec))
        .map_err(|refusal| refused(py, refusal))?;
    Ok(PyCageChild { inner: child })
}

/// A running child inside the wall, as seen from Python.
#[pyclass(module = "senbonzakura._native", name = "CageChild")]
pub struct PyCageChild {
    inner: CageChild,
}

#[pymethods]
impl PyCageChild {
    /// The process id of the wall.
    #[getter]
    fn pid(&self) -> u32 {
        self.inner.pid()
    }

    /// The plain sentence to show about the child, such as the graphics card fallback, or None.
    #[getter]
    fn notice(&self) -> Option<String> {
        self.inner.notice.clone()
    }

    /// The free RAM in bytes read when the child started, or None when it could not be read.
    #[getter]
    fn available_bytes(&self) -> Option<u64> {
        self.inner.available_bytes
    }

    /// The address-space cap in bytes the child was started with.
    #[getter]
    fn address_space_bytes(&self) -> u64 {
        self.inner.address_space_bytes
    }

    /// True when the watchdog stopped the child at its wall deadline.
    #[getter]
    fn timed_out(&self) -> bool {
        self.inner.timed_out()
    }

    /// The plain sentence for why the watchdog stopped the child over its scratch space, or None.
    #[getter]
    fn stop_reason(&self) -> Option<&'static str> {
        self.inner.stop_cause().map(|cause| cause.reason)
    }

    /// The log detail for `stop_reason`, or None. Never shown to the person.
    #[getter]
    fn stop_detail(&self) -> Option<String> {
        self.inner.stop_cause().map(|cause| cause.detail)
    }

    /// Writes bytes to the child's input. Raises on a broken pipe, so a dead child is seen at once.
    ///
    /// Every method here takes `&self`: a thread waiting for the child's exit must not stop another from
    /// writing, reading or killing it, so each stream has its own lock, taken with the GIL released.
    fn send(&self, py: Python<'_>, data: &[u8]) -> PyResult<()> {
        let stdin = &self.inner.stdin;
        py.detach(move || lock(stdin).write_all(data))
            .map_err(|err| {
                PyOSError::new_err(format!("the model stopped reading its input: {err}"))
            })
    }

    /// Reads up to `max_bytes` from the child's output, waiting at most `timeout_ms`. Returns b"" at
    /// the end of the output. Raises `TimeoutError` when nothing arrives in time.
    fn recv<'py>(
        &self,
        py: Python<'py>,
        max_bytes: usize,
        timeout_ms: u64,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let timeout = Duration::from_millis(timeout_ms);
        let mut buf = vec![0u8; max_bytes.clamp(1, MAX_RECV_BYTES)];
        let stdout = &self.inner.stdout;
        let buffer = &mut buf;
        let n = py.detach(move || {
            let mut stdout = lock(stdout);
            if !wait_readable(&stdout, timeout)? {
                return Err(PyTimeoutError::new_err("the model did not answer in time"));
            }
            stdout.read(buffer).map_err(|err| {
                PyOSError::new_err(format!("the model's output could not be read: {err}"))
            })
        })?;
        buf.truncate(n);
        Ok(PyBytes::new(py, &buf))
    }

    /// Waits at most `timeout_ms` for the child's output. True when a read would return at once, or the
    /// output has closed; False when the wait ended with nothing to read. Reads nothing.
    fn poll(&self, py: Python<'_>, timeout_ms: u64) -> PyResult<bool> {
        let timeout = Duration::from_millis(timeout_ms);
        let stdout = &self.inner.stdout;
        py.detach(move || wait_readable(&lock(stdout), timeout))
    }

    /// Kills the child and everything it started.
    fn kill(&self) -> PyResult<()> {
        self.inner
            .kill()
            .map_err(|err| PyOSError::new_err(format!("the model could not be stopped: {err}")))
    }

    /// Waits for the child to exit and returns its exit code. A child killed by a signal returns the
    /// negative signal number.
    fn wait(&self, py: Python<'_>) -> PyResult<i32> {
        let status = py.detach(|| self.inner.wait()).map_err(|err| {
            PyOSError::new_err(format!("the model's exit could not be read: {err}"))
        })?;
        Ok(exit_code(&status))
    }

    /// The end of the child's error output, for the log. Bounded.
    fn stderr_tail(&self) -> String {
        self.inner.stderr_tail()
    }

    /// How many bytes of the child's error output were dropped from the start of `stderr_tail`.
    #[getter]
    fn stderr_dropped(&self) -> u64 {
        self.inner.stderr_dropped()
    }
}

#[cfg(unix)]
fn exit_code(status: &std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    match (status.code(), status.signal()) {
        (Some(code), _) => code,
        (None, Some(signal)) => -signal,
        (None, None) => -1,
    }
}

#[cfg(not(unix))]
fn exit_code(status: &std::process::ExitStatus) -> i32 {
    status.code().unwrap_or(-1)
}

/// Waits until the output has data or the end of file, or the timeout passes. Linux only, where the
/// poll call and its layout are fixed; elsewhere the output cannot be waited on with a deadline, so
/// the call refuses rather than blocking. The descriptor is read here, not by the caller, so the
/// Unix-only descriptor API stays out of every other platform's build.
#[cfg(target_os = "linux")]
fn wait_readable(stdout: &std::process::ChildStdout, timeout: Duration) -> PyResult<bool> {
    use std::ffi::{c_int, c_ulong};
    use std::os::fd::AsRawFd;

    #[repr(C)]
    struct PollFd {
        fd: c_int,
        events: i16,
        revents: i16,
    }
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
    }
    const POLLIN: i16 = 0x001;
    const POLLHUP: i16 = 0x010;
    const POLLERR: i16 = 0x008;

    let millis = c_int::try_from(timeout.as_millis()).unwrap_or(c_int::MAX);
    let mut pfd = PollFd {
        fd: stdout.as_raw_fd(),
        events: POLLIN,
        revents: 0,
    };
    // SAFETY: poll reads and writes exactly one pollfd, which is the struct declared above with the
    // Linux layout, and it is alive for the whole call.
    let rc = unsafe { poll(&mut pfd, 1, millis) };
    if rc < 0 {
        return Err(PyOSError::new_err(format!(
            "waiting for the model's output failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(rc > 0 && pfd.revents & (POLLIN | POLLHUP | POLLERR) != 0)
}

/// The same wait on Windows, where the output is a pipe and `PeekNamedPipe` says whether bytes are waiting.
#[cfg(windows)]
fn wait_readable(stdout: &std::process::ChildStdout, timeout: Duration) -> PyResult<bool> {
    super::windows::wait_pipe_readable(
        std::os::windows::io::AsRawHandle::as_raw_handle(stdout),
        timeout,
    )
    .map_err(|err| PyOSError::new_err(format!("waiting for the model's output failed: {err}")))
}

#[cfg(not(any(target_os = "linux", windows)))]
fn wait_readable(_stdout: &std::process::ChildStdout, _timeout: Duration) -> PyResult<bool> {
    Err(PyOSError::new_err(
        "waiting for the model's output with a deadline is only built for Linux and Windows so far",
    ))
}
