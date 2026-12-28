// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Opening a model's file once, and only where its link rule allows.
//!
//! The rule is `sz-cachepaths::resolve_within`. This is the open step that follows it: the file is opened
//! at the real path the rule named, the path is resolved again, and the open file must be the very file that
//! second resolution names. The same-file test needs the file's identity, which the standard library does not
//! offer on Windows, so the Windows calls live here in the binding and nowhere in the core crates.
//!
//! A refusal raises `LinkRefusedError` with the plain sentence the Python module has always raised. When the
//! refusal came from a system error, that error is attached as the cause, so the diagnostic chain is kept.

use std::fs::File;
use std::io;

use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use pyo3::types::PyAny;
use sz_cachepaths::resolve_within;

use super::cachepaths::{fspath, guarded, refusal_error};

/// Why a read was refused: the plain sentence a person reads, and the system error behind it, if any.
struct Failure {
    text: String,
    cause: Option<io::Error>,
}

impl Failure {
    fn plain(text: String) -> Self {
        Self { text, cause: None }
    }
}

/// Opens `path` for binary reading, once, and only if it resolves inside `root`. Returns a Python binary
/// file object that owns the descriptor.
///
/// `between_check_and_open` is a test seam: a Python callable that runs after the check and before the open,
/// so a test can swap the link at the exact point where a race would land. It is called with `path`.
#[pyfunction]
#[pyo3(signature = (path, root, between_check_and_open=None))]
pub fn link_open_within(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    root: &Bound<'_, PyAny>,
    between_check_and_open: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let (path, root) = (fspath(path)?, fspath(root)?);
    let name = display_name(&path);
    let real = guarded("open_within", || resolve_within(&path, &root))?
        .map_err(|refused| refusal_error(refused.message()))?;
    if let Some(seam) = between_check_and_open {
        seam.call1((&path,))?;
    }
    let file = guarded("open_within", || open_checked(&path, &root, &real, &name))?
        .map_err(|failure| failure_error(py, failure))?;
    attach(py, file, "rb")
}

fn failure_error(py: Python<'_>, failure: Failure) -> PyErr {
    let err = refusal_error(&failure.text);
    if let Some(cause) = failure.cause {
        err.set_cause(py, Some(PyOSError::new_err(cause.to_string())));
    }
    err
}

/// The open and the second check. Every refusal leaves here before anything is read.
fn open_checked(path: &str, root: &str, real: &str, name: &str) -> Result<File, Failure> {
    let file = File::open(real).map_err(|cause| Failure {
        text: format!("{name} could not be opened, so it wasn't read."),
        cause: Some(cause),
    })?;
    let again = resolve_within(path, root)
        .map_err(|refused| Failure::plain(refused.message().to_string()))?;
    confirm(name, real, &again, || same_file(&file, &again))?;
    Ok(file)
}

/// The decision after the second resolution. Any doubt is a refusal: a different path, a file that is not
/// the same file, or an identity that cannot be read.
fn confirm(
    name: &str,
    real: &str,
    again: &str,
    same: impl FnOnce() -> io::Result<bool>,
) -> Result<(), Failure> {
    if again != real {
        return Err(changed(name, None));
    }
    match same() {
        Ok(true) => Ok(()),
        Ok(false) => Err(changed(name, None)),
        Err(cause) => Err(changed(name, Some(cause))),
    }
}

fn changed(name: &str, cause: Option<io::Error>) -> Failure {
    Failure {
        text: format!(
            "{name} changed while it was being read, so it wasn't read. Try again once nothing is changing in the folder."
        ),
        cause,
    }
}

/// The name a refusal gives the file: its last path part, or the whole path when there is none (a folder
/// written with a trailing separator, or an empty path). This is `os.path.basename`, with its fallback.
fn display_name(path: &str) -> String {
    let tail = basename(path);
    if tail.is_empty() {
        path.to_string()
    } else {
        tail.to_string()
    }
}

#[cfg(unix)]
fn basename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

#[cfg(windows)]
fn basename(path: &str) -> &str {
    // `ntpath.splitdrive` drops a leading `C:`, then both separators count.
    let bytes = path.as_bytes();
    let rest = if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        &path[2..]
    } else {
        path
    };
    rest.rsplit(['/', '\\']).next().unwrap_or(rest)
}

#[cfg(unix)]
fn same_file(file: &File, again: &str) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let here = file.metadata()?;
    let there = std::fs::metadata(again)?;
    Ok(here.dev() == there.dev() && here.ino() == there.ino())
}

#[cfg(windows)]
fn same_file(file: &File, again: &str) -> io::Result<bool> {
    use std::os::windows::io::AsRawHandle;
    let here = win::identity_of_handle(file.as_raw_handle())?;
    let there = win::identity_of_path(again)?;
    Ok(here == there)
}

/// Hands the open file to Python as a binary file object. On success Python owns the descriptor. On failure
/// the descriptor is closed here, because `os.fdopen` did not take it.
#[cfg(unix)]
fn attach(py: Python<'_>, file: File, mode: &str) -> PyResult<Py<PyAny>> {
    use std::os::unix::io::{FromRawFd, IntoRawFd};
    let os = py.import("os")?;
    let fd = file.into_raw_fd();
    match os.call_method1("fdopen", (fd, mode)) {
        Ok(handle) => Ok(handle.unbind()),
        Err(err) => {
            // SAFETY: `fd` came from `into_raw_fd` just above, and `fdopen` failed, so Python does not own it.
            drop(unsafe { File::from_raw_fd(fd) });
            Err(err)
        }
    }
}

/// Windows has no file descriptor, so the handle goes through the C runtime first: `msvcrt.open_osfhandle`
/// gives a runtime descriptor, and `os.fdopen` wraps that. Each failure releases exactly what it holds.
#[cfg(windows)]
fn attach(py: Python<'_>, file: File, mode: &str) -> PyResult<Py<PyAny>> {
    use std::os::windows::io::IntoRawHandle;
    let msvcrt = py.import("msvcrt")?;
    let os = py.import("os")?;
    let flags: i32 =
        os.getattr("O_RDONLY")?.extract::<i32>()? | os.getattr("O_BINARY")?.extract::<i32>()?;
    let handle = file.into_raw_handle();
    let fd = match msvcrt.call_method1("open_osfhandle", (handle as isize, flags)) {
        Ok(fd) => fd,
        Err(err) => return Err(fail_with_close(py, err, win::close(handle))),
    };
    match os.call_method1("fdopen", (&fd, mode)) {
        Ok(handle) => Ok(handle.unbind()),
        Err(err) => {
            // The runtime descriptor owns the handle now, so closing it through the runtime closes the handle.
            let closed = os.call_method1("close", (&fd,)).map(|_| ());
            Err(fail_with_close_py(py, err, closed))
        }
    }
}

#[cfg(windows)]
fn fail_with_close(py: Python<'_>, err: PyErr, closed: io::Result<()>) -> PyErr {
    if let Err(cause) = closed {
        err.set_cause(py, Some(PyOSError::new_err(cause.to_string())));
    }
    err
}

#[cfg(windows)]
fn fail_with_close_py(py: Python<'_>, err: PyErr, closed: PyResult<()>) -> PyErr {
    if let Err(cause) = closed {
        err.set_cause(py, Some(cause));
    }
    err
}

#[cfg(windows)]
mod win {
    use std::ffi::OsStr;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::RawHandle;

    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE,
        FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };

    /// What names a file on a volume: the volume serial number and the file index.
    #[derive(Debug, PartialEq, Eq)]
    pub struct Identity {
        volume: u32,
        index: u64,
    }

    pub fn identity_of_handle(handle: RawHandle) -> io::Result<Identity> {
        // SAFETY: `BY_HANDLE_FILE_INFORMATION` is plain old data, so the zeroed value is valid to be overwritten.
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: `handle` is open for the caller, and `info` is a writable struct of the size the call expects.
        if unsafe { GetFileInformationByHandle(handle as _, &mut info) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Identity {
            volume: info.dwVolumeSerialNumber,
            index: (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow),
        })
    }

    /// The identity of the file a path names, read without any access right to its contents. The reparse
    /// point is opened rather than followed, so a link answers with its own identity and never another file's.
    pub fn identity_of_path(path: &str) -> io::Result<Identity> {
        let wide: Vec<u16> = OsStr::new(path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is NUL-terminated and lives across the call. No security attributes or template handle is passed.
        let handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                0,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                std::ptr::null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        let identity = identity_of_handle(handle);
        let closed = close(handle);
        let identity = identity?;
        closed?;
        Ok(identity)
    }

    pub fn close(handle: RawHandle) -> io::Result<()> {
        // SAFETY: the caller hands over a handle it owns and never uses it again.
        if unsafe { CloseHandle(handle as _) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("sbz-openwithin-{}-{name}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("an earlier run's scratch folder can be removed");
        }
        std::fs::create_dir_all(&dir).expect("the test scratch folder can be created");
        dir
    }

    #[test]
    fn a_plain_name_is_its_own_display_name() {
        assert_eq!(display_name("model.safetensors"), "model.safetensors");
    }

    #[test]
    fn the_display_name_is_the_last_part_of_a_path() {
        assert_eq!(display_name("a/b/model.bin"), "model.bin");
        assert_eq!(display_name("a/.."), "..");
    }

    #[test]
    fn a_path_ending_in_a_separator_or_empty_is_its_own_display_name() {
        assert_eq!(display_name("dir/"), "dir/");
        assert_eq!(display_name(""), "");
    }

    #[cfg(unix)]
    #[test]
    fn a_backslash_is_an_ordinary_character_on_unix() {
        assert_eq!(display_name("m\\w.bin"), "m\\w.bin");
    }

    #[cfg(windows)]
    #[test]
    fn on_windows_both_separators_and_a_drive_letter_are_stripped() {
        assert_eq!(display_name("m\\w.bin"), "w.bin");
        assert_eq!(display_name("C:\\m\\w.bin"), "w.bin");
        assert_eq!(display_name("C:w.bin"), "w.bin");
        assert_eq!(display_name("C:"), "C:");
    }

    #[test]
    fn confirm_passes_only_the_same_path_and_the_same_file() {
        assert!(confirm("f", "/r/a", "/r/a", || Ok(true)).is_ok());
    }

    #[test]
    fn confirm_refuses_a_different_path_without_asking_about_identity() {
        let failure = confirm("f", "/r/a", "/r/b", || {
            panic!("identity is not asked for a different path")
        })
        .expect_err("a different path is refused");
        assert!(failure
            .text
            .starts_with("f changed while it was being read"));
        assert!(failure.cause.is_none());
    }

    #[test]
    fn confirm_refuses_a_different_file_at_the_same_path() {
        let failure =
            confirm("f", "/r/a", "/r/a", || Ok(false)).expect_err("a different file is refused");
        assert!(failure.text.contains("changed while it was being read"));
        assert!(failure.cause.is_none());
    }

    #[test]
    fn confirm_refuses_an_unreadable_identity_and_keeps_its_cause() {
        let failure = confirm("f", "/r/a", "/r/a", || Err(io::Error::other("no identity")))
            .expect_err("an identity that cannot be read is refused");
        assert!(failure.text.contains("changed while it was being read"));
        assert_eq!(
            failure.cause.map(|c| c.to_string()).as_deref(),
            Some("no identity")
        );
    }

    #[test]
    fn a_missing_file_is_reported_as_not_opened_with_its_cause() {
        let dir = scratch("missing");
        let missing = dir.join("gone.bin");
        let failure = open_checked(
            missing.to_str().expect("the scratch path is text"),
            dir.to_str().expect("the scratch path is text"),
            missing.to_str().expect("the scratch path is text"),
            "gone.bin",
        )
        .expect_err("a file that is not there cannot be opened");
        assert_eq!(
            failure.text,
            "gone.bin could not be opened, so it wasn't read."
        );
        assert!(failure.cause.is_some());
    }

    #[test]
    fn a_path_that_leaves_the_root_after_the_check_is_refused_before_the_second_look() {
        let dir = scratch("leaves");
        let inside = dir.join("inside.bin");
        std::fs::write(&inside, b"x").expect("the test file can be written");
        let root = dir.join("root");
        std::fs::create_dir_all(&root).expect("the root can be created");
        let outside = dir.to_str().expect("the scratch path is text").to_string();
        let failure = open_checked(
            &outside,
            root.to_str().expect("the root path is text"),
            inside.to_str().expect("the file path is text"),
            "outside.bin",
        )
        .expect_err("a path outside the root is refused on the second look");
        assert!(failure.text.contains("outside the model's folder"));
        assert!(failure.cause.is_none());
    }

    #[test]
    fn the_same_file_is_the_same_and_another_file_is_not() {
        let dir = scratch("identity");
        let a = dir.join("a.bin");
        let b = dir.join("b.bin");
        std::fs::write(&a, b"a").expect("the test file can be written");
        std::fs::write(&b, b"b").expect("the test file can be written");
        let open_a = File::open(&a).expect("the test file opens");
        let a_path = a.to_str().expect("the test path is text");
        let b_path = b.to_str().expect("the test path is text");
        assert!(same_file(&open_a, a_path).expect("identity is readable"));
        assert!(!same_file(&open_a, b_path).expect("identity is readable"));
    }

    #[test]
    fn an_identity_that_cannot_be_read_is_an_error_not_a_match() {
        let dir = scratch("unreadable");
        let a = dir.join("a.bin");
        std::fs::write(&a, b"a").expect("the test file can be written");
        let open_a = File::open(&a).expect("the test file opens");
        let gone = dir.join("gone.bin");
        assert!(same_file(&open_a, gone.to_str().expect("the test path is text")).is_err());
    }
}
