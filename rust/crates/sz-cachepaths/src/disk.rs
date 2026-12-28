// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The filesystem questions the link rule asks, behind a trait so a test can make any one of them fail.
//!
//! `OsDisk` answers from the real disk. The trait exists for the error paths: a link the system cannot
//! read is hard to produce with real files as the owning user, so a test wraps `OsDisk` and makes one
//! call fail.

use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;

pub trait Disk {
    /// True when `path` is a symbolic link. A path that cannot be inspected is not a link, which is
    /// what the Python rule answered.
    fn is_symlink(&self, path: &str) -> bool;
    /// True when `path` is a directory, following links. An error is not a directory.
    fn is_dir(&self, path: &str) -> bool;
    /// The target text of a symbolic link.
    fn read_link(&self, path: &str) -> io::Result<String>;
    /// The absolute, link-free form of `path`, for a path that exists.
    fn canonicalize(&self, path: &str) -> io::Result<String>;
    /// True when `path` carries the Windows reparse-point attribute (junctions and other mount points).
    /// Always false off Windows.
    fn has_reparse_attribute(&self, path: &str) -> io::Result<bool>;
    /// True when `path` is a symbolic link to a file. On Windows a directory symlink and a junction both
    /// answer `is_symlink`, so this is the test that tells the followed kind from the refused ones.
    fn is_file_link(&self, path: &str) -> bool;
    /// The first `cap + 1` bytes of a file, so the caller can tell "exactly at the limit" from "over it".
    fn read_capped(&self, path: &str, cap: usize) -> io::Result<Vec<u8>>;
}

/// The real disk.
#[derive(Debug, Default, Clone, Copy)]
pub struct OsDisk;

fn text(path: PathBuf) -> io::Result<String> {
    path.into_os_string().into_string().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "a path on this disk is not text, so it cannot be checked",
        )
    })
}

impl Disk for OsDisk {
    fn is_symlink(&self, path: &str) -> bool {
        fs::symlink_metadata(path)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
    }

    fn is_dir(&self, path: &str) -> bool {
        fs::metadata(path).map(|m| m.is_dir()).unwrap_or(false)
    }

    fn read_link(&self, path: &str) -> io::Result<String> {
        text(fs::read_link(path)?).map(readlink_text)
    }

    fn canonicalize(&self, path: &str) -> io::Result<String> {
        let resolved = text(fs::canonicalize(path)?)?;
        Ok(strip_verbatim(&resolved))
    }

    #[cfg(windows)]
    fn has_reparse_attribute(&self, path: &str) -> io::Result<bool> {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        Ok(fs::symlink_metadata(path)?.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0)
    }

    #[cfg(not(windows))]
    fn has_reparse_attribute(&self, _path: &str) -> io::Result<bool> {
        Ok(false)
    }

    #[cfg(windows)]
    fn is_file_link(&self, path: &str) -> bool {
        use std::os::windows::fs::FileTypeExt;
        fs::symlink_metadata(path)
            .map(|m| m.file_type().is_symlink_file())
            .unwrap_or(false)
    }

    #[cfg(not(windows))]
    fn is_file_link(&self, path: &str) -> bool {
        self.is_symlink(path)
    }

    fn read_capped(&self, path: &str, cap: usize) -> io::Result<Vec<u8>> {
        let mut data = Vec::new();
        fs::File::open(path)?
            .take(cap as u64 + 1)
            .read_to_end(&mut data)?;
        Ok(data)
    }
}

/// `fs::canonicalize` returns the `\\?\` verbatim form on Windows. Python's `realpath` returns the plain
/// form, and the comparisons in the link rule are made on that form.
#[cfg(windows)]
fn strip_verbatim(resolved: &str) -> String {
    if let Some(rest) = resolved.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = resolved.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        resolved.to_string()
    }
}

/// The runtime's `os.readlink` returns an absolute drive target in verbatim form (`\\?\C:\...`), and the
/// standard library returns it without the prefix. The link rule compares the verbatim form, so the prefix
/// is put back for a drive target. A relative target is returned as it was written.
#[cfg(windows)]
fn readlink_text(target: String) -> String {
    // A forward slash in a link target is accepted when the link is made, but canonicalizing a link
    // that has one fails with "the filename syntax is incorrect", so the target is written with backslashes.
    let target = target.replace('/', r"\");
    let bytes = target.as_bytes();
    let drive =
        bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && bytes[2] == b'\\';
    if drive {
        format!(r"\\?\{target}")
    } else {
        target
    }
}

#[cfg(not(windows))]
fn readlink_text(target: String) -> String {
    target
}

#[cfg(not(windows))]
fn strip_verbatim(resolved: &str) -> String {
    resolved.to_string()
}

/// The error number a filesystem reports for a symbolic link loop. Python's `realpath` answers a loop
/// with the unresolved path rather than an error, and the link rule relies on that to name the loop.
pub fn is_loop(err: &io::Error) -> bool {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const ELOOP: i32 = 62;
    #[cfg(all(unix, not(any(target_os = "macos", target_os = "ios"))))]
    const ELOOP: i32 = 40;
    #[cfg(windows)]
    const CANT_RESOLVE_FILENAME: i32 = 1921;

    #[cfg(unix)]
    let code = ELOOP;
    #[cfg(windows)]
    let code = CANT_RESOLVE_FILENAME;
    #[cfg(not(any(unix, windows)))]
    let code = -1;

    err.raw_os_error() == Some(code)
}

/// `os.path.realpath` for a path that may not exist. The existing part is resolved by the filesystem.
/// A dangling link is followed to its target, and a missing last part is kept after its resolved parent.
pub fn real_path<D: Disk>(disk: &D, path: &str, windows: bool) -> io::Result<String> {
    real_at(disk, path, windows, 0)
}

const MAX_REAL_HOPS: usize = 40;

/// A verbatim (`\\?\`) path is resolved in its plain form. Windows does not resolve `..` inside a verbatim
/// path, so a link target joined onto one would otherwise fail to resolve.
pub(crate) fn plain_form(path: &str, windows: bool) -> String {
    if !windows {
        return path.to_string();
    }
    if let Some(rest) = path.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{rest}");
    }
    path.strip_prefix(r"\\?\").unwrap_or(path).to_string()
}

fn real_at<D: Disk>(disk: &D, path: &str, windows: bool, hops: usize) -> io::Result<String> {
    let path = if path.is_empty() { "." } else { path };
    let plain = plain_form(path, windows);
    let path = plain.as_str();
    match disk.canonicalize(path) {
        Ok(resolved) => Ok(resolved),
        // Windows cannot always resolve a symlink through the filesystem (a forward slash in its target
        // fails), so a symlink is followed by hand, as Python's realpath does.
        Err(err)
            if err.kind() == io::ErrorKind::NotFound
                || (!is_loop(&err) && disk.is_symlink(path)) =>
        {
            if disk.is_symlink(path) {
                if hops >= MAX_REAL_HOPS {
                    return Ok(path.to_string());
                }
                let target = disk.read_link(path)?;
                let full =
                    crate::pystr::join(crate::pystr::dirname(path, windows), &target, windows);
                return real_at(disk, &full, windows, hops + 1);
            }
            let trimmed = path.trim_end_matches(|c| crate::pystr::is_sep(c, windows));
            let name = crate::pystr::basename(trimmed, windows);
            let parent = crate::pystr::dirname(trimmed, windows);
            if name.is_empty() || name == "." || name == ".." {
                return Ok(path.to_string());
            }
            let parent = if parent.is_empty() { "." } else { parent };
            let resolved_parent = real_at(disk, parent, windows, hops)?;
            Ok(crate::pystr::join(&resolved_parent, name, windows))
        }
        Err(err) if is_loop(&err) => Ok(path.to_string()),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_verbatim_path_is_given_in_plain_form_on_the_windows_rules() {
        assert_eq!(plain_form(r"\\?\C:\a\b", true), r"C:\a\b");
        assert_eq!(
            plain_form(r"\\?\UNC\server\share\x", true),
            r"\\server\share\x"
        );
        assert_eq!(plain_form(r"C:\a", true), r"C:\a");
        assert_eq!(plain_form(r"\\?\C:\a", false), r"\\?\C:\a");
    }

    #[cfg(windows)]
    #[test]
    fn a_verbatim_path_is_resolved_to_its_plain_form() {
        let resolved =
            real_path(&OsDisk, r"\\?\C:\models\missing.bin", true).expect("verbatim");
        assert!(!resolved.starts_with(r"\\?\"), "{resolved}");
        assert!(resolved.ends_with(r"models\missing.bin"), "{resolved}");
    }

    #[test]
    fn a_verbatim_prefix_is_an_ordinary_name_on_the_unix_rules() {
        let resolved = real_path(&OsDisk, r"\\?\missing-name.bin", false).expect("unix name");
        assert!(resolved.ends_with(r"\\?\missing-name.bin"), "{resolved}");
    }

    #[test]
    fn a_dangling_link_is_followed_to_its_target_name() {
        let base = std::env::temp_dir().join(format!("sz-cachepaths-disk-{}", std::process::id()));
        std::fs::create_dir_all(&base).expect("base");
        let link = base.join("dangling.bin");
        let _ = std::fs::remove_file(&link);
        #[cfg(unix)]
        std::os::unix::fs::symlink(base.join("gone.bin"), &link).expect("link");
        #[cfg(windows)]
        std::os::windows::fs::symlink_file(base.join("gone.bin"), &link).expect("link");
        let resolved =
            real_path(&OsDisk, &link.to_string_lossy(), cfg!(windows)).expect("dangling");
        let _ = std::fs::remove_dir_all(&base);
        assert!(resolved.ends_with("gone.bin"), "{resolved}");
    }
}
