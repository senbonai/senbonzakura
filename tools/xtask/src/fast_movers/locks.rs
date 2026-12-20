// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Reads the version a lock file currently pins, so a candidate can be compared with the index.
//!
//! uv.lock and Cargo.lock are read by a line scanner that takes only the top level `name` and
//! `version` lines of each `[[package]]` table. package-lock.json is read through the JSON reader.
//! Nothing here runs a resolver: the lock is the record of what ships, and it is read as text.

use super::candidates::{Ecosystem, LockFormat};
use super::json;

/// Every version of `id` that the lock pins. Usually one. Zero means the package is not in that
/// lock at all, which the caller reports rather than treating as "nothing to bump".
pub fn current_versions(
    format: LockFormat,
    ecosystem: Ecosystem,
    id: &str,
    text: &str,
) -> Result<Vec<String>, String> {
    match format {
        LockFormat::Uv => {
            let want = if ecosystem == Ecosystem::PyPi {
                normalise_pypi(id)
            } else {
                id.to_string()
            };
            scan_tables(text, |name| {
                let have = if ecosystem == Ecosystem::PyPi {
                    normalise_pypi(name)
                } else {
                    name.to_string()
                };
                have == want
            })
        }
        LockFormat::Cargo => scan_tables(text, |name| name == id),
        LockFormat::Npm => npm_versions(id, text),
    }
}

/// The release a locked version belongs to. A lane such as a CPU build carries a `+` suffix on the
/// same release, so `2.14.1+cpu` is release `2.14.1`.
pub fn base_version(version: &str) -> &str {
    version.split_once('+').map_or(version, |(base, _)| base)
}

/// PyPI treats `Setuptools_Rust`, `setuptools.rust` and `setuptools-rust` as one project.
fn normalise_pypi(name: &str) -> String {
    name.chars()
        .map(|c| match c {
            '_' | '.' => '-',
            other => other.to_ascii_lowercase(),
        })
        .collect()
}

#[derive(Default)]
struct Block {
    name: Option<String>,
    version: Option<String>,
}

/// The versions of every `[[package]]` whose name the matcher accepts. A table with a name and no
/// version is an error, because it cannot be compared and must not be skipped silently.
fn scan_tables(text: &str, wanted: impl Fn(&str) -> bool) -> Result<Vec<String>, String> {
    let mut found = Vec::new();
    let mut current: Option<Block> = None;
    let finish = |block: Option<Block>, found: &mut Vec<String>| -> Result<(), String> {
        let Some(block) = block else { return Ok(()) };
        let Some(name) = block.name else {
            return Ok(());
        };
        if !wanted(&name) {
            return Ok(());
        }
        match block.version {
            Some(version) => {
                found.push(version);
                Ok(())
            }
            None => Err(format!("the lock entry for {name:?} has no version line")),
        }
    };
    for line in text.lines() {
        if line == "[[package]]" {
            finish(current.take(), &mut found)?;
            current = Some(Block::default());
        } else if line.starts_with('[') {
            finish(current.take(), &mut found)?;
        } else if let Some(block) = current.as_mut() {
            if let Some(v) = top_level_string(line, "name") {
                block.name = Some(v.to_string());
            } else if let Some(v) = top_level_string(line, "version") {
                block.version = Some(v.to_string());
            }
        }
    }
    finish(current.take(), &mut found)?;
    Ok(found)
}

/// `key = "value"` at the start of a line, with no indentation (an indented key belongs to a
/// nested table or an inline array, not to the package).
fn top_level_string<'l>(line: &'l str, key: &str) -> Option<&'l str> {
    let rest = line.strip_prefix(key)?.strip_prefix(" = \"")?;
    rest.strip_suffix('"')
}

fn npm_versions(id: &str, text: &str) -> Result<Vec<String>, String> {
    let doc = json::parse(text).map_err(|e| format!("the npm lock is not readable: {e}"))?;
    let key = format!("node_modules/{id}");
    let Some(packages) = doc.get("packages") else {
        return Err(
            "the npm lock has no \"packages\" map (lockfileVersion 2 or later is expected)"
                .to_string(),
        );
    };
    match packages.get(&key) {
        None => Ok(Vec::new()),
        Some(entry) => match entry.get("version").and_then(json::Value::as_str) {
            Some(v) => Ok(vec![v.to_string()]),
            None => Err(format!(
                "the npm lock entry for {id:?} has no version string"
            )),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UV: &str = "version = 1\n\n[[package]]\nname = \"setuptools-rust\"\nversion = \"1.14.0\"\nsource = { registry = \"https://pypi.org/simple\" }\n\n[[package]]\nname = \"Some_Pkg\"\nversion = \"2.0\"\n\n[package.metadata]\nrequires-dist = []\n\n[[package]]\nname = \"other\"\nversion = \"9\"\n";

    #[test]
    fn uv_reads_the_pinned_version_and_normalises_pypi_names() {
        assert_eq!(
            current_versions(LockFormat::Uv, Ecosystem::PyPi, "setuptools-rust", UV).unwrap(),
            vec!["1.14.0"]
        );
        assert_eq!(
            current_versions(LockFormat::Uv, Ecosystem::PyPi, "some.pkg", UV).unwrap(),
            vec!["2.0"]
        );
        assert_eq!(
            current_versions(LockFormat::Uv, Ecosystem::PyPi, "SOME_PKG", UV).unwrap(),
            vec!["2.0"]
        );
    }

    #[test]
    fn a_lane_suffix_is_not_part_of_the_release() {
        assert_eq!(base_version("2.14.1+cpu"), "2.14.1");
        assert_eq!(base_version("2.14.1"), "2.14.1");
        assert_eq!(base_version("1.0+a+b"), "1.0");
        assert_eq!(base_version(""), "");
    }

    #[test]
    fn a_package_not_in_the_lock_is_an_empty_answer_not_an_error() {
        assert!(
            current_versions(LockFormat::Uv, Ecosystem::PyPi, "absent", UV)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn uv_ignores_nested_tables_and_indented_keys() {
        let text =
            "[[package]]\nname = \"x\"\nversion = \"1\"\n[package.sdist]\nversion = \"nested\"\n";
        assert_eq!(
            current_versions(LockFormat::Uv, Ecosystem::PyPi, "x", text).unwrap(),
            vec!["1"]
        );
        let indented = "[[package]]\nname = \"x\"\n  version = \"nested\"\nversion = \"1\"\n";
        assert_eq!(
            current_versions(LockFormat::Uv, Ecosystem::PyPi, "x", indented).unwrap(),
            vec!["1"]
        );
    }

    #[test]
    fn a_named_table_with_no_version_is_refused() {
        let text = "[[package]]\nname = \"x\"\n";
        assert!(current_versions(LockFormat::Uv, Ecosystem::PyPi, "x", text)
            .unwrap_err()
            .contains("no version"));
    }

    #[test]
    fn a_table_with_no_name_is_skipped() {
        let text = "[[package]]\nversion = \"1\"\n";
        assert!(current_versions(LockFormat::Uv, Ecosystem::PyPi, "x", text)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn cargo_returns_every_version_so_a_duplicate_can_be_refused_by_the_caller() {
        let text = "[[package]]\nname = \"windows-sys\"\nversion = \"0.52.0\"\n\n[[package]]\nname = \"windows-sys\"\nversion = \"0.61.0\"\n\n[[package]]\nname = \"rustls\"\nversion = \"0.23.46\"\n";
        let found =
            current_versions(LockFormat::Cargo, Ecosystem::Crates, "windows-sys", text).unwrap();
        assert_eq!(found, vec!["0.52.0", "0.61.0"]);
        assert_eq!(
            current_versions(LockFormat::Cargo, Ecosystem::Crates, "rustls", text).unwrap(),
            vec!["0.23.46"]
        );
        assert!(
            current_versions(LockFormat::Cargo, Ecosystem::Crates, "Rustls", text)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn npm_reads_the_top_level_entry_only() {
        let text = r#"{"lockfileVersion":3,"packages":{"":{"name":"app"},"node_modules/left-pad":{"version":"1.3.0"},"node_modules/a/node_modules/left-pad":{"version":"0.0.1"}}}"#;
        assert_eq!(
            current_versions(LockFormat::Npm, Ecosystem::Npm, "left-pad", text).unwrap(),
            vec!["1.3.0"]
        );
        assert!(
            current_versions(LockFormat::Npm, Ecosystem::Npm, "missing", text)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn npm_errors_are_specific() {
        assert!(
            current_versions(LockFormat::Npm, Ecosystem::Npm, "x", "not json")
                .unwrap_err()
                .contains("not readable")
        );
        assert!(current_versions(LockFormat::Npm, Ecosystem::Npm, "x", "{}")
            .unwrap_err()
            .contains("packages"));
        let no_version = r#"{"packages":{"node_modules/x":{}}}"#;
        assert!(
            current_versions(LockFormat::Npm, Ecosystem::Npm, "x", no_version)
                .unwrap_err()
                .contains("no version string")
        );
    }
}
