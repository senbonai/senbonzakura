// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The list of fast movers, read from `tools/fast-movers/fast-movers.toml`.
//!
//! Adding a package is one `[[package]]` table. The file uses a strict subset of TOML: tables of
//! string values, `#` comment lines, nothing else. Anything outside that subset is an error rather
//! than a guess, because a silently skipped package is a package that never gets bumped and nobody
//! notices.

use std::collections::BTreeSet;

/// Largest candidate file the reader accepts. The real list is a few kilobytes.
pub const MAX_BYTES: usize = 64 * 1024;
/// Most candidates one file may name. A limit, so a runaway list cannot fan out without bound.
pub const MAX_PACKAGES: usize = 256;

const KEYS: [&str; 6] = ["name", "ecosystem", "id", "lock", "lock_format", "reserved"];

/// The longest reason a package may be reserved for. It is copied into the hold file and the report.
const MAX_REASON_BYTES: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ecosystem {
    PyPi,
    Crates,
    Npm,
}

impl Ecosystem {
    pub fn parse(text: &str) -> Result<Ecosystem, String> {
        match text {
            "pypi" => Ok(Ecosystem::PyPi),
            "crates" => Ok(Ecosystem::Crates),
            "npm" => Ok(Ecosystem::Npm),
            other => Err(format!(
                "ecosystem {other:?} is not one of pypi, crates, npm"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockFormat {
    /// uv.lock: a sequence of `[[package]]` tables with top level `name` and `version` lines.
    Uv,
    /// Cargo.lock: the same table shape as uv.lock.
    Cargo,
    /// package-lock.json: a `packages` map keyed by `node_modules/<name>`.
    Npm,
}

impl LockFormat {
    pub fn parse(text: &str) -> Result<LockFormat, String> {
        match text {
            "uv" => Ok(LockFormat::Uv),
            "cargo" => Ok(LockFormat::Cargo),
            "npm" => Ok(LockFormat::Npm),
            other => Err(format!(
                "lock_format {other:?} is not one of uv, cargo, npm"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// A label for reports, unique within the file.
    pub name: String,
    pub ecosystem: Ecosystem,
    /// The name the index knows the package by (PyPI project, crate, npm package).
    pub id: String,
    /// The lock file that pins this package, relative to the repository root.
    pub lock: String,
    pub lock_format: LockFormat,
    /// Why this package is never bumped by the job. The plan still checks it and reports it.
    pub reserved: Option<String>,
}

/// Reads the candidate list. Every field is validated here, at the boundary, so nothing downstream
/// has to check a package name before putting it in a URL or a path.
pub fn parse(text: &str) -> Result<Vec<Candidate>, String> {
    if text.len() > MAX_BYTES {
        return Err(format!(
            "candidate list is {} bytes, over the {MAX_BYTES} byte limit",
            text.len()
        ));
    }
    let mut tables: Vec<Vec<(String, String)>> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let lineno = index + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[package]]" {
            if tables.len() == MAX_PACKAGES {
                return Err(format!(
                    "more than {MAX_PACKAGES} packages in the candidate list"
                ));
            }
            tables.push(Vec::new());
            continue;
        }
        let Some(table) = tables.last_mut() else {
            return Err(format!(
                "line {lineno}: a value appears before any [[package]] table"
            ));
        };
        let (key, value) =
            split_pair(line).ok_or_else(|| format!("line {lineno}: expected key = \"value\""))?;
        if !KEYS.contains(&key) {
            return Err(format!("line {lineno}: unknown key {key:?}"));
        }
        if table.iter().any(|(k, _)| k == key) {
            return Err(format!(
                "line {lineno}: key {key:?} given twice in one package"
            ));
        }
        table.push((key.to_string(), value.to_string()));
    }

    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(tables.len());
    for table in &tables {
        let name = field(table, "name")?.to_string();
        validate_label(&name)?;
        if !seen.insert(name.clone()) {
            return Err(format!("two [[package]] tables are called {name:?}"));
        }
        let ecosystem =
            Ecosystem::parse(field(table, "ecosystem")?).map_err(|e| format!("{name}: {e}"))?;
        let id = field(table, "id")?.to_string();
        validate_id(ecosystem, &id).map_err(|e| format!("{name}: {e}"))?;
        let lock = field(table, "lock")?.to_string();
        validate_relative_path(&lock).map_err(|e| format!("{name}: {e}"))?;
        let lock_format =
            LockFormat::parse(field(table, "lock_format")?).map_err(|e| format!("{name}: {e}"))?;
        let reserved = match table.iter().find(|(k, _)| k == "reserved") {
            None => None,
            Some((_, reason)) => Some(validate_reason(reason).map_err(|e| format!("{name}: {e}"))?),
        };
        out.push(Candidate {
            name,
            ecosystem,
            id,
            lock,
            lock_format,
            reserved,
        });
    }
    if out.is_empty() {
        return Err("the candidate list names no packages".to_string());
    }
    Ok(out)
}

fn validate_reason(reason: &str) -> Result<String, String> {
    if reason.trim().is_empty() {
        return Err("reserved is empty; say why the package is reserved".to_string());
    }
    if reason.len() > MAX_REASON_BYTES {
        return Err(format!(
            "reserved is {} bytes, over the {MAX_REASON_BYTES} byte limit",
            reason.len()
        ));
    }
    if reason.chars().any(char::is_control) {
        return Err("reserved contains a control character".to_string());
    }
    Ok(reason.to_string())
}

fn field<'t>(table: &'t [(String, String)], key: &str) -> Result<&'t str, String> {
    table
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
        .ok_or_else(|| format!("a [[package]] table has no {key:?} key"))
}

/// `key = "value"`, with the value in double quotes and no escapes inside. Trailing text after the
/// closing quote is refused, so a comment cannot silently become part of a value.
fn split_pair(line: &str) -> Option<(&str, &str)> {
    let (key, rest) = line.split_once('=')?;
    let key = key.trim();
    let value = rest.trim().strip_prefix('"')?.strip_suffix('"')?;
    if key.is_empty() || value.contains('"') || value.contains('\\') {
        return None;
    }
    Some((key, value))
}

fn validate_label(name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if ok {
        Ok(())
    } else {
        Err(format!(
            "name {name:?} may use only letters, digits, '.', '_' and '-'"
        ))
    }
}

/// A package id, as the index it is looked up in spells it. Refused if it could change the URL it
/// is put into: a slash or a dot-dot in a PyPI or crate id would reach a different resource.
pub fn validate_id(ecosystem: Ecosystem, id: &str) -> Result<(), String> {
    let bad = |what: &str| Err(format!("id {id:?} is not a valid {what} name"));
    if id.is_empty() || id.len() > 214 {
        return bad("package");
    }
    match ecosystem {
        Ecosystem::PyPi => {
            if id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            {
                Ok(())
            } else {
                bad("PyPI")
            }
        }
        Ecosystem::Crates => {
            if id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            {
                Ok(())
            } else {
                bad("crate")
            }
        }
        Ecosystem::Npm => {
            let charset = id.bytes().all(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'@' | b'/')
            });
            if charset && !id.contains("..") && !id.starts_with('/') {
                Ok(())
            } else {
                bad("npm")
            }
        }
    }
}

/// A path inside the repository: relative, forward slashes, no `.` or `..` parts, no drive letter.
/// The caller also canonicalises it and checks the result stays inside the root, which catches a
/// symlink that points outside; this check catches the textual cases first.
pub fn validate_relative_path(path: &str) -> Result<(), String> {
    if path.is_empty() || path.len() > 260 {
        return Err(format!("lock path {path:?} is empty or too long"));
    }
    if path.starts_with('/') || path.contains('\\') || path.contains(':') {
        return Err(format!(
            "lock path {path:?} must be relative and use forward slashes"
        ));
    }
    if path
        .split('/')
        .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(format!("lock path {path:?} has an empty, '.' or '..' part"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: &str = "[[package]]\nname = \"rustls\"\necosystem = \"crates\"\nid = \"rustls\"\nlock = \"lock/Cargo.lock\"\nlock_format = \"cargo\"\n";

    #[test]
    fn a_well_formed_list_reads() {
        let text = format!("# comment\n\n{ONE}\n[[package]]\nname = \"setuptools-rust\"\necosystem = \"pypi\"\nid = \"setuptools-rust\"\nlock = \"uv.lock\"\nlock_format = \"uv\"\n");
        let found = parse(&text).unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].name, "rustls");
        assert_eq!(found[0].ecosystem, Ecosystem::Crates);
        assert_eq!(found[0].lock_format, LockFormat::Cargo);
        assert_eq!(found[1].ecosystem, Ecosystem::PyPi);
        assert_eq!(found[1].lock_format, LockFormat::Uv);
    }

    #[test]
    fn an_empty_list_is_an_error_not_an_empty_success() {
        assert!(parse("# nothing here\n")
            .unwrap_err()
            .contains("no packages"));
    }

    #[test]
    fn a_reserved_reason_is_read_and_must_be_said_plainly() {
        let base = "[[package]]\nname = \"torch\"\necosystem = \"pypi\"\nid = \"torch\"\nlock = \"uv.lock\"\nlock_format = \"uv\"\n";
        let reserved = parse(&format!(
            "{base}reserved = \"another change owns this upgrade\"\n"
        ))
        .unwrap();
        assert_eq!(
            reserved[0].reserved.as_deref(),
            Some("another change owns this upgrade")
        );
        assert!(parse(base).unwrap()[0].reserved.is_none());
        let empty = parse(&format!("{base}reserved = \"\"\n")).unwrap_err();
        assert!(empty.contains("reserved is empty"), "{empty}");
        let long = parse(&format!("{base}reserved = \"{}\"\n", "x".repeat(513))).unwrap_err();
        assert!(long.contains("byte limit"), "{long}");
        let control = parse(&format!("{base}reserved = \"a\u{7}b\"\n")).unwrap_err();
        assert!(control.contains("control character"), "{control}");
    }

    #[test]
    fn a_value_before_any_table_is_refused() {
        assert!(parse("name = \"x\"\n")
            .unwrap_err()
            .contains("before any [[package]]"));
    }

    #[test]
    fn unknown_and_repeated_keys_are_refused() {
        let unknown = format!("{ONE}colour = \"red\"\n");
        assert!(
            parse(&unknown.replace("[[package]]\n", "[[package]]\ncolour = \"red\"\n"))
                .unwrap_err()
                .contains("unknown key")
        );
        let twice = ONE.replace(
            "lock_format = \"cargo\"\n",
            "lock_format = \"cargo\"\nlock_format = \"cargo\"\n",
        );
        assert!(parse(&twice).unwrap_err().contains("given twice"));
    }

    #[test]
    fn a_missing_key_is_refused_with_its_name() {
        let missing = ONE.replace("lock_format = \"cargo\"\n", "");
        assert!(parse(&missing).unwrap_err().contains("\"lock_format\""));
    }

    #[test]
    fn duplicate_names_are_refused() {
        let twice = format!("{ONE}{ONE}");
        assert!(parse(&twice).unwrap_err().contains("called \"rustls\""));
    }

    #[test]
    fn malformed_lines_are_refused_with_the_line_number() {
        let bad = format!("{ONE}no equals sign here\n");
        let err = parse(&bad).unwrap_err();
        assert!(err.contains("line 7"), "{err}");
        for line in [
            "name = rustls",
            "name = \"a\" # trailing",
            "name = \"a\\b\"",
            "= \"x\"",
            "name = \"a\"b\"",
        ] {
            let text = format!("[[package]]\n{line}\n");
            assert!(parse(&text).is_err(), "{line:?} should be refused");
        }
    }

    #[test]
    fn oversized_lists_are_refused() {
        let big = "#".repeat(MAX_BYTES + 1);
        assert!(parse(&big).unwrap_err().contains("byte limit"));
        let many = format!("{}", "[[package]]\n".repeat(MAX_PACKAGES + 1));
        assert!(parse(&many).unwrap_err().contains("more than"));
    }

    #[test]
    fn the_package_cap_admits_exactly_the_limit() {
        let entry = "[[package]]\nname = \"p{i}\"\necosystem = \"npm\"\nid = \"p\"\nlock = \"a.lock\"\nlock_format = \"npm\"\n";
        let mut text = String::new();
        for i in 0..MAX_PACKAGES {
            text.push_str(&entry.replace("{i}", &i.to_string()));
        }
        assert_eq!(parse(&text).unwrap().len(), MAX_PACKAGES);
    }

    #[test]
    fn unknown_ecosystems_and_lock_formats_are_refused() {
        assert!(Ecosystem::parse("rubygems").is_err());
        assert!(LockFormat::parse("pip").is_err());
        let bad = ONE.replace("\"crates\"", "\"rubygems\"");
        assert!(parse(&bad).unwrap_err().contains("ecosystem"));
        let bad = ONE.replace("\"cargo\"", "\"pip\"");
        assert!(parse(&bad).unwrap_err().contains("lock_format"));
    }

    #[test]
    fn ids_are_checked_against_their_index_charset() {
        assert!(validate_id(Ecosystem::PyPi, "setuptools-rust").is_ok());
        assert!(validate_id(Ecosystem::PyPi, "a/b").is_err());
        assert!(validate_id(Ecosystem::PyPi, "").is_err());
        assert!(validate_id(Ecosystem::PyPi, &"a".repeat(215)).is_err());
        assert!(validate_id(Ecosystem::Crates, "windows_x86_64_msvc").is_ok());
        assert!(validate_id(Ecosystem::Crates, "a.b").is_err());
        assert!(validate_id(Ecosystem::Npm, "@scope/pkg").is_ok());
        assert!(validate_id(Ecosystem::Npm, "../evil").is_err());
        assert!(validate_id(Ecosystem::Npm, "/abs").is_err());
        assert!(validate_id(Ecosystem::Npm, "a?b").is_err());
    }

    #[test]
    fn labels_are_checked() {
        assert!(validate_label("ok-name.1_x").is_ok());
        assert!(validate_label("").is_err());
        assert!(validate_label("has space").is_err());
        assert!(validate_label(&"a".repeat(65)).is_err());
    }

    #[test]
    fn lock_paths_must_be_plain_and_relative() {
        assert!(validate_relative_path("uv.lock").is_ok());
        assert!(validate_relative_path("").is_err());
        assert!(validate_relative_path("/etc/passwd").is_err());
        assert!(validate_relative_path("a\\b").is_err());
        assert!(validate_relative_path("C:x").is_err());
        assert!(validate_relative_path("a/../b").is_err());
        assert!(validate_relative_path("a/./b").is_err());
        assert!(validate_relative_path("a//b").is_err());
        assert!(validate_relative_path(&"a/".repeat(200)).is_err());
    }
}
