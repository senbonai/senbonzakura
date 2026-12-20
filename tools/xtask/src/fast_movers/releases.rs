// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Release lists from the three package indexes, and the bounded fetch that gets them.
//!
//! The fetch is `curl` run as a subprocess with its arguments passed as a list, never through a
//! shell, so a package id cannot inject a command. curl is bounded by `--max-time` and
//! `--max-filesize`, and the reader enforces the same size cap on what it actually received, so
//! neither a slow host nor a large response can hold the job.

use std::ffi::OsStr;
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::thread;

use super::candidates::Ecosystem;
use super::dates::Day;
use super::json::{self, Value};

/// Seconds curl may take in total for one index request. Past this the request fails loudly.
pub const FETCH_TIMEOUT_SECS: u32 = 30;
/// Largest index response accepted. The biggest project pages are a few megabytes.
pub const FETCH_MAX_BYTES: u64 = 32 * 1024 * 1024;
/// Most stderr kept from a failed child, for the error message.
const STDERR_CAP: u64 = 16 * 1024;
/// The user agent. It names the tool only: no person, machine or project.
const USER_AGENT: &str = "senbonzakura-xtask-fast-movers";

/// One published version and the day it was published.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Release {
    pub version: String,
    pub published: Day,
}

/// The release list for one package, from the index's own JSON.
///
/// A release with no date is dropped rather than guessed at. Dropping it means it can never be
/// adopted, which is the safe direction: a missing date must not make a young release look old.
/// A date that is present but unreadable is an error, because that means the index changed shape.
pub fn parse_index(ecosystem: Ecosystem, text: &str) -> Result<Vec<Release>, String> {
    let doc = json::parse(text).map_err(|e| format!("the index response is not readable: {e}"))?;
    match ecosystem {
        Ecosystem::PyPi => pypi_releases(&doc),
        Ecosystem::Crates => crates_releases(&doc),
        Ecosystem::Npm => npm_releases(&doc),
    }
}

fn pypi_releases(doc: &Value) -> Result<Vec<Release>, String> {
    let releases = doc
        .get("releases")
        .and_then(Value::as_object)
        .ok_or("the PyPI response has no \"releases\" object")?;
    let mut out = Vec::new();
    for (version, files) in releases {
        let files = files
            .as_array()
            .ok_or_else(|| format!("PyPI release {version:?} is not a list of files"))?;
        let mut earliest: Option<Day> = None;
        for file in files {
            if file.get("yanked").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            let Some(stamp) = file.get("upload_time").and_then(Value::as_str) else {
                continue;
            };
            let day = Day::parse(stamp).map_err(|e| format!("PyPI release {version:?}: {e}"))?;
            earliest = Some(earliest.map_or(day, |e| e.min(day)));
        }
        if let Some(published) = earliest {
            out.push(Release {
                version: version.clone(),
                published,
            });
        }
    }
    Ok(out)
}

fn crates_releases(doc: &Value) -> Result<Vec<Release>, String> {
    let versions = doc
        .get("versions")
        .and_then(Value::as_array)
        .ok_or("the crates.io response has no \"versions\" list")?;
    let mut out = Vec::new();
    for entry in versions {
        if entry.get("yanked").and_then(Value::as_bool) == Some(true) {
            continue;
        }
        let (Some(num), Some(created)) = (
            entry.get("num").and_then(Value::as_str),
            entry.get("created_at").and_then(Value::as_str),
        ) else {
            continue;
        };
        let published = Day::parse(created).map_err(|e| format!("crate version {num:?}: {e}"))?;
        out.push(Release {
            version: num.to_string(),
            published,
        });
    }
    Ok(out)
}

fn npm_releases(doc: &Value) -> Result<Vec<Release>, String> {
    let time = doc
        .get("time")
        .and_then(Value::as_object)
        .ok_or("the npm response has no \"time\" map")?;
    let mut out = Vec::new();
    for (version, stamp) in time {
        if version == "created" || version == "modified" {
            continue;
        }
        let stamp = stamp
            .as_str()
            .ok_or_else(|| format!("npm publish time for {version:?} is not a string"))?;
        let published = Day::parse(stamp).map_err(|e| format!("npm version {version:?}: {e}"))?;
        out.push(Release {
            version: version.clone(),
            published,
        });
    }
    Ok(out)
}

/// The index URL for a package. The id is validated before this is called; a scoped npm name has
/// its slash encoded, as the registry requires.
pub fn index_url(ecosystem: Ecosystem, id: &str) -> String {
    match ecosystem {
        Ecosystem::PyPi => format!("https://pypi.org/pypi/{id}/json"),
        Ecosystem::Crates => format!("https://crates.io/api/v1/crates/{id}"),
        Ecosystem::Npm => format!("https://registry.npmjs.org/{}", id.replace('/', "%2f")),
    }
}

/// The curl arguments for one index request. Every value is a separate argument.
pub fn curl_args(url: &str) -> Vec<String> {
    vec![
        "--fail".into(),
        "--silent".into(),
        "--show-error".into(),
        "--proto".into(),
        "=https".into(),
        "--tlsv1.2".into(),
        "--max-time".into(),
        FETCH_TIMEOUT_SECS.to_string(),
        "--max-filesize".into(),
        FETCH_MAX_BYTES.to_string(),
        "--user-agent".into(),
        USER_AGENT.into(),
        "--header".into(),
        "Accept: application/json".into(),
        url.to_string(),
    ]
}

/// Fetches one index response through the given curl binary.
pub fn fetch(curl: &OsStr, ecosystem: Ecosystem, id: &str) -> Result<String, String> {
    let url = index_url(ecosystem, id);
    let bytes = capture(curl, &curl_args(&url), FETCH_MAX_BYTES)?;
    String::from_utf8(bytes).map_err(|_| format!("the index response for {id:?} is not UTF-8"))
}

/// Runs a program with a list of arguments, no shell, and returns what it wrote to stdout.
///
/// Fails loudly on a missing program, a non-zero exit (with the first part of its stderr), or
/// output past `max_bytes`, in which case the child is stopped rather than read to the end.
pub fn capture(program: &OsStr, args: &[String], max_bytes: u64) -> Result<Vec<u8>, String> {
    let shown = Path::new(program).display().to_string();
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not start {shown}: {e}"))?;
    let (Some(mut stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        let note = stop(&mut child);
        return Err(format!("could not read the output of {shown}{note}"));
    };
    let err_reader = thread::spawn(move || {
        let mut buf = Vec::new();
        stderr.take(STDERR_CAP).read_to_end(&mut buf).map(|_| buf)
    });
    let out = match read_capped(&mut stdout, max_bytes) {
        Ok(out) => out,
        Err(e) => {
            let note = stop(&mut child);
            drop(err_reader);
            return Err(format!("{shown}: {e}{note}"));
        }
    };
    let status = child
        .wait()
        .map_err(|e| format!("could not collect the exit status of {shown}: {e}"))?;
    let stderr_text = match err_reader.join() {
        Ok(Ok(bytes)) => String::from_utf8_lossy(&bytes).trim().to_string(),
        Ok(Err(e)) => format!("(stderr could not be read: {e})"),
        Err(_) => "(the stderr reader stopped unexpectedly)".to_string(),
    };
    if status.success() {
        Ok(out)
    } else {
        Err(format!("{shown} exited with {status}: {stderr_text}"))
    }
}

fn read_capped(from: &mut impl Read, max_bytes: u64) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    from.by_ref()
        .take(max_bytes + 1)
        .read_to_end(&mut out)
        .map_err(|e| format!("reading its output failed: {e}"))?;
    if out.len() as u64 > max_bytes {
        return Err(format!("output went past the {max_bytes} byte limit"));
    }
    Ok(out)
}

/// Stops a child that will not be read to the end and reaps it. Returns a note for the error
/// message when either step fails, so the failure is reported rather than swallowed.
fn stop(child: &mut Child) -> String {
    let killed = child
        .kill()
        .err()
        .map(|e| format!(" (the process could not be stopped: {e})"))
        .unwrap_or_default();
    let reaped = child
        .wait()
        .err()
        .map(|e| format!(" (the process could not be collected: {e})"))
        .unwrap_or_default();
    format!("{killed}{reaped}")
}

#[cfg(test)]
mod tests {
    use super::*;

    const PYPI: &str = r#"{"releases":{
        "1.0":[{"upload_time":"2026-01-02T10:00:00","yanked":false},{"upload_time":"2026-01-01T09:00:00"}],
        "1.1":[{"upload_time":"2026-06-01T00:00:00","yanked":true}],
        "1.2":[{"upload_time":"2026-09-10T00:00:00","yanked":false}],
        "1.3":[],
        "1.4":[{"packagetype":"sdist"}],
        "2.0rc":[{"upload_time":"2026-12-16T01:02:03Z"}]
    }}"#;

    #[test]
    fn pypi_takes_the_earliest_unyanked_upload_and_drops_undated_releases() {
        let found = parse_index(Ecosystem::PyPi, PYPI).unwrap();
        let mut names: Vec<(String, String)> = found
            .iter()
            .map(|r| (r.version.clone(), r.published.to_string()))
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                ("1.0".to_string(), "2026-01-01".to_string()),
                ("1.2".to_string(), "2026-09-10".to_string()),
                ("2.0rc".to_string(), "2026-12-16".to_string()),
            ]
        );
    }

    #[test]
    fn pypi_errors_name_the_broken_part() {
        assert!(parse_index(Ecosystem::PyPi, "{}")
            .unwrap_err()
            .contains("releases"));
        assert!(parse_index(Ecosystem::PyPi, r#"{"releases":{"1":5}}"#)
            .unwrap_err()
            .contains("not a list"));
        let bad = r#"{"releases":{"1":[{"upload_time":"soon"}]}}"#;
        assert!(parse_index(Ecosystem::PyPi, bad)
            .unwrap_err()
            .contains("\"1\""));
    }

    const CRATES: &str = r#"{"versions":[
        {"num":"0.23.46","created_at":"2026-09-01T00:00:00Z","yanked":false},
        {"num":"0.23.47","created_at":"2026-12-01T00:00:00Z","yanked":true},
        {"num":"0.23.48","yanked":false},
        {"created_at":"2026-12-01T00:00:00Z"}
    ]}"#;

    #[test]
    fn crates_skips_yanked_and_undated_versions() {
        let found = parse_index(Ecosystem::Crates, CRATES).unwrap();
        assert_eq!(
            found,
            vec![Release {
                version: "0.23.46".into(),
                published: Day::parse("2026-09-01").unwrap()
            }]
        );
        assert!(parse_index(Ecosystem::Crates, "{}")
            .unwrap_err()
            .contains("versions"));
        let bad = r#"{"versions":[{"num":"1","created_at":"nope"}]}"#;
        assert!(parse_index(Ecosystem::Crates, bad)
            .unwrap_err()
            .contains("crate version"));
    }

    const NPM: &str = r#"{"time":{"created":"2020-01-01T00:00:00Z","modified":"2026-12-01T00:00:00Z","1.0.0":"2026-03-04T05:06:07.890Z"}}"#;

    #[test]
    fn npm_reads_the_time_map_and_skips_its_bookkeeping_keys() {
        let found = parse_index(Ecosystem::Npm, NPM).unwrap();
        assert_eq!(
            found,
            vec![Release {
                version: "1.0.0".into(),
                published: Day::parse("2026-03-04").unwrap()
            }]
        );
        assert!(parse_index(Ecosystem::Npm, "{}")
            .unwrap_err()
            .contains("time"));
        assert!(parse_index(Ecosystem::Npm, r#"{"time":{"1":5}}"#)
            .unwrap_err()
            .contains("not a string"));
        assert!(parse_index(Ecosystem::Npm, r#"{"time":{"1":"x"}}"#)
            .unwrap_err()
            .contains("npm version"));
    }

    #[test]
    fn an_unreadable_index_response_is_refused() {
        assert!(parse_index(Ecosystem::Npm, "<html>")
            .unwrap_err()
            .contains("not readable"));
    }

    #[test]
    fn index_urls_use_the_public_endpoints_and_encode_scopes() {
        assert_eq!(
            index_url(Ecosystem::PyPi, "setuptools-rust"),
            "https://pypi.org/pypi/setuptools-rust/json"
        );
        assert_eq!(
            index_url(Ecosystem::Crates, "rustls"),
            "https://crates.io/api/v1/crates/rustls"
        );
        assert_eq!(
            index_url(Ecosystem::Npm, "@scope/pkg"),
            "https://registry.npmjs.org/@scope%2fpkg"
        );
        assert_eq!(
            index_url(Ecosystem::Npm, "left-pad"),
            "https://registry.npmjs.org/left-pad"
        );
    }

    #[test]
    fn curl_is_bounded_and_secure_and_gets_the_url_last() {
        let args = curl_args("https://example.test/x");
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--max-time" && w[1] == "30"));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--max-filesize" && w[1] == FETCH_MAX_BYTES.to_string()));
        assert!(args
            .windows(2)
            .any(|w| w[0] == "--proto" && w[1] == "=https"));
        assert!(args.iter().any(|a| a == "--fail"));
        assert_eq!(
            args.last().map(String::as_str),
            Some("https://example.test/x")
        );
    }

    #[test]
    fn a_missing_program_is_reported_by_name() {
        let err = capture(OsStr::new("/definitely/not/a/program"), &[], 10).unwrap_err();
        assert!(err.contains("could not start"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn fetch_runs_curl_with_the_arguments_and_returns_its_output() {
        let text = fetch(OsStr::new("/bin/echo"), Ecosystem::Crates, "rustls").unwrap();
        assert!(
            text.contains("https://crates.io/api/v1/crates/rustls"),
            "{text}"
        );
        assert!(text.contains("--max-time"), "{text}");
    }

    #[cfg(unix)]
    #[test]
    fn capture_returns_what_the_child_wrote() {
        assert_eq!(
            capture(OsStr::new("/bin/echo"), &["hi".to_string()], 100).unwrap(),
            b"hi\n"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_non_zero_exit_carries_the_stderr_it_wrote() {
        let err = capture(
            OsStr::new("/bin/ls"),
            &["/definitely/not/here".to_string()],
            100,
        )
        .unwrap_err();
        assert!(err.contains("exited with"), "{err}");
        assert!(err.contains("definitely"), "stderr was not carried: {err}");
    }

    #[cfg(unix)]
    #[test]
    fn an_endless_child_is_stopped_at_the_size_cap() {
        let err = capture(OsStr::new("/usr/bin/yes"), &[], 1000).unwrap_err();
        assert!(err.contains("byte limit"), "{err}");
    }

    #[test]
    fn read_capped_admits_exactly_the_limit() {
        let mut exact: &[u8] = b"12345";
        assert_eq!(read_capped(&mut exact, 5).unwrap(), b"12345");
        let mut over: &[u8] = b"123456";
        assert!(read_capped(&mut over, 5)
            .unwrap_err()
            .contains("byte limit"));
    }

    #[test]
    fn a_failing_reader_is_reported_not_swallowed() {
        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("disk gone"))
            }
        }
        let err = read_capped(&mut Broken, 5).unwrap_err();
        assert!(err.contains("disk gone"), "{err}");
    }
}
