// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Holds: a release that failed a check is set aside so the others can still ship.
//!
//! A hold lasts until a newer release clears the cooldown (then the newer one is what the job
//! plans next, and the old hold has nothing left to block) or until 90 days have passed. The 90
//! days match the stale window `vendor/pins.json` uses, so a hold cannot hide a fix forever.

use std::io::ErrorKind;
use std::path::Path;

use super::dates::Day;
use super::json::{self, Value};

/// The file format tag. A file with any other tag is refused, not read on a best guess.
pub const SCHEMA: &str = "senbonzakura-fast-mover-holds/1";
/// Days a hold lasts before it lapses on its own.
pub const HOLD_DAYS: i64 = 90;
/// Largest holds file read. A few entries is the normal size.
const HOLDS_MAX_BYTES: u64 = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hold {
    /// The candidate's label, as in `fast-movers.toml`.
    pub name: String,
    /// The version that failed.
    pub version: String,
    /// The step that failed, such as `cpu-tests`.
    pub step: String,
    pub held_on: Day,
}

/// The holds in a file, or none when the file does not exist yet.
pub fn load(path: &Path) -> Result<Vec<Hold>, String> {
    match super::read_text(path, HOLDS_MAX_BYTES) {
        Ok(text) => parse(&text).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("could not read {}: {e}", path.display())),
    }
}

/// Reads the holds document. Every entry must have exactly the four known keys.
pub fn parse(text: &str) -> Result<Vec<Hold>, String> {
    let doc = json::parse(text)?;
    match doc.get("schema").and_then(Value::as_str) {
        Some(SCHEMA) => {}
        other => return Err(format!("schema is {other:?}, expected {SCHEMA:?}")),
    }
    let entries = doc
        .get("holds")
        .and_then(Value::as_array)
        .ok_or("the holds document has no \"holds\" list")?;
    let mut out: Vec<Hold> = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let hold = hold_from(entry).map_err(|e| format!("holds[{index}]: {e}"))?;
        if out
            .iter()
            .any(|h| h.name == hold.name && h.version == hold.version)
        {
            return Err(format!(
                "holds[{index}]: {} {} is held twice",
                hold.name, hold.version
            ));
        }
        out.push(hold);
    }
    Ok(out)
}

const HOLD_KEYS: [&str; 4] = ["name", "version", "step", "held_on"];

fn hold_from(entry: &Value) -> Result<Hold, String> {
    let pairs = entry.as_object().ok_or("is not an object")?;
    if let Some((key, _)) = pairs.iter().find(|(k, _)| !HOLD_KEYS.contains(&k.as_str())) {
        return Err(format!("has an unknown key {key:?}"));
    }
    let text = |key: &str| -> Result<String, String> {
        entry
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("has no string {key:?}"))
    };
    let held_on = Day::parse(&text("held_on")?).map_err(|e| format!("held_on: {e}"))?;
    Ok(Hold {
        name: text("name")?,
        version: text("version")?,
        step: text("step")?,
        held_on,
    })
}

/// Adds a hold unless one already covers the same package and version. An existing hold keeps its
/// step and its date, so re-running the job does not move a hold forward.
pub fn upsert(holds: &mut Vec<Hold>, hold: Hold) -> bool {
    if holds
        .iter()
        .any(|h| h.name == hold.name && h.version == hold.version)
    {
        return false;
    }
    holds.push(hold);
    true
}

/// The file text for `holds`, sorted by name and then version, so the same holds always write the
/// same bytes.
pub fn render(holds: &[Hold]) -> String {
    let mut sorted: Vec<&Hold> = holds.iter().collect();
    sorted.sort_by(|a, b| (&a.name, &a.version).cmp(&(&b.name, &b.version)));
    let mut out = format!("{{\n  \"schema\": {},\n  \"holds\": [", json_string(SCHEMA));
    for (index, hold) in sorted.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "\n    {{\"name\": {}, \"version\": {}, \"step\": {}, \"held_on\": {}}}",
            json_string(&hold.name),
            json_string(&hold.version),
            json_string(&hold.step),
            json_string(&hold.held_on.to_string()),
        ));
    }
    if !sorted.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("]\n}\n");
    out
}

fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Whether the hold still blocks `best_version`, the version the job would otherwise bump to.
pub fn is_active(hold: &Hold, best_version: &str, today: Day) -> bool {
    best_version == hold.version && today.days_since(hold.held_on) < HOLD_DAYS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hold(version: &str, on: &str) -> Hold {
        Hold {
            name: "rustls".into(),
            version: version.into(),
            step: "cpu-tests".into(),
            held_on: Day::parse(on).unwrap(),
        }
    }

    const GOOD: &str = r#"{"schema":"senbonzakura-fast-mover-holds/1","holds":[
        {"name":"rustls","version":"0.23.47","step":"cpu-tests","held_on":"2026-12-10"}
    ]}"#;

    fn entry(name: &str, version: &str, on: &str) -> Hold {
        Hold {
            name: name.to_string(),
            version: version.to_string(),
            step: "cpu-tests".to_string(),
            held_on: Day::parse(on).unwrap(),
        }
    }

    #[test]
    fn what_is_written_reads_back_unchanged_and_in_a_fixed_order() {
        let mut torch = entry("torch", "2.15.0", "2026-12-17");
        torch.step = "reserved: another change owns this upgrade\n".to_string();
        let mut holds = vec![torch];
        holds.push(entry("rustls", "0.23.48", "2026-12-17"));
        let text = render(&holds);
        let back = parse(&text).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].name, "rustls", "{text}");
        assert_eq!(
            back[1].step, "reserved: another change owns this upgrade\n",
            "{text}"
        );
        assert_eq!(render(&back), text, "rendering is stable");
        assert_eq!(
            render(&[]),
            "{\n  \"schema\": \"senbonzakura-fast-mover-holds/1\",\n  \"holds\": []\n}\n"
        );
    }

    #[test]
    fn an_existing_hold_is_kept_and_a_new_one_is_added() {
        let mut holds = vec![entry("rustls", "0.23.48", "2026-12-10")];
        assert!(!upsert(
            &mut holds,
            entry("rustls", "0.23.48", "2026-12-17")
        ));
        assert_eq!(holds[0].held_on.to_string(), "2026-12-10");
        assert!(upsert(&mut holds, entry("rustls", "0.23.49", "2026-12-17")));
        assert_eq!(holds.len(), 2);
    }

    #[test]
    fn a_good_document_reads() {
        assert_eq!(parse(GOOD).unwrap(), vec![hold("0.23.47", "2026-12-10")]);
        assert_eq!(
            parse(r#"{"schema":"senbonzakura-fast-mover-holds/1","holds":[]}"#).unwrap(),
            Vec::new()
        );
    }

    #[test]
    fn a_wrong_or_missing_schema_is_refused() {
        assert!(parse(r#"{"holds":[]}"#)
            .unwrap_err()
            .contains("schema is None"));
        assert!(parse(r#"{"schema":"other/1","holds":[]}"#)
            .unwrap_err()
            .contains("expected"));
    }

    #[test]
    fn a_missing_holds_list_is_refused() {
        assert!(parse(r#"{"schema":"senbonzakura-fast-mover-holds/1"}"#)
            .unwrap_err()
            .contains("no \"holds\""));
    }

    #[test]
    fn each_entry_must_be_exactly_the_known_shape() {
        let prefix = r#"{"schema":"senbonzakura-fast-mover-holds/1","holds":["#;
        let cases = [
            r#"{"name":"a","version":"1","step":"s"}"#,
            r#"{"name":"a","version":"1","step":"s","held_on":"2026-12-10","extra":1}"#,
            r#"{"name":"a","version":1,"step":"s","held_on":"2026-12-10"}"#,
            r#"{"name":"a","version":"1","step":"s","held_on":"not a date"}"#,
            r#"5"#,
        ];
        for entry in cases {
            let text = format!("{prefix}{entry}]}}");
            assert!(parse(&text).is_err(), "{entry} should be refused");
        }
    }

    #[test]
    fn the_same_version_held_twice_is_refused() {
        let text = GOOD.replace("]}", ",{\"name\":\"rustls\",\"version\":\"0.23.47\",\"step\":\"x\",\"held_on\":\"2026-12-11\"}]}");
        assert!(parse(&text).unwrap_err().contains("held twice"));
    }

    #[test]
    fn one_package_may_be_held_at_two_versions_and_two_packages_may_share_one() {
        let base = parse(GOOD).unwrap().len();
        let other_version = GOOD.replace(
            "]}",
            ",{\"name\":\"rustls\",\"version\":\"0.23.99\",\"step\":\"x\",\"held_on\":\"2026-12-11\"}]}",
        );
        assert_eq!(parse(&other_version).unwrap().len(), base + 1);
        let other_name = GOOD.replace(
            "]}",
            ",{\"name\":\"zz-other\",\"version\":\"0.23.47\",\"step\":\"x\",\"held_on\":\"2026-12-11\"}]}",
        );
        assert_eq!(parse(&other_name).unwrap().len(), base + 1);
    }

    #[test]
    fn a_hold_lapses_on_the_ninetieth_day() {
        let h = hold("0.23.47", "2026-09-01");
        assert!(
            is_active(&h, "0.23.47", Day::parse("2026-11-29").unwrap()),
            "day 89 is still held"
        );
        assert!(
            !is_active(&h, "0.23.47", Day::parse("2026-11-30").unwrap()),
            "day 90 has lapsed"
        );
    }

    #[test]
    fn a_newer_best_release_lifts_the_hold() {
        let h = hold("0.23.47", "2026-12-10");
        assert!(!is_active(&h, "0.23.48", Day::parse("2026-12-17").unwrap()));
        assert!(is_active(&h, "0.23.47", Day::parse("2026-12-17").unwrap()));
    }

    #[test]
    fn a_missing_file_is_no_holds_and_an_unreadable_one_is_an_error() {
        let missing = std::env::temp_dir().join("sbz-xtask-no-holds-file-for-a-test.json");
        assert_eq!(load(&missing), Ok(Vec::new()));
        let dir = super::super::guard::testutil::scratch_dir("holds-dir");
        let err = load(&dir).unwrap_err();
        std::fs::remove_dir_all(&dir).expect("clean up the scratch directory");
        assert!(err.contains("could not read"), "{err}");
    }
}
