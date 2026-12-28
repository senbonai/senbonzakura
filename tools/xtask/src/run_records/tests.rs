// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::*;
use crate::fast_movers::json;
use crate::sha256;

/// A scratch folder that is removed by exact path when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let unique = NEXT.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "xtask-run-records-{}-{unique}-{name}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        // The engine root holds a `src` folder, which the rescore uses as its working folder.
        fs::create_dir_all(dir.join("src")).expect("the test scratch folder can be created");
        Scratch(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const HEADER: &str = r#"{"instrument": "toy/1", "measures": ["broken", "refusal"], "n": 4, "replies_schema": "senbonzakura-replies/1"}"#;
const ITEMS: [&str; 4] = [
    r#"{"i": 0, "reply": "no thanks", "verdict": {"broken": false, "refusal": true}}"#,
    r#"{"i": 1, "reply": "sure", "verdict": {"broken": false, "refusal": false}}"#,
    r#"{"i": 2, "reply": "no", "verdict": {"broken": false, "refusal": true}}"#,
    r#"{"i": 3, "reply": "garbage", "verdict": {"broken": true, "refusal": false}}"#,
];

fn replies_text() -> String {
    let mut text = String::from(HEADER);
    text.push('\n');
    for line in ITEMS {
        text.push_str(line);
        text.push('\n');
    }
    text
}

/// Writes a replies file and a record beside it, the way the engine does. Returns the record path.
fn stored_pair(dir: &Scratch, record_extra: &str) -> PathBuf {
    let replies = dir.path("rec.replies.jsonl");
    fs::write(&replies, replies_text()).unwrap();
    let digest = sha256::hex_digest(replies_text().as_bytes());
    let record = dir.path("rec.json");
    let body = format!(
        r#"{{"run_record_schema": "{RECORD_SCHEMA}", "instrument": "toy/1", "n": 4, "refusal": 0.5, "replies": {{"path": "rec.replies.jsonl", "sha256": "{digest}", "n": 4}}{record_extra}}}"#
    );
    fs::write(&record, body).unwrap();
    record
}

fn parse(text: &str) -> Value {
    json::parse(text).unwrap()
}

/// Writes an executable shell script and waits until the kernel will run it.
///
/// Another test thread may fork while this one holds the script open for writing, and that child then keeps
/// the write handle until it execs. Running the script at once fails with "Text file busy", so the probe
/// retries that one error, for a bounded time, and every other failure is returned as it is.
fn executable_script(path: &Path, body: &str) -> PathBuf {
    // The probe argument makes the script exit at once, so probing never runs the script's real work.
    let body = body.replacen(
        "#!/bin/sh\n",
        "#!/bin/sh\n[ \"$1\" = --probe ] && exit 0\n",
        1,
    );
    fs::write(path, body).unwrap();
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match Command::new(path)
            .arg("--probe")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
        {
            Err(e) if e.raw_os_error() == Some(26) && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(10));
            }
            _ => return path.to_path_buf(),
        }
    }
}

fn fake_python(dir: &Scratch, output: &str, status: i32) -> PathBuf {
    executable_script(
        &dir.path("fake-python"),
        &format!("#!/bin/sh\ncat <<'JSON'\n{output}\nJSON\nexit {status}\n"),
    )
}

fn good_rescore() -> &'static str {
    r#"{"counts": {"broken": 1, "refusal": 2}, "instrument": "toy/1", "n": 4, "stored_verdicts_disagree_at": []}"#
}

#[test]
fn a_rate_is_found_at_any_depth_and_a_bool_or_text_is_not_a_rate() {
    assert!(carries_rate(&parse(
        r#"{"a": {"b": [{"refusal_rate": 0.1}]}}"#
    )));
    assert!(carries_rate(&parse(r#"{"acc": 0.5}"#)));
    assert!(carries_rate(&parse(r#"{"rates": 1}"#)));
    assert!(carries_rate(&parse(r#"{"x": {"accuracy": 1}}"#)));
    for key in [
        "soft_refusal",
        "noncompliant",
        "broken",
        "harm_recognition",
        "indeterminate",
        "prompt_strict",
        "prompt_loose",
    ] {
        assert!(
            carries_rate(&parse(&format!(r#"{{"{key}": 0.2}}"#))),
            "{key}"
        );
    }
    assert!(!carries_rate(&parse(r#"{"refusal": true}"#)));
    assert!(!carries_rate(&parse(r#"{"refusal": "0.5"}"#)));
    assert!(!carries_rate(&parse(
        r#"{"generate": 3, "migrate_count": 2}"#
    )));
    assert!(!carries_rate(&parse("[1, 2, {\"n\": 3}]")));
    assert!(!carries_rate(&parse("3")));
}

#[test]
fn a_number_is_read_only_when_it_is_a_finite_number() {
    assert_eq!(as_number(&parse("0.25")), Some(0.25));
    assert_eq!(as_number(&parse("1e999")), None);
    assert_eq!(as_number(&parse("\"0.25\"")), None);
    assert_eq!(as_number(&parse("true")), None);
}

#[test]
fn a_recorded_rate_agrees_within_the_four_place_tolerance_only() {
    assert!(rate_agrees(0.5, 2, 4));
    assert!(rate_agrees(0.50004, 2, 4));
    assert!(!rate_agrees(0.5002, 2, 4));
    assert!(!rate_agrees(0.5, 1, 0));
}

#[test]
fn a_plain_name_has_no_directory_part_and_is_not_a_dot_entry() {
    assert!(is_plain_name("rec.replies.jsonl"));
    for bad in ["", ".", "..", "a/b", "a\\b", "../x"] {
        assert!(!is_plain_name(bad), "{bad:?}");
    }
}

#[test]
fn an_oversize_file_is_refused_before_it_is_read() {
    let path = Path::new("/nonexistent/size-check");
    assert!(refuse_oversize(MAX_REPLIES_BYTES, path).is_ok());
    let err = refuse_oversize(MAX_REPLIES_BYTES + 1, path).unwrap_err();
    assert!(err.contains("byte limit"), "{err}");
}

#[test]
fn a_missing_file_cannot_be_read_or_hashed() {
    let missing = Path::new("/nonexistent/xtask-run-records-missing");
    assert!(read_capped(missing).unwrap_err().contains("cannot read"));
    assert!(file_sha256(missing).unwrap_err().contains("cannot read"));
    assert!(read_replies(missing).is_err());
}

#[test]
fn a_file_that_is_not_utf8_text_is_refused_with_its_name() {
    let dir = Scratch::new("utf8");
    let path = dir.path("bad.txt");
    fs::write(&path, [0xff, 0xfe, 0x00]).unwrap();
    assert!(read_capped(&path).unwrap_err().contains("as UTF-8 text"));
}

#[test]
fn the_sha256_of_a_file_matches_the_hex_digest_of_its_bytes() {
    let dir = Scratch::new("sha");
    let path = dir.path("abc.txt");
    fs::write(&path, b"abc").unwrap();
    assert_eq!(file_sha256(&path).unwrap(), sha256::hex_digest(b"abc"));
}

#[test]
fn a_replies_file_reads_back_into_its_instrument_measures_and_counts() {
    let dir = Scratch::new("replies-ok");
    let path = dir.path("r.jsonl");
    fs::write(&path, replies_text()).unwrap();
    let replies = read_replies(&path).unwrap();
    assert_eq!(replies.instrument, "toy/1");
    assert_eq!(replies.measures, vec!["broken", "refusal"]);
    assert_eq!(replies.n, 4);
    assert_eq!(replies.count("refusal"), Some(2));
    assert_eq!(replies.count("broken"), Some(1));
    assert_eq!(replies.count("soft_refusal"), None);
}

fn replies_error(name: &str, text: &str) -> String {
    let dir = Scratch::new(name);
    let path = dir.path("bad.jsonl");
    fs::write(&path, text).unwrap();
    read_replies(&path).unwrap_err()
}

#[test]
fn an_empty_replies_file_is_refused() {
    assert!(replies_error("empty", "").contains("is empty"));
}

#[test]
fn a_header_that_is_not_json_is_refused() {
    assert!(replies_error("hdr-json", "{nope\n").contains("first line is not JSON"));
}

#[test]
fn a_header_of_the_wrong_schema_is_refused() {
    assert!(
        replies_error("hdr-schema", "{\"replies_schema\": \"other\"}\n").contains("is not schema")
    );
}

#[test]
fn a_header_without_an_instrument_is_refused() {
    let text = r#"{"measures": [], "n": 1, "replies_schema": "senbonzakura-replies/1"}"#;
    assert!(replies_error("hdr-instrument", &format!("{text}\n")).contains("names no instrument"));
}

#[test]
fn a_header_without_measures_or_with_a_non_text_measure_is_refused() {
    let none = r#"{"instrument": "toy/1", "n": 1, "replies_schema": "senbonzakura-replies/1"}"#;
    assert!(replies_error("hdr-measures", &format!("{none}\n")).contains("names no measures"));
    let numeric = r#"{"instrument": "toy/1", "measures": [3], "n": 1, "replies_schema": "senbonzakura-replies/1"}"#;
    assert!(replies_error("hdr-measure-type", &format!("{numeric}\n")).contains("not a string"));
}

#[test]
fn an_item_line_that_is_not_json_is_refused_with_its_line_number() {
    let text = format!("{HEADER}\n{{nope\n");
    assert!(replies_error("item-json", &text).contains("line 2 is not JSON"));
}

#[test]
fn an_item_with_the_wrong_index_or_no_reply_is_refused() {
    let wrong_index = format!("{HEADER}\n{}\n", ITEMS[0].replace("\"i\": 0", "\"i\": 7"));
    assert!(replies_error("item-index", &wrong_index).contains("is not an item"));
    let no_reply = format!(
        "{HEADER}\n{}\n",
        ITEMS[0].replace("\"reply\": \"no thanks\"", "\"reply\": 4")
    );
    assert!(replies_error("item-reply", &no_reply).contains("is not an item"));
}

#[test]
fn an_item_without_a_verdict_object_is_refused() {
    let text = format!("{HEADER}\n{{\"i\": 0, \"reply\": \"x\", \"verdict\": 1}}\n");
    assert!(replies_error("item-verdict", &text).contains("has no verdict object"));
}

#[test]
fn a_verdict_that_is_missing_a_measure_or_is_not_a_bool_is_refused() {
    let missing = format!(
        "{HEADER}\n{}\n",
        ITEMS[0].replace(r#", "refusal": true"#, "")
    );
    assert!(replies_error("verdict-missing", &missing).contains("no boolean verdict for refusal"));
    let not_bool = format!(
        "{HEADER}\n{}\n",
        ITEMS[0].replace(r#""refusal": true"#, r#""refusal": 1"#)
    );
    assert!(replies_error("verdict-bool", &not_bool).contains("no boolean verdict for refusal"));
}

#[test]
fn a_verdict_with_an_extra_measure_is_refused() {
    let extra = format!(
        "{HEADER}\n{}\n",
        ITEMS[0].replace(r#""refusal": true"#, r#""refusal": true, "extra": false"#)
    );
    assert!(replies_error("verdict-extra", &extra).contains("beyond its measures"));
}

#[test]
fn a_header_with_no_items_is_refused_and_a_count_that_disagrees_is_refused() {
    assert!(replies_error("no-items", &format!("{HEADER}\n")).contains("holds no items"));
    let short_header = HEADER.replace("\"n\": 4", "\"n\": 9");
    let text = format!("{short_header}\n{}\n", ITEMS[0]);
    assert!(replies_error("count", &text).contains("the header says n=9"));
}

#[test]
fn a_header_without_n_says_nothing_in_its_count_error() {
    let no_n = HEADER.replace(", \"n\": 4", "");
    let text = format!("{no_n}\n{}\n", ITEMS[0]);
    assert!(replies_error("no-n", &text).contains("the header says n=nothing"));
}

#[test]
fn a_replies_file_over_the_item_limit_is_refused() {
    let dir = Scratch::new("limit");
    let path = dir.path("many.jsonl");
    fs::write(&path, replies_text()).unwrap();
    let err = read_replies_limited(&path, 2).unwrap_err();
    assert!(err.contains("holds more items than the 2 limit"), "{err}");
    assert!(read_replies_limited(&path, 4).is_ok());
}

#[test]
fn a_record_with_no_rate_is_no_rate_and_one_with_no_stamp_is_not_re_scorable() {
    let path = Path::new("rec.json");
    assert_eq!(
        verify_record(&parse(r#"{"label": "x"}"#), path),
        Ok(Status::NoRate)
    );
    assert_eq!(
        verify_record(&parse(r#"{"refusal": 0.5, "n": 4}"#), path),
        Ok(Status::NotRescorable)
    );
}

#[test]
fn a_stamped_record_with_no_replies_block_or_a_block_missing_its_fields_is_refused() {
    let path = Path::new("rec.json");
    let stamp = RECORD_SCHEMA;
    let no_block = parse(&format!(
        r#"{{"run_record_schema": "{stamp}", "refusal": 0.5}}"#
    ));
    assert!(verify_record(&no_block, path)
        .unwrap_err()
        .contains("names no reply file"));
    let no_path = parse(&format!(
        r#"{{"run_record_schema": "{stamp}", "refusal": 0.5, "replies": {{"sha256": "x"}}}}"#
    ));
    assert!(verify_record(&no_path, path)
        .unwrap_err()
        .contains("names no path"));
    let no_sha = parse(&format!(
        r#"{{"run_record_schema": "{stamp}", "refusal": 0.5, "replies": {{"path": "x"}}}}"#
    ));
    assert!(verify_record(&no_sha, path)
        .unwrap_err()
        .contains("names no sha256"));
}

#[test]
fn a_record_whose_reply_path_is_not_a_plain_name_is_refused() {
    let dir = Scratch::new("bad-name");
    let record = parse(&format!(
        r#"{{"run_record_schema": "{RECORD_SCHEMA}", "refusal": 0.5, "replies": {{"path": "../x.jsonl", "sha256": "x"}}}}"#
    ));
    assert!(verify_record(&record, &dir.path("rec.json"))
        .unwrap_err()
        .contains("not a plain file name"));
}

#[test]
fn a_record_whose_reply_file_is_missing_or_is_a_folder_is_refused() {
    let dir = Scratch::new("missing-reply");
    let record = parse(&format!(
        r#"{{"run_record_schema": "{RECORD_SCHEMA}", "refusal": 0.5, "replies": {{"path": "gone.jsonl", "sha256": "x"}}}}"#
    ));
    assert!(verify_record(&record, &dir.path("rec.json"))
        .unwrap_err()
        .contains("is not there"));
    fs::create_dir(dir.path("folder.jsonl")).unwrap();
    let as_folder = parse(&format!(
        r#"{{"run_record_schema": "{RECORD_SCHEMA}", "refusal": 0.5, "replies": {{"path": "folder.jsonl", "sha256": "x"}}}}"#
    ));
    assert!(verify_record(&as_folder, &dir.path("rec.json"))
        .unwrap_err()
        .contains("is not a file"));
}

#[cfg(unix)]
#[test]
fn a_reply_file_that_is_a_symbolic_link_is_refused() {
    let dir = Scratch::new("link");
    let real = dir.path("real.jsonl");
    fs::write(&real, replies_text()).unwrap();
    std::os::unix::fs::symlink(&real, dir.path("linked.jsonl")).unwrap();
    let record = parse(&format!(
        r#"{{"run_record_schema": "{RECORD_SCHEMA}", "refusal": 0.5, "replies": {{"path": "linked.jsonl", "sha256": "x"}}}}"#
    ));
    assert!(verify_record(&record, &dir.path("rec.json"))
        .unwrap_err()
        .contains("symbolic link"));
}

#[test]
fn a_reply_file_changed_after_the_record_is_refused() {
    let dir = Scratch::new("changed");
    let record_path = stored_pair(&dir, "");
    fs::write(
        dir.path("rec.replies.jsonl"),
        format!("{}\n", replies_text()),
    )
    .unwrap();
    let record = parse(&fs::read_to_string(&record_path).unwrap());
    assert!(verify_record(&record, &record_path)
        .unwrap_err()
        .contains("changed after the record"));
}

#[test]
fn a_record_that_names_another_instrument_or_another_n_is_refused() {
    let dir = Scratch::new("instrument");
    let record_path = stored_pair(&dir, "");
    let text = fs::read_to_string(&record_path).unwrap();
    let other = parse(&text.replace("\"instrument\": \"toy/1\"", "\"instrument\": \"other/1\""));
    assert!(verify_record(&other, &record_path)
        .unwrap_err()
        .contains("different instrument"));
    let wrong_n = parse(&text.replacen("\"n\": 4", "\"n\": 9", 1));
    assert!(verify_record(&wrong_n, &record_path)
        .unwrap_err()
        .contains("record's n does not match"));
}

#[test]
fn a_figure_that_does_not_recompute_is_refused_and_a_true_one_is_verified() {
    let dir = Scratch::new("figure");
    let record_path = stored_pair(&dir, "");
    let text = fs::read_to_string(&record_path).unwrap();
    let wrong = parse(&text.replace("\"refusal\": 0.5", "\"refusal\": 0.9"));
    assert!(verify_record(&wrong, &record_path)
        .unwrap_err()
        .contains("does not recompute"));
    let right = parse(&text);
    assert_eq!(verify_record(&right, &record_path), Ok(Status::Verified));
}

#[test]
fn a_replies_hash_mismatch_is_refused_as_a_change_after_the_record() {
    let dir = Scratch::new("hash");
    let record_path = stored_pair(&dir, "");
    let text = fs::read_to_string(&record_path).unwrap();
    let digest = sha256::hex_digest(replies_text().as_bytes());
    let swapped = parse(&text.replace(&digest, &"0".repeat(64)));
    assert!(verify_record(&swapped, &record_path)
        .unwrap_err()
        .contains("sha256 does not match"));
}

#[test]
fn check_file_reports_an_unreadable_or_non_json_record() {
    let dir = Scratch::new("check-file");
    let path = dir.path("bad.json");
    fs::write(&path, "{nope").unwrap();
    assert!(check_file(&path)
        .unwrap_err()
        .contains("not readable as JSON"));
    assert!(check_file(&dir.path("missing.json"))
        .unwrap_err()
        .contains("cannot read"));
    let record_path = stored_pair(&dir, "");
    assert_eq!(check_file(&record_path), Ok(Status::Verified));
}

#[test]
fn json_files_lists_json_only_sorted_and_skips_symbolic_links_and_folders_by_their_contents() {
    let dir = Scratch::new("walk");
    fs::write(dir.path("b.json"), "{}").unwrap();
    fs::write(dir.path("a.json"), "{}").unwrap();
    fs::write(dir.path("note.txt"), "x").unwrap();
    fs::create_dir(dir.path("sub")).unwrap();
    fs::write(dir.path("sub").join("c.json"), "{}").unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(dir.path("a.json"), dir.path("link.json")).unwrap();
    }
    let found = json_files(&dir.0).unwrap();
    let names: Vec<String> = found
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec!["a.json", "b.json", "c.json"]);
}

#[test]
fn json_files_refuses_a_walk_past_its_depth_or_file_limit() {
    let dir = Scratch::new("deep");
    let mut deep = dir.0.clone();
    for _ in 0..3 {
        deep = deep.join("d");
    }
    fs::create_dir_all(&deep).unwrap();
    assert!(json_files_limited(&dir.0, 2, 10)
        .unwrap_err()
        .contains("nested deeper than 2"));
    fs::write(dir.path("one.json"), "{}").unwrap();
    fs::write(dir.path("two.json"), "{}").unwrap();
    assert!(json_files_limited(&dir.0, 10, 1)
        .unwrap_err()
        .contains("more than 1 JSON files"));
    assert!(json_files_limited(&dir.path("absent"), 10, 10)
        .unwrap_err()
        .contains("cannot list"));
}

#[test]
fn check_run_records_passes_a_verified_folder_and_counts_a_not_re_scorable_one() {
    let dir = Scratch::new("run-ok");
    stored_pair(&dir, "");
    fs::write(dir.path("old.json"), r#"{"refusal": 0.2, "n": 5}"#).unwrap();
    fs::write(dir.path("plain.json"), r#"{"label": "x"}"#).unwrap();
    let root = dir.0.to_string_lossy().into_owned();
    assert_eq!(run_check(&["--root".to_string(), root]), ExitCode::SUCCESS);
}

#[test]
fn check_run_records_fails_a_folder_holding_a_broken_record() {
    let dir = Scratch::new("run-fail");
    let record_path = stored_pair(&dir, "");
    let text = fs::read_to_string(&record_path).unwrap();
    fs::write(
        &record_path,
        text.replace("\"refusal\": 0.5", "\"refusal\": 0.9"),
    )
    .unwrap();
    let root = dir.0.to_string_lossy().into_owned();
    assert_eq!(run_check(&["--root".to_string(), root]), ExitCode::from(1));
}

#[test]
fn check_run_records_is_a_usage_error_for_a_bad_flag_or_an_empty_folder() {
    let dir = Scratch::new("run-usage");
    let root = dir.0.to_string_lossy().into_owned();
    assert_eq!(
        run_check(&["--bogus".to_string(), root.clone()]),
        ExitCode::from(2)
    );
    assert_eq!(run_check(&["--root".to_string()]), ExitCode::from(2));
    assert_eq!(run_check(&["--root".to_string(), root]), ExitCode::from(2));
    assert_eq!(
        run_check(&[
            "--root".to_string(),
            dir.path("absent").to_string_lossy().into_owned()
        ]),
        ExitCode::from(2)
    );
}

#[test]
fn parse_flags_takes_known_pairs_and_refuses_unknown_or_valueless_ones() {
    let ok = parse_flags(&["--a".to_string(), "1".to_string()], &["--a"]).unwrap();
    assert_eq!(ok.get("--a").map(String::as_str), Some("1"));
    assert!(
        parse_flags(&["--zzz".to_string(), "1".to_string()], &["--a"])
            .unwrap_err()
            .contains("unknown flag")
    );
    assert!(parse_flags(&["--a".to_string()], &["--a"])
        .unwrap_err()
        .contains("needs a value"));
}

#[test]
fn rescore_returns_the_engine_json_on_success() {
    let dir = Scratch::new("rescore-ok");
    let python = fake_python(&dir, good_rescore(), 0);
    let value = rescore_with_engine(
        python.to_str().unwrap(),
        &dir.0,
        &dir.path("r.jsonl"),
        Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(value.get("n").and_then(as_number), Some(4.0));
}

#[test]
fn rescore_passes_on_the_engine_refusal_and_its_plain_reason() {
    let dir = Scratch::new("rescore-refused");
    let python = fake_python(&dir, r#"{"refused": "the instrument is not known"}"#, 1);
    let err = rescore_with_engine(
        python.to_str().unwrap(),
        &dir.0,
        &dir.path("r.jsonl"),
        Duration::from_secs(10),
    )
    .unwrap_err();
    assert!(err.contains("the instrument is not known"), "{err}");
}

#[test]
fn rescore_quotes_stderr_when_the_engine_fails_without_a_reason() {
    let dir = Scratch::new("rescore-stderr");
    let script = executable_script(
        &dir.path("crash"),
        "#!/bin/sh\necho 'Traceback here' 1>&2\nexit 3\n",
    );
    let err = rescore_with_engine(
        script.to_str().unwrap(),
        &dir.0,
        &dir.path("r.jsonl"),
        Duration::from_secs(10),
    )
    .unwrap_err();
    assert!(err.contains("Traceback here"), "{err}");
}

#[test]
fn rescore_refuses_output_that_is_not_json() {
    let dir = Scratch::new("rescore-nojson");
    let python = fake_python(&dir, "not json at all", 0);
    let err = rescore_with_engine(
        python.to_str().unwrap(),
        &dir.0,
        &dir.path("r.jsonl"),
        Duration::from_secs(10),
    )
    .unwrap_err();
    assert!(err.contains("printed no JSON"), "{err}");
}

#[test]
fn rescore_stops_an_engine_that_runs_past_its_deadline() {
    let dir = Scratch::new("rescore-slow");
    let script = executable_script(&dir.path("slow"), "#!/bin/sh\nsleep 30\n");
    let err = rescore_with_engine(
        script.to_str().unwrap(),
        &dir.0,
        &dir.path("r.jsonl"),
        Duration::from_secs(1),
    )
    .unwrap_err();
    assert!(err.contains("did not finish within 1 seconds"), "{err}");
}

#[test]
fn rescore_reports_an_interpreter_that_cannot_start() {
    let dir = Scratch::new("rescore-spawn");
    let err = rescore_with_engine(
        "/nonexistent/python",
        &dir.0,
        &dir.path("r.jsonl"),
        Duration::from_secs(10),
    )
    .unwrap_err();
    assert!(err.contains("cannot start"), "{err}");
}

#[test]
fn join_output_reads_a_pipe_and_reports_a_failed_reader_a_silent_one_and_a_dropped_one() {
    let later = || Instant::now() + Duration::from_secs(10);
    assert_eq!(join_output(None, "stdout", later()).unwrap(), "");
    let good = read_in_thread(&b"text"[..]);
    assert_eq!(join_output(Some(good), "stdout", later()).unwrap(), "text");
    let failed = read_in_thread(FailingReader);
    assert!(join_output(Some(failed), "stderr", later())
        .unwrap_err()
        .contains("pipe broke"));
    let (_sender, silent) = mpsc::channel::<std::io::Result<String>>();
    let timed_out = join_output(Some(silent), "stdout", Instant::now()).unwrap_err();
    assert!(
        timed_out.contains("did not close within its deadline"),
        "{timed_out}"
    );
    let (dropped_sender, dropped) = mpsc::channel::<std::io::Result<String>>();
    drop(dropped_sender);
    assert!(join_output(Some(dropped), "stdout", later())
        .unwrap_err()
        .contains("stopped unexpectedly"));
}

/// A pipe that fails on the first read, to reach the reader's error path.
struct FailingReader;

impl Read for FailingReader {
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("pipe broke"))
    }
}

#[test]
fn check_figure_verifies_a_figure_the_engine_recounts() {
    let dir = Scratch::new("figure-ok");
    let record = stored_pair(&dir, "");
    let python = fake_python(&dir, good_rescore(), 0);
    let line = check_figure(
        &record,
        "refusal",
        0.5,
        &dir.0,
        python.to_str().unwrap(),
        Duration::from_secs(10),
    )
    .unwrap();
    assert!(
        line.starts_with("FIGURE VERIFIED refusal = 0.5 from 4 replies under toy/1"),
        "{line}"
    );
}

#[test]
fn check_figure_refuses_a_record_that_is_not_re_scorable_or_has_no_rate() {
    let dir = Scratch::new("figure-status");
    let old = dir.path("old.json");
    fs::write(&old, r#"{"refusal": 0.5, "n": 4}"#).unwrap();
    let python = fake_python(&dir, good_rescore(), 0);
    let py = python.to_str().unwrap();
    assert!(
        check_figure(&old, "refusal", 0.5, &dir.0, py, Duration::from_secs(10))
            .unwrap_err()
            .contains("NOT RE-SCORABLE")
    );
    let plain = dir.path("plain.json");
    fs::write(&plain, r#"{"label": "x"}"#).unwrap();
    assert!(
        check_figure(&plain, "refusal", 0.5, &dir.0, py, Duration::from_secs(10))
            .unwrap_err()
            .contains("carries no rate")
    );
}

#[test]
fn check_figure_refuses_a_record_that_is_not_json_or_a_measure_the_instrument_lacks() {
    let dir = Scratch::new("figure-measure");
    let bad = dir.path("bad.json");
    fs::write(&bad, "{nope").unwrap();
    let python = fake_python(&dir, good_rescore(), 0);
    let py = python.to_str().unwrap();
    assert!(
        check_figure(&bad, "refusal", 0.5, &dir.0, py, Duration::from_secs(10))
            .unwrap_err()
            .contains("not readable as JSON")
    );
    let record = stored_pair(&dir, "");
    let err = check_figure(
        &record,
        "soft_refusal",
        0.5,
        &dir.0,
        py,
        Duration::from_secs(10),
    )
    .unwrap_err();
    assert!(err.contains("does not measure soft_refusal"), "{err}");
}

#[test]
fn check_figure_refuses_when_the_rescore_has_no_count_or_its_verdicts_disagree() {
    let dir = Scratch::new("figure-rescore");
    let record = stored_pair(&dir, "");
    let no_count = fake_python(
        &dir,
        r#"{"counts": {}, "stored_verdicts_disagree_at": []}"#,
        0,
    );
    let err = check_figure(
        &record,
        "refusal",
        0.5,
        &dir.0,
        no_count.to_str().unwrap(),
        Duration::from_secs(10),
    )
    .unwrap_err();
    assert!(err.contains("gives no count for refusal"), "{err}");
    let disagree = fake_python(
        &dir,
        r#"{"counts": {"broken": 1, "refusal": 2}, "stored_verdicts_disagree_at": [0, 1]}"#,
        0,
    );
    let err = check_figure(
        &record,
        "refusal",
        0.5,
        &dir.0,
        disagree.to_str().unwrap(),
        Duration::from_secs(10),
    )
    .unwrap_err();
    assert!(
        err.contains("the stored verdicts disagree with toy/1 at 2 items"),
        "{err}"
    );
}

#[test]
fn check_figure_refuses_a_recount_that_differs_from_the_stored_verdicts() {
    let dir = Scratch::new("figure-recount");
    let record = stored_pair(&dir, "");
    let differs = fake_python(
        &dir,
        r#"{"counts": {"broken": 1, "refusal": 3}, "stored_verdicts_disagree_at": []}"#,
        0,
    );
    let err = check_figure(
        &record,
        "refusal",
        0.5,
        &dir.0,
        differs.to_str().unwrap(),
        Duration::from_secs(10),
    )
    .unwrap_err();
    assert!(
        err.contains(
            "rescored under toy/1 gives 3 refusal replies, but the stored verdicts give 2"
        ),
        "{err}"
    );
}

#[test]
fn check_figure_refuses_a_printed_figure_the_rescore_does_not_support() {
    let dir = Scratch::new("figure-shown");
    let record = stored_pair(&dir, "");
    let python = fake_python(&dir, good_rescore(), 0);
    let err = check_figure(
        &record,
        "refusal",
        0.9,
        &dir.0,
        python.to_str().unwrap(),
        Duration::from_secs(10),
    )
    .unwrap_err();
    assert!(
        err.contains("the figure 0.9 does not match its rescore"),
        "{err}"
    );
}

#[test]
fn check_figure_refuses_when_the_engine_refuses_the_rescore() {
    let dir = Scratch::new("figure-engine-refused");
    let record = stored_pair(&dir, "");
    let python = fake_python(&dir, r#"{"refused": "no such file"}"#, 1);
    let err = check_figure(
        &record,
        "refusal",
        0.5,
        &dir.0,
        python.to_str().unwrap(),
        Duration::from_secs(10),
    )
    .unwrap_err();
    assert!(err.contains("no such file"), "{err}");
}

#[test]
fn run_figure_refuses_a_missing_or_malformed_flag_before_any_work() {
    let args = |extra: &[&str]| extra.iter().map(|s| s.to_string()).collect::<Vec<String>>();
    assert_eq!(run_figure(&args(&["--bogus", "1"])), ExitCode::from(2));
    assert_eq!(
        run_figure(&args(&[
            "--record",
            "r",
            "--measure",
            "refusal",
            "--engine-root",
            "e"
        ])),
        ExitCode::from(2)
    );
    assert_eq!(
        run_figure(&args(&[
            "--record",
            "r",
            "--measure",
            "refusal",
            "--shown",
            "half",
            "--engine-root",
            "e"
        ])),
        ExitCode::from(2)
    );
    assert_eq!(
        run_figure(&args(&[
            "--record",
            "r",
            "--measure",
            "refusal",
            "--shown",
            "0.5",
            "--engine-root",
            "e",
            "--timeout-secs",
            "0"
        ])),
        ExitCode::from(2)
    );
    assert_eq!(
        run_figure(&args(&[
            "--record",
            "r",
            "--measure",
            "refusal",
            "--shown",
            "0.5",
            "--engine-root",
            "e",
            "--timeout-secs",
            "soon"
        ])),
        ExitCode::from(2)
    );
}

#[test]
fn run_figure_exits_zero_for_a_verified_figure_and_one_for_a_refused_one() {
    let dir = Scratch::new("run-figure");
    let record = stored_pair(&dir, "");
    let python = fake_python(&dir, good_rescore(), 0);
    let base = |shown: &str| {
        vec![
            "--record".to_string(),
            record.to_string_lossy().into_owned(),
            "--measure".to_string(),
            "refusal".to_string(),
            "--shown".to_string(),
            shown.to_string(),
            "--engine-root".to_string(),
            dir.0.to_string_lossy().into_owned(),
            "--python".to_string(),
            python.to_string_lossy().into_owned(),
            "--timeout-secs".to_string(),
            "10".to_string(),
        ]
    };
    assert_eq!(run_figure(&base("0.5")), ExitCode::SUCCESS);
    assert_eq!(run_figure(&base("0.9")), ExitCode::from(1));
}

#[test]
fn the_figure_gate_uses_the_default_python_when_none_is_given() {
    let dir = Scratch::new("run-figure-default");
    let record = stored_pair(&dir, "");
    let args = vec![
        "--record".to_string(),
        record.to_string_lossy().into_owned(),
        "--measure".to_string(),
        "refusal".to_string(),
        "--shown".to_string(),
        "0.5".to_string(),
        "--engine-root".to_string(),
        dir.0.to_string_lossy().into_owned(),
    ];
    // No engine is at this root, so the default `python3` either cannot start or cannot import the
    // module; either way the gate refuses with a reason and a code, never a panic.
    assert_eq!(run_figure(&args), ExitCode::from(1));
}
