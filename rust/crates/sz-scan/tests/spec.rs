// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Behaviour the Python scanner's tests pin (`test_guard_picklescan.py`, `test_picklescan_container_limits.py`),
//! restated as verdicts in and verdicts out: bytes go in, the state, the names and the note come out.
//! Every bound has a test that passes at the limit and refuses one past it.

use std::time::{Duration, Instant};

use sz_scan::caps::Limits;
use sz_scan::verdict::{IMPORTS, NOT_A_PICKLE, TENSOR_ONLY, UNVERIFIED};
use sz_scan::{inspect_bytes, Report};

fn scan(name: &str, data: &[u8]) -> Option<Report> {
    inspect_bytes(
        name,
        data,
        Instant::now() + Duration::from_secs(60),
        Limits::default(),
    )
}

fn scan_with(name: &str, data: &[u8], limits: Limits) -> Option<Report> {
    inspect_bytes(name, data, Instant::now() + Duration::from_secs(60), limits)
}

fn global(module: &str, name: &str) -> Vec<u8> {
    let mut out = b"c".to_vec();
    out.extend_from_slice(module.as_bytes());
    out.push(b'\n');
    out.extend_from_slice(name.as_bytes());
    out.push(b'\n');
    out
}

fn proto2() -> Vec<u8> {
    vec![0x80, 0x02]
}

fn expect(report: Option<Report>) -> Report {
    report.expect("this file should be a pickle candidate")
}

#[test]
fn a_global_that_runs_code_is_named_in_the_report() {
    let mut data = proto2();
    data.extend(global("os", "system"));
    data.extend_from_slice(b"R.");
    let report = expect(scan("weights.pkl", &data));
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.imports, vec!["os.system".to_string()]);
    assert_eq!(report.more_imports, 0);
    assert_eq!(report.safe_imports, 0);
    assert_eq!(report.kind, "pickle");
}

#[test]
fn a_tensor_rebuild_only_pickle_is_tensor_only() {
    let mut data = proto2();
    data.extend(global("torch._utils", "_rebuild_tensor_v2"));
    data.push(b'.');
    let report = expect(scan("head.bin", &data));
    assert_eq!(report.state, TENSOR_ONLY);
    assert_eq!(report.safe_imports, 1);
    assert!(report.imports.is_empty());
}

#[test]
fn a_name_built_by_stack_global_resolves_through_the_memo_slots() {
    let mut data = vec![0x80, 0x04];
    data.extend_from_slice(b"\x8c\x02os\x94\x8c\x06system\x94\x93.");
    let report = expect(scan("tokenizer.pt", &data));
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.imports, vec!["os.system".to_string()]);
}

#[test]
fn a_name_hidden_behind_put_and_get_is_still_resolved() {
    let mut data = proto2();
    data.extend_from_slice(b"\x8c\x02osq\x00\x8c\x06systemq\x01h\x00h\x01\x93.");
    let report = expect(scan("hidden.pkl", &data));
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.imports, vec!["os.system".to_string()]);
}

#[test]
fn a_marked_stream_that_never_stops_is_not_a_pickle() {
    let mut data = proto2();
    data.extend_from_slice(b"}q\x00");
    let report = expect(scan("cut.pkl", &data));
    assert_eq!(report.state, NOT_A_PICKLE);
    assert_eq!(
        report.note.as_deref(),
        Some("it doesn't parse as a pickle, so it can't run code")
    );
}

#[test]
fn an_unmarked_protocol_zero_import_is_found_by_the_blind_parse() {
    let mut data = global("os", "system");
    data.push(b'.');
    let report = expect(scan("model", &data));
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.imports, vec!["os.system".to_string()]);
}

#[test]
fn prose_that_starts_with_a_c_is_not_accused() {
    assert!(scan("notes", b"crazy text with no newline").is_none());
}

#[test]
fn an_empty_file_with_a_pickle_name_fails_closed_and_without_one_is_ignored() {
    let report = expect(scan("empty.bin", b""));
    assert_eq!(report.state, UNVERIFIED);
    assert_eq!(report.note.as_deref(), Some("it is empty"));
    assert!(scan("empty", b"").is_none());
}

#[test]
fn a_gguf_file_is_not_a_candidate_even_with_a_blind_guess() {
    let mut data = b"GGUF".to_vec();
    data.extend_from_slice(&[0u8; 32]);
    assert!(scan("model", &data).is_none());
}

#[test]
fn a_safetensors_header_that_looks_like_pickle_magic_is_not_flagged() {
    let mut data = 10u64.to_le_bytes().to_vec();
    data.extend_from_slice(b"{\"a\":1}");
    assert!(scan("model", &data).is_none());
}

#[test]
fn invalid_utf8_in_a_string_is_a_parse_failure_not_an_import() {
    let mut data = proto2();
    data.extend_from_slice(b"\x8c\x01\xff.");
    let report = expect(scan("bad.pkl", &data));
    assert_eq!(report.state, NOT_A_PICKLE);
    assert!(report.imports.is_empty());
}

#[test]
fn a_utf8_surrogate_in_a_string_is_accepted_as_python_accepts_it() {
    let mut data = proto2();
    data.extend_from_slice(b"\x8c\x03\xed\xa0\x80.");
    let report = expect(scan("odd.pkl", &data));
    assert_eq!(report.state, TENSOR_ONLY);
}

#[test]
fn a_global_name_is_escape_decoded_as_pickletools_decodes_it() {
    let mut data = proto2();
    data.push(b'c');
    data.extend_from_slice(b"\\x6f\\x73\nsystem\n.");
    let report = expect(scan("escaped.pkl", &data));
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.imports, vec!["os.system".to_string()]);
}

#[test]
fn the_opcode_cap_is_exact() {
    let data = [0x80, 0x02, b')', b')', b'.'];
    let at_cap = Limits {
        max_ops: 4,
        ..Limits::default()
    };
    let one_under = Limits {
        max_ops: 3,
        ..Limits::default()
    };
    assert_eq!(expect(scan_with("m.pkl", &data, at_cap)).state, TENSOR_ONLY);
    assert_eq!(
        expect(scan_with("m.pkl", &data, one_under)).state,
        UNVERIFIED
    );
}

/// A stream that ends exactly at the byte budget is reported as cut, not as clean. The legacy-stream
/// loop probes for a second pickle, and that probe reads one byte past the budget. The Python
/// scanner does the same, so the parity suite depends on it; the answer fails closed.
#[test]
fn the_byte_cap_is_exact() {
    let data = [0x80, 0x02, b')', b'.'];
    let one_over = Limits {
        max_pickle_bytes: 5,
        ..Limits::default()
    };
    let at_the_end = Limits {
        max_pickle_bytes: 4,
        ..Limits::default()
    };
    let cut_inside_stop = Limits {
        max_pickle_bytes: 3,
        ..Limits::default()
    };
    assert_eq!(
        expect(scan_with("m.pkl", &data, one_over)).state,
        TENSOR_ONLY
    );
    assert_eq!(
        expect(scan_with("m.pkl", &data, at_the_end)).state,
        UNVERIFIED
    );
    assert_eq!(
        expect(scan_with("m.pkl", &data, cut_inside_stop)).state,
        UNVERIFIED
    );
}

#[test]
fn the_distinct_import_cap_is_exact() {
    let mut data = proto2();
    data.extend(global("torch", "Size"));
    data.extend(global("torch", "device"));
    data.extend(global("collections", "OrderedDict"));
    data.push(b'.');
    let at_cap = Limits {
        max_distinct_imports: 3,
        ..Limits::default()
    };
    let one_under = Limits {
        max_distinct_imports: 2,
        ..Limits::default()
    };
    let report = expect(scan_with("m.pkl", &data, at_cap));
    assert_eq!(report.state, TENSOR_ONLY);
    assert_eq!(report.safe_imports, 3);
    assert_eq!(
        expect(scan_with("m.pkl", &data, one_under)).state,
        UNVERIFIED
    );
}

#[test]
fn the_clock_bounds_the_walk_at_the_check_interval() {
    let mut data = proto2();
    data.extend(std::iter::repeat(b')').take(10_000));
    data.push(b'.');
    let past = Instant::now()
        .checked_sub(Duration::from_secs(1))
        .expect("the clock has been running for longer than a second");
    let report = expect(inspect_bytes("m.pkl", &data, past, Limits::default()));
    assert_eq!(report.state, UNVERIFIED);
}

#[test]
fn more_than_twenty_unsafe_imports_are_counted_not_listed() {
    let mut data = proto2();
    for i in 0..25 {
        data.extend(global("mod", &format!("f{i:02}")));
    }
    data.push(b'.');
    let report = expect(scan("many.pkl", &data));
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.imports.len(), 20);
    assert_eq!(report.more_imports, 5);
    assert_eq!(report.imports[0], "mod.f00");
}

#[test]
fn two_pickles_back_to_back_are_both_read() {
    let mut data = proto2();
    data.extend_from_slice(b").");
    data.extend(global("os", "system"));
    data.push(b'.');
    let report = expect(scan("two.pkl", &data));
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.imports, vec!["os.system".to_string()]);
}

#[test]
fn a_string_with_an_address_or_command_punctuation_is_kept_with_the_import() {
    let mut data = proto2();
    data.extend_from_slice(b"\x8c\x0bfoo:bar/baz");
    data.extend(global("os", "system"));
    data.push(b'.');
    let report = expect(scan("kept.pkl", &data));
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.strings, vec!["foo:bar/baz".to_string()]);
}

#[test]
fn a_container_is_pending_and_never_cleared() {
    let report = expect(scan("torch.zip", b"PK\x03\x04\x14\x00"));
    assert_eq!(report.state, UNVERIFIED);
    assert_eq!(report.kind, "zip");
}

#[test]
fn every_truncation_and_single_byte_mutation_of_a_valid_stream_is_answered_without_panic() {
    let mut base = vec![0x80, 0x04];
    base.extend_from_slice(b"\x8c\x02os\x94\x8c\x06system\x94\x93");
    base.push(0x95);
    base.extend_from_slice(&[0u8; 8]);
    base.extend_from_slice(b"(I01\nF1.5\nL12L\nJ\x01\x00\x00\x00C\x02ab");
    base.extend_from_slice(b"\x82\x01p0\ng0\n");
    base.extend(global("torch", "FloatStorage"));
    base.extend_from_slice(b"R}\x8e\x00\x00\x00\x00\x00\x00\x00\x00.");

    let known = [IMPORTS, TENSOR_ONLY, UNVERIFIED, NOT_A_PICKLE];
    let check = |bytes: &[u8]| {
        for name in ["m.pkl", "m"] {
            if let Some(report) = scan(name, bytes) {
                assert!(known.contains(&report.state), "{}", report.state);
            }
        }
    };
    for len in 0..=base.len() {
        check(&base[..len]);
    }
    for at in 0..base.len() {
        for byte in [0x00, 0x80, 0xFF, b'\n', b'.', b'('] {
            let mut mutated = base.clone();
            mutated[at] = byte;
            check(&mutated);
        }
    }
}

// Length and count fields. A length the data cannot supply must never clear a file. The Python reader
// says "unverified" for a length past its budget, and "not a pickle" only for a truncation inside it.

const BINBYTES8: u8 = 0x8e;
const BYTEARRAY8: u8 = 0x96;
const BINUNICODE8: u8 = 0x8d;
const BINBYTES4: u8 = b'B';
const BINUNICODE4: u8 = b'X';
const BINSTRING4: u8 = b'T';
const LONG4: u8 = 0x8b;
const FRAME: u8 = 0x95;

fn with_u64(opcode: u8, n: u64) -> Vec<u8> {
    let mut data = vec![0x80, 0x04, opcode];
    data.extend_from_slice(&n.to_le_bytes());
    data
}

fn with_u32(opcode: u8, n: u32) -> Vec<u8> {
    let mut data = vec![0x80, 0x04, opcode];
    data.extend_from_slice(&n.to_le_bytes());
    data
}

/// Writes `data` to a file of its own under the build's scratch folder and scans it from disk, where
/// the byte budget is unbounded. The file is removed afterwards.
fn scan_on_disk(tag: &str, data: &[u8]) -> Report {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join(format!("sz_scan_length_{tag}.pkl"));
    std::fs::write(&path, data).expect("the scratch file is written");
    let report = sz_scan::inspect_file(
        "m.pkl",
        &path,
        Instant::now() + Duration::from_secs(60),
        Limits::default(),
    );
    std::fs::remove_file(&path).expect("the scratch file is removed");
    expect(report)
}

fn assert_unverified_both_ways(tag: &str, data: &[u8]) {
    let in_memory = expect(scan("m.pkl", data));
    assert_eq!(in_memory.state, UNVERIFIED, "in memory: {tag}");
    let on_disk = scan_on_disk(tag, data);
    assert_eq!(on_disk.state, UNVERIFIED, "on disk: {tag}");
}

#[test]
fn an_eight_byte_length_of_two_to_the_63_minus_1_is_unverified() {
    for (tag, op) in [
        ("b8_63", BINBYTES8),
        ("ba8_63", BYTEARRAY8),
        ("u8_63", BINUNICODE8),
    ] {
        assert_unverified_both_ways(tag, &with_u64(op, (1u64 << 63) - 1));
    }
}

#[test]
fn an_eight_byte_length_of_two_to_the_32_is_unverified() {
    for (tag, op) in [
        ("b8_32", BINBYTES8),
        ("ba8_32", BYTEARRAY8),
        ("u8_32", BINUNICODE8),
    ] {
        assert_unverified_both_ways(tag, &with_u64(op, 1u64 << 32));
    }
}

#[test]
fn an_eight_byte_length_above_the_signed_maximum_is_unverified_not_cleared() {
    for (tag, op) in [
        ("b8_max", BINBYTES8),
        ("ba8_max", BYTEARRAY8),
        ("u8_max", BINUNICODE8),
    ] {
        assert_unverified_both_ways(tag, &with_u64(op, u64::MAX));
        assert_unverified_both_ways(tag, &with_u64(op, 1u64 << 63));
        assert_unverified_both_ways(tag, &with_u64(op, usize::MAX as u64));
    }
}

#[test]
fn a_four_byte_length_of_two_to_the_32_minus_1_is_unverified() {
    for (tag, op) in [("b4_max", BINBYTES4), ("u4_max", BINUNICODE4)] {
        assert_unverified_both_ways(tag, &with_u32(op, u32::MAX));
    }
}

#[test]
fn a_signed_four_byte_length_of_two_to_the_31_minus_1_is_unverified() {
    for (tag, op) in [("s4_max", BINSTRING4), ("l4_max", LONG4)] {
        assert_unverified_both_ways(tag, &with_u32(op, i32::MAX as u32));
    }
}

#[test]
fn a_length_past_the_end_of_the_file_and_past_the_budget_is_unverified() {
    let limits = Limits {
        max_pickle_bytes: 64,
        ..Limits::default()
    };
    for (op, data) in [
        (BINBYTES8, with_u64(BINBYTES8, 1000)),
        (BINBYTES4, with_u32(BINBYTES4, 1000)),
        (BINUNICODE4, with_u32(BINUNICODE4, 1000)),
        (LONG4, with_u32(LONG4, 1000)),
        (BINSTRING4, with_u32(BINSTRING4, 1000)),
    ] {
        let mut data = data;
        data.extend_from_slice(b"abc");
        let report = expect(scan_with("m.pkl", &data, limits));
        assert_eq!(report.state, UNVERIFIED, "opcode {op:#x}");
    }
}

#[test]
fn a_one_byte_length_past_a_tight_budget_is_unverified() {
    let limits = Limits {
        max_pickle_bytes: 8,
        ..Limits::default()
    };
    for opcode in [b'C', 0x8c, b'U', 0x8a] {
        let data = vec![0x80, 0x04, opcode, 0xff, b'a', b'b'];
        let report = expect(scan_with("m.pkl", &data, limits));
        assert_eq!(report.state, UNVERIFIED, "opcode {opcode:#x}");
    }
}

#[test]
fn a_length_past_the_end_of_a_file_on_disk_but_past_the_pickle_cap_is_unverified() {
    let mut data = with_u64(BINBYTES8, (Limits::default().max_pickle_bytes) + 1);
    data.extend_from_slice(b"abc");
    let report = scan_on_disk("past_cap", &data);
    assert_eq!(report.state, UNVERIFIED);
}

#[test]
fn a_truncation_inside_the_budget_is_not_a_pickle_as_the_reference_says() {
    // The Python reference reports this as not a pickle; only a length past the budget is a cut.
    for (tag, op) in [("t8", BINBYTES8), ("ta8", BYTEARRAY8), ("tu8", BINUNICODE8)] {
        let mut data = with_u64(op, 1000);
        data.extend_from_slice(b"abc");
        assert_eq!(expect(scan("m.pkl", &data)).state, NOT_A_PICKLE, "{tag}");
        assert_eq!(scan_on_disk(tag, &data).state, NOT_A_PICKLE, "{tag}");
    }
    for opcode in [b'C', 0x8c, b'U', 0x8a] {
        let data = vec![0x80, 0x04, opcode, 0xff, b'a', b'b'];
        assert_eq!(expect(scan("m.pkl", &data)).state, NOT_A_PICKLE);
    }
}

#[test]
fn a_negative_four_byte_length_is_not_a_pickle_as_the_reference_says() {
    for opcode in [BINSTRING4, LONG4] {
        let data = with_u32(opcode, u32::MAX);
        assert_eq!(expect(scan("m.pkl", &data)).state, NOT_A_PICKLE);
    }
}

#[test]
fn a_length_that_fits_is_read_and_one_past_the_data_is_not() {
    let mut exact = with_u64(BINBYTES8, 3);
    exact.extend_from_slice(b"abc.");
    assert_eq!(expect(scan("m.pkl", &exact)).state, TENSOR_ONLY);
    let mut short = with_u64(BINBYTES8, 5);
    short.extend_from_slice(b"abc.");
    assert_eq!(expect(scan("m.pkl", &short)).state, NOT_A_PICKLE);
}

#[test]
fn a_frame_length_is_read_and_never_trusted() {
    let mut data = with_u64(FRAME, u64::MAX);
    data.push(b'.');
    assert_eq!(expect(scan("m.pkl", &data)).state, TENSOR_ONLY);
}

#[test]
fn an_import_before_an_oversized_length_is_still_named() {
    let mut data = vec![0x80, 0x02];
    data.extend(global("os", "system"));
    data.push(b'R');
    data.push(BINBYTES8);
    data.extend_from_slice(&u64::MAX.to_le_bytes());
    let report = expect(scan("m.pkl", &data));
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.imports, vec!["os.system".to_string()]);
}

#[test]
fn an_import_before_a_truncated_bytes_value_is_still_named() {
    // Truncation inside the budget stays "not a pickle" on its own, but it must never hide an
    // import the walk had already seen.
    for (tag, truncated) in [
        ("b4", {
            let mut t = vec![BINBYTES4];
            t.extend_from_slice(&1000u32.to_le_bytes());
            t
        }),
        ("b8", {
            let mut t = vec![BINBYTES8];
            t.extend_from_slice(&1000u64.to_le_bytes());
            t
        }),
    ] {
        let mut data = vec![0x80, 0x02];
        data.extend(global("os", "system"));
        data.push(b'R');
        data.extend(truncated);
        data.extend_from_slice(b"abc");
        let report = expect(scan("m.pkl", &data));
        assert_eq!(report.state, IMPORTS, "{tag}");
        assert_eq!(report.imports, vec!["os.system".to_string()], "{tag}");
        let report = scan_on_disk(tag, &data);
        assert_eq!(report.state, IMPORTS, "{tag} on disk");
        assert_eq!(
            report.imports,
            vec!["os.system".to_string()],
            "{tag} on disk"
        );
    }
}

#[test]
fn an_import_after_a_complete_bytes_value_and_before_a_truncated_one_is_still_named() {
    let mut data = vec![0x80, 0x04];
    data.extend_from_slice(b"B\x02\x00\x00\x00hi");
    data.extend_from_slice(b"\x8c\x02os\x94\x8c\x06system\x94\x93R");
    data.push(BINBYTES4);
    data.extend_from_slice(&1000u32.to_le_bytes());
    data.extend_from_slice(b"abc");
    let report = expect(scan("m.pkl", &data));
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.imports, vec!["os.system".to_string()]);
    let report = scan_on_disk("after_complete", &data);
    assert_eq!(report.state, IMPORTS);
    assert_eq!(report.imports, vec!["os.system".to_string()]);
}
