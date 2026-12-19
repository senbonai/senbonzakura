// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Checks the frame reader and the egress contract against the verdicts the Python code gives.
//!
//! `testdata/wire_goldens.tsv` is written by `testdata/gen_wire_goldens.py` from the workbench's Python
//! modules. Every row must get the same verdict here, except the rows listed in `DIVERGENCES`, where
//! Python accepts a body that Rust refuses on purpose.

use super::egress::validate_egress;
use super::ipc::decode_frame;

const GOLDENS: &str = include_str!("testdata/wire_goldens.tsv");

/// Intended divergences: rows where Python accepts a body and the Rust wall refuses it. This is the stricter
/// behaviour a wall should have. A Python string can hold a lone surrogate escape, a Rust string cannot, so the
/// Rust reader refuses the escape rather than losing it. The seam parity test must treat these names as expected
/// differences, not failures. Any new divergence needs a row here and a reason.
const DIVERGENCES: [&str; 2] = [
    "divergence-lone-high-surrogate-escape",
    "divergence-lone-low-surrogate-escape",
];

struct Row<'a> {
    kind: &'a str,
    name: &'a str,
    body: Vec<u8>,
    verdict: &'a str,
}

fn unhex(text: &str) -> Vec<u8> {
    assert!(text.len() % 2 == 0, "a hex body has an odd length: {text}");
    (0..text.len())
        .step_by(2)
        .map(|at| {
            u8::from_str_radix(&text[at..at + 2], 16)
                .unwrap_or_else(|_| panic!("a golden body is not hex: {text}"))
        })
        .collect()
}

fn rows() -> Vec<Row<'static>> {
    GOLDENS
        .lines()
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 4, "a golden row has four tab fields: {line}");
            assert!(
                matches!(fields[3], "ok" | "refused"),
                "a golden verdict is ok or refused: {line}"
            );
            Row {
                kind: fields[0],
                name: fields[1],
                body: unhex(fields[2]),
                verdict: fields[3],
            }
        })
        .collect()
}

fn rust_verdict(row: &Row<'_>) -> bool {
    match row.kind {
        "decode" => decode_frame(&row.body).is_ok(),
        "egress" => std::str::from_utf8(&row.body)
            .map(|text| validate_egress(text).is_ok())
            .unwrap_or(false),
        other => panic!("a golden row has an unknown kind {other}"),
    }
}

#[test]
fn every_golden_row_gets_the_python_verdict_or_a_listed_divergence() {
    for row in rows() {
        let expected = if DIVERGENCES.contains(&row.name) {
            false
        } else {
            row.verdict == "ok"
        };
        assert_eq!(
            rust_verdict(&row),
            expected,
            "{} row {} differs from the Python verdict {}",
            row.kind,
            row.name,
            row.verdict
        );
    }
}

#[test]
fn every_divergence_is_a_row_that_python_accepts() {
    for name in DIVERGENCES {
        let row = rows()
            .into_iter()
            .find(|row| row.name == name)
            .unwrap_or_else(|| panic!("the divergence {name} has no golden row"));
        assert_eq!(
            row.verdict, "ok",
            "{name} is listed as a divergence but Python refuses it"
        );
    }
}

#[test]
fn both_kinds_have_accepted_and_refused_rows() {
    let all = rows();
    for kind in ["decode", "egress"] {
        for verdict in ["ok", "refused"] {
            assert!(
                all.iter()
                    .any(|row| row.kind == kind && row.verdict == verdict),
                "no {kind} row has the verdict {verdict}"
            );
        }
    }
}

#[test]
fn a_hex_body_decodes_to_its_bytes() {
    assert_eq!(unhex("00ff7b"), vec![0x00, 0xff, 0x7b]);
    assert!(unhex("").is_empty());
}
