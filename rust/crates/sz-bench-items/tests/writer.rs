// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

use sz_bench_items::writer::{dumps_indent2, float_repr, string_json, Value};

#[test]
fn float_repr_matches_cpython_for_the_common_cases() {
    assert_eq!(float_repr(0.1), "0.1");
    assert_eq!(float_repr(1.0), "1.0");
    assert_eq!(float_repr(-2.5), "-2.5");
    assert_eq!(float_repr(0.0), "0.0");
    assert_eq!(float_repr(-0.0), "-0.0");
    assert_eq!(float_repr(1.0 / 3.0), "0.3333333333333333");
}

#[test]
fn float_repr_switches_to_exponent_notation_outside_the_fixed_range() {
    assert_eq!(float_repr(1e15), "1000000000000000.0");
    assert_eq!(float_repr(1e16), "1e+16");
    assert_eq!(float_repr(0.0001), "0.0001");
    assert_eq!(float_repr(0.00001), "1e-05");
    assert_eq!(float_repr(1.5e-5), "1.5e-05");
    assert_eq!(float_repr(1.5e300), "1.5e+300");
    assert_eq!(float_repr(-2.5e-7), "-2.5e-07");
}

#[test]
fn non_finite_floats_use_json_words() {
    assert_eq!(sz_bench_items::writer::float_json(f64::NAN), "NaN");
    assert_eq!(
        sz_bench_items::writer::float_json(f64::INFINITY),
        "Infinity"
    );
    assert_eq!(
        sz_bench_items::writer::float_json(f64::NEG_INFINITY),
        "-Infinity"
    );
}

#[test]
fn strings_escape_quotes_controls_and_non_ascii_as_python_does() {
    assert_eq!(
        string_json("a\"b\\c\n\t\u{08}\u{0c}\r"),
        "\"a\\\"b\\\\c\\n\\t\\b\\f\\r\""
    );
    assert_eq!(string_json("\u{01}\u{7f}"), "\"\\u0001\\u007f\"");
    assert_eq!(string_json("é"), "\"\\u00e9\"");
    assert_eq!(string_json("😀"), "\"\\ud83d\\ude00\"");
    assert_eq!(string_json("/"), "\"/\"");
}

#[test]
fn objects_and_arrays_indent_by_two_spaces_like_json_dump() {
    let v = Value::Object(vec![
        ("a".into(), Value::Int("1".into())),
        (
            "b".into(),
            Value::Array(vec![Value::Bool(true), Value::Null]),
        ),
        ("c".into(), Value::Object(vec![])),
        ("d".into(), Value::Array(vec![])),
    ]);
    assert_eq!(
        dumps_indent2(&v),
        "{\n  \"a\": 1,\n  \"b\": [\n    true,\n    null\n  ],\n  \"c\": {},\n  \"d\": []\n}"
    );
}

#[test]
fn scalars_at_the_top_level_are_written_bare() {
    assert_eq!(dumps_indent2(&Value::Float(0.5)), "0.5");
    assert_eq!(dumps_indent2(&Value::Str("x".into())), "\"x\"");
    assert_eq!(dumps_indent2(&Value::Bool(false)), "false");
}
