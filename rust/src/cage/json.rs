// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! A small, strict JSON reader for the cage spec, and the writer for the argv it returns.
//!
//! WHY NOT A CRATE. The spec is a fixed schema of a few strings, integers and lists. A parser crate
//! would add a dependency graph to a crate that carries one dependency by policy (baseline section 5).
//! The reader below is strict where it matters: it refuses floats, duplicate keys, trailing text,
//! unpaired surrogates and anything deeper or larger than the caps, and each refusal says where.
//!
//! CAPS (documented limits, section 2.1 of the baseline):
//!   - input: 64 KiB
//!   - nesting: 8 levels
//!   - one string: 4096 bytes
//!   - one array: 256 items

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::{CageSpec, Device, Mount, MountKind};

pub const MAX_INPUT_BYTES: usize = 64 * 1024;
pub const MAX_DEPTH: usize = 8;
pub const MAX_STRING_BYTES: usize = 4096;
pub const MAX_ITEMS: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<Value>),
    Obj(BTreeMap<String, Value>),
}

/// Reads one JSON document. Returns a message that names the byte offset of the first problem.
pub fn parse(text: &str) -> Result<Value, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!(
            "the JSON is {} bytes, over the {MAX_INPUT_BYTES} byte limit",
            text.len()
        ));
    }
    let mut reader = Reader {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let value = reader.value(0)?;
    reader.skip_space();
    if reader.pos != reader.bytes.len() {
        return Err(format!(
            "unexpected text after the JSON value at byte {}",
            reader.pos
        ));
    }
    Ok(value)
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn skip_space(&mut self) {
        while let Some(b' ' | b'\t' | b'\n' | b'\r') = self.bytes.get(self.pos) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn fail<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("{what} at byte {}", self.pos))
    }

    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > MAX_DEPTH {
            return self.fail("the JSON is nested too deeply");
        }
        self.skip_space();
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => self.string().map(Value::Str),
            Some(b't') => self.word("true", Value::Bool(true)),
            Some(b'f') => self.word("false", Value::Bool(false)),
            Some(b'n') => self.word("null", Value::Null),
            Some(b'-' | b'0'..=b'9') => self.integer(),
            Some(_) => self.fail("an unexpected character"),
            None => self.fail("the JSON ends too early"),
        }
    }

    fn word(&mut self, text: &str, value: Value) -> Result<Value, String> {
        if self.bytes[self.pos..].starts_with(text.as_bytes()) {
            self.pos += text.len();
            Ok(value)
        } else {
            self.fail("an unknown word")
        }
    }

    fn integer(&mut self) -> Result<Value, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        let digits = &self.bytes[digits_start..self.pos];
        if digits.is_empty() {
            return self.fail("a number has no digits");
        }
        if digits.len() > 1 && digits[0] == b'0' {
            return self.fail("a number has a leading zero");
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return self.fail("a decimal or exponent is not allowed here");
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "a number is not text".to_string())?;
        text.parse::<i64>()
            .map(Value::Int)
            .map_err(|_| format!("a number is out of range at byte {start}"))
    }

    fn string(&mut self) -> Result<String, String> {
        self.pos += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(byte) = self.peek() else {
                return self.fail("a string never closes");
            };
            self.pos += 1;
            match byte {
                b'"' => break,
                b'\\' => {
                    let Some(escape) = self.peek() else {
                        return self.fail("a string ends in a backslash");
                    };
                    self.pos += 1;
                    let ch = match escape {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.unicode_escape()?,
                        _ => return self.fail("an unknown escape"),
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                0x00..=0x1f => return self.fail("a control character in a string"),
                _ => out.push(byte),
            }
            if out.len() > MAX_STRING_BYTES {
                return self.fail("a string is over the length limit");
            }
        }
        String::from_utf8(out).map_err(|_| "a string is not valid UTF-8".to_string())
    }

    fn unicode_escape(&mut self) -> Result<char, String> {
        let hex = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| format!("a \\u escape is cut short at byte {}", self.pos))?;
        let text = std::str::from_utf8(hex).map_err(|_| "a \\u escape is not hex".to_string())?;
        let code = u32::from_str_radix(text, 16)
            .map_err(|_| format!("a \\u escape is not hex at byte {}", self.pos))?;
        self.pos += 4;
        char::from_u32(code).ok_or_else(|| {
            format!(
                "a \\u escape is a surrogate or invalid at byte {}",
                self.pos
            )
        })
    }

    fn array(&mut self, depth: usize) -> Result<Value, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_space();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Arr(items));
        }
        loop {
            if items.len() >= MAX_ITEMS {
                return self.fail("an array is over the item limit");
            }
            items.push(self.value(depth + 1)?);
            self.skip_space();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Arr(items));
                }
                _ => return self.fail("an array is not closed"),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_space();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Obj(map));
        }
        loop {
            self.skip_space();
            if self.peek() != Some(b'"') {
                return self.fail("an object key must be a string");
            }
            let key = self.string()?;
            self.skip_space();
            if self.peek() != Some(b':') {
                return self.fail("an object key has no colon");
            }
            self.pos += 1;
            let value = self.value(depth + 1)?;
            if map.insert(key.clone(), value).is_some() {
                return Err(format!("the key {key:?} appears twice"));
            }
            if map.len() > MAX_ITEMS {
                return self.fail("an object has too many keys");
            }
            self.skip_space();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Obj(map));
                }
                _ => return self.fail("an object is not closed"),
            }
        }
    }
}

/// Writes a list of strings as a JSON array, escaping what must be escaped.
pub fn string_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        for ch in item.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
    }
    out.push(']');
    out
}

const SPEC_KEYS: &[&str] = &[
    "model_dir",
    "scratch_dir",
    "device",
    "cpu_seconds",
    "memory_bytes",
    "base_bytes",
    "wall_seconds",
    "nproc",
    "scratch_cap_bytes",
    "nofile",
    "entry",
    "mounts",
    "pythonpath",
    "profile_dir",
];

/// Builds a spec from the JSON the Python caller sends. Unknown keys are refused, so a typo in a
/// limit name fails loudly instead of silently keeping the default.
pub fn spec_from_json(text: &str) -> Result<CageSpec, String> {
    let root = parse(text)?;
    let Value::Obj(map) = root else {
        return Err("the spec must be a JSON object".into());
    };
    for key in map.keys() {
        if !SPEC_KEYS.contains(&key.as_str()) {
            return Err(format!("the spec has an unknown key {key:?}"));
        }
    }
    let model_dir = required_str(&map, "model_dir")?;
    let scratch_dir = required_str(&map, "scratch_dir")?;
    let entry = required_str_list(&map, "entry")?;
    let mut spec = CageSpec::new(PathBuf::from(model_dir), PathBuf::from(scratch_dir), entry);
    spec.device = match map.get("device") {
        None => Device::default(),
        Some(Value::Str(s)) if s == "gpu" => Device::Gpu,
        Some(Value::Str(s)) if s == "cpu" => Device::Cpu,
        Some(_) => return Err("the device must be \"gpu\" or \"cpu\"".into()),
    };
    spec.wall_seconds = optional_u64(&map, "wall_seconds")?.unwrap_or(spec.wall_seconds);
    spec.cpu_seconds = match optional_u64(&map, "cpu_seconds")? {
        Some(cpu) => cpu,
        None => super::cpu_backstop_for_wall(spec.wall_seconds),
    };
    spec.nproc = optional_u64(&map, "nproc")?.unwrap_or(spec.nproc);
    spec.scratch_cap_bytes =
        optional_u64(&map, "scratch_cap_bytes")?.unwrap_or(spec.scratch_cap_bytes);
    spec.nofile = optional_u64(&map, "nofile")?.unwrap_or(spec.nofile);
    spec.memory_bytes = match map.get("memory_bytes") {
        None | Some(Value::Null) => None,
        Some(_) => optional_u64(&map, "memory_bytes")?,
    };
    spec.base_bytes = optional_u64(&map, "base_bytes")?.unwrap_or(spec.base_bytes);
    spec.mounts = mounts_from(map.get("mounts"))?;
    spec.pythonpath = match map.get("pythonpath") {
        None | Some(Value::Null) => Vec::new(),
        Some(_) => required_str_list(&map, "pythonpath")?
            .into_iter()
            .map(PathBuf::from)
            .collect(),
    };
    spec.profile_dir = match map.get("profile_dir") {
        None | Some(Value::Null) => None,
        Some(Value::Str(path)) => Some(PathBuf::from(path)),
        Some(_) => return Err("profile_dir must be a string".into()),
    };
    Ok(spec)
}

fn required_str(map: &BTreeMap<String, Value>, key: &str) -> Result<String, String> {
    match map.get(key) {
        Some(Value::Str(s)) => Ok(s.clone()),
        Some(_) => Err(format!("{key} must be a string")),
        None => Err(format!("the spec has no {key}")),
    }
}

fn required_str_list(map: &BTreeMap<String, Value>, key: &str) -> Result<Vec<String>, String> {
    match map.get(key) {
        Some(Value::Arr(items)) => items
            .iter()
            .map(|item| match item {
                Value::Str(s) => Ok(s.clone()),
                _ => Err(format!("every item of {key} must be a string")),
            })
            .collect(),
        Some(_) => Err(format!("{key} must be a list of strings")),
        None => Err(format!("the spec has no {key}")),
    }
}

fn optional_u64(map: &BTreeMap<String, Value>, key: &str) -> Result<Option<u64>, String> {
    match map.get(key) {
        None => Ok(None),
        Some(Value::Int(n)) if *n >= 0 => Ok(Some(*n as u64)),
        Some(_) => Err(format!("{key} must be a whole number, zero or more")),
    }
}

fn mounts_from(value: Option<&Value>) -> Result<Vec<Mount>, String> {
    let items = match value {
        None => return Ok(Vec::new()),
        Some(Value::Arr(items)) => items,
        Some(_) => return Err("mounts must be a list".into()),
    };
    items
        .iter()
        .map(|item| {
            let Value::Obj(fields) = item else {
                return Err("every mount must be an object".to_string());
            };
            let kind = match fields.get("kind") {
                Some(Value::Str(name)) => MountKind::from_name(name)
                    .ok_or_else(|| format!("the mount kind {name:?} is not allowed"))?,
                _ => return Err("every mount needs a string kind".into()),
            };
            Ok(Mount {
                kind,
                src: required_str(fields, "src")?,
                dst: required_str(fields, "dst")?,
            })
        })
        .collect()
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn reads_nested_values_and_escapes() {
        let value =
            parse(r#"{"a": [1, -2, "x\"y\n\u00e9"], "b": true, "c": null}"#).expect("parses");
        let Value::Obj(map) = value else {
            panic!("an object")
        };
        assert_eq!(map.get("b"), Some(&Value::Bool(true)));
        assert_eq!(map.get("c"), Some(&Value::Null));
        assert_eq!(
            map.get("a"),
            Some(&Value::Arr(vec![
                Value::Int(1),
                Value::Int(-2),
                Value::Str("x\"y\n\u{e9}".into())
            ]))
        );
    }

    #[test]
    fn refuses_floats_duplicates_trailing_text_and_bad_escapes() {
        assert!(parse("1.5").is_err());
        assert!(parse("1e3").is_err());
        assert!(parse("{\"a\":1,\"a\":2}").is_err());
        assert!(parse("1 2").is_err());
        assert!(parse("\"\\ud800\"").is_err(), "a lone surrogate is refused");
        assert!(parse("\"\\q\"").is_err());
        assert!(parse("01").is_err(), "a leading zero is refused");
    }

    #[test]
    fn refuses_input_past_the_caps() {
        let deep = "[".repeat(MAX_DEPTH + 2) + &"]".repeat(MAX_DEPTH + 2);
        assert!(parse(&deep).is_err(), "nesting past the cap is refused");
        let long = format!("\"{}\"", "a".repeat(MAX_STRING_BYTES + 1));
        assert!(parse(&long).is_err(), "a long string is refused");
        let many = format!("[{}]", vec!["1"; MAX_ITEMS + 1].join(","));
        assert!(parse(&many).is_err(), "a long array is refused");
        let huge = format!("\"{}\"", "a".repeat(MAX_INPUT_BYTES));
        assert!(parse(&huge).is_err(), "input over the byte cap is refused");
    }

    #[test]
    fn each_malformed_input_names_its_own_reason() {
        let cases: &[(&str, &str)] = &[
            ("", "ends too early"),
            ("[", "ends too early"),
            ("@", "an unexpected character"),
            ("tru", "an unknown word"),
            ("nul", "an unknown word"),
            ("-", "a number has no digits"),
            ("-x", "a number has no digits"),
            ("1.", "a decimal or exponent"),
            ("\"abc", "a string never closes"),
            ("\"abc\\", "a string ends in a backslash"),
            ("\"\\u12\"", "a \\u escape is cut short"),
            ("\"\\uzzzz\"", "a \\u escape is not hex"),
            ("\"\\u123\u{20ac}\"", "a \\u escape is not hex"),
            ("\"\u{1}\"", "a control character"),
            ("[1 2]", "an array is not closed"),
            ("[1", "an array is not closed"),
            ("{1:2}", "an object key must be a string"),
            ("{\"a\" 1}", "an object key has no colon"),
            ("{\"a\":1 \"b\":2}", "an object is not closed"),
            ("{\"a\":1,}", "an object key must be a string"),
            ("99999999999999999999", "out of range"),
        ];
        for (text, reason) in cases {
            let err = parse(text).expect_err(text);
            assert!(
                err.contains(reason),
                "{text:?} gave {err:?}, wanted {reason:?}"
            );
        }
    }

    #[test]
    fn an_object_over_the_key_limit_is_refused() {
        let keys: Vec<String> = (0..=MAX_ITEMS).map(|i| format!("\"k{i}\":0")).collect();
        let text = format!("{{{}}}", keys.join(","));
        assert!(
            text.len() < MAX_INPUT_BYTES,
            "the fixture must fit the byte cap"
        );
        let err = parse(&text).expect_err("too many keys");
        assert!(err.contains("too many keys"), "{err}");
    }

    #[test]
    fn spec_from_json_names_each_bad_field() {
        let base = r#""model_dir":"/m","scratch_dir":"/s","entry":["/bin/true"]"#;
        let cases: Vec<(String, &str)> = vec![
            ("[]".into(), "must be a JSON object"),
            (
                r#"{"scratch_dir":"/s","entry":["/bin/true"]}"#.into(),
                "the spec has no model_dir",
            ),
            (
                r#"{"model_dir":1,"scratch_dir":"/s","entry":["/bin/true"]}"#.into(),
                "model_dir must be a string",
            ),
            (
                r#"{"model_dir":"/m","entry":["/bin/true"]}"#.into(),
                "the spec has no scratch_dir",
            ),
            (
                r#"{"model_dir":"/m","scratch_dir":"/s"}"#.into(),
                "the spec has no entry",
            ),
            (
                r#"{"model_dir":"/m","scratch_dir":"/s","entry":"x"}"#.into(),
                "entry must be a list of strings",
            ),
            (
                r#"{"model_dir":"/m","scratch_dir":"/s","entry":[1]}"#.into(),
                "every item of entry must be a string",
            ),
            (format!("{{{base},\"device\":1}}"), "the device must be"),
            (format!("{{{base},\"mounts\":1}}"), "mounts must be a list"),
            (
                format!("{{{base},\"mounts\":[1]}}"),
                "every mount must be an object",
            ),
            (
                format!("{{{base},\"mounts\":[{{\"src\":\"a\",\"dst\":\"b\"}}]}}"),
                "every mount needs a string kind",
            ),
            (
                format!("{{{base},\"mounts\":[{{\"kind\":\"ro-bind\",\"dst\":\"b\"}}]}}"),
                "the spec has no src",
            ),
            (
                format!("{{{base},\"pythonpath\":1}}"),
                "pythonpath must be a list of strings",
            ),
            (
                format!("{{{base},\"wall_seconds\":-1}}"),
                "wall_seconds must be a whole number",
            ),
            (
                format!("{{{base},\"memory_bytes\":\"x\"}}"),
                "memory_bytes must be a whole number",
            ),
        ];
        for (text, reason) in &cases {
            let Err(err) = spec_from_json(text) else {
                panic!("{text} was accepted");
            };
            assert!(
                err.contains(reason),
                "{text} gave {err:?}, wanted {reason:?}"
            );
        }
    }

    #[test]
    fn writes_arrays_with_escapes_that_read_back() {
        let items = vec!["plain".to_string(), "quo\"te\\back\nline\u{1}".to_string()];
        let text = string_array(&items);
        let Value::Arr(back) = parse(&text).expect("reads back") else {
            panic!("an array")
        };
        assert_eq!(
            back,
            vec![Value::Str("plain".into()), Value::Str(items[1].clone())]
        );
    }

    #[test]
    fn spec_from_json_applies_defaults_and_refuses_unknown_keys() {
        let spec =
            spec_from_json(r#"{"model_dir":"/m","scratch_dir":"/s","entry":["/model/probe.sh"]}"#)
                .expect("builds");
        assert_eq!(spec.device, Device::Gpu);
        assert_eq!(spec.nproc, crate::cage::host_task_limit());
        assert_eq!(spec.memory_bytes, None);
        assert!(spec_from_json(
            r#"{"model_dir":"/m","scratch_dir":"/s","entry":["/x"],"nprco":3}"#
        )
        .is_err());
    }

    #[test]
    fn spec_from_json_reads_every_field() {
        let text = r#"{"model_dir":"/m","scratch_dir":"/s","entry":["/bin/sh","/model/p"],
            "device":"cpu","cpu_seconds":10,"memory_bytes":4096,"wall_seconds":20,"nproc":8,
            "mounts":[{"kind":"symlink","src":"usr/bin","dst":"/bin"}]}"#;
        let spec = spec_from_json(text).expect("builds");
        assert_eq!(spec.device, Device::Cpu);
        assert_eq!(spec.cpu_seconds, 10);
        assert_eq!(spec.memory_bytes, Some(4096));
        assert_eq!(spec.wall_seconds, 20);
        assert_eq!(spec.nproc, 8);
        assert_eq!(
            spec.mounts,
            vec![Mount {
                kind: MountKind::Symlink,
                src: "usr/bin".into(),
                dst: "/bin".into()
            }]
        );
    }

    #[test]
    fn spec_from_json_reads_the_profile_folder_and_refuses_a_non_string() {
        let base = r#""model_dir":"/m","scratch_dir":"/s","entry":["/x"]"#;
        let spec = spec_from_json(&format!("{{{base}}}")).expect("builds");
        assert_eq!(spec.profile_dir, None);
        let spec = spec_from_json(&format!(r#"{{{base},"profile_dir":null}}"#)).expect("builds");
        assert_eq!(spec.profile_dir, None);
        let spec = spec_from_json(&format!(r#"{{{base},"profile_dir":"/r/p"}}"#)).expect("builds");
        assert_eq!(spec.profile_dir, Some(PathBuf::from("/r/p")));
        let refusal = spec_from_json(&format!(r#"{{{base},"profile_dir":3}}"#));
        assert_eq!(
            refusal.err().as_deref(),
            Some("profile_dir must be a string")
        );
    }

    #[test]
    fn spec_from_json_reads_the_scratch_cap_and_descriptor_cap() {
        let base = r#""model_dir":"/m","scratch_dir":"/s","entry":["/x"]"#;
        let spec = spec_from_json(&format!(
            "{{{base},\"scratch_cap_bytes\":1048576,\"nofile\":64}}"
        ))
        .expect("builds");
        assert_eq!(spec.scratch_cap_bytes, 1_048_576);
        assert_eq!(spec.nofile, 64);
        let spec = spec_from_json(&format!("{{{base}}}")).expect("builds");
        assert_eq!(
            spec.scratch_cap_bytes,
            crate::cage::SCRATCH_CAP_BYTES,
            "the default is the production cap"
        );
        assert_eq!(spec.nofile, crate::cage::DEFAULT_NOFILE);
    }

    #[test]
    fn spec_from_json_reads_the_base_address_space_and_defaults_to_the_converter_figure() {
        let base = r#""model_dir":"/m","scratch_dir":"/s","entry":["/x"]"#;
        let spec = spec_from_json(&format!("{{{base},\"base_bytes\":67108864}}")).expect("builds");
        assert_eq!(spec.base_bytes, 64 << 20);
        let spec = spec_from_json(&format!("{{{base}}}")).expect("builds");
        assert_eq!(spec.base_bytes, crate::cage::CHILD_BASE_BYTES);
        assert!(
            spec_from_json(&format!("{{{base},\"base_bytes\":0}}"))
                .expect("parses")
                .validate()
                .is_err(),
            "a zero base is refused at validation"
        );
    }

    #[test]
    fn spec_from_json_refuses_a_cap_above_the_production_ceiling() {
        let base = r#""model_dir":"/m","scratch_dir":"/s","entry":["/x"]"#;
        let over = format!("{{{base},\"scratch_cap_bytes\":2000000001}}");
        let parsed = spec_from_json(&over).expect("the JSON reads");
        assert!(
            parsed.validate().is_err(),
            "a caller cannot raise the scratch cap past 2 GB"
        );
        assert!(spec_from_json(&format!("{{{base},\"scratch_cap_bytes\":-1}}")).is_err());
        assert!(spec_from_json(&format!("{{{base},\"nofile\":0}}"))
            .expect("reads")
            .validate()
            .is_err());
    }

    #[test]
    fn spec_from_json_refuses_bad_device_and_bad_mount_kind() {
        let base = r#""model_dir":"/m","scratch_dir":"/s","entry":["/x"]"#;
        assert!(spec_from_json(&format!("{{{base},\"device\":\"tpu\"}}")).is_err());
        assert!(spec_from_json(&format!(
            "{{{base},\"mounts\":[{{\"kind\":\"tmpfs\",\"src\":\"a\",\"dst\":\"/b\"}}]}}"
        ))
        .is_err());
        assert!(spec_from_json(&format!("{{{base},\"nproc\":-1}}")).is_err());
    }

    #[test]
    fn spec_from_json_reads_a_single_file_mount_as_its_own_kind() {
        let base = r#""model_dir":"/m","scratch_dir":"/s","entry":["/x"]"#;
        let spec = spec_from_json(&format!(
            "{{{base},\"mounts\":[{{\"kind\":\"ro-bind-file\",\"src\":\"/cache/blobs/abc\",\"dst\":\"/model/model.bin\"}}]}}"
        ))
        .expect("a single file mount reads");
        assert_eq!(
            spec.mounts,
            vec![Mount {
                kind: MountKind::RoBindFile,
                src: "/cache/blobs/abc".into(),
                dst: "/model/model.bin".into(),
            }]
        );
    }

    #[test]
    fn spec_from_json_reads_pythonpath_as_a_list_and_defaults_to_none() {
        let base = r#""model_dir":"/m","scratch_dir":"/s","entry":["/x"]"#;
        let listed = spec_from_json(&format!(
            "{{{base},\"pythonpath\":[\"/opt/a\",\"/opt/b\"]}}"
        ))
        .expect("a list of folders reads");
        assert_eq!(
            listed.pythonpath,
            vec![PathBuf::from("/opt/a"), PathBuf::from("/opt/b")]
        );
        let absent = spec_from_json(&format!("{{{base}}}")).expect("the key is optional");
        assert!(absent.pythonpath.is_empty());
        let null =
            spec_from_json(&format!("{{{base},\"pythonpath\":null}}")).expect("null is none");
        assert!(null.pythonpath.is_empty());
    }

    #[test]
    fn spec_from_json_refuses_a_pythonpath_that_is_not_a_list_of_strings() {
        let base = r#""model_dir":"/m","scratch_dir":"/s","entry":["/x"]"#;
        for bad in ["\"/opt/a\"", "[3]", "[\"/opt/a\",null]", "{}"] {
            let text = format!("{{{base},\"pythonpath\":{bad}}}");
            assert!(spec_from_json(&text).is_err(), "{bad} must be refused");
        }
    }
}
