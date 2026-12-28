// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The sandbox wall's three operations for Python: the bubblewrap argument list, the frame reader
//! and the egress validator. Each takes and returns text, so the boundary is plain strings and the
//! Python wall tests can run the same assertions against the Python wall and this one.
//!
//! The argument list is built from the inputs the caller gives. `bwrap` is the binary the caller
//! found, and None means the bare name, as the Python builder does when none is installed. The
//! graphics card nodes are the ones the caller probed. Nothing here reads the host.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::cage::{argv, egress, ipc, json};

/// The reason given on every platform that has no bubblewrap wall. Plain words for the caller, with no
/// mechanism name in it beyond the one the person can look up.
const NOT_LINUX: &str =
    "the bubblewrap wall runs only on Linux, so this computer has no argument list to give";

/// The argument list for one spec, as a JSON array of strings. The spec is the JSON that
/// `json::spec_from_json` reads, so an unknown key is refused rather than ignored.
///
/// The list is a bubblewrap command line, so it is built only where bubblewrap runs. `linux` is the
/// platform the caller is on; `wall_argv` passes the real one, and the tests pass both.
pub fn argv_for_platform(
    linux: bool,
    spec_json: &str,
    bwrap: Option<&str>,
    gpu_nodes: &[String],
) -> Result<String, String> {
    if !linux {
        return Err(NOT_LINUX.into());
    }
    argv_text(spec_json, bwrap, gpu_nodes)
}

/// The argument list for one spec, as a JSON array of strings. See `argv_for_platform` for the
/// platform check, which this function does not make.
pub fn argv_text(
    spec_json: &str,
    bwrap: Option<&str>,
    gpu_nodes: &[String],
) -> Result<String, String> {
    let spec = json::spec_from_json(spec_json)?;
    spec.validate()?;
    let mut nodes = Vec::with_capacity(gpu_nodes.len());
    for node in gpu_nodes {
        if !is_allowed_gpu_node(node) {
            return Err(format!(
                "the graphics card node {node:?} is not one the wall may pass"
            ));
        }
        nodes.push(PathBuf::from(node));
    }
    let items = argv::linux_argv(bwrap.unwrap_or("bwrap"), &spec, &nodes);
    Ok(json::string_array(&items))
}

/// A node is allowed when it sits directly under `/dev` with one of the known prefixes and carries
/// no `..` segment, so a caller cannot name a path that climbs out of the device folder.
fn is_allowed_gpu_node(node: &str) -> bool {
    node.starts_with("/dev/")
        && !node.split('/').any(|segment| segment == "..")
        && argv::GPU_NODE_PREFIXES
            .iter()
            .any(|prefix| node.starts_with(prefix))
}

/// Runs one operation behind `catch_unwind`, so a bug in a parser becomes a plain refusal and never
/// unwinds into the interpreter. Kept free of Python types so the refusal can be tested without one.
fn guarded_text(
    what: &str,
    operation: impl FnOnce() -> Result<String, String>,
) -> Result<String, String> {
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(outcome) => outcome,
        Err(_) => Err(format!(
            "the wall could not finish {what}, so it is refused"
        )),
    }
}

fn guarded(what: &str, operation: impl FnOnce() -> Result<String, String>) -> PyResult<String> {
    guarded_text(what, operation).map_err(PyValueError::new_err)
}

/// The bubblewrap argument list for `spec` (JSON text), as a JSON array of strings.
#[pyfunction]
#[pyo3(signature = (spec, bwrap, gpu_nodes))]
pub fn wall_argv(spec: &str, bwrap: Option<&str>, gpu_nodes: Vec<String>) -> PyResult<String> {
    guarded("the argument list", || {
        argv_for_platform(cfg!(target_os = "linux"), spec, bwrap, &gpu_nodes)
    })
}

/// One frame body checked against the reader's caps. Returns the body as text, which parses to the
/// same object the Python reader returns.
#[pyfunction]
#[pyo3(signature = (body))]
pub fn wall_ipc_parse(body: &[u8]) -> PyResult<String> {
    guarded("the frame", || ipc::decode_frame(body))
}

/// One egress frame checked against the fixed contract. Returns the frame as JSON text.
#[pyfunction]
#[pyo3(signature = (text))]
pub fn wall_egress_validate(text: &str) -> PyResult<String> {
    guarded("the egress frame", || egress::validate_egress(text))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "/tmp";

    fn spec(extra: &str) -> String {
        format!(
            "{{\"model_dir\":\"{MODEL}\",\"scratch_dir\":\"/var/empty\",\"entry\":[\"/bin/true\"]{extra}}}"
        )
    }

    #[test]
    fn off_linux_the_argument_list_is_refused_in_plain_words() {
        let err = argv_for_platform(false, &spec(""), Some("/usr/bin/bwrap"), &[])
            .expect_err("no bubblewrap off Linux");
        assert_eq!(err, NOT_LINUX);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn on_linux_the_argument_list_is_built_for_the_platform() {
        let text = argv_for_platform(true, &spec(""), Some("/usr/bin/bwrap"), &[]).expect("builds");
        assert!(text.starts_with("[\"/usr/bin/bwrap\""));
    }

    // The fixtures use Linux paths (`/tmp`, `/usr/bin/bwrap`, `/dev/nvidia0`). Those are not absolute host
    // paths on Windows, where the spec check refuses them before any bubblewrap text is built, so these
    // tests exist only where bubblewrap does.
    #[test]
    #[cfg(target_os = "linux")]
    fn the_argument_list_starts_with_the_bare_root_tmpfs() {
        let text = argv_text(&spec(""), Some("/usr/bin/bwrap"), &[]).expect("a valid spec builds");
        let items = json::parse(&text).expect("the output is JSON");
        let json::Value::Arr(list) = items else {
            panic!("the argument list is a JSON array");
        };
        assert_eq!(list[0], json::Value::Str("/usr/bin/bwrap".into()));
        assert_eq!(list[1], json::Value::Str("--tmpfs".into()));
        assert_eq!(list[2], json::Value::Str("/".into()));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn no_installed_binary_means_the_bare_name() {
        let text = argv_text(&spec(""), None, &[]).expect("a valid spec builds");
        assert!(text.starts_with("[\"bwrap\""));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn an_allowed_gpu_node_is_bound_in_the_argument_list() {
        let nodes = vec!["/dev/nvidia0".to_string()];
        let text = argv_text(&spec(""), Some("/usr/bin/bwrap"), &nodes).expect("builds");
        assert!(text.contains("\"--dev-bind\",\"/dev/nvidia0\",\"/dev/nvidia0\""));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_gpu_node_outside_the_device_folder_is_refused() {
        for node in [
            "/etc/passwd",
            "/dev/sda",
            "/dev/nvidia/../../etc/shadow",
            "nvidia0",
        ] {
            let err =
                argv_text(&spec(""), None, &[node.to_string()]).expect_err("the node is refused");
            assert!(err.contains("not one the wall may pass"), "{node}: {err}");
        }
    }

    #[test]
    fn a_spec_with_an_unknown_key_is_refused() {
        let err = argv_text(&spec(",\"gpuu\":true"), None, &[]).expect_err("refused");
        assert!(err.contains("unknown key"), "{err}");
    }

    #[test]
    fn a_spec_that_fails_validation_is_refused() {
        let text = "{\"model_dir\":\"relative/model\",\"scratch_dir\":\"/var/empty\",\"entry\":[\"/bin/true\"]}";
        assert!(argv_text(text, None, &[]).is_err());
    }

    #[test]
    fn the_frame_reader_returns_the_body_for_a_valid_object() {
        let text = wall_ipc_parse(br#"{"op":"ok"}"#).expect("a valid frame");
        assert_eq!(text, r#"{"op":"ok"}"#);
    }

    #[test]
    fn the_frame_reader_refuses_a_non_object() {
        assert!(wall_ipc_parse(b"[]").is_err());
    }

    #[test]
    fn the_egress_validator_returns_a_valid_frame() {
        let text = wall_egress_validate(r#"{"type":"egress_more","count":2}"#).expect("valid");
        assert!(text.contains("egress_more"));
    }

    #[test]
    fn the_egress_validator_refuses_an_unknown_type() {
        assert!(wall_egress_validate(r#"{"type":"heartbeat"}"#).is_err());
    }

    #[test]
    fn a_panic_inside_an_operation_is_a_value_error_not_an_unwind() {
        let err = guarded_text("the test", || panic!("boom")).expect_err("a panic is refused");
        assert!(err.contains("could not finish the test"), "{err}");
    }
}
