// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! What a walk means, as a report. The states, the import lists and the notes are the same strings
//! the Python scanner writes, because the app shows them and the parity test compares them.

use crate::caps::{MAX_REPORTED_IMPORTS, MAX_STRINGS};
use crate::digest;
use crate::walk::Walk;

pub const TENSOR_ONLY: &str = "tensor_only";
pub const IMPORTS: &str = "imports";
pub const UNVERIFIED: &str = "unverified";
pub const NOT_A_PICKLE: &str = "not_a_pickle";

pub const TOO_LARGE_NOTE: &str = "it is too large or too long to check completely";
pub const NOT_PARSED_NOTE: &str = "it doesn't parse as a pickle, so it can't run code";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub path: String,
    pub kind: String,
    pub state: &'static str,
    pub note: Option<String>,
    pub imports: Vec<String>,
    pub more_imports: usize,
    pub safe_imports: usize,
    pub strings: Vec<String>,
    /// Set only for `imports`: the v2 digest of the payload (see `digest`), `None` for every other state.
    pub fingerprint: Option<String>,
}

impl Report {
    pub fn unverified(path: &str, kind: &str, note: &str) -> Self {
        Self::bare(path, kind, UNVERIFIED, Some(note.to_string()))
    }

    pub fn not_a_pickle(path: &str, kind: &str, note: &str) -> Self {
        Self::bare(path, kind, NOT_A_PICKLE, Some(note.to_string()))
    }

    fn bare(path: &str, kind: &str, state: &'static str, note: Option<String>) -> Self {
        Self {
            path: path.to_string(),
            kind: kind.to_string(),
            state,
            note,
            imports: Vec::new(),
            more_imports: 0,
            safe_imports: 0,
            strings: Vec::new(),
            fingerprint: None,
        }
    }
}

/// The verdict for one walk. Any unsafe import makes it `imports`, even when the walk was cut
/// short, because a name that would run code is reported whatever else is unknown.
pub fn verdict(path: &str, kind: &str, walk: &Walk) -> Report {
    let unsafe_names: Vec<&String> = walk
        .imports
        .iter()
        .filter(|name| !is_safe_import(name))
        .collect();
    let safe_imports = walk.imports.len() - unsafe_names.len();
    if !unsafe_names.is_empty() {
        let names: Vec<&str> = unsafe_names.iter().map(|name| name.as_str()).collect();
        let shape = digest::shape_digest(&walk.shape_ops);
        return Report {
            path: path.to_string(),
            kind: kind.to_string(),
            state: IMPORTS,
            note: None,
            imports: names
                .iter()
                .take(MAX_REPORTED_IMPORTS)
                .map(|name| (*name).to_string())
                .collect(),
            more_imports: unsafe_names.len().saturating_sub(MAX_REPORTED_IMPORTS),
            safe_imports,
            strings: walk.strings.clone(),
            fingerprint: Some(digest::payload_fingerprint(&names, &shape)),
        };
    }
    let (state, note) = if walk.incomplete() {
        (UNVERIFIED, Some(TOO_LARGE_NOTE))
    } else if walk.ended == 0 {
        (NOT_A_PICKLE, Some(NOT_PARSED_NOTE))
    } else {
        (TENSOR_ONLY, None)
    };
    Report {
        path: path.to_string(),
        kind: kind.to_string(),
        state,
        note: note.map(str::to_string),
        imports: Vec::new(),
        more_imports: 0,
        safe_imports,
        strings: Vec::new(),
        fingerprint: None,
    }
}

/// One report for a container, from the reports of what it holds. The worst state wins, and an
/// import anywhere beats an unverified member, which beats a clean one.
pub fn combine(path: &str, kind: &str, reports: &[Report], empty_note: &str) -> Report {
    if reports.is_empty() {
        return Report::not_a_pickle(path, kind, empty_note);
    }
    let found: Vec<&Report> = reports.iter().filter(|r| r.state == IMPORTS).collect();
    let imports: std::collections::BTreeSet<&str> = found
        .iter()
        .flat_map(|r| r.imports.iter().map(String::as_str))
        .collect();
    let more: usize = reports.iter().map(|r| r.more_imports).sum();
    let safe: usize = reports.iter().map(|r| r.safe_imports).sum();
    if !imports.is_empty() {
        let where_found: std::collections::BTreeSet<&str> =
            found.iter().map(|r| r.path.as_str()).collect();
        let joined = where_found.iter().copied().collect::<Vec<_>>().join("; ");
        let note = (joined != path).then(|| format!("found in {joined}"));
        let strings: Vec<String> = found
            .iter()
            .flat_map(|r| r.strings.iter().cloned())
            .take(MAX_STRINGS)
            .collect();
        let members: Vec<&str> = found
            .iter()
            .filter_map(|r| r.fingerprint.as_deref())
            .collect();
        let shown: Vec<String> = imports
            .iter()
            .take(MAX_REPORTED_IMPORTS)
            .map(|s| (*s).to_string())
            .collect();
        return Report {
            path: path.to_string(),
            kind: kind.to_string(),
            state: IMPORTS,
            note,
            more_imports: more + imports.len().saturating_sub(MAX_REPORTED_IMPORTS),
            imports: shown,
            safe_imports: safe,
            strings,
            fingerprint: (!members.is_empty()).then(|| digest::combined_fingerprint(&members)),
        };
    }
    if let Some(trouble) = reports.iter().find(|r| r.state == UNVERIFIED) {
        let why = trouble.note.as_deref().unwrap_or("unknown reason");
        let mut report = Report::unverified(path, kind, &format!("{}: {why}", trouble.path));
        report.safe_imports = safe;
        return report;
    }
    if reports.iter().any(|r| r.state == TENSOR_ONLY) {
        let mut report = Report::bare(path, kind, TENSOR_ONLY, None);
        report.safe_imports = safe;
        return report;
    }
    Report::not_a_pickle(path, kind, empty_note)
}

const SAFE_TORCH: [&str; 10] = [
    "torch._utils._rebuild_tensor",
    "torch._utils._rebuild_tensor_v2",
    "torch._utils._rebuild_parameter",
    "torch._utils._rebuild_parameter_with_state",
    "torch.Size",
    "torch.device",
    "torch.storage.UntypedStorage",
    "torch.storage.TypedStorage",
    "collections.OrderedDict",
    "_codecs.encode",
];

const SAFE_NUMPY: [&str; 4] = [
    "numpy.core.multiarray._reconstruct",
    "numpy._core.multiarray._reconstruct",
    "numpy.ndarray",
    "numpy.dtype",
];

const TORCH_STORAGE: [&str; 10] = [
    "FloatStorage",
    "DoubleStorage",
    "HalfStorage",
    "BFloat16Storage",
    "LongStorage",
    "IntStorage",
    "ShortStorage",
    "CharStorage",
    "ByteStorage",
    "BoolStorage",
];

const TORCH_DTYPE: [&str; 15] = [
    "float16",
    "float32",
    "float64",
    "bfloat16",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bool",
    "complex64",
    "complex128",
];

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// The Python patterns end in `$`, which also matches before one final newline. The strip below
/// keeps that behaviour, so `torch.FloatStorage\n` is safe in both scanners.
fn without_final_newline(name: &str) -> &str {
    name.strip_suffix('\n').unwrap_or(name)
}

/// True for the names PyTorch's own weights-only loader accepts, which cannot run code.
pub fn is_safe_import(qualified: &str) -> bool {
    if SAFE_TORCH.contains(&qualified) || SAFE_NUMPY.contains(&qualified) {
        return true;
    }
    let Some(rest) = without_final_newline(qualified).strip_prefix("torch.") else {
        return false;
    };
    TORCH_DTYPE.contains(&rest) || TORCH_STORAGE.contains(&rest) || complex_storage(rest)
}

/// `Complex\w*Storage`
fn complex_storage(rest: &str) -> bool {
    rest.strip_prefix("Complex")
        .and_then(|tail| tail.strip_suffix("Storage"))
        .is_some_and(|middle| middle.chars().all(is_word))
}

/// `^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$`: two or more dotted identifiers.
pub fn is_dotted_name(name: &str) -> bool {
    let body = without_final_newline(name);
    let mut parts = 0;
    for part in body.split('.') {
        let mut chars = part.chars();
        match chars.next() {
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
            _ => return false,
        }
        if !chars.all(is_word) {
            return false;
        }
        parts += 1;
    }
    parts >= 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_torch_loader_names_are_safe_and_a_shell_is_not() {
        assert!(is_safe_import("torch._utils._rebuild_tensor_v2"));
        assert!(is_safe_import("torch.FloatStorage"));
        assert!(is_safe_import("torch.ComplexFloatStorage"));
        assert!(is_safe_import("torch.uint8"));
        assert!(is_safe_import("numpy.dtype"));
        assert!(!is_safe_import("os.system"));
        assert!(!is_safe_import("torch.FloatStorageX"));
        assert!(!is_safe_import("torch.ComplexStorageX"));
        assert!(!is_safe_import("torch.float128"));
    }

    #[test]
    fn a_final_newline_is_ignored_by_the_storage_patterns_only() {
        assert!(is_safe_import("torch.FloatStorage\n"));
        assert!(!is_safe_import("torch.float128\n"));
        assert!(!is_safe_import("numpy.dtype\n"));
    }

    #[test]
    fn dotted_names_need_two_identifiers() {
        assert!(is_dotted_name("os.system"));
        assert!(is_dotted_name("a.b.c\n"));
        assert!(!is_dotted_name("system"));
        assert!(!is_dotted_name("os.1bad"));
        assert!(!is_dotted_name("os..system"));
        assert!(!is_dotted_name(""));
    }
}
