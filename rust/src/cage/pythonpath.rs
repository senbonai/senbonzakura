// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The folders a research child may import from, named in the spec as `pythonpath`.
//!
//! WHY IT EXISTS. The child's environment is fixed (`argv::sorted_env`), so nothing tells the measure
//! host where the app's packages live when the app runs from a source checkout or an editable install.
//! Each entry is bound read only at the same path inside the wall, and named in PYTHONPATH. PYTHONPATH
//! is the only variable this changes.
//!
//! TWO STAGES. `check_entries` is pure: it looks at the text of each entry, and runs with the rest of
//! the spec's validation, so `cage_plan` refuses the same specs as a launch. `resolve` reads the disk:
//! it canonicalises each entry, so a symlink is judged by the folder it points at, and then refuses a
//! folder that is not a directory, that lies inside or holds the model folder or the scratch folder, or
//! that is listed twice. Canonicalising resolves every `..` against the disk, so the path that gets
//! bound is the path that was checked. A `..` that somehow survives resolution is refused as well.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

/// The most entries a spec may name. The app needs two or three, so the ceiling only stops a runaway list.
pub const MAX_PYTHONPATH_ENTRIES: usize = 16;
/// The longest entry in bytes, the usual system limit for one path.
pub const MAX_PYTHONPATH_ENTRY_BYTES: usize = 4096;
/// Why an entry can't go into PYTHONPATH: Python splits the value on `;` on Windows and on `:` elsewhere, so an
/// entry holding that byte would become two folders. A Windows path keeps its drive colon.
fn separator_fault(entry: &[u8], windows: bool) -> Option<&'static str> {
    let (separator, fault) = if windows {
        (b';', "a semicolon")
    } else {
        (b':', "a colon")
    };
    entry.contains(&separator).then_some(fault)
}

/// The text rules for each entry, checked before anything touches the disk.
pub fn check_entries(entries: &[PathBuf]) -> Result<(), String> {
    if entries.len() > MAX_PYTHONPATH_ENTRIES {
        return Err(format!(
            "pythonpath names {} folders, and the most allowed is {MAX_PYTHONPATH_ENTRIES}",
            entries.len()
        ));
    }
    for entry in entries {
        if !entry.is_absolute() {
            return Err(format!(
                "the pythonpath entry {:?} is not an absolute path",
                entry.display().to_string()
            ));
        }
        let bytes = entry.as_os_str().as_encoded_bytes();
        if bytes.len() > MAX_PYTHONPATH_ENTRY_BYTES {
            return Err(format!(
                "the pythonpath entry is longer than {MAX_PYTHONPATH_ENTRY_BYTES} bytes"
            ));
        }
        if bytes.contains(&0) {
            return Err("a pythonpath entry contains a NUL byte".into());
        }
        if let Some(fault) = separator_fault(bytes, cfg!(windows)) {
            return Err(format!(
                "the pythonpath entry {:?} contains {fault}, which PYTHONPATH reads as a separator",
                entry.display().to_string()
            ));
        }
    }
    Ok(())
}

/// The entries as they will be bound: canonical, checked against the model and scratch folders, unique.
/// Returns them in the order given. An empty list touches nothing on disk.
pub fn resolve(
    entries: &[PathBuf],
    model_dir: &Path,
    scratch_dir: &Path,
) -> Result<Vec<PathBuf>, String> {
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    check_entries(entries)?;
    let model = canonical_folder(model_dir, "model folder")?;
    let scratch = canonical_folder(scratch_dir, "scratch folder")?;
    let mut resolved: Vec<PathBuf> = Vec::with_capacity(entries.len());
    for entry in entries {
        let real = fs::canonicalize(entry).map_err(|err| describe_missing(entry, &err))?;
        let shown = real.display().to_string();
        if real.components().any(|part| part == Component::ParentDir) {
            return Err(format!(
                "the pythonpath entry {shown:?} still contains a parent reference after resolution"
            ));
        }
        if !real.is_dir() {
            return Err(format!("the pythonpath entry {shown:?} is not a folder"));
        }
        let text = real
            .to_str()
            .ok_or_else(|| format!("the pythonpath entry {shown:?} is not valid UTF-8"))?;
        if let Some(fault) = separator_fault(text.as_bytes(), cfg!(windows)) {
            return Err(format!(
                "the pythonpath entry {shown:?} contains {fault}, which PYTHONPATH reads as a separator"
            ));
        }
        if real.starts_with(&model) {
            return Err(format!(
                "the pythonpath entry {shown:?} lies inside the model folder"
            ));
        }
        if model.starts_with(&real) {
            return Err(format!(
                "the pythonpath entry {shown:?} contains the model folder"
            ));
        }
        if real.starts_with(&scratch) {
            return Err(format!(
                "the pythonpath entry {shown:?} lies inside the scratch folder, which the child can write to"
            ));
        }
        if scratch.starts_with(&real) {
            return Err(format!(
                "the pythonpath entry {shown:?} contains the scratch folder"
            ));
        }
        if resolved.contains(&real) {
            return Err(format!(
                "the pythonpath entry {shown:?} is listed more than once"
            ));
        }
        resolved.push(real);
    }
    Ok(resolved)
}

fn canonical_folder(path: &Path, label: &str) -> Result<PathBuf, String> {
    fs::canonicalize(path).map_err(|err| {
        format!(
            "the {label} {:?} cannot be read to check the pythonpath: {err}",
            path.display().to_string()
        )
    })
}

fn describe_missing(entry: &Path, err: &io::Error) -> String {
    let shown = entry.display().to_string();
    match err.kind() {
        io::ErrorKind::NotFound => format!("the pythonpath entry {shown:?} does not exist"),
        _ => format!("the pythonpath entry {shown:?} cannot be read: {err}"),
    }
}

// These tests build links and byte-exact names, which only Unix has.
#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::symlink;

    /// A scratch tree under the system temporary folder, removed when the test ends.
    struct Tree(PathBuf);

    impl Tree {
        fn new(label: &str) -> Tree {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "senbonzakura-pythonpath-{label}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir(&path).expect("the test folder is new");
            Tree(path)
        }

        fn folder(&self, name: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::create_dir_all(&path).expect("the test folder is created");
            path
        }

        fn file(&self, name: &str) -> PathBuf {
            let path = self.0.join(name);
            fs::write(&path, b"not a folder").expect("the test file is written");
            path
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn refusal(result: Result<Vec<PathBuf>, String>) -> String {
        result.expect_err("the entry is refused")
    }

    #[test]
    fn an_empty_list_and_absolute_folders_pass_the_text_rules() {
        assert!(check_entries(&[]).is_ok());
        assert!(check_entries(&[PathBuf::from("/usr/lib/python3/dist-packages")]).is_ok());
    }

    #[test]
    fn the_text_rules_refuse_more_entries_than_the_ceiling() {
        let entries: Vec<PathBuf> = (0..=MAX_PYTHONPATH_ENTRIES)
            .map(|i| PathBuf::from(format!("/opt/pkg{i}")))
            .collect();
        let detail = check_entries(&entries).expect_err("too many entries");
        assert!(detail.contains("the most allowed is 16"), "{detail}");
    }

    #[test]
    fn the_text_rules_accept_exactly_the_ceiling() {
        let entries: Vec<PathBuf> = (0..MAX_PYTHONPATH_ENTRIES)
            .map(|i| PathBuf::from(format!("/opt/pkg{i}")))
            .collect();
        assert!(check_entries(&entries).is_ok());
    }

    #[test]
    fn the_text_rules_refuse_a_relative_entry_and_an_empty_one() {
        for bad in ["usr/lib", "", "./pkg"] {
            let detail = check_entries(&[PathBuf::from(bad)]).expect_err("not absolute");
            assert!(detail.contains("is not an absolute path"), "{detail}");
        }
    }

    #[test]
    fn the_text_rules_refuse_a_nul_byte() {
        let entry = PathBuf::from(OsStr::from_bytes(b"/opt/a\0b"));
        let detail = check_entries(&[entry]).expect_err("a NUL byte");
        assert!(detail.contains("NUL byte"), "{detail}");
    }

    #[test]
    fn the_text_rules_refuse_a_colon_because_pythonpath_splits_on_it() {
        let detail = check_entries(&[PathBuf::from("/opt/a:/etc")]).expect_err("a colon");
        assert!(detail.contains("colon"), "{detail}");
    }

    #[test]
    fn the_text_rules_refuse_an_entry_over_the_byte_limit() {
        let long = format!("/{}", "a".repeat(MAX_PYTHONPATH_ENTRY_BYTES));
        let detail = check_entries(&[PathBuf::from(long)]).expect_err("too long");
        assert!(detail.contains("longer than 4096 bytes"), "{detail}");
    }

    #[test]
    fn a_parent_reference_is_resolved_against_the_disk_and_the_real_folder_is_bound() {
        let tree = Tree::new("dotdot");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let pkgs = tree.folder("pkgs");
        let detour = tree.0.join("pkgs/../pkgs");
        let resolved = resolve(&[detour], &model, &scratch).expect("accepted");
        assert_eq!(resolved, vec![fs::canonicalize(&pkgs).expect("real path")]);
    }

    #[test]
    fn resolving_an_empty_list_reads_nothing_so_missing_folders_do_not_matter() {
        let resolved = resolve(
            &[],
            Path::new("/no/such/model"),
            Path::new("/no/such/scratch"),
        );
        assert_eq!(resolved, Ok(Vec::new()));
    }

    #[test]
    fn a_missing_entry_is_refused_as_missing() {
        let tree = Tree::new("missing");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let detail = refusal(resolve(&[tree.0.join("absent")], &model, &scratch));
        assert!(detail.contains("does not exist"), "{detail}");
    }

    #[test]
    fn an_entry_that_cannot_be_read_for_another_reason_is_refused_with_the_reason() {
        let tree = Tree::new("unreadable");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let file = tree.file("plain");
        let detail = refusal(resolve(&[file.join("below")], &model, &scratch));
        assert!(detail.contains("cannot be read"), "{detail}");
    }

    #[test]
    fn a_file_is_refused_because_only_a_folder_can_be_imported_from() {
        let tree = Tree::new("file");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let file = tree.file("module.py");
        let detail = refusal(resolve(&[file], &model, &scratch));
        assert!(detail.contains("is not a folder"), "{detail}");
    }

    #[test]
    fn a_folder_is_returned_in_its_canonical_form() {
        let tree = Tree::new("canonical");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let real = tree.folder("pkgs");
        let alias = tree.0.join("alias");
        symlink(&real, &alias).expect("the alias is made");
        let resolved = resolve(std::slice::from_ref(&alias), &model, &scratch).expect("accepted");
        assert_eq!(resolved, vec![fs::canonicalize(&real).expect("real path")]);
    }

    #[test]
    fn an_entry_inside_the_model_folder_is_refused() {
        let tree = Tree::new("inside-model");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let inner = tree.folder("model/vendored");
        let detail = refusal(resolve(&[inner], &model, &scratch));
        assert!(detail.contains("inside the model folder"), "{detail}");
    }

    #[test]
    fn the_model_folder_itself_is_refused_as_an_entry() {
        let tree = Tree::new("model-itself");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let detail = refusal(resolve(std::slice::from_ref(&model), &model, &scratch));
        assert!(detail.contains("inside the model folder"), "{detail}");
    }

    #[test]
    fn a_symlink_that_points_into_the_model_folder_is_refused_by_what_it_points_at() {
        let tree = Tree::new("link-into-model");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let inner = tree.folder("model/code");
        let alias = tree.0.join("innocent");
        symlink(&inner, &alias).expect("the alias is made");
        let detail = refusal(resolve(&[alias], &model, &scratch));
        assert!(detail.contains("inside the model folder"), "{detail}");
    }

    #[test]
    fn an_entry_inside_the_scratch_folder_is_refused() {
        let tree = Tree::new("inside-scratch");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let inner = tree.folder("scratch/lib");
        let detail = refusal(resolve(&[inner], &model, &scratch));
        assert!(detail.contains("inside the scratch folder"), "{detail}");
    }

    #[test]
    fn an_entry_that_contains_the_model_folder_is_refused() {
        let tree = Tree::new("contains-model");
        let model = tree.folder("home/model");
        let scratch = tree.folder("scratch");
        let detail = refusal(resolve(&[tree.0.join("home")], &model, &scratch));
        assert!(detail.contains("contains the model folder"), "{detail}");
    }

    #[test]
    fn an_entry_that_contains_the_scratch_folder_is_refused() {
        let tree = Tree::new("contains-scratch");
        let model = tree.folder("model");
        let scratch = tree.folder("home/scratch");
        let detail = refusal(resolve(&[tree.0.join("home")], &model, &scratch));
        assert!(detail.contains("contains the scratch folder"), "{detail}");
    }

    #[test]
    fn the_filesystem_root_is_refused_because_it_contains_everything() {
        let tree = Tree::new("root");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let detail = refusal(resolve(&[PathBuf::from("/")], &model, &scratch));
        assert!(detail.contains("contains the model folder"), "{detail}");
    }

    #[test]
    fn a_folder_listed_twice_is_refused_even_through_an_alias() {
        let tree = Tree::new("twice");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let real = tree.folder("pkgs");
        let alias = tree.0.join("alias");
        symlink(&real, &alias).expect("the alias is made");
        let detail = refusal(resolve(&[real, alias], &model, &scratch));
        assert!(detail.contains("more than once"), "{detail}");
    }

    #[test]
    fn two_distinct_folders_are_returned_in_the_order_given() {
        let tree = Tree::new("order");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let first = tree.folder("first");
        let second = tree.folder("second");
        let resolved =
            resolve(&[second.clone(), first.clone()], &model, &scratch).expect("accepted");
        assert_eq!(resolved, vec![second, first]);
    }

    #[test]
    fn a_missing_model_folder_is_refused_before_any_entry_is_read() {
        let tree = Tree::new("no-model");
        let scratch = tree.folder("scratch");
        let pkg = tree.folder("pkg");
        let detail = refusal(resolve(&[pkg], &tree.0.join("absent-model"), &scratch));
        assert!(detail.contains("model folder"), "{detail}");
        assert!(detail.contains("cannot be read"), "{detail}");
    }

    #[test]
    fn a_missing_scratch_folder_is_refused_before_any_entry_is_read() {
        let tree = Tree::new("no-scratch");
        let model = tree.folder("model");
        let pkg = tree.folder("pkg");
        let detail = refusal(resolve(&[pkg], &model, &tree.0.join("absent-scratch")));
        assert!(detail.contains("scratch folder"), "{detail}");
    }

    #[test]
    fn a_folder_whose_name_is_not_valid_utf8_is_refused_because_the_variable_is_text() {
        let tree = Tree::new("utf8");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let odd = tree.0.join(OsStr::from_bytes(b"pk\xffg"));
        fs::create_dir(&odd).expect("the odd folder is made");
        let detail = refusal(resolve(&[odd], &model, &scratch));
        assert!(detail.contains("not valid UTF-8"), "{detail}");
    }

    #[test]
    fn a_folder_whose_real_path_holds_a_colon_is_refused_after_canonicalising() {
        let tree = Tree::new("colon");
        let model = tree.folder("model");
        let scratch = tree.folder("scratch");
        let odd = tree.folder("a:b");
        let alias = tree.0.join("aliased");
        symlink(&odd, &alias).expect("the alias is made");
        let detail = refusal(resolve(&[alias], &model, &scratch));
        assert!(detail.contains("contains a colon"), "{detail}");
    }
}

#[cfg(test)]
mod separator_tests {
    use super::*;

    #[test]
    fn a_windows_drive_path_is_not_split_on_windows() {
        let entry = br"C:\Users\person\app\src";
        assert_eq!(separator_fault(entry, true), None);
        assert_eq!(separator_fault(entry, false), Some("a colon"));
        assert_eq!(separator_fault(br"C:\a;C:\b", true), Some("a semicolon"));
        assert_eq!(separator_fault(b"/usr/lib/a;b", false), None);
    }

    #[cfg(windows)]
    #[test]
    fn a_real_windows_folder_passes_the_text_and_disk_rules() {
        let base = std::env::temp_dir().join(format!("sbz-pythonpath-{}", std::process::id()));
        let folders = ["packages", "model", "scratch"].map(|name| base.join(name));
        for folder in &folders {
            fs::create_dir_all(folder).expect("the test folder is made");
        }
        let [packages, model, scratch] = folders;
        let entries = vec![packages];
        let text = check_entries(&entries);
        let disk = resolve(&entries, &model, &scratch);
        fs::remove_dir_all(&base).expect("the test folder is removed");
        assert_eq!(text, Ok(()));
        assert_eq!(disk.map(|found| found.len()), Ok(1));
    }
}
