// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The link rule on real symlinks in a scratch folder. Every escape target lives outside the model's
//! folder and the shared blob folder, and the tests check the refusal text and that the rule answers
//! without reading the outside file. The Python suite this ports is `tests/test_cachepaths.py`.
//!
//! The tests that build links are Unix-only: on Windows the rule refuses a link outright, so the
//! Windows answers are pinned by the parity goldens and by the Windows tests at the end of this file.
#![cfg_attr(not(unix), allow(dead_code))]

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sz_cachepaths::disk::{Disk, OsDisk};
use sz_cachepaths::{
    is_within, model_folder, resolve_within, resolve_within_on, MAX_LINKS, MAX_RECORD_BYTES,
};

const SENTINEL: &[u8] = b"OUTSIDE-SENTINEL-BYTES";
const MECHANISM_WORDS: &[&str] = &[
    "sandbox",
    "cage",
    "jail",
    "bubblewrap",
    "namespace",
    "seccomp",
    "container",
    "isolation",
    "appcontainer",
    "seatbelt",
    "job object",
    "landlock",
    "chroot",
];

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A scratch folder that is removed when the test ends. It is named from the process, a counter and the
/// clock, so two tests never share one.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("sz-cachepaths-{}-{n}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).expect("scratch folder");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn link_file(target: &Path, link: &Path) {
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).expect("symlink");
    #[cfg(windows)]
    std::os::windows::fs::symlink_file(target, link).expect("symlink");
}

fn link_dir(target: &Path, link: &Path) {
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).expect("symlink");
    #[cfg(windows)]
    std::os::windows::fs::symlink_dir(target, link).expect("symlink");
}

fn s(path: &Path) -> String {
    path.to_str().expect("test paths are text").to_string()
}

fn real(path: &Path) -> String {
    OsDisk.canonicalize(&s(path)).expect("canonical")
}

/// A real Hugging Face cache: a snapshot whose files are links into blobs. `shared` puts the bytes in
/// `<hub>/blobs/ab/` with a `.refs` record each, and the model's own `blobs/` holds links into it.
fn hf_layout(tmp: &Path, shared: bool, record: bool) -> (PathBuf, PathBuf) {
    let hub = tmp.join("hub");
    let model = hub.join("models--org--name");
    if shared {
        let store = hub.join("blobs").join("ab");
        fs::create_dir_all(&store).expect("store");
        for (name, payload) in [("wtsha", &b"weights"[..]), ("cfgsha", &b"{}"[..])] {
            fs::write(store.join(name), payload).expect("blob");
            if record {
                fs::write(
                    store.join(format!("{name}.refs")),
                    format!("models--org--name/blobs/{name}\n"),
                )
                .expect("refs");
            }
        }
        let model_blobs = model.join("blobs");
        fs::create_dir_all(&model_blobs).expect("model blobs");
        for name in ["wtsha", "cfgsha"] {
            link_file(
                Path::new(&format!("../../blobs/ab/{name}")),
                &model_blobs.join(name),
            );
        }
    } else {
        let blobs = model.join("blobs");
        fs::create_dir_all(&blobs).expect("blobs");
        fs::write(blobs.join("wtsha"), b"weights").expect("blob");
        fs::write(blobs.join("cfgsha"), b"{}").expect("blob");
    }
    let snapshot = hub.join("models--org--name").join("snapshots").join("rev1");
    fs::create_dir_all(&snapshot).expect("snapshot");
    link_file(
        Path::new("../../blobs/wtsha"),
        &snapshot.join("model.safetensors"),
    );
    link_file(
        Path::new("../../blobs/cfgsha"),
        &snapshot.join("config.json"),
    );
    (hub, snapshot)
}

fn refusal_text(result: Result<String, sz_cachepaths::LinkRefused>) -> String {
    match result {
        Ok(value) => panic!("expected a refusal, got {value}"),
        Err(refused) => refused.message().to_string(),
    }
}

#[test]
#[cfg(unix)]
fn hf_cache_symlinks_inside_root_are_accepted() {
    for (case, shared) in [("plain", false), ("shared", true)] {
        let scratch = Scratch::new();
        let (hub, snapshot) = hf_layout(&scratch.0.join(case), shared, true);
        let root = model_folder(&s(&snapshot));
        assert_eq!(root, s(&hub.join("models--org--name")));
        let resolved =
            resolve_within(&s(&snapshot.join("model.safetensors")), &root).expect("inside");
        assert!(resolved.ends_with("wtsha"), "{resolved}");
    }
}

#[test]
#[cfg(unix)]
fn a_shared_blob_is_followed_when_its_record_has_crlf_and_other_models() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), true, true);
    fs::write(
        hub.join("blobs").join("ab").join("wtsha.refs"),
        b"models--other--model/blobs/wtsha\r\n  models--org--name/blobs/wtsha \r\n",
    )
    .expect("refs");
    let root = model_folder(&s(&snapshot));
    assert!(resolve_within(&s(&snapshot.join("model.safetensors")), &root).is_ok());
}

#[test]
fn the_root_is_the_model_folder_whether_given_the_snapshot_or_the_model_folder() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), true, true);
    let repo = s(&hub.join("models--org--name"));
    assert_eq!(model_folder(&repo), repo);
    assert_eq!(model_folder(&s(&snapshot)), repo);
    let plain = scratch.path().join("not-a-cache");
    fs::create_dir_all(&plain).expect("plain");
    assert_eq!(model_folder(&s(&plain)), s(&plain));
}

#[test]
#[cfg(unix)]
fn a_symlink_escaping_the_cache_root_is_refused() {
    let scratch = Scratch::new();
    let (_hub, snapshot) = hf_layout(scratch.path(), false, true);
    let outside = scratch.path().join("outside.bin");
    fs::write(&outside, SENTINEL).expect("outside");
    let link = snapshot.join("model.safetensors");
    let root = model_folder(&s(&snapshot));
    fs::remove_file(&link).expect("remove");
    link_file(&outside, &link);
    let text = refusal_text(resolve_within(&s(&link), &root));
    assert!(
        text.ends_with("is a link to somewhere outside the model's folder, so it wasn't read."),
        "{text}"
    );
    fs::remove_file(&link).expect("remove");
    link_file(Path::new("../../../../outside.bin"), &link);
    assert!(refusal_text(resolve_within(&s(&link), &root)).contains("outside the model's folder"));
}

#[test]
#[cfg(unix)]
fn a_link_into_a_sibling_folder_whose_name_extends_the_model_is_refused() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), false, true);
    let sibling = hub.join("models--org--name-extra").join("blobs");
    fs::create_dir_all(&sibling).expect("sibling");
    fs::write(sibling.join("wtsha"), SENTINEL).expect("sibling blob");
    let link = snapshot.join("model.safetensors");
    let root = model_folder(&s(&snapshot));
    fs::remove_file(&link).expect("remove");
    link_file(
        Path::new("../../../models--org--name-extra/blobs/wtsha"),
        &link,
    );
    let text = refusal_text(resolve_within(&s(&link), &root));
    assert!(text.contains("outside the model's folder"), "{text}");
}

#[test]
#[cfg(unix)]
fn a_link_to_another_models_blob_is_refused() {
    let scratch = Scratch::new();
    let cache = scratch.path().join("hub");
    let other = cache.join("models--other--model").join("blobs");
    fs::create_dir_all(&other).expect("other");
    fs::write(other.join("othersha"), SENTINEL).expect("blob");
    let snapshot = cache
        .join("models--org--name")
        .join("snapshots")
        .join("rev1");
    fs::create_dir_all(&snapshot).expect("snapshot");
    link_file(&other.join("othersha"), &snapshot.join("model.safetensors"));
    let root = model_folder(&s(&snapshot));
    let text = refusal_text(resolve_within(
        &s(&snapshot.join("model.safetensors")),
        &root,
    ));
    assert!(text.contains("outside the model's folder"), "{text}");
}

#[test]
#[cfg(unix)]
fn a_shared_blob_another_model_owns_is_refused() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), true, true);
    let store = hub.join("blobs").join("ab");
    fs::write(store.join("othersha"), SENTINEL).expect("blob");
    fs::write(
        store.join("othersha.refs"),
        "models--other--model/blobs/othersha\n",
    )
    .expect("refs");
    link_file(
        Path::new("../../blobs/ab/othersha"),
        &hub.join("models--org--name").join("blobs").join("othersha"),
    );
    fs::remove_file(snapshot.join("model.safetensors")).expect("remove");
    link_file(
        Path::new("../../blobs/othersha"),
        &snapshot.join("model.safetensors"),
    );
    let root = model_folder(&s(&snapshot));
    let text = refusal_text(resolve_within(
        &s(&snapshot.join("model.safetensors")),
        &root,
    ));
    assert!(
        text.contains("this model's own record doesn't list, so it wasn't read"),
        "{text}"
    );
}

#[test]
#[cfg(unix)]
fn a_record_naming_this_model_under_another_entry_name_is_refused() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), true, true);
    fs::write(
        hub.join("blobs").join("ab").join("wtsha.refs"),
        "models--org--name/blobs/some-other-entry\n",
    )
    .expect("refs");
    let root = model_folder(&s(&snapshot));
    assert!(refusal_text(resolve_within(
        &s(&snapshot.join("model.safetensors")),
        &root
    ))
    .contains("this model's own record doesn't list"));
}

#[test]
#[cfg(unix)]
fn a_shared_blob_without_a_record_is_refused_in_plain_words() {
    let scratch = Scratch::new();
    let (_hub, snapshot) = hf_layout(scratch.path(), true, false);
    let root = model_folder(&s(&snapshot));
    let text = refusal_text(resolve_within(
        &s(&snapshot.join("model.safetensors")),
        &root,
    ));
    assert!(
        text.contains("whose record could not be read, so it wasn't read"),
        "{text}"
    );
}

#[test]
#[cfg(unix)]
fn an_unreadable_oversized_or_non_text_record_is_refused() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), true, true);
    let record = hub.join("blobs").join("ab").join("wtsha.refs");
    let root = model_folder(&s(&snapshot));
    let link = s(&snapshot.join("model.safetensors"));

    fs::remove_file(&record).expect("remove");
    fs::create_dir(&record).expect("dir");
    assert!(refusal_text(resolve_within(&link, &root)).contains("whose record could not be read"));
    fs::remove_dir(&record).expect("rmdir");

    fs::write(&record, vec![b'x'; MAX_RECORD_BYTES + 1]).expect("oversized");
    assert!(refusal_text(resolve_within(&link, &root)).contains("whose record could not be read"));

    fs::write(&record, b"\xff\xfe models--org--name/blobs/wtsha").expect("bad utf8");
    assert!(refusal_text(resolve_within(&link, &root)).contains("whose record could not be read"));
}

#[test]
#[cfg(unix)]
fn a_record_exactly_at_the_size_limit_is_read() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), true, true);
    let line = "models--org--name/blobs/wtsha\n";
    let padding = "#".repeat(MAX_RECORD_BYTES - line.len());
    fs::write(
        hub.join("blobs").join("ab").join("wtsha.refs"),
        format!("{line}{padding}"),
    )
    .expect("refs");
    assert!(resolve_within(
        &s(&snapshot.join("model.safetensors")),
        &model_folder(&s(&snapshot))
    )
    .is_ok());
}

#[test]
#[cfg(unix)]
fn a_record_with_python_only_line_breaks_and_separators_is_read() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), true, true);
    let refs = hub.join("blobs").join("ab").join("wtsha.refs");
    fs::write(
        &refs,
        "junk\x1cmodels--org--name/blobs/wtsha\u{2028}other\n",
    )
    .expect("refs");
    assert!(resolve_within(
        &s(&snapshot.join("model.safetensors")),
        &model_folder(&s(&snapshot))
    )
    .is_ok());
}

#[test]
#[cfg(unix)]
fn a_record_with_a_byte_order_mark_is_refused() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), true, true);
    fs::write(
        hub.join("blobs").join("ab").join("wtsha.refs"),
        "\u{feff}models--org--name/blobs/wtsha\n",
    )
    .expect("refs");
    assert!(refusal_text(resolve_within(
        &s(&snapshot.join("model.safetensors")),
        &model_folder(&s(&snapshot))
    ))
    .contains("this model's own record doesn't list"));
}

#[test]
#[cfg(unix)]
fn a_snapshot_link_straight_into_the_shared_store_is_refused() {
    let scratch = Scratch::new();
    let (_hub, snapshot) = hf_layout(scratch.path(), true, true);
    fs::remove_file(snapshot.join("model.safetensors")).expect("remove");
    link_file(
        Path::new("../../../blobs/ab/wtsha"),
        &snapshot.join("model.safetensors"),
    );
    assert!(refusal_text(resolve_within(
        &s(&snapshot.join("model.safetensors")),
        &model_folder(&s(&snapshot))
    ))
    .contains("this model's own record doesn't list"));
}

#[test]
#[cfg(unix)]
fn a_link_into_the_hub_outside_its_blob_store_is_refused() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), true, true);
    let elsewhere = hub.join("other");
    fs::create_dir_all(&elsewhere).expect("other");
    fs::write(elsewhere.join("x.bin"), SENTINEL).expect("x");
    let model_blobs = hub.join("models--org--name").join("blobs");
    fs::remove_file(model_blobs.join("wtsha")).expect("remove");
    link_file(Path::new("../../other/x.bin"), &model_blobs.join("wtsha"));
    assert!(refusal_text(resolve_within(
        &s(&snapshot.join("model.safetensors")),
        &model_folder(&s(&snapshot))
    ))
    .contains("outside the model's folder"));
}

#[test]
#[cfg(unix)]
fn a_folder_that_is_not_a_model_gets_no_shared_store() {
    let scratch = Scratch::new();
    let (hub, _snapshot) = hf_layout(scratch.path(), true, true);
    let stray = hub.join("not-a-model");
    fs::create_dir_all(&stray).expect("stray");
    link_file(
        Path::new("../blobs/ab/wtsha"),
        &stray.join("model.safetensors"),
    );
    assert!(refusal_text(resolve_within(
        &s(&stray.join("model.safetensors")),
        &s(&stray)
    ))
    .contains("outside the model's folder"));
}

#[test]
#[cfg(unix)]
fn a_symlink_loop_and_a_long_chain_are_refused() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    fs::write(folder.join("data.bin"), b"x").expect("data");
    link_file(&folder.join("b.bin"), &folder.join("a.bin"));
    link_file(&folder.join("a.bin"), &folder.join("b.bin"));
    assert!(
        refusal_text(resolve_within(&s(&folder.join("a.bin")), &s(&folder)))
            .contains("links back to itself")
    );

    for hops in [MAX_LINKS, MAX_LINKS + 1] {
        let chain = scratch.path().join(format!("chain{hops}"));
        fs::create_dir_all(&chain).expect("chain");
        fs::write(chain.join("end.bin"), b"x").expect("end");
        let mut previous = "end.bin".to_string();
        for i in 0..hops {
            let name = format!("l{i}.bin");
            link_file(&chain.join(&previous), &chain.join(&name));
            previous = name;
        }
        let result = resolve_within(&s(&chain.join(&previous)), &s(&chain));
        if hops == MAX_LINKS {
            assert!(result.expect("eight hops").ends_with("end.bin"));
        } else {
            assert!(refusal_text(result).contains("linked through too many other files to follow"));
        }
    }
}

#[test]
fn a_regular_folder_still_works_exactly_as_before() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("plain");
    fs::create_dir_all(&folder).expect("plain");
    fs::write(folder.join("model.safetensors"), b"weights").expect("weights");
    fs::write(folder.join("config.json"), "{}").expect("config");
    assert_eq!(model_folder(&s(&folder)), s(&folder));
    assert_eq!(
        resolve_within(&s(&folder.join("config.json")), &s(&folder)).expect("plain"),
        real(&folder.join("config.json"))
    );
    assert!(is_within(
        &s(&folder.join("model.safetensors")),
        &s(&folder)
    ));
}

#[test]
#[cfg(unix)]
fn an_is_within_answer_is_no_for_an_escape() {
    let scratch = Scratch::new();
    let (_hub, snapshot) = hf_layout(scratch.path(), false, true);
    let root = model_folder(&s(&snapshot));
    assert!(is_within(&s(&snapshot.join("model.safetensors")), &root));
    let outside = scratch.path().join("outside.bin");
    fs::write(&outside, SENTINEL).expect("outside");
    fs::remove_file(snapshot.join("config.json")).expect("remove");
    link_file(&outside, &snapshot.join("config.json"));
    assert!(!is_within(&s(&snapshot.join("config.json")), &root));
}

#[test]
#[cfg(unix)]
fn a_dangling_link_and_a_missing_file_resolve_to_where_they_point() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    link_file(&folder.join("gone.bin"), &folder.join("dangling.bin"));
    let resolved = resolve_within(&s(&folder.join("dangling.bin")), &s(&folder)).expect("inside");
    assert!(resolved.ends_with("gone.bin"), "{resolved}");
    assert!(resolve_within(&s(&folder.join("missing.bin")), &s(&folder))
        .expect("missing")
        .ends_with("missing.bin"));
}

#[test]
#[cfg(unix)]
fn a_directory_link_in_the_middle_of_a_path_is_refused() {
    let scratch = Scratch::new();
    let outside_dir = scratch.path().join("outside");
    fs::create_dir_all(&outside_dir).expect("outside");
    fs::write(outside_dir.join("w.bin"), SENTINEL).expect("w");
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    link_dir(&outside_dir, &folder.join("dir"));
    assert!(refusal_text(resolve_within(
        &s(&folder.join("dir").join("w.bin")),
        &s(&folder)
    ))
    .contains("outside the model's folder"));
}

#[test]
#[cfg(unix)]
fn a_deep_chain_of_dangling_folder_links_is_bounded() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    let mut previous = "missing".to_string();
    for i in 0..60 {
        let name = format!("d{i}");
        link_dir(Path::new(&previous), &folder.join(&name));
        previous = name;
    }
    let resolved = resolve_within(&s(&folder.join(&previous).join("file.bin")), &s(&folder))
        .expect("bounded walk");
    assert!(resolved.ends_with("file.bin"), "{resolved}");
}

#[test]
fn a_symlink_is_followed_under_the_windows_shortcut_rule() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    fs::write(folder.join("real.bin"), b"x").expect("real");
    link_file(&folder.join("real.bin"), &folder.join("link.bin"));
    let followed = resolve_within_on(&OsDisk, &s(&folder.join("link.bin")), &s(&folder), true);
    assert_eq!(followed.expect("followed"), real(&folder.join("real.bin")));
    let resolved =
        resolve_within_on(&OsDisk, &s(&folder.join("real.bin")), &s(&folder), true).expect("plain");
    assert_eq!(resolved, real(&folder.join("real.bin")));
}

/// A disk that fails one named question, so each error path of the rule is reached.
struct Failing<'a> {
    inner: OsDisk,
    fail: &'a str,
    path: &'a str,
}

impl Disk for Failing<'_> {
    fn is_symlink(&self, path: &str) -> bool {
        self.inner.is_symlink(path)
    }
    fn is_dir(&self, path: &str) -> bool {
        self.inner.is_dir(path)
    }
    fn is_file_link(&self, path: &str) -> bool {
        self.inner.is_file_link(path)
    }
    fn read_link(&self, path: &str) -> io::Result<String> {
        if self.fail == "read_link" && path == self.path {
            return Err(io::Error::from(io::ErrorKind::PermissionDenied));
        }
        self.inner.read_link(path)
    }
    fn canonicalize(&self, path: &str) -> io::Result<String> {
        if self.fail == "canonicalize" && path == self.path {
            return Err(io::Error::from(io::ErrorKind::PermissionDenied));
        }
        self.inner.canonicalize(path)
    }
    fn has_reparse_attribute(&self, path: &str) -> io::Result<bool> {
        if self.fail == "reparse" && path == self.path {
            return Err(io::Error::from(io::ErrorKind::PermissionDenied));
        }
        if self.fail == "reparse_missing" && path == self.path {
            return Err(io::Error::from(io::ErrorKind::NotFound));
        }
        self.inner.has_reparse_attribute(path)
    }
    fn read_capped(&self, path: &str, cap: usize) -> io::Result<Vec<u8>> {
        self.inner.read_capped(path, cap)
    }
}

#[test]
fn a_link_the_system_cannot_read_fails_in_plain_words() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    fs::write(folder.join("real.bin"), b"x").expect("real");
    link_file(&folder.join("real.bin"), &folder.join("link.bin"));
    let link = s(&folder.join("link.bin"));
    let disk = Failing {
        inner: OsDisk,
        fail: "read_link",
        path: &link,
    };
    let text = refusal_text(resolve_within_on(&disk, &link, &s(&folder), false));
    assert_eq!(text, "link.bin could not be checked, so it wasn't read.");
}

#[test]
fn a_path_that_cannot_be_checked_is_refused_without_the_system_text() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    fs::write(folder.join("real.bin"), b"x").expect("real");
    let target = s(&folder.join("real.bin"));
    let disk = Failing {
        inner: OsDisk,
        fail: "canonicalize",
        path: &target,
    };
    let text = refusal_text(resolve_within_on(&disk, &target, &s(&folder), false));
    assert_eq!(text, "real.bin could not be checked, so it wasn't read.");
    assert!(!text.contains("denied"), "{text}");
}

#[test]
fn a_reparse_attribute_that_cannot_be_read_is_refused() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    fs::write(folder.join("real.bin"), b"x").expect("real");
    let target = s(&folder.join("real.bin"));
    let disk = Failing {
        inner: OsDisk,
        fail: "reparse",
        path: &target,
    };
    let text = refusal_text(resolve_within_on(&disk, &target, &s(&folder), true));
    assert_eq!(text, "real.bin could not be checked, so it wasn't read.");
}

#[test]
#[cfg(unix)]
fn a_link_target_that_is_not_text_is_refused_as_unchecked() {
    #[cfg(unix)]
    {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let scratch = Scratch::new();
        let folder = scratch.path().join("model");
        fs::create_dir_all(&folder).expect("folder");
        std::os::unix::fs::symlink(OsStr::from_bytes(b"\xff.bin"), folder.join("link.bin"))
            .expect("symlink");
        let link = s(&folder.join("link.bin"));
        let text = refusal_text(resolve_within(&link, &s(&folder)));
        assert_eq!(text, "link.bin could not be checked, so it wasn't read.");
    }
}

#[test]
#[cfg(unix)]
fn refusal_messages_have_no_mechanism_words_or_hyphens() {
    let scratch = Scratch::new();
    let (hub, snapshot) = hf_layout(scratch.path(), true, true);
    fs::write(
        hub.join("blobs").join("ab").join("wtsha.refs"),
        "models--other--model/blobs/wtsha\n",
    )
    .expect("refs");
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    let outside = scratch.path().join("outside.bin");
    fs::write(&outside, SENTINEL).expect("outside");
    link_file(&outside, &folder.join("escape.bin"));
    link_file(&folder.join("b.bin"), &folder.join("a.bin"));
    link_file(&folder.join("a.bin"), &folder.join("b.bin"));
    link_file(&folder.join("gone.bin"), &folder.join("dangling.bin"));
    let mut messages = Vec::new();
    for name in ["escape.bin", "a.bin"] {
        messages.push(refusal_text(resolve_within(
            &s(&folder.join(name)),
            &s(&folder),
        )));
    }
    messages.push(refusal_text(resolve_within(
        &s(&snapshot.join("model.safetensors")),
        &model_folder(&s(&snapshot)),
    )));
    for message in messages {
        let lowered = message.to_lowercase();
        for word in MECHANISM_WORDS {
            assert!(!lowered.contains(word), "{message}");
        }
        assert!(!message.contains('-'), "{message}");
    }
}

/// On Windows the link target is read in its verbatim form. The walk strips that prefix before it compares
/// the target with the model folder, so an inside target is found inside.
#[cfg(windows)]
#[test]
fn on_windows_a_link_target_keeps_the_verbatim_prefix() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    fs::write(folder.join("real.bin"), b"x").expect("real");
    link_file(&folder.join("real.bin"), &folder.join("link.bin"));
    let target = OsDisk
        .read_link(&s(&folder.join("link.bin")))
        .expect("link");
    assert!(target.starts_with(r"\\?\"), "{target}");
}

/// On Windows a file that does not exist cannot be inspected, so it is refused as unchecked.
#[cfg(windows)]
#[test]
fn on_windows_a_missing_file_is_refused_as_unchecked() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    let text = refusal_text(resolve_within(&s(&folder.join("missing.bin")), &s(&folder)));
    assert_eq!(text, "missing.bin could not be checked, so it wasn't read.");
}

/// On Windows a symlink whose target is inside the model folder is followed to that target.
#[cfg(windows)]
#[test]
fn on_windows_an_inside_link_is_followed_to_its_target() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    fs::write(folder.join("real.bin"), b"x").expect("real");
    link_file(&folder.join("real.bin"), &folder.join("link.bin"));
    let resolved = resolve_within(&s(&folder.join("link.bin")), &s(&folder)).expect("inside link");
    assert_eq!(resolved, real(&folder.join("real.bin")));
}

/// On Windows a link whose target is written with forward slashes is followed, as Python writes it.
#[cfg(windows)]
#[test]
fn on_windows_a_forward_slash_link_target_is_followed() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(folder.join("sub")).expect("sub");
    fs::write(folder.join("sub").join("real.bin"), b"x").expect("real");
    link_file(Path::new("sub/real.bin"), &folder.join("link.bin"));
    let resolved = resolve_within(&s(&folder.join("link.bin")), &s(&folder)).expect("inside link");
    assert_eq!(resolved, real(&folder.join("sub").join("real.bin")));
}

/// On Windows a symlink whose target is outside the model folder is refused.
#[cfg(windows)]
#[test]
fn on_windows_a_link_outside_the_model_is_refused() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    fs::write(scratch.path().join("outside.bin"), SENTINEL).expect("outside");
    link_file(&scratch.path().join("outside.bin"), &folder.join("link.bin"));
    let text = refusal_text(resolve_within(&s(&folder.join("link.bin")), &s(&folder)));
    assert!(
        text.ends_with("is a link to somewhere outside the model's folder, so it wasn't read."),
        "{text}"
    );
}

/// A disk on which every path is a junction that is not a symlink, so the shortcut rule is reached on any OS.
struct JunctionDisk;

impl Disk for JunctionDisk {
    fn is_symlink(&self, _path: &str) -> bool {
        false
    }
    fn is_dir(&self, path: &str) -> bool {
        OsDisk.is_dir(path)
    }
    fn read_link(&self, path: &str) -> io::Result<String> {
        OsDisk.read_link(path)
    }
    fn canonicalize(&self, path: &str) -> io::Result<String> {
        OsDisk.canonicalize(path)
    }
    fn has_reparse_attribute(&self, _path: &str) -> io::Result<bool> {
        Ok(true)
    }
    fn is_file_link(&self, _path: &str) -> bool {
        false
    }
    fn read_capped(&self, path: &str, cap: usize) -> io::Result<Vec<u8>> {
        OsDisk.read_capped(path, cap)
    }
}

#[test]
fn a_junction_is_refused_as_a_shortcut_under_the_windows_rule() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    let text = refusal_text(resolve_within_on(
        &JunctionDisk,
        &s(&folder.join("junction")),
        &s(&folder),
        true,
    ));
    assert!(
        text.ends_with("is a shortcut or junction, which this doesn't follow, so it wasn't read."),
        "{text}"
    );
}

/// On Windows a symlink to a directory is refused as a shortcut too. The rule follows links to files only,
/// because a directory link and a junction cannot be told apart with the standard library.
#[cfg(windows)]
#[test]
fn on_windows_a_directory_link_is_refused_as_a_shortcut() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    let target = folder.join("real_dir");
    fs::create_dir_all(&target).expect("target");
    link_dir(&target, &folder.join("dir_link"));
    let text = refusal_text(resolve_within(&s(&folder.join("dir_link")), &s(&folder)));
    assert!(
        text.ends_with("is a shortcut or junction, which this doesn't follow, so it wasn't read."),
        "{text}"
    );
}

/// On Windows a junction is refused as a shortcut, even when its target is inside the model folder.
#[cfg(windows)]
#[test]
fn on_windows_a_junction_is_refused_as_a_shortcut() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    let target = folder.join("real_dir");
    fs::create_dir_all(&target).expect("target");
    fs::write(target.join("file.bin"), b"x").expect("file");
    let junction = folder.join("junction");
    let status = std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&junction)
        .arg(&target)
        .status()
        .expect("mklink");
    assert!(status.success(), "mklink /J failed: {status}");
    let text = refusal_text(resolve_within(&s(&junction), &s(&folder)));
    assert!(
        text.ends_with("is a shortcut or junction, which this doesn't follow, so it wasn't read."),
        "{text}"
    );
}

/// A dangling link and an escaping link, resolved under a verbatim (`\\?\`) root as the reader gives it. The
/// link's own target does not exist as written, so the reparse check on it must read "not there" as "no
/// reparse point" and let `real_path` decide where it leads, not report the whole path as uncheckable.
#[test]
#[cfg(windows)]
fn a_dangling_link_and_an_escape_under_a_verbatim_root_resolve_on_windows() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    fs::write(scratch.path().join("outside.bin"), b"xxxx").expect("outside");
    link_file(Path::new("missing.bin"), &folder.join("dangling.bin"));
    link_file(Path::new("../outside.bin"), &folder.join("escape.bin"));
    let verbatim = fs::canonicalize(&folder).expect("canonical");
    let root = s(&verbatim);
    let dangling = resolve_within_on(&OsDisk, &s(&verbatim.join("dangling.bin")), &root, true)
        .expect("a dangling link resolves to where it points");
    assert!(dangling.ends_with("missing.bin"), "{dangling}");
    let text = refusal_text(resolve_within_on(
        &OsDisk,
        &s(&verbatim.join("escape.bin")),
        &root,
        true,
    ));
    assert!(text.contains("outside the model's folder"), "{text}");
}

/// A link whose target is missing, with the reparse check failing as "not there" on the target. The target
/// has no reparse point, so the rule goes on to `real_path` and resolves the link to where it points.
#[test]
fn a_missing_link_target_is_not_a_reparse_point_and_resolves_to_where_it_points() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    link_file(Path::new("missing.bin"), &folder.join("dangling.bin"));
    let link = s(&folder.join("dangling.bin"));
    let target = s(&folder.join("missing.bin"));
    let disk = Failing {
        inner: OsDisk,
        fail: "reparse_missing",
        path: &target,
    };
    let resolved = resolve_within_on(&disk, &link, &s(&folder), true)
        .expect("a dangling link resolves to where it points");
    assert!(resolved.ends_with("missing.bin"), "{resolved}");
}

/// A missing name that is not a link's target stays unchecked when its reparse check cannot find it.
#[test]
fn a_missing_name_that_is_not_a_target_stays_unchecked() {
    let scratch = Scratch::new();
    let folder = scratch.path().join("model");
    fs::create_dir_all(&folder).expect("folder");
    let missing = s(&folder.join("missing.bin"));
    let disk = Failing {
        inner: OsDisk,
        fail: "reparse_missing",
        path: &missing,
    };
    let text = refusal_text(resolve_within_on(&disk, &missing, &s(&folder), true));
    assert_eq!(text, "missing.bin could not be checked, so it wasn't read.");
}

// -- Held links (rule 4) ------------------------------------------------------------------------

/// `<tmp>/.senbonzakura-held<model>`, and an open file whose handle a link there may name.
#[cfg(target_os = "linux")]
fn held(tmp: &Path) -> (PathBuf, fs::File) {
    let folder = tmp.join(".senbonzakura-held/models/one");
    fs::create_dir_all(&folder).expect("held folder");
    fs::write(tmp.join("blob"), b"weights").expect("blob");
    let file = fs::File::open(tmp.join("blob")).expect("open");
    (folder, file)
}

#[cfg(target_os = "linux")]
fn handle(pid: u32, file: &fs::File) -> PathBuf {
    use std::os::fd::AsRawFd;
    PathBuf::from(format!("/proc/{pid}/fd/{}", file.as_raw_fd()))
}

#[test]
#[cfg(target_os = "linux")]
fn a_link_to_a_handle_this_process_holds_is_followed_as_it_stands() {
    let scratch = Scratch::new();
    let (folder, file) = held(scratch.path());
    let link = folder.join("model.safetensors");
    link_file(&handle(std::process::id(), &file), &link);
    assert_eq!(resolve_within(&s(&link), &s(&folder)), Ok(s(&link)));
    assert_eq!(fs::read(&link).expect("read"), b"weights");
}

#[test]
#[cfg(target_os = "linux")]
fn a_handle_held_by_a_parent_process_is_followed() {
    let scratch = Scratch::new();
    let (folder, file) = held(scratch.path());
    let link = folder.join("model.safetensors");
    let parent = std::os::unix::process::parent_id();
    link_file(&handle(parent, &file), &link);
    assert_eq!(resolve_within(&s(&link), &s(&folder)), Ok(s(&link)));
}

#[test]
#[cfg(target_os = "linux")]
fn a_handle_of_a_process_that_did_not_start_this_one_is_refused() {
    let scratch = Scratch::new();
    let (folder, file) = held(scratch.path());
    let mut other = std::process::Command::new("sleep")
        .arg("30")
        .stdin(fs::File::open(scratch.path().join("blob")).expect("stdin"))
        .spawn()
        .expect("another process");
    let link = folder.join("model.safetensors");
    link_file(Path::new(&format!("/proc/{}/fd/0", other.id())), &link);
    let answer = resolve_within(&s(&link), &s(&folder));
    other.kill().expect("stop");
    other.wait().expect("reap");
    drop(file);
    assert!(refusal_text(answer).contains("outside the model's folder"));
}

#[test]
#[cfg(target_os = "linux")]
fn only_a_marked_folder_under_the_root_and_only_a_handle_are_held_links() {
    let scratch = Scratch::new();
    let (folder, file) = held(scratch.path());
    let pid = std::process::id();
    let good = handle(pid, &file);

    let unmarked = scratch.path().join("plain");
    fs::create_dir_all(&unmarked).expect("plain");
    link_file(&good, &unmarked.join("w"));
    assert!(resolve_within(&s(&unmarked.join("w")), &s(&unmarked)).is_err());

    let link = folder.join("w");
    link_file(&good, &link);
    assert!(
        resolve_within(&s(&link), &s(&unmarked)).is_err(),
        "outside the root"
    );
    let climbing = folder.join("..").join("one").join("w");
    assert!(
        resolve_within(&s(&climbing), &s(&folder)).is_err(),
        "a path that climbs"
    );

    for (name, target) in [
        ("a", "/proc/self/fd/0".to_string()),
        ("b", format!("/proc/{pid}/environ")),
        ("c", format!("/proc/{pid}/fd/../environ")),
        ("d", s(&scratch.path().join("blob"))),
    ] {
        link_file(Path::new(&target), &folder.join(name));
        assert!(
            resolve_within(&s(&folder.join(name)), &s(&folder)).is_err(),
            "{target}"
        );
    }
    let ordinary = folder.join("file");
    fs::write(&ordinary, b"x").expect("file");
    assert_eq!(
        resolve_within(&s(&ordinary), &s(&folder)),
        Ok(real(&ordinary))
    );
}

/// The real disk, except that one file cannot be read, or reads as the given text.
struct Stat(Option<&'static [u8]>);

impl Disk for Stat {
    fn is_symlink(&self, path: &str) -> bool {
        OsDisk.is_symlink(path)
    }
    fn is_dir(&self, path: &str) -> bool {
        OsDisk.is_dir(path)
    }
    fn read_link(&self, path: &str) -> io::Result<String> {
        OsDisk.read_link(path)
    }
    fn canonicalize(&self, path: &str) -> io::Result<String> {
        OsDisk.canonicalize(path)
    }
    fn has_reparse_attribute(&self, path: &str) -> io::Result<bool> {
        OsDisk.has_reparse_attribute(path)
    }
    fn is_file_link(&self, path: &str) -> bool {
        OsDisk.is_file_link(path)
    }
    fn read_capped(&self, path: &str, cap: usize) -> io::Result<Vec<u8>> {
        match (path.ends_with("/stat"), self.0) {
            (true, Some(text)) => Ok(text.to_vec()),
            (true, None) => Err(io::Error::from(io::ErrorKind::PermissionDenied)),
            (false, _) => OsDisk.read_capped(path, cap),
        }
    }
}

#[test]
#[cfg(target_os = "linux")]
fn a_process_tree_that_cannot_be_walked_to_the_holder_refuses_the_link() {
    let scratch = Scratch::new();
    let (folder, file) = held(scratch.path());
    let link = folder.join("w");
    link_file(&handle(std::os::unix::process::parent_id(), &file), &link);
    for stat in [
        None,
        Some(&b"no brackets"[..]),
        Some(&b"1 (a) S x"[..]),
        Some(&b"1 (a) S 0"[..]),
        // A parent that is never the holder, so the walk stops at its limit.
        Some(&b"9 (a ) b) S 4000000000"[..]),
    ] {
        let answer = resolve_within_on(&Stat(stat), &s(&link), &s(&folder), false);
        assert!(answer.is_err(), "{stat:?}");
    }
}
