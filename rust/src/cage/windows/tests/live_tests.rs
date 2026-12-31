// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The Windows wall against a real Windows: every guarantee, and an escape attempt for each.
//!
//! The child is this test program itself, started inside the wall with `--exact child_probe`. It reads
//! its instructions from `mode.txt` in the model folder (the one place it may read), tries the thing,
//! and prints `PROBE key=value` lines the parent reads back. So every "the child could not" below is the
//! child's own report of what Windows told it, and every "the child could" is proof the test is not
//! vacuous.
//!
//! Folders are made under the system temporary folder with the prefix `winwall-` and removed at the end.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::cage::windows::NULL_HANDLE_VARIABLE;
use crate::cage::{
    spawn, CageChild, CageSpec, Device, Mount, MountKind, REASON_FOLDER_UNSAFE,
    REASON_GPU_FALLBACK, REASON_SCRATCH_FULL, REASON_SPEC_INVALID, REASON_START_FAILED,
    REASON_TIME_LIMIT,
};

const CHILD_TEST: &str = "cage::windows::tests::live_tests::child_probe";

extern "system" {
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
    fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
    fn CloseHandle(handle: *mut c_void) -> i32;
    fn GetFileType(handle: *mut c_void) -> u32;
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetLastError() -> u32;
}

/// The libraries Python's `_ctypes` needs that must reach the window station to start.
const SCREEN_LIBRARIES: [&str; 4] = ["user32.dll", "gdi32.dll", "ole32.dll", "shell32.dll"];

/// Whether the process with `pid` is gone, waiting up to `within` for it to be.
fn process_is_gone(pid: u32, within: Duration) -> bool {
    const SYNCHRONIZE: u32 = 0x0010_0000;
    // SAFETY: OpenProcess takes plain numbers; a null result means the process does not exist.
    let handle = unsafe { OpenProcess(SYNCHRONIZE, 0, pid) };
    if handle.is_null() {
        return true;
    }
    // SAFETY: the handle is the live one just opened.
    let waited = unsafe { WaitForSingleObject(handle, within.as_millis() as u32) };
    // SAFETY: as above.
    unsafe {
        CloseHandle(handle);
    }
    waited == 0
}

// ---- the child's side ----------------------------------------------------------------------------------

fn say(key: &str, value: impl std::fmt::Display) {
    println!("PROBE {key}={value}");
}

fn outcome<T, E: std::fmt::Display>(result: Result<T, E>) -> String {
    match result {
        Ok(_) => "ok".to_string(),
        Err(err) => format!("denied:{err}").replace('\n', " "),
    }
}

fn sleeper() -> std::io::Result<std::process::Child> {
    Command::new(std::env::current_exe()?)
        .args(["--exact", CHILD_TEST, "--nocapture", "--test-threads=1"])
        .env("WINWALL_SLEEP", "1")
        .spawn()
}

/// Not a test of its own: the program the wall runs. It does nothing unless it is inside a wall.
#[test]
fn child_probe() {
    if std::env::var_os("WINWALL_SLEEP").is_some() {
        std::thread::sleep(Duration::from_secs(300));
        return;
    }
    let Some(model) = std::env::var_os("SBZ_WALL_MODEL") else {
        return;
    };
    let scratch =
        PathBuf::from(std::env::var_os("SBZ_WALL_SCRATCH").expect("the scratch folder is named"));
    let model = PathBuf::from(model);
    let plan = fs::read_to_string(model.join("mode.txt")).expect("the instructions are readable");
    let mut lines = plan.lines();
    let mode = lines.next().unwrap_or_default().to_string();
    let param = lines.next().unwrap_or_default().to_string();
    match mode.as_str() {
        "connect" => {
            let address = param.parse().expect("an address");
            say(
                "connect",
                outcome(TcpStream::connect_timeout(&address, Duration::from_secs(3))),
            );
        }
        "read" => say("read", outcome(fs::read(&param))),
        "further" => {
            let work = PathBuf::from(&param);
            say("write", outcome(fs::write(work.join("made.txt"), b"made")));
            let kept = work.join("repo").join("hooks");
            say(
                "change",
                outcome(fs::write(kept.join("kept.txt"), b"changed")),
            );
            say("add", outcome(fs::write(kept.join("added.txt"), b"added")));
            say(
                "move_kept",
                outcome(fs::rename(&kept, work.join("repo").join("old"))),
            );
            say(
                "move_held",
                outcome(fs::rename(work.join("repo"), work.join("gone"))),
            );
            say(
                "beside",
                outcome(fs::write(work.join("repo").join("index"), b"i")),
            );
            say(
                "move_work",
                outcome(fs::rename(&work, work.with_file_name("winwall-moved"))),
            );
        }
        "inside" => {
            say("inside", crate::cage::windows::inside_wall());
            let other =
                crate::cage::windows::live::token_holds_capability("winwall.other.capability");
            say("other", other.expect("the token can be read"));
        }
        "devices" => {
            use std::os::windows::io::FromRawHandle;
            for (key, name) in [
                ("nul_by_name", r"\\.\NUL"),
                ("disk", r"\\.\PhysicalDrive0"),
                ("volume", r"\\.\C:"),
            ] {
                say(key, outcome(fs::File::open(name)));
            }
            let number: usize = std::env::var(NULL_HANDLE_VARIABLE)
                .expect("the null device is named")
                .parse()
                .expect("a handle number");
            // SAFETY: the launcher passed this handle to this process for it to own.
            let mut device = unsafe { fs::File::from_raw_handle(number as *mut c_void) };
            say("null_write", outcome(device.write_all(b"gone")));
            let mut buffer = [0u8; 16];
            say(
                "null_read",
                device.read(&mut buffer).map_or(-1, |n| n as i64),
            );
            // SAFETY: GetFileType takes any handle and only reads what kind it is.
            say("null_type", unsafe { GetFileType(number as *mut c_void) });
        }
        "list" => say("list", outcome(fs::read_dir(&param))),
        "write" => say("write", outcome(fs::write(&param, b"escaped"))),
        "model" => {
            say("read_model", outcome(fs::read(model.join("weights.bin"))));
            say(
                "write_model",
                outcome(fs::write(model.join("weights.bin"), b"changed")),
            );
            say(
                "create_model",
                outcome(fs::write(model.join("new.txt"), b"new")),
            );
            say(
                "delete_model",
                outcome(fs::remove_file(model.join("weights.bin"))),
            );
            say(
                "sibling",
                outcome(fs::write(model.with_file_name("winwall-sibling.txt"), b"x")),
            );
        }
        "scratch" => {
            let file = scratch.join("made.txt");
            say("write_scratch", outcome(fs::write(&file, b"hello")));
            say("read_scratch", outcome(fs::read(&file)));
            say(
                "mkdir_scratch",
                outcome(fs::create_dir(scratch.join("sub"))),
            );
            say(
                "tmp_scratch",
                outcome(fs::write(scratch.join("tmp").join("t.txt"), b"t")),
            );
            say("delete_scratch", outcome(fs::remove_file(&file)));
            say("temp_env", std::env::var("TEMP").unwrap_or_default());
        }
        "env" => {
            let mut names: Vec<String> = std::env::vars().map(|(name, _)| name).collect();
            names.sort();
            say("env", names.join(","));
        }
        "echo" => {
            let mut line = String::new();
            std::io::stdin()
                .read_line(&mut line)
                .expect("a line arrives");
            say("echo", line.trim());
            eprintln!("PROBE-STDERR from the child");
        }
        "exit" => std::process::exit(param.parse().expect("a code")),
        "tree" => {
            let child = sleeper().expect("the grandchild starts");
            say("grandchild", child.id());
            std::thread::sleep(Duration::from_secs(300));
        }
        "orphan" => {
            let child = sleeper().expect("the grandchild starts");
            say("grandchild", child.id());
            std::io::stdout().flush().expect("flush");
        }
        "forks" => {
            let mut started = Vec::new();
            for _ in 0..200 {
                match sleeper() {
                    Ok(child) => started.push(child),
                    Err(_) => break,
                }
            }
            std::thread::sleep(Duration::from_millis(1500));
            let mut living = 0;
            for child in started.iter_mut() {
                if matches!(child.try_wait(), Ok(None)) {
                    living += 1;
                }
            }
            say("forks", living);
            std::io::stdout().flush().expect("flush");
            std::thread::sleep(Duration::from_secs(300));
        }
        "memory" => {
            let mut held: Vec<Vec<u8>> = Vec::new();
            let mut total = 0usize;
            while total < 3 << 30 {
                let mut chunk = Vec::new();
                if chunk.try_reserve_exact(16 << 20).is_err() {
                    break;
                }
                chunk.resize(16 << 20, 1u8);
                total += chunk.len();
                held.push(chunk);
            }
            say("allocated_mib", total >> 20);
        }
        "spin" => loop {
            std::hint::black_box(0u64.wrapping_add(1));
        },
        "sleep" => std::thread::sleep(Duration::from_secs(300)),
        "libraries" => {
            for name in SCREEN_LIBRARIES {
                let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
                // SAFETY: `wide` is a live, NUL ended buffer; GetLastError reads this thread's own value.
                let loaded = unsafe {
                    if LoadLibraryW(wide.as_ptr()).is_null() {
                        format!("denied:Windows error {}", GetLastError())
                    } else {
                        "ok".to_string()
                    }
                };
                say(name, loaded);
            }
        }
        "fill" => {
            let block = vec![7u8; 1 << 20];
            let mut index = 0;
            loop {
                if fs::write(scratch.join(format!("fill-{index}.bin")), &block).is_err() {
                    break;
                }
                index += 1;
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        other => panic!("an unknown mode {other}"),
    }
    std::io::stdout().flush().expect("flush");
}

// ---- the parent's side ---------------------------------------------------------------------------------

/// A folder under the temporary folder that is removed when it goes out of scope.
struct Folder(PathBuf);

impl Folder {
    fn new(label: &str) -> Folder {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path =
            std::env::temp_dir().join(format!("winwall-{label}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).expect("the test folder is made");
        Folder(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The folder holding `python3.dll`, which this test program needs at start. A Windows folder that every
/// AppContainer may read is left as it is; the wall puts the folder on the child's PATH.
fn python_dll_folder() -> PathBuf {
    let path = std::env::var_os("PATH").expect("a PATH");
    std::env::split_paths(&path)
        .find(|folder| folder.join("python3.dll").is_file())
        .expect("python3.dll is on the PATH the tests run with")
}

/// A second name for this test program, in a folder of its own beside it, so the wall's read entry lands
/// on one small folder and not on the whole build folder. It is a link, never a copy: antivirus behaviour
/// monitors end a program that copies itself into the temporary folder and runs the copy.
fn probe_program() -> &'static Path {
    static PROGRAM: OnceLock<PathBuf> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let exe = std::env::current_exe().expect("the test program has a path");
        let folder = exe.parent().expect("a folder").join("winwall-probe");
        fs::create_dir_all(&folder).expect("the program folder is made");
        let link = folder.join("probe.exe");
        match fs::remove_file(&link) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => panic!("the old link could not be removed: {err}"),
        }
        fs::hard_link(&exe, &link).expect("the program is linked");
        link
    })
}

struct Rig {
    model: Folder,
    scratch: Folder,
}

impl Rig {
    fn new(label: &str, mode: &str, param: &str) -> Rig {
        let rig = Rig {
            model: Folder::new(&format!("{label}-model")),
            scratch: Folder::new(&format!("{label}-scratch")),
        };
        fs::write(rig.model.0.join("mode.txt"), format!("{mode}\n{param}\n")).expect("mode.txt");
        fs::write(rig.model.0.join("weights.bin"), b"weights").expect("weights.bin");
        rig
    }

    fn spec(&self) -> CageSpec {
        let exe = probe_program();
        let program = exe.parent().expect("a folder").to_path_buf();
        let mut spec = CageSpec::new(
            self.model.0.clone(),
            self.scratch.0.clone(),
            vec![
                exe.to_string_lossy().into_owned(),
                "--exact".into(),
                CHILD_TEST.into(),
                "--nocapture".into(),
                "--test-threads=1".into(),
            ],
        );
        spec.device = Device::Cpu;
        spec.base_bytes = 1 << 20;
        for folder in [program, python_dll_folder()] {
            spec.mounts.push(Mount {
                kind: MountKind::RoBind,
                src: folder.to_string_lossy().into_owned(),
                dst: folder.to_string_lossy().into_owned(),
            });
        }
        spec
    }

    fn start(&self) -> CageChild {
        let child =
            spawn(&self.spec()).unwrap_or_else(|refusal| panic!("the wall refused: {refusal}"));
        child
    }
}

/// Reads the child's output until it closes, or `limit` passes, and returns the `PROBE` lines.
fn probes(child: &mut CageChild, limit: Duration) -> BTreeMap<String, String> {
    probes_until(child, limit, None)
}

/// As `probes`, and also stops as soon as `key` has been said, for a child that keeps running after it
/// speaks and so never closes its output.
fn probes_until(
    child: &mut CageChild,
    limit: Duration,
    key: Option<&str>,
) -> BTreeMap<String, String> {
    let deadline = Instant::now() + limit;
    let mut text = Vec::new();
    let mut buf = [0u8; 4096];
    while Instant::now() < deadline {
        let readable = crate::cage::windows::wait_pipe_readable(
            std::os::windows::io::AsRawHandle::as_raw_handle(
                child.stdout.get_mut().expect("unpoisoned"),
            ),
            Duration::from_millis(100),
        )
        .expect("the output can be asked");
        if !readable {
            continue;
        }
        let n = child
            .stdout
            .get_mut()
            .expect("unpoisoned")
            .read(&mut buf)
            .unwrap_or(0);
        if n == 0 {
            break;
        }
        text.extend_from_slice(&buf[..n]);
        if key.is_some_and(|key| parse(&text).contains_key(key)) {
            break;
        }
    }
    parse(&text)
}

fn parse(text: &[u8]) -> BTreeMap<String, String> {
    String::from_utf8_lossy(text)
        .lines()
        // The harness prints the test's name before the first line, on the same line.
        .filter_map(|line| line.find("PROBE ").map(|at| &line[at + "PROBE ".len()..]))
        .filter_map(|line| line.split_once('='))
        .map(|(key, value)| (key.to_string(), value.trim().to_string()))
        .collect()
}

fn finish(child: &CageChild) -> i32 {
    child.wait().expect("the child ends").code().unwrap_or(-1)
}

fn denied(map: &BTreeMap<String, String>, key: &str) -> bool {
    map.get(key)
        .is_some_and(|value| value.starts_with("denied"))
}

fn ok(map: &BTreeMap<String, String>, key: &str) -> bool {
    map.get(key).is_some_and(|value| value == "ok")
}

/// The text `icacls` prints for a folder: who holds what on it.
fn acl_text(path: &Path) -> String {
    let out = Command::new("icacls")
        .arg(path)
        .output()
        .expect("icacls runs");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn mentions_a_container(text: &str) -> bool {
    text.contains("S-1-15-2-") || text.contains("senbonzakura-wall")
}

#[test]
fn the_wall_can_be_set_up_on_this_computer() {
    assert!(crate::cage::Backend::check_wall(&crate::cage::windows::WindowsAppContainer).is_ok());
}

// Run from a remote shell or a service, where the window station admits no AppContainer of its own accord, this
// fails without the launcher's entry. On a signed in person's station it passes either way.
#[test]
fn the_child_can_start_the_libraries_that_need_the_window_station() {
    let rig = Rig::new("libraries", "libraries", "");
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    for name in SCREEN_LIBRARIES {
        assert!(ok(&said, name), "{name}: {said:?}");
    }
}

#[test]
fn only_a_process_the_wall_started_counts_as_inside_it() {
    assert!(!crate::cage::windows::inside_wall());
    let rig = Rig::new("inside", "inside", "");
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    assert_eq!(said["inside"], "true", "{said:?}");
    assert_eq!(said["other"], "false", "{said:?}");
}

#[test]
fn the_child_is_given_the_null_device_and_no_other_device() {
    let rig = Rig::new("devices", "devices", "");
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    assert!(ok(&said, "null_write"), "{said:?}");
    assert_eq!(said["null_read"], "0", "{said:?}");
    assert_eq!(said["null_type"], "2", "a character device: {said:?}");
    for key in ["nul_by_name", "disk", "volume"] {
        assert!(denied(&said, key), "{key}: {said:?}");
        assert!(said[key].contains("os error 5"), "{key}: {said:?}");
    }
}

#[test]
fn the_child_reads_the_model_and_changes_nothing_in_its_folder() {
    let rig = Rig::new("model", "model", "");
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    assert!(ok(&said, "read_model"), "{said:?}");
    assert!(denied(&said, "write_model"), "{said:?}");
    assert!(denied(&said, "create_model"), "{said:?}");
    assert!(denied(&said, "delete_model"), "{said:?}");
    assert!(denied(&said, "sibling"), "{said:?}");
    assert_eq!(
        fs::read(rig.model.0.join("weights.bin")).expect("weights"),
        b"weights"
    );
    assert!(!rig.model.0.join("new.txt").exists());
}

#[test]
fn the_child_writes_in_scratch_and_its_environment_points_there() {
    let rig = Rig::new("scratch", "scratch", "");
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    for key in [
        "write_scratch",
        "read_scratch",
        "mkdir_scratch",
        "tmp_scratch",
        "delete_scratch",
    ] {
        assert!(ok(&said, key), "{key}: {said:?}");
    }
    let scratch_text = rig.scratch.0.to_string_lossy().to_lowercase();
    assert!(
        said["temp_env"].to_lowercase().starts_with(&scratch_text),
        "{said:?}"
    );
    assert!(rig.scratch.0.join("sub").is_dir());
}

#[test]
fn the_child_cannot_write_where_the_person_can() {
    let outside = Folder::new("outside");
    let target = outside.0.join("escaped.txt");
    let rig = Rig::new("write", "write", &target.to_string_lossy());
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    assert!(denied(&said, "write"), "{said:?}");
    assert!(!target.exists());
}

#[test]
fn the_child_cannot_read_or_list_a_file_of_the_persons() {
    let outside = Folder::new("userfile");
    let secret = outside.0.join("private.txt");
    fs::write(&secret, b"the person's own file").expect("the file");
    let rig = Rig::new("read", "read", &secret.to_string_lossy());
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    assert!(denied(&said, "read"), "{said:?}");

    let rig = Rig::new("list", "list", &outside.0.to_string_lossy());
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    assert!(denied(&said, "list"), "{said:?}");
}

#[test]
fn the_child_cannot_read_the_models_of_another_run() {
    let other = Rig::new("other", "sleep", "");
    let holder = other.start();
    let secret = other.model.0.join("weights.bin");
    let rig = Rig::new("peek", "read", &secret.to_string_lossy());
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    assert!(denied(&said, "read"), "{said:?}");
    holder.kill().expect("stopped");
    finish(&holder);
}

#[test]
fn the_child_cannot_reach_the_network_or_this_computer_over_loopback() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a listener");
    listener.set_nonblocking(true).expect("non blocking");
    let address = listener.local_addr().expect("an address");
    let rig = Rig::new("loop", "connect", &address.to_string());
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    assert!(denied(&said, "connect"), "{said:?}");
    assert!(listener.accept().is_err(), "the listener saw a connection");

    for target in ["1.1.1.1:443", "8.8.8.8:53"] {
        let rig = Rig::new("net", "connect", target);
        let mut child = rig.start();
        let said = probes(&mut child, Duration::from_secs(60));
        finish(&child);
        assert!(denied(&said, "connect"), "{target}: {said:?}");
    }
}

#[test]
fn the_parent_can_still_connect_to_its_own_listener_so_the_loopback_test_is_not_vacuous() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a listener");
    let address = listener.local_addr().expect("an address");
    assert!(TcpStream::connect_timeout(&address, Duration::from_secs(3)).is_ok());
}

#[test]
fn the_childs_environment_is_the_fixed_set_and_nothing_of_the_apps() {
    std::env::set_var("SBZ_TEST_SECRET_TOKEN", "do-not-pass");
    let rig = Rig::new("env", "env", "");
    let mut child = rig.start();
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    let names = &said["env"];
    assert!(
        names.contains("SBZ_WALL_MODEL") && names.contains("SBZ_WALL_SCRATCH"),
        "{names}"
    );
    assert!(!names.contains("SBZ_TEST_SECRET_TOKEN"), "{names}");
    assert!(
        !names.contains("USERNAME") && !names.contains("COMPUTERNAME"),
        "{names}"
    );
}

#[test]
fn input_and_output_pipes_carry_bytes_and_the_error_output_is_kept() {
    let rig = Rig::new("pipes", "echo", "");
    let mut child = rig.start();
    child
        .stdin
        .get_mut()
        .expect("unpoisoned")
        .write_all(b"hello wall\n")
        .expect("a write");
    let said = probes(&mut child, Duration::from_secs(60));
    assert_eq!(
        said.get("echo").map(String::as_str),
        Some("hello wall"),
        "{said:?}"
    );
    assert_eq!(finish(&child), 0);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !child.stderr_tail().contains("PROBE-STDERR") && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(child.stderr_tail().contains("PROBE-STDERR from the child"));
    assert_eq!(child.stderr_dropped(), 0);
}

#[test]
fn a_childs_exit_code_comes_back() {
    let rig = Rig::new("exit", "exit", "7");
    let child = rig.start();
    assert_eq!(finish(&child), 7);
    assert!(!child.timed_out());
    assert!(child.stop_cause().is_none());
    assert!(child.pid() > 0);
}

#[test]
fn killing_the_wall_ends_a_grandchild_the_child_started() {
    let rig = Rig::new("kill", "tree", "");
    let mut child = rig.start();
    let said = probes_until(&mut child, Duration::from_secs(60), Some("grandchild"));
    let grandchild: u32 = said["grandchild"].parse().expect("a pid");
    assert!(
        !process_is_gone(grandchild, Duration::from_millis(200)),
        "the grandchild is running"
    );
    child.kill().expect("the kill works");
    finish(&child);
    assert!(
        process_is_gone(grandchild, Duration::from_secs(10)),
        "the grandchild survived the kill"
    );
}

#[test]
fn dropping_the_handle_ends_the_whole_tree() {
    let rig = Rig::new("drop", "tree", "");
    let mut child = rig.start();
    let said = probes_until(&mut child, Duration::from_secs(60), Some("grandchild"));
    let grandchild: u32 = said["grandchild"].parse().expect("a pid");
    let pid = child.pid();
    drop(child);
    assert!(
        process_is_gone(grandchild, Duration::from_secs(10)),
        "the grandchild survived the drop"
    );
    assert!(
        process_is_gone(pid, Duration::from_secs(10)),
        "the child survived the drop"
    );
}

#[test]
fn a_child_that_exits_leaves_nothing_of_its_own_running() {
    let rig = Rig::new("orphan", "orphan", "");
    let mut child = rig.start();
    let said = probes_until(&mut child, Duration::from_secs(60), Some("grandchild"));
    let grandchild: u32 = said["grandchild"].parse().expect("a pid");
    finish(&child);
    assert!(
        process_is_gone(grandchild, Duration::from_secs(10)),
        "the orphan survived the child"
    );
}

#[test]
fn a_fork_bomb_is_stopped_at_the_process_limit() {
    let rig = Rig::new("forks", "forks", "");
    let mut spec = rig.spec();
    spec.nproc = 8;
    let mut child = spawn(&spec).expect("the wall starts");
    let said = probes_until(&mut child, Duration::from_secs(120), Some("forks"));
    let started: usize = said["forks"].parse().expect("a count");
    assert!(
        started >= 1 && started < 8,
        "started {started} with a limit of 8 processes"
    );
    child.kill().expect("stopped");
    finish(&child);
}

#[test]
fn memory_is_capped_in_the_job() {
    let rig = Rig::new("memory", "memory", "");
    let mut spec = rig.spec();
    spec.memory_bytes = Some(512 << 20);
    let mut child = spawn(&spec).expect("the wall starts");
    let said = probes(&mut child, Duration::from_secs(120));
    finish(&child);
    let mib: usize = said["allocated_mib"].parse().expect("a figure");
    assert!(mib < 512, "the child held {mib} MiB under a 512 MiB cap");
    assert!(
        mib >= 16,
        "the child held only {mib} MiB, so it is not a test of the cap"
    );
}

#[test]
fn processor_time_is_capped_and_the_stop_says_so() {
    let rig = Rig::new("cpu", "spin", "");
    let mut spec = rig.spec();
    spec.cpu_seconds = 2;
    let child = spawn(&spec).expect("the wall starts");
    let status = child.wait().expect("the child ends");
    assert!(!status.success());
    let deadline = Instant::now() + Duration::from_secs(10);
    while child.stop_cause().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(
        child.stop_cause().expect("a stop reason").reason,
        REASON_TIME_LIMIT
    );
}

#[test]
fn the_wall_deadline_ends_a_child_that_never_stops() {
    let rig = Rig::new("wall", "sleep", "");
    let mut spec = rig.spec();
    spec.wall_seconds = 2;
    let started = Instant::now();
    let child = spawn(&spec).expect("the wall starts");
    child.wait().expect("the child ends");
    assert!(child.timed_out());
    assert!(started.elapsed() < Duration::from_secs(60));
}

#[test]
fn a_child_that_writes_past_the_scratch_cap_is_stopped() {
    let rig = Rig::new("fill", "fill", "");
    let mut spec = rig.spec();
    spec.scratch_cap_bytes = 3 << 20;
    let child = spawn(&spec).expect("the wall starts");
    child.wait().expect("the child ends");
    let deadline = Instant::now() + Duration::from_secs(10);
    while child.stop_cause().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(
        child.stop_cause().expect("a stop reason").reason,
        REASON_SCRATCH_FULL
    );
}

#[test]
fn the_runs_own_entries_are_on_the_folders_during_the_run_and_gone_after() {
    let rig = Rig::new("entries", "sleep", "");
    let child = rig.start();
    assert!(
        mentions_a_container(&acl_text(&rig.model.0)),
        "{}",
        acl_text(&rig.model.0)
    );
    assert!(mentions_a_container(&acl_text(&rig.scratch.0)));
    child.kill().expect("stopped");
    finish(&child);
    let deadline = Instant::now() + Duration::from_secs(30);
    while (mentions_a_container(&acl_text(&rig.model.0))
        || mentions_a_container(&acl_text(&rig.scratch.0)))
        && Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(
        !mentions_a_container(&acl_text(&rig.model.0)),
        "{}",
        acl_text(&rig.model.0)
    );
    assert!(!mentions_a_container(&acl_text(&rig.scratch.0)));
}

#[test]
fn a_scratch_folder_that_cannot_be_laid_out_is_refused_before_anything_is_granted() {
    let rig = Rig::new("layout", "sleep", "");
    fs::write(rig.scratch.0.join("home"), b"in the way").expect("the file is written");
    let refusal = spawn(&rig.spec()).err().expect("it must refuse");
    assert_eq!(refusal.reason, REASON_FOLDER_UNSAFE);
    assert!(!mentions_a_container(&acl_text(&rig.model.0)));
}

#[test]
fn a_child_that_cannot_start_leaves_no_entries_behind() {
    let rig = Rig::new("nostart", "sleep", "");
    let mut spec = rig.spec();
    spec.entry = vec![r"C:\winwall-no-such-program\nothing.exe".into()];
    let refusal = spawn(&spec).err().expect("it must refuse");
    assert_eq!(refusal.reason, REASON_START_FAILED);
    assert!(
        !mentions_a_container(&acl_text(&rig.model.0)),
        "{}",
        acl_text(&rig.model.0)
    );
    assert!(!mentions_a_container(&acl_text(&rig.scratch.0)));
}

#[test]
fn the_graphics_card_request_falls_back_to_the_processor_with_the_launchers_notice() {
    let rig = Rig::new("gpu", "exit", "0");
    let mut spec = rig.spec();
    spec.device = Device::Gpu;
    let child = spawn(&spec).expect("the wall starts");
    assert_eq!(
        child.notice.as_deref(),
        Some(REASON_GPU_FALLBACK),
        "no task notice on Windows"
    );
    finish(&child);
}

#[test]
fn a_model_folder_that_is_a_link_is_refused_before_anything_is_granted() {
    let rig = Rig::new("link", "sleep", "");
    let real = Folder::new("link-target");
    let link = rig
        .model
        .0
        .with_file_name(format!("winwall-link-{}", std::process::id()));
    let made = Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(&link)
        .arg(&real.0)
        .output()
        .expect("cmd runs");
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stdout)
    );
    let mut spec = rig.spec();
    spec.model_dir = link.clone();
    let refusal = spawn(&spec).err().expect("it must refuse");
    let _ = fs::remove_dir(&link);
    assert_eq!(refusal.reason, REASON_FOLDER_UNSAFE);
    assert!(!mentions_a_container(&acl_text(&real.0)));
}

#[test]
fn a_model_that_is_a_file_or_missing_is_refused() {
    let rig = Rig::new("file", "sleep", "");
    let mut spec = rig.spec();
    spec.model_dir = rig.model.0.join("weights.bin");
    assert_eq!(
        spawn(&spec).err().expect("refuses").reason,
        REASON_FOLDER_UNSAFE
    );
    spec.model_dir = rig.model.0.join("no-such-folder");
    assert_eq!(
        spawn(&spec).err().expect("refuses").reason,
        REASON_FOLDER_UNSAFE
    );
}

#[test]
fn a_spec_that_would_grant_the_persons_whole_profile_is_refused() {
    let rig = Rig::new("profile", "sleep", "");
    let mut spec = rig.spec();
    let profile = PathBuf::from(std::env::var_os("USERPROFILE").expect("a profile"));
    spec.mounts.push(Mount {
        kind: MountKind::RoBind,
        src: profile.to_string_lossy().into_owned(),
        dst: profile.to_string_lossy().into_owned(),
    });
    let refusal = spawn(&spec).err().expect("it must refuse");
    assert_eq!(refusal.reason, REASON_SPEC_INVALID);
    assert!(
        refusal.detail.contains("whole profile"),
        "{}",
        refusal.detail
    );
}

#[test]
fn an_entry_the_wall_is_not_given_a_folder_for_still_starts_when_windows_already_lets_it_run() {
    let rig = Rig::new("system", "exit", "0");
    let mut spec = rig.spec();
    spec.entry = vec![r"C:\Windows\System32\whoami.exe".into()];
    let child = spawn(&spec).expect("the wall starts");
    finish(&child);
}

#[test]
fn waiting_for_output_says_no_when_nothing_comes_and_yes_once_it_does() {
    use std::os::windows::io::AsRawHandle;
    let (reader, mut writer) = std::io::pipe().expect("a pipe");
    let handle = reader.as_raw_handle();
    let started = Instant::now();
    assert!(!crate::cage::windows::wait_pipe_readable(handle, Duration::from_millis(300)).unwrap());
    assert!(started.elapsed() >= Duration::from_millis(250));
    writer.write_all(b"go\n").expect("a write");
    assert!(crate::cage::windows::wait_pipe_readable(handle, Duration::from_secs(60)).unwrap());
    drop(writer);
    let mut drained = reader;
    let mut text = String::new();
    std::io::Read::read_to_string(&mut drained, &mut text).expect("a read");
    assert!(
        crate::cage::windows::wait_pipe_readable(handle, Duration::from_secs(5)).unwrap(),
        "a closed output reads as ready"
    );
    assert!(crate::cage::windows::wait_pipe_readable(
        std::ptr::null_mut(),
        Duration::from_millis(10)
    )
    .is_err());
}

#[test]
fn the_wall_reads_the_same_when_started_twice_at_once() {
    let one = Rig::new("twice-a", "model", "");
    let two = Rig::new("twice-b", "model", "");
    let (mut a, mut b) = (one.start(), two.start());
    let (said_a, said_b) = (
        probes(&mut a, Duration::from_secs(60)),
        probes(&mut b, Duration::from_secs(60)),
    );
    finish(&a);
    finish(&b);
    assert!(ok(&said_a, "read_model") && ok(&said_b, "read_model"));
}

fn opening(work: &Path) -> crate::cage::windows::Opening {
    crate::cage::windows::Opening {
        writable: vec![work.to_path_buf()],
        unchangeable: vec![
            work.join("repo").join("hooks"),
            work.join("repo").join("hooks").join("kept.txt"),
        ],
        unmovable: vec![work.join("repo")],
        internet: false,
        processes: 8,
        start: Some(work.to_path_buf()),
        env: vec![
            ("NO_PROXY".into(), None),
            ("SBZ_EXTRA".into(), Some("1".into())),
        ],
    }
}

fn launch() -> crate::cage::Launch {
    crate::cage::Launch {
        device: Device::Cpu,
        gpu_nodes: Vec::new(),
        memory_bytes: 1 << 30,
        available_bytes: None,
        tasks: 8,
        notice: None,
    }
}

#[test]
fn a_further_folder_is_writable_but_for_what_is_kept_and_its_access_lists_come_back() {
    let work = Folder::new("further-work");
    let hooks = work.0.join("repo").join("hooks");
    fs::create_dir_all(&hooks).expect("the folders");
    fs::write(hooks.join("kept.txt"), b"mine").expect("the file");
    let lists = || {
        [
            &work.0,
            &work.0.join("repo"),
            &hooks,
            &hooks.join("kept.txt"),
        ]
        .map(|p| acl_text(p))
    };
    let before = lists();
    let rig = Rig::new("further", "further", &work.0.to_string_lossy());
    let crate::cage::windows::Opened { mut child, stderr } =
        crate::cage::windows::WindowsAppContainer
            .open(
                &rig.spec(),
                &launch(),
                &crate::cage::windows::Opening {
                    internet: true,
                    ..opening(&work.0)
                },
            )
            .unwrap_or_else(|refusal| panic!("the wall refused: {refusal}"));
    drop(stderr);
    let said = probes(&mut child, Duration::from_secs(60));
    finish(&child);
    assert!(ok(&said, "write") && ok(&said, "beside"), "{said:?}");
    for key in ["change", "add", "move_kept", "move_held", "move_work"] {
        assert!(denied(&said, key), "{key}: {said:?}");
    }
    assert_eq!(fs::read(hooks.join("kept.txt")).expect("kept"), b"mine");
    assert_eq!(lists(), before);
}

#[test]
fn an_opening_that_names_a_drive_a_missing_folder_or_a_link_starts_nothing() {
    let work = Folder::new("further-refused");
    let target = Folder::new("further-target");
    let link = work.0.join("link");
    let made = Command::new("cmd")
        .args(["/c", "mklink", "/J"])
        .arg(&link)
        .arg(&target.0)
        .output()
        .expect("mklink runs");
    assert!(made.status.success());
    let rig = Rig::new("further-refused", "sleep", "");
    for folder in [PathBuf::from(r"C:\"), work.0.join("missing"), link.clone()] {
        let wanted = crate::cage::windows::Opening {
            writable: vec![folder.clone()],
            processes: 8,
            ..Default::default()
        };
        let refused = crate::cage::windows::WindowsAppContainer
            .open(&rig.spec(), &launch(), &wanted)
            .err()
            .unwrap_or_else(|| panic!("{} was taken", folder.display()));
        assert_eq!(refused.reason, REASON_FOLDER_UNSAFE, "{refused}");
    }
    fs::remove_dir(&link).expect("the link is removed");
}

#[test]
fn an_opened_run_is_ended_when_its_processor_time_is_spent() {
    let rig = Rig::new("further-spin", "spin", "");
    let mut spec = rig.spec();
    spec.cpu_seconds = 2;
    let wanted = crate::cage::windows::Opening {
        processes: 8,
        ..Default::default()
    };
    let opened = crate::cage::windows::WindowsAppContainer
        .open(&spec, &launch(), &wanted)
        .unwrap_or_else(|refusal| panic!("the wall refused: {refusal}"));
    let started = Instant::now();
    finish(&opened.child);
    assert!(started.elapsed() < Duration::from_secs(60));
    assert!(!opened.child.timed_out());
    assert_eq!(
        opened.child.stop_cause().expect("a cause").reason,
        REASON_TIME_LIMIT
    );
}
