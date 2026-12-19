// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The bubblewrap argument list, built as a pure function of the spec.
//!
//! PARITY WITH THE PYTHON WALL. The companion package's sandbox backend builds the same wall in Python, and
//! it stays in place until this launcher passes the same tests. For the same mounts and the same
//! environment, this function produces the same argv, with four deliberate differences, and the parity
//! test applies exactly those four and no others:
//!   1. The scratch folder is a bind of the caller's folder (`--bind <scratch> /scratch`), not an empty
//!      tmpfs, because the parent measures and empties it. Python's `--tmpfs /scratch` is replaced.
//!   2. `--unshare-all` is spelled out as the namespaces it means (user, ipc, pid, net, uts, cgroup),
//!      so each one is visible in the argv and a removal of any one is caught by a test.
//!   3. There is no writable tmpfs on `/tmp`, `/home` or `/root`, because each one is RAM the parent
//!      does not measure. Home, temporary and cache paths point into scratch instead, and the child
//!      starts there (`--chdir`). The root is remounted read only once the mount points exist.
//!   4. The environment paths that name `/home` name `/scratch` instead, for the same reason as 3.
//!   5. `/dev` is a RAM tmpfs made by `--dev`, and the Python wall has no cap on it. Here `/dev/shm` is a
//!      nested tmpfs with its own size cap (`DEV_SHM_BYTES`), and `/dev` is read only once its device
//!      nodes exist. The Python wall lacks both, so it is still uncapped until it is retired.
//!   6. The command runs as the PID namespace's first process (`--as-pid-1`), with no reaper in front of
//!      it, so the launcher's wait reports the processor time the model used (`AS_PID_ONE`). The Python
//!      wall has the reaper, so its children's time is not reported.
//!
//! WHAT IS NOT AN ARGUMENT. Resource limits are set by the scope (`limits.rs`), not as flags. The
//! seccomp filter arrives on file descriptor 3, which the launcher sets up (`linux.rs`), so the argv
//! only names that number. The one spec-driven variable is PYTHONPATH, from `pythonpath`, and its
//! folders are also bound here read only at their own paths.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::{CageSpec, Mount, MountKind};

/// The file descriptor the seccomp filter is read from inside the wall's launcher.
pub const SECCOMP_FD: i32 = 3;

/// Where the model folder appears inside the wall.
pub const MODEL_DIR: &str = "/model";
/// Where the scratch folder appears inside the wall. It is the only writable place in the wall, so the
/// home folder, the temporary folder and the cache all point here too.
pub const SCRATCH_DIR: &str = "/scratch";
/// The home folder inside the wall, and the working directory the child starts in. It is the scratch
/// folder, not a tmpfs, so anything the model writes there is counted against the scratch cap.
pub const HOME_DIR: &str = SCRATCH_DIR;

/// Where a coverage build's profile folder appears inside the wall. It is outside the scratch folder on
/// purpose: the file set the converter's parent checks is the scratch folder, and the coverage runtime
/// would otherwise leave a `.profraw` file there.
#[cfg(coverage)]
pub const PROFILE_DIR: &str = "/senbonzakura-profile";
/// The profile file's name inside the wall. `%p` is the process id and `%m` the binary's signature, so
/// a child that forks, or two different binaries, never write the same file.
#[cfg(coverage)]
pub const PROFILE_FILE: &str = "/senbonzakura-profile/child-%p-%m.profraw";

/// The environment a child starts with. Nothing else reaches it, so no credential in the parent's
/// environment can reach the model's code. Every path points into scratch; the values differ from
/// `SANDBOX_ENV` in `backend.py` only there, and the parity test names that difference.
pub const SANDBOX_ENV: &[(&str, &str)] = &[
    ("HOME", SCRATCH_DIR),
    ("PATH", "/usr/bin:/bin"),
    ("TMPDIR", SCRATCH_DIR),
    ("LANG", "C.UTF-8"),
    ("LC_ALL", "C.UTF-8"),
    ("PYTHONUNBUFFERED", "1"),
    ("PYTHONUTF8", "1"),
    ("PYTHONIOENCODING", "utf-8"),
    ("HF_HOME", "/scratch/.cache/huggingface"),
    ("TORCH_HOME", "/scratch/.cache/torch"),
    ("XDG_CACHE_HOME", "/scratch/.cache"),
    ("XDG_RUNTIME_DIR", SCRATCH_DIR),
    ("NO_PROXY", "*"),
    ("no_proxy", "*"),
    // Must equal `MALLOC_ARENAS` in mod.rs, which the task sizing reserves; a test holds the two together.
    ("MALLOC_ARENA_MAX", "2"),
];

/// The namespaces the child is placed in, spelled out. Together these are what `--unshare-all` means
/// in bubblewrap. Network is the one the wall depends on: with it unshared the child has loopback only.
pub const UNSHARE_FLAGS: &[&str] = &[
    "--unshare-user",
    "--unshare-ipc",
    "--unshare-pid",
    "--unshare-net",
    "--unshare-uts",
    "--unshare-cgroup-try",
];

/// Runs the command as the PID namespace's first process, with no reaper process in front of it. With
/// the default reaper, the processor time the model used is never credited to the launcher's wait for
/// the bubblewrap process (measured on the GPU machine with bubblewrap 0.9.0: 0.0 seconds against 2.0 seconds
/// for a spinning child), so a time limit could not be told from a kill. Without the reaper the command
/// is waited for directly, and the namespace still ends with it: when the first process exits, the
/// kernel kills everything left inside.
pub const AS_PID_ONE: &str = "--as-pid-1";

/// The most the child's shared memory folder (`/dev/shm`) may hold, in bytes. Shared memory is RAM and
/// the parent does not measure it, so this cap is the only bound on it. 256 MiB is far more than the
/// multi-process tensor libraries need for their small shared blocks.
pub const DEV_SHM_BYTES: u64 = 256 * 1024 * 1024;

/// The GPU device nodes that may be passed in. Empty unless the platform has proven isolation, so
/// nothing in this list is ever reachable by default. Kept here so a test can assert the list.
pub const GPU_NODE_PREFIXES: &[&str] = &["/dev/nvidia", "/dev/dxg"];

/// The argument list for bubblewrap. `bwrap` is the binary path the caller found; `gpu_nodes` is the
/// proven device list, which is empty unless isolation was proven.
pub fn linux_argv(bwrap: &str, spec: &CageSpec, gpu_nodes: &[PathBuf]) -> Vec<String> {
    let mut argv: Vec<String> = vec![
        bwrap.to_string(),
        "--tmpfs".into(),
        "/".into(),
        "--bind".into(),
        spec.scratch_dir.to_string_lossy().into_owned(),
        SCRATCH_DIR.into(),
    ];
    push_profile_bind(&mut argv, spec);
    for mount in spec
        .mounts
        .iter()
        .filter(|mount| mount.kind != MountKind::RoBindFile)
    {
        push_mount(&mut argv, mount);
    }
    // The wall binds /usr, which would show the bundled bubblewrap to the model's code, and that copy
    // carries the user namespace permission. Binding an empty file over it makes it unrunnable inside
    // the wall. The launcher starts bubblewrap from outside the namespaces, so it is unaffected. Only
    // the bundled copy needs this: when the resolved program is anything else, the file is not there
    // to hide, and bubblewrap cannot create a mount point inside the read-only /usr to bind onto.
    if bwrap == super::BUNDLED_BWRAP {
        argv.push("--ro-bind".into());
        argv.push("/dev/null".into());
        argv.push(super::BUNDLED_BWRAP.into());
    }
    for path in &spec.pythonpath {
        let text = path.to_string_lossy().into_owned();
        argv.push("--ro-bind".into());
        argv.push(text.clone());
        argv.push(text);
    }
    argv.push("--ro-bind".into());
    argv.push(spec.model_dir.to_string_lossy().into_owned());
    argv.push(MODEL_DIR.into());
    // A single file under the model folder comes after the folder's own bind, which would otherwise hide it.
    for mount in spec
        .mounts
        .iter()
        .filter(|mount| mount.kind == MountKind::RoBindFile)
    {
        push_mount(&mut argv, mount);
    }
    argv.push("--proc".into());
    argv.push("/proc".into());
    // `--dev` builds a RAM tmpfs with the device nodes and no size limit, so `/dev/shm` inside it would be
    // uncapped. A nested tmpfs at `/dev/shm` with `--size` caps it, and `/dev` is then remounted read only:
    // the nodes (null, zero, urandom and the rest) stay usable, and nothing can be written into `/dev`.
    // The read only remount must come after the nodes exist and before the command starts.
    argv.push("--dev".into());
    argv.push("/dev".into());
    argv.push("--size".into());
    argv.push(DEV_SHM_BYTES.to_string());
    argv.push("--tmpfs".into());
    argv.push("/dev/shm".into());
    // A graphics card node is bound here, before `/dev` goes read only: bubblewrap must create the node's mount
    // point inside `/dev`, and it cannot do that on a read only `/dev`.
    for node in gpu_nodes {
        let text = node.to_string_lossy().into_owned();
        argv.push("--dev-bind".into());
        argv.push(text.clone());
        argv.push(text);
    }
    argv.push("--remount-ro".into());
    argv.push("/dev".into());
    argv.push("--remount-ro".into());
    argv.push("/".into());
    argv.extend(UNSHARE_FLAGS.iter().map(|flag| flag.to_string()));
    argv.push(AS_PID_ONE.into());
    argv.push("--die-with-parent".into());
    argv.push("--new-session".into());
    argv.push("--seccomp".into());
    argv.push(SECCOMP_FD.to_string());
    argv.push("--clearenv".into());
    argv.push("--chdir".into());
    argv.push(HOME_DIR.into());
    for (name, value) in sorted_env(&spec.pythonpath, spec.profile_dir.as_deref()) {
        argv.push("--setenv".into());
        argv.push(name);
        argv.push(value);
    }
    argv.push("--".into());
    argv.extend(spec.entry.iter().cloned());
    argv
}

fn push_mount(argv: &mut Vec<String>, mount: &Mount) {
    argv.push(mount.kind.flag().into());
    argv.push(mount.src.clone());
    argv.push(mount.dst.clone());
}

/// Binds the spec's profile folder, writable, at `PROFILE_DIR`. Only a coverage build binds anything;
/// the release build has no such folder in its argument list.
#[cfg(coverage)]
fn push_profile_bind(argv: &mut Vec<String>, spec: &CageSpec) {
    if let Some(dir) = &spec.profile_dir {
        argv.push("--bind".into());
        argv.push(dir.to_string_lossy().into_owned());
        argv.push(PROFILE_DIR.into());
    }
}

#[cfg(not(coverage))]
fn push_profile_bind(_argv: &mut Vec<String>, _spec: &CageSpec) {}

/// The environment as a sorted map, so the order of the `--setenv` flags never depends on the order
/// the constants were written in. PYTHONPATH is the only entry a spec can add: it names the folders
/// in `pythonpath`, which are already checked and canonical, so this never reads a value from the model.
/// A coverage build adds `LLVM_PROFILE_FILE` when the spec has a profile folder; a release build never
/// does, whatever `profile_dir` holds.
pub fn sorted_env(pythonpath: &[PathBuf], profile_dir: Option<&Path>) -> BTreeMap<String, String> {
    let mut env: BTreeMap<String, String> = SANDBOX_ENV
        .iter()
        .map(|(name, value)| (name.to_string(), value.to_string()))
        .collect();
    if !pythonpath.is_empty() {
        let joined = pythonpath
            .iter()
            .map(|path| path.to_string_lossy().into_owned())
            .collect::<Vec<String>>()
            .join(":");
        env.insert("PYTHONPATH".to_string(), joined);
    }
    add_profile_env(&mut env, profile_dir);
    env
}

#[cfg(coverage)]
fn add_profile_env(env: &mut BTreeMap<String, String>, profile_dir: Option<&Path>) {
    if profile_dir.is_some() {
        env.insert("LLVM_PROFILE_FILE".to_string(), PROFILE_FILE.to_string());
    }
}

#[cfg(not(coverage))]
fn add_profile_env(_env: &mut BTreeMap<String, String>, _profile_dir: Option<&Path>) {}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::cage::json::{self, Value};
    use crate::cage::{Device, Mount, MountKind};

    #[test]
    fn a_system_bubblewrap_gets_no_hide_bind_because_there_is_no_bundled_file_to_hide() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        assert!(
            !argv.iter().any(|item| item == super::super::BUNDLED_BWRAP),
            "binding onto a path that does not exist fails inside the read-only /usr"
        );
    }

    #[test]
    fn the_bundled_bubblewrap_is_hidden_from_the_child_after_the_usr_bind() {
        let argv = linux_argv(crate::cage::BUNDLED_BWRAP, &spec(), &[]);
        let hide = argv
            .windows(3)
            .position(|w| {
                w[0] == "--ro-bind" && w[1] == "/dev/null" && w[2] == crate::cage::BUNDLED_BWRAP
            })
            .expect("the bundled bubblewrap is hidden inside the wall");
        let usr = argv
            .windows(3)
            .position(|w| w[0] == "--ro-bind" && w[1] == "/usr" && w[2] == "/usr")
            .expect("the fixture binds /usr");
        assert!(
            hide > usr,
            "the hide must come after the /usr bind, or the bind shows it again"
        );
    }

    fn spec() -> CageSpec {
        let mut s = CageSpec::new(
            "/fixture/model",
            "/fixture/scratch",
            vec!["/model/probe.sh".into()],
        );
        s.mounts = vec![
            Mount {
                kind: MountKind::RoBind,
                src: "/usr".into(),
                dst: "/usr".into(),
            },
            Mount {
                kind: MountKind::Symlink,
                src: "usr/bin".into(),
                dst: "/bin".into(),
            },
        ];
        s
    }

    fn has_run(argv: &[String], run: &[&str]) -> bool {
        argv.windows(run.len())
            .any(|window| window.iter().zip(run).all(|(a, b)| a == b))
    }

    #[test]
    fn test_linux_argv_has_no_network_and_read_only_model() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        assert!(
            argv.iter().any(|a| a == "--unshare-net"),
            "the child must have no network"
        );
        assert!(argv.iter().all(|a| a != "--share-net"));
        assert!(
            has_run(&argv, &["--ro-bind", "/fixture/model", "/model"]),
            "model folder read only"
        );
        assert!(!has_run(&argv, &["--bind", "/fixture/model", "/model"]));
        assert!(
            has_run(&argv, &["--bind", "/fixture/scratch", "/scratch"]),
            "scratch read and write"
        );
    }

    #[test]
    fn test_every_namespace_the_wall_needs_is_named_in_the_argv() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        for flag in [
            "--unshare-user",
            "--unshare-ipc",
            "--unshare-pid",
            "--unshare-net",
            "--unshare-uts",
        ] {
            assert!(
                argv.iter().any(|a| a == flag),
                "{flag} missing from the argv"
            );
        }
        assert!(argv.iter().any(|a| a == "--die-with-parent"));
        assert!(argv.iter().any(|a| a == "--new-session"));
        assert!(argv.iter().any(|a| a == "--clearenv"));
    }

    #[test]
    fn test_the_command_runs_as_pid_one_without_a_reaper() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        let pid_ns = argv
            .iter()
            .position(|a| a == "--unshare-pid")
            .expect("the pid namespace is named");
        let as_pid_one = argv
            .iter()
            .position(|a| a == AS_PID_ONE)
            .expect("the command runs as pid one");
        let separator = argv.iter().position(|a| a == "--").expect("separator");
        assert!(pid_ns < as_pid_one && as_pid_one < separator);
    }

    #[test]
    fn test_the_seccomp_filter_is_read_from_the_fixed_descriptor() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        assert!(has_run(&argv, &["--seccomp", "3"]));
    }

    #[test]
    fn test_the_command_comes_after_the_separator_and_is_passed_unchanged() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        let at = argv.iter().position(|a| a == "--").expect("separator");
        assert_eq!(&argv[at + 1..], &["/model/probe.sh".to_string()]);
    }

    #[test]
    fn test_gpu_never_opened_without_isolation() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        assert!(argv
            .iter()
            .all(|a| !GPU_NODE_PREFIXES.iter().any(|p| a.starts_with(p))));
    }

    #[test]
    fn test_gpu_nodes_are_bound_only_when_given() {
        let nodes = vec![
            PathBuf::from("/dev/nvidia0"),
            PathBuf::from("/dev/nvidiactl"),
        ];
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &nodes);
        assert!(has_run(
            &argv,
            &["--dev-bind", "/dev/nvidia0", "/dev/nvidia0"]
        ));
        assert!(has_run(
            &argv,
            &["--dev-bind", "/dev/nvidiactl", "/dev/nvidiactl"]
        ));
        assert_eq!(argv.iter().filter(|a| *a == "--dev-bind").count(), 2);
    }

    #[test]
    fn test_gpu_node_is_bound_before_dev_goes_read_only() {
        let nodes = vec![PathBuf::from("/dev/dxg")];
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &nodes);
        let bind = argv
            .windows(3)
            .position(|w| w[0] == "--dev-bind" && w[1] == "/dev/dxg")
            .expect("the graphics card node is bound");
        let remount = argv
            .windows(2)
            .position(|w| w[0] == "--remount-ro" && w[1] == "/dev")
            .expect("/dev is remounted read only");
        assert!(
            bind < remount,
            "bubblewrap cannot make the node's mount point after /dev is read only"
        );
    }

    #[test]
    fn test_gpu_is_the_default_device_request() {
        assert_eq!(
            CageSpec::new("/m", "/s", vec!["/x".into()]).device,
            Device::Gpu
        );
    }

    #[test]
    fn test_the_environment_is_fixed_and_sorted() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        let setenv: Vec<&String> = argv
            .windows(3)
            .filter(|w| w[0] == "--setenv")
            .map(|w| &w[1])
            .collect();
        let mut sorted = setenv.clone();
        sorted.sort();
        assert_eq!(setenv, sorted, "setenv flags must come out sorted");
        assert_eq!(setenv.len(), SANDBOX_ENV.len());
        assert!(argv.iter().all(|a| a != "AWS_SECRET_ACCESS_KEY"));
    }

    #[test]
    fn the_child_is_told_the_malloc_arena_cap_the_task_sizing_reserves() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        assert!(has_run(&argv, &["--setenv", "MALLOC_ARENA_MAX", "2"]));
        let cap: u64 = SANDBOX_ENV
            .iter()
            .find(|(name, _)| *name == "MALLOC_ARENA_MAX")
            .and_then(|(_, value)| value.parse().ok())
            .expect("the arena cap is in the environment");
        assert_eq!(cap, crate::cage::MALLOC_ARENAS);
    }

    #[test]
    fn a_pythonpath_folder_is_bound_read_only_at_its_own_path_and_named_in_pythonpath() {
        let mut spec = spec();
        spec.pythonpath = vec![PathBuf::from("/fixture/pkgs")];
        let argv = linux_argv("/usr/bin/bwrap", &spec, &[]);
        assert!(has_run(
            &argv,
            &["--ro-bind", "/fixture/pkgs", "/fixture/pkgs"]
        ));
        assert!(has_run(&argv, &["--setenv", "PYTHONPATH", "/fixture/pkgs"]));
    }

    #[test]
    fn several_pythonpath_folders_are_joined_in_the_order_given() {
        let mut spec = spec();
        spec.pythonpath = vec![PathBuf::from("/fixture/a"), PathBuf::from("/fixture/b")];
        let argv = linux_argv("/usr/bin/bwrap", &spec, &[]);
        assert!(has_run(
            &argv,
            &["--setenv", "PYTHONPATH", "/fixture/a:/fixture/b"]
        ));
    }

    #[test]
    fn without_a_pythonpath_no_variable_or_bind_is_added() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        assert!(!argv.iter().any(|arg| arg == "PYTHONPATH"));
        assert_eq!(sorted_env(&[], None).len(), SANDBOX_ENV.len());
    }

    #[test]
    fn a_pythonpath_bind_comes_before_the_model_folder_bind() {
        let mut spec = spec();
        spec.pythonpath = vec![PathBuf::from("/fixture/pkgs")];
        let argv = linux_argv("/usr/bin/bwrap", &spec, &[]);
        let pkgs = argv
            .windows(3)
            .position(|w| w[0] == "--ro-bind" && w[1] == "/fixture/pkgs")
            .expect("the pythonpath bind");
        let model = argv
            .windows(3)
            .position(|w| w[0] == "--ro-bind" && w[2] == "/model")
            .expect("the model folder bind");
        assert!(pkgs < model);
    }

    #[test]
    fn sorted_env_adds_only_pythonpath_to_the_fixed_environment() {
        let env = sorted_env(&[PathBuf::from("/fixture/a")], None);
        assert_eq!(env.len(), SANDBOX_ENV.len() + 1);
        assert_eq!(
            env.get("PYTHONPATH").map(String::as_str),
            Some("/fixture/a")
        );
        for &(name, value) in SANDBOX_ENV.iter() {
            assert_eq!(env.get(name).map(String::as_str), Some(value), "{name}");
        }
    }

    /// The argv backend.py builds for the same inputs, as recorded on the GPU machine by
    /// `testdata/gen_backend_argv.py`. The Rust side must equal it after exactly two deliberate
    /// differences are accounted for: the scratch folder is a bind (not a tmpfs), and `--unshare-all`
    /// is spelled out. The `--seccomp` pair is removed from the Rust side before comparing, because
    /// the Python wall has no filter.
    #[test]
    fn argv_matches_backend_py_for_the_same_inputs() {
        let text = include_str!("testdata/backend_argv.json");
        let Value::Obj(fixture) = json::parse(text).expect("the fixture is valid JSON") else {
            panic!("the fixture is an object");
        };
        let Some(Value::Str(bwrap)) = fixture.get("bwrap") else {
            panic!("the fixture names bwrap")
        };
        let Some(Value::Arr(items)) = fixture.get("argv") else {
            panic!("the fixture has an argv")
        };
        let python: Vec<String> = items
            .iter()
            .map(|item| match item {
                Value::Str(s) => s.clone(),
                other => panic!("a fixture argv item is not a string: {other:?}"),
            })
            .collect();

        let scratch = "/fixture/scratch";
        let mut expected = Vec::new();
        let mut i = 0;
        while i < python.len() {
            let next = python.get(i + 1).map(String::as_str);
            if python[i] == "--tmpfs" && next == Some("/scratch") {
                expected.extend([
                    "--bind".to_string(),
                    scratch.to_string(),
                    "/scratch".to_string(),
                ]);
                i += 2;
            } else if python[i] == "--tmpfs" && matches!(next, Some("/tmp" | "/home" | "/root")) {
                i += 2;
            } else if python[i] == "--chdir" && next == Some("/home") {
                expected.extend(["--chdir".to_string(), SCRATCH_DIR.to_string()]);
                i += 2;
            } else if python[i] == "--setenv"
                && python
                    .get(i + 2)
                    .is_some_and(|value| value.starts_with("/home"))
            {
                let value = python[i + 2].replacen("/home", SCRATCH_DIR, 1);
                expected.extend(["--setenv".to_string(), python[i + 1].clone(), value]);
                i += 3;
            } else if python[i] == "--unshare-all" {
                expected.extend(
                    [
                        "--unshare-user",
                        "--unshare-ipc",
                        "--unshare-pid",
                        "--unshare-net",
                        "--unshare-uts",
                        "--unshare-cgroup-try",
                    ]
                    .map(String::from),
                );
                i += 1;
            } else {
                expected.push(python[i].clone());
                i += 1;
            }
        }

        let mut spec = CageSpec::new("/fixture/model", scratch, vec!["/model/probe.sh".into()]);
        spec.mounts = vec![
            Mount {
                kind: MountKind::RoBind,
                src: "/usr".into(),
                dst: "/usr".into(),
            },
            Mount {
                kind: MountKind::Symlink,
                src: "usr/bin".into(),
                dst: "/bin".into(),
            },
            Mount {
                kind: MountKind::RoBind,
                src: "/opt/venv".into(),
                dst: "/opt/venv".into(),
            },
            Mount {
                kind: MountKind::RoBind,
                src: "/opt/src/pkg".into(),
                dst: "/opt/src/pkg".into(),
            },
        ];
        let mut got = linux_argv(bwrap, &spec, &[]);
        let filter = got
            .iter()
            .position(|a| a == "--seccomp")
            .expect("the Rust argv names the filter");
        got.drain(filter..filter + 2);
        let remount = got
            .windows(2)
            .position(|pair| pair[0] == "--remount-ro" && pair[1] == "/")
            .expect("the Rust argv remounts the root read only");
        got.drain(remount..remount + 2);
        let shm = got
            .iter()
            .position(|a| a == "--size")
            .expect("the Rust argv caps the shared memory folder");
        got.drain(shm..shm + 4);
        let as_pid_one = got
            .iter()
            .position(|a| a == AS_PID_ONE)
            .expect("the Rust argv runs the command as pid one");
        got.remove(as_pid_one);
        let dev_read_only = got
            .windows(2)
            .position(|pair| pair[0] == "--remount-ro" && pair[1] == "/dev")
            .expect("the Rust argv makes /dev read only");
        got.drain(dev_read_only..dev_read_only + 2);

        assert_eq!(
            got, expected,
            "the Rust argv must equal backend.py's apart from the four stated differences"
        );
    }

    #[test]
    fn test_no_writable_tmpfs_on_tmp_home_or_root() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        for place in ["/tmp", "/home", "/root"] {
            assert!(
                !has_run(&argv, &["--tmpfs", place]),
                "{place} must not be a writable tmpfs: its writes are RAM the scratch cap never sees"
            );
        }
        assert_eq!(
            argv.iter().filter(|a| *a == "--tmpfs").count(),
            2,
            "only the root and the size capped shared memory folder are tmpfs mounts"
        );
        assert!(has_run(&argv, &["--tmpfs", "/"]));
        assert!(has_run(&argv, &["--tmpfs", "/dev/shm"]));
    }

    #[test]
    fn test_the_root_is_read_only_once_the_mount_points_exist() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        let remount = argv
            .windows(2)
            .position(|pair| pair[0] == "--remount-ro" && pair[1] == "/")
            .expect("the root is remounted read only");
        let dev = argv
            .windows(2)
            .position(|pair| pair[0] == "--dev" && pair[1] == "/dev")
            .expect("the dev mount is named");
        let separator = argv.iter().position(|a| a == "--").expect("separator");
        assert!(dev < remount && remount < separator);
        assert!(has_run(&argv, &["--tmpfs", "/"]));
    }

    #[test]
    fn test_dev_shm_is_a_size_capped_tmpfs_inside_dev() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        let cap = DEV_SHM_BYTES.to_string();
        assert!(
            has_run(&argv, &["--size", cap.as_str(), "--tmpfs", "/dev/shm"]),
            "/dev/shm must be a tmpfs with its own size cap, set directly before its mount"
        );
        assert_eq!(
            argv.iter().filter(|a| *a == "--size").count(),
            1,
            "the only size cap in the argv is the shared memory cap"
        );
        let dev = argv
            .windows(2)
            .position(|pair| pair[0] == "--dev" && pair[1] == "/dev")
            .expect("the dev mount is named");
        let shm = argv
            .windows(2)
            .position(|pair| pair[0] == "--tmpfs" && pair[1] == "/dev/shm")
            .expect("the shared memory mount is named");
        assert!(
            dev < shm,
            "the shared memory mount nests inside the dev mount"
        );
    }

    #[test]
    fn test_dev_shm_cap_is_256_mebibytes() {
        assert_eq!(DEV_SHM_BYTES, 256 * 1024 * 1024);
    }

    #[test]
    fn test_dev_is_read_only_once_its_nodes_exist() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        let dev = argv
            .windows(2)
            .position(|pair| pair[0] == "--dev" && pair[1] == "/dev")
            .expect("the dev mount is named");
        let shm = argv
            .windows(2)
            .position(|pair| pair[0] == "--tmpfs" && pair[1] == "/dev/shm")
            .expect("the shared memory mount is named");
        let read_only = argv
            .windows(2)
            .position(|pair| pair[0] == "--remount-ro" && pair[1] == "/dev")
            .expect("/dev is remounted read only");
        let separator = argv.iter().position(|a| a == "--").expect("separator");
        assert!(
            dev < shm && shm < read_only && read_only < separator,
            "the nodes and the capped folder exist before /dev goes read only, and before the command"
        );
    }

    fn profiled_spec() -> CageSpec {
        let mut s = spec();
        s.profile_dir = Some(PathBuf::from("/fixture/results/child-run"));
        s
    }

    #[cfg(not(coverage))]
    #[test]
    fn a_release_argv_has_no_profile_variable_and_no_profile_bind_even_when_the_spec_names_a_folder(
    ) {
        let with = linux_argv("/usr/bin/bwrap", &profiled_spec(), &[]);
        let without = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        assert_eq!(
            with, without,
            "the profile folder must not change a release argv"
        );
        assert!(with.iter().all(|a| !a.contains("LLVM_PROFILE_FILE")));
        assert!(with.iter().all(|a| !a.contains("/fixture/results")));
        assert!(with.iter().all(|a| !a.contains("senbonzakura-profile")));
        let env = sorted_env(&[], Some(Path::new("/fixture/results/child-run")));
        assert_eq!(env.len(), SANDBOX_ENV.len());
        assert!(!env.contains_key("LLVM_PROFILE_FILE"));
    }

    #[cfg(coverage)]
    #[test]
    fn a_coverage_argv_binds_the_profile_folder_outside_scratch_and_names_the_profile_file() {
        let argv = linux_argv("/usr/bin/bwrap", &profiled_spec(), &[]);
        assert!(has_run(
            &argv,
            &["--bind", "/fixture/results/child-run", PROFILE_DIR]
        ));
        assert!(has_run(
            &argv,
            &["--setenv", "LLVM_PROFILE_FILE", PROFILE_FILE]
        ));
        assert!(PROFILE_FILE.starts_with(PROFILE_DIR) && !PROFILE_DIR.starts_with(SCRATCH_DIR));
        assert!(PROFILE_FILE.contains("%p") && PROFILE_FILE.contains("%m"));
        let bind = argv
            .iter()
            .position(|a| a == PROFILE_DIR)
            .expect("the profile bind");
        let read_only = argv
            .windows(2)
            .position(|w| w[0] == "--remount-ro" && w[1] == "/")
            .expect("the root is remounted read only");
        assert!(
            bind < read_only,
            "the bind must exist before the root goes read only"
        );
        let env = sorted_env(&[], Some(Path::new("/fixture/results/child-run")));
        assert_eq!(env.len(), SANDBOX_ENV.len() + 1);
    }

    #[cfg(coverage)]
    #[test]
    fn a_coverage_argv_without_a_profile_folder_equals_the_release_shape() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        assert!(argv.iter().all(|a| !a.contains("LLVM_PROFILE_FILE")));
        assert!(argv.iter().all(|a| a != PROFILE_DIR));
        assert!(!sorted_env(&[], None).contains_key("LLVM_PROFILE_FILE"));
    }

    #[test]
    fn test_home_temp_and_cache_point_into_scratch() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        assert!(has_run(&argv, &["--chdir", "/scratch"]));
        for (name, value) in [
            ("HOME", "/scratch"),
            ("TMPDIR", "/scratch"),
            ("XDG_CACHE_HOME", "/scratch/.cache"),
            ("HF_HOME", "/scratch/.cache/huggingface"),
            ("TORCH_HOME", "/scratch/.cache/torch"),
        ] {
            assert!(
                has_run(&argv, &["--setenv", name, value]),
                "{name} must point into scratch"
            );
        }
        assert!(
            argv.iter().all(|a| !a.starts_with("/home")),
            "nothing in the argv names the home folder"
        );
    }

    #[test]
    fn a_model_file_mount_comes_after_the_model_folder_bind_so_the_folder_cannot_hide_it() {
        let mut spec = spec();
        spec.mounts.push(Mount {
            kind: MountKind::RoBindFile,
            src: "/cache/blobs/abc".into(),
            dst: "/model/model.bin".into(),
        });
        let argv = linux_argv("/usr/bin/bwrap", &spec, &[]);
        let folder = argv
            .windows(3)
            .position(|w| w[0] == "--ro-bind" && w[1] == "/fixture/model" && w[2] == "/model")
            .expect("the model folder bind");
        let file = argv
            .windows(3)
            .position(|w| {
                w[0] == "--ro-bind" && w[1] == "/cache/blobs/abc" && w[2] == "/model/model.bin"
            })
            .expect("the model file bind");
        assert!(folder < file, "the file bind must follow the folder bind");
        let usr = argv.iter().position(|a| a == "/usr").expect("usr mount");
        assert!(
            usr < folder,
            "folder mounts stay before the model folder bind"
        );
    }

    #[test]
    fn test_mounts_come_before_the_model_and_the_command_last() {
        let argv = linux_argv("/usr/bin/bwrap", &spec(), &[]);
        let usr = argv.iter().position(|a| a == "/usr").expect("usr mount");
        let model = argv
            .iter()
            .position(|a| a == "/model")
            .expect("model mount");
        assert!(usr < model);
        assert_eq!(argv.first().map(String::as_str), Some("/usr/bin/bwrap"));
    }
}
