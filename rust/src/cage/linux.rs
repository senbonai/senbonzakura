// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The Linux wall: bubblewrap, the seccomp deny list, and the limits, applied before the child runs.
//!
//! ORDER OF OPERATIONS IN `launch`. The seccomp filter is written into a pipe first, so the read end
//! is ready before the child starts. The child is then started through systemd-run, which places it in
//! its own user scope with a task limit (`limits::scoped_argv_with_limits`), with a `pre_exec` hook that
//! moves the read end to descriptor 3, and only then execs bubblewrap, which builds the namespaces and runs
//! the entry command. The resource limits are set by `prlimit` inside that scope, on the command only, so
//! they apply to the child and never to the wrapper, which must start with its own descriptor and memory
//! needs. Nothing runs between the limits and the wall.
//!
//! WHAT `pre_exec` MAY CALL. Between `fork` and `exec` the code must be async-signal-safe: no
//! allocation, no locks, no formatting. The hook below calls only `dup2` and `fcntl`, and it captures
//! only plain copies of its numbers.
//!
//! WHAT IS NOT CLAIMED HERE. A kernel bug reachable through an allowed call is not stopped by this
//! wall. The GPU is proven only on WSL2 (`gpu_isolation_for`); elsewhere the model runs on the processor.

use std::ffi::{c_int, c_ulong};
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use super::argv::{self, SECCOMP_FD};
use super::limits;
use super::scopes;
use super::seccomp;
use super::supervise::{ScratchWatch, Supervised};
use super::{
    Backend, CageChild, CageRefusal, CageSpec, GpuIsolation, Inner, Launch, MountKind,
    REASON_MISSING_TOOL, REASON_NAMESPACES_OFF, REASON_REINSTALL, REASON_SPEC_INVALID,
    REASON_START_FAILED,
};

/// How long the user-namespace probe may run before it is killed and the launch refused.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(20);
const PROBE_POLL: Duration = Duration::from_millis(25);

/// The permission profiles the native package installs for the wall. The same paths the Python gate checks.
const PROFILE_FILES: [&str; 2] = [
    "/etc/apparmor.d/senbonzakura-python",
    "/etc/apparmor.d/senbonzakura-bwrap",
];
/// The kernel switch that makes unprivileged user namespaces need a profile (Ubuntu 24.04 and later).
const USERNS_RESTRICTION_SYSCTL: &str = "/proc/sys/kernel/apparmor_restrict_unprivileged_userns";

const F_SETFD: c_int = 2;
const O_CLOEXEC: c_int = 0o2000000;

extern "C" {
    fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
    fn dup2(old: c_int, new: c_int) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn prctl(option: c_int, ...) -> c_int;
}

/// `PR_SET_PDEATHSIG` from `<sys/prctl.h>`: the signal the kernel sends when the parent thread exits.
const PR_SET_PDEATHSIG: c_int = 1;
/// `SIGKILL` from `<signal.h>`, as the argument `PR_SET_PDEATHSIG` takes.
const SIGKILL_NUMBER: c_ulong = 9;

/// The Linux launcher. Stateless: each call looks up bubblewrap and probes the kernel afresh, so a
/// change on the machine between two launches is seen by the second one.
#[derive(Clone, Copy, Debug, Default)]
pub struct LinuxBubblewrap;

/// The device node WSL2 hands the Windows GPU driver through.
const WSL_GPU_NODE: &str = "/dev/dxg";
/// The CUDA library WSL2 maps in from the Windows driver. It is the second half of the WSL2 check, so a
/// Linux host that happens to have a `/dev/dxg` node is not taken for WSL2.
const WSL_CUDA_LIBRARY: &str = "/usr/lib/wsl/lib/libcuda.so.1";

const GPU_NOT_WSL: &str =
    "only WSL2 has a proven graphics card isolation so far; native NVIDIA device nodes are not proven on real hardware yet";
const GPU_WSL_NO_CUDA: &str =
    "WSL2 was found, but its CUDA library is missing, so the graphics card can't be checked";

/// The graphics card rule on Linux. The card is passed through only on WSL2, where the `/dev/dxg` node and
/// the CUDA library are both present. That case was proved on hardware (WSL2 Ubuntu 24.04, RTX 3060, a CUDA
/// operation inside the wall). Native `/dev/nvidia*` nodes stay unproven until a native NVIDIA machine tests them.
pub fn gpu_isolation_for(device: &Path, cuda_library: &Path) -> GpuIsolation {
    if !device.exists() {
        return GpuIsolation::NotProven {
            detail: GPU_NOT_WSL,
        };
    }
    if !cuda_library.is_file() {
        return GpuIsolation::NotProven {
            detail: GPU_WSL_NO_CUDA,
        };
    }
    GpuIsolation::Proven {
        nodes: vec![device.to_path_buf()],
    }
}

impl Backend for LinuxBubblewrap {
    fn name(&self) -> &'static str {
        "linux-bubblewrap"
    }

    fn check_wall(&self) -> Result<(), CageRefusal> {
        scopes::sweep_orphans();
        let bwrap = find_bwrap()?;
        probe_namespaces(&bwrap)?;
        let systemd_run = find_systemd_run()?;
        probe_process_scope(&systemd_run, &bwrap)
    }

    fn gpu_isolation(&self, _spec: &CageSpec) -> GpuIsolation {
        gpu_isolation_for(Path::new(WSL_GPU_NODE), Path::new(WSL_CUDA_LIBRARY))
    }

    fn launch(&self, spec: &CageSpec, launch: &Launch) -> Result<CageChild, CageRefusal> {
        let bwrap = find_bwrap()?;
        let bwrap_text = path_text(&bwrap, "launcher")?;
        preflight_folders(spec)?;
        let argv = argv::linux_argv(bwrap_text, spec, &launch.gpu_nodes);
        let systemd_run = find_systemd_run()?;
        let systemd_text = path_text(&systemd_run, "systemd-run")?;
        let limits = limits::rlimit_plan(spec, launch.memory_bytes);
        let prlimit = find_prlimit()?;
        let prlimit_text = path_text(&prlimit, "prlimit")?;
        scopes::sweep_orphans();
        let launcher = scopes::this_launcher().map_err(launch_failed)?;
        let unit = scopes::unit_name(launcher, scopes::next_serial());
        let scope = scopes::scope_path_for(&unit);
        let scoped = limits::scoped_argv_with_limits(
            systemd_text,
            launch.tasks,
            &unit,
            prlimit_text,
            &limits,
            &argv,
        );
        let filter = seccomp_pipe()?;

        let mut command = Command::new(&scoped[0]);
        command
            .args(&scoped[1..])
            .env_clear()
            .envs(limits::scope_bus_env())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let filter_fd = filter.as_raw_fd();
        // SAFETY: the hook runs in the forked child before exec. It calls only dup2, fcntl and prctl,
        // which are async-signal-safe, and it captures a copy of a plain integer, so it allocates nothing
        // and touches no lock inherited from the parent.
        unsafe {
            command.pre_exec(move || prepare_child(filter_fd));
        }
        let mut child = command.spawn().map_err(launch_failed)?;
        drop(filter);

        let (stdin, stdout) = match take_pipes(child.stdin.take(), child.stdout.take()) {
            Ok(pipes) => pipes,
            Err(refusal) => return Err(stop_unsupervised(&mut child, refusal)),
        };
        let scratch = ScratchWatch {
            dir: spec.scratch_dir.clone(),
            cap_bytes: spec.scratch_cap_bytes,
        };
        let cpu_stat = scope_cpu_stat_path(child.id());
        let supervised = Supervised::start(
            child,
            Duration::from_secs(spec.wall_seconds),
            Duration::from_secs(spec.cpu_seconds),
            cpu_stat,
            scratch,
            scope,
        )
        .map_err(watchdog_refusal)?;
        Ok(CageChild {
            stdin: std::sync::Mutex::new(stdin),
            stdout: std::sync::Mutex::new(stdout),
            notice: launch.notice.clone(),
            available_bytes: launch.available_bytes,
            address_space_bytes: launch.memory_bytes,
            inner: Inner::Posix(supervised),
        })
    }
}

fn find_bwrap() -> Result<PathBuf, CageRefusal> {
    bwrap_or_refuse(bwrap_or_none()?)
}

fn bwrap_or_refuse(found: Option<PathBuf>) -> Result<PathBuf, CageRefusal> {
    found.ok_or_else(|| {
        CageRefusal::new(
            REASON_MISSING_TOOL,
            "no bwrap executable was found, neither the bundled copy nor one on the PATH",
        )
    })
}

/// The text form of a path the launcher hands to a command line. A path that is not UTF-8 cannot be
/// written into the argument list, so it is refused by name instead of being rewritten.
fn path_text<'a>(path: &'a Path, label: &str) -> Result<&'a str, CageRefusal> {
    path.to_str().ok_or_else(|| {
        CageRefusal::new(
            REASON_MISSING_TOOL,
            format!("the {label} path is not valid UTF-8"),
        )
    })
}

fn start_refusal(detail: impl Into<String>) -> CageRefusal {
    CageRefusal::new(REASON_START_FAILED, detail)
}

fn launch_failed(err: io::Error) -> CageRefusal {
    start_refusal(format!("the launcher could not start: {err}"))
}

fn watchdog_refusal(err: io::Error) -> CageRefusal {
    start_refusal(format!("the watchdog could not start: {err}"))
}

/// The child's two pipes, or a refusal naming the one that is missing. Both are requested as piped, so a
/// missing one means the child cannot be fed or read, and the launch is refused rather than run blind.
fn take_pipes(
    stdin: Option<ChildStdin>,
    stdout: Option<ChildStdout>,
) -> Result<(ChildStdin, ChildStdout), CageRefusal> {
    match (stdin, stdout) {
        (Some(stdin), Some(stdout)) => Ok((stdin, stdout)),
        (None, _) => Err(start_refusal("the child's input pipe was not created")),
        (Some(_), None) => Err(start_refusal("the child's output pipe was not created")),
    }
}

/// Kills and reaps a child that started but cannot be handed on, so the refusal does not leave it running.
/// A failed kill or reap is added to the refusal, not dropped.
fn stop_unsupervised(child: &mut Child, refusal: CageRefusal) -> CageRefusal {
    let kill = child.kill();
    let reap = child.wait();
    let mut detail = refusal.detail;
    if let Err(err) = kill {
        detail.push_str(&format!("; the child could not be killed: {err}"));
    }
    if let Err(err) = reap {
        detail.push_str(&format!("; the child could not be reaped: {err}"));
    }
    CageRefusal::new(refusal.reason, detail)
}

/// The bubblewrap the wall starts, or `None` when neither the bundled copy nor one on the PATH exists.
pub fn bwrap_or_none() -> Result<Option<PathBuf>, CageRefusal> {
    let fallback = path_fallback_allowed(userns_restricted(), profiles_present());
    resolve_bwrap(
        Path::new(super::BUNDLED_BWRAP),
        &std::env::var_os("PATH").unwrap_or_default(),
        fallback,
    )
}

/// Whether a copy of bubblewrap on the PATH may stand in for a missing bundled one.
///
/// It may not on a restricted system with the profiles installed. The profile is granted to the bundled copy
/// only, so the PATH copy would be refused by the kernel, and the person would see a failure they cannot act on.
pub fn path_fallback_allowed(restricted: bool, profiles_present: bool) -> bool {
    !(restricted && profiles_present)
}

/// Whether the kernel restricts unprivileged user namespaces. A switch that cannot be read counts as
/// restricted, the same as the Python gate, so the stricter rule applies when the state is unknown.
fn userns_restricted() -> bool {
    restricted_from(fs::read_to_string(USERNS_RESTRICTION_SYSCTL))
}

/// Reads the switch's text: "1" is restricted, a switch that does not exist is not, and any other read
/// failure counts as restricted.
fn restricted_from(read: io::Result<String>) -> bool {
    match read {
        Ok(text) => text.trim() == "1",
        Err(err) if err.kind() == io::ErrorKind::NotFound => false,
        Err(_) => true,
    }
}

/// Whether every permission profile the package installs is present. A path that cannot be read counts as
/// absent, the same as the Python gate's file check.
fn profiles_present() -> bool {
    PROFILE_FILES
        .iter()
        .all(|path| fs::metadata(path).is_ok_and(|meta| meta.is_file()))
}

/// The bundled bubblewrap when its file is present, otherwise the first one on `path`, and only when
/// `path_fallback` allows it. When the bundled file is missing and the fallback is refused, the refusal is the
/// plain reinstall sentence.
///
/// A present bundled file that cannot run is a refusal, never a fallback: a system copy would start
/// without the permission the package's profile grants the bundled one, and the person would not be told.
/// A dangling link counts as present for the same reason.
pub fn resolve_bwrap(
    bundled: &Path,
    path: &std::ffi::OsStr,
    path_fallback: bool,
) -> Result<Option<PathBuf>, CageRefusal> {
    match fs::symlink_metadata(bundled) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if path_fallback {
                Ok(find_in("bwrap", path))
            } else {
                Err(CageRefusal::new(
                    REASON_REINSTALL,
                    format!(
                        "the bundled bubblewrap at {} is missing on a restricted system with the profiles installed, \
                         so a copy on the PATH was refused",
                        bundled.display()
                    ),
                ))
            }
        }
        Err(err) => Err(bundled_refusal(
            bundled,
            &format!("could not be checked: {err}"),
        )),
        Ok(_) => match fs::metadata(bundled) {
            Ok(meta) if meta.is_file() && meta.permissions().mode() & 0o111 != 0 => {
                Ok(Some(bundled.to_path_buf()))
            }
            Ok(_) => Err(bundled_refusal(bundled, "is not an executable file")),
            Err(err) => Err(bundled_refusal(
                bundled,
                &format!("cannot be opened: {err}"),
            )),
        },
    }
}

fn bundled_refusal(bundled: &Path, why: &str) -> CageRefusal {
    CageRefusal::new(
        REASON_MISSING_TOOL,
        format!("the bundled bubblewrap at {} {why}", bundled.display()),
    )
}

fn find_prlimit() -> Result<PathBuf, CageRefusal> {
    find_prlimit_in(&std::env::var_os("PATH").unwrap_or_default())
}

fn find_prlimit_in(path: &std::ffi::OsStr) -> Result<PathBuf, CageRefusal> {
    find_in("prlimit", path).ok_or_else(|| {
        CageRefusal::new(
            REASON_MISSING_TOOL,
            "no prlimit executable was found on the PATH",
        )
    })
}

/// How long the launcher waits for the wrapper to join its scope before it gives up on measuring the
/// child. The wrapper joins within milliseconds; the bound only keeps a stuck start from holding the
/// launch.
const SCOPE_FIND_WAIT: Duration = Duration::from_secs(5);
const SCOPE_FIND_POLL: Duration = Duration::from_millis(20);

/// The path of the cgroup v2 line in a `/proc/<pid>/cgroup` file, or None when there is none or the path
/// climbs out of its folder with a `..` segment.
pub fn cgroup_v2_path(text: &str) -> Option<String> {
    let path = text.lines().find_map(|line| line.strip_prefix("0::"))?;
    if path.split('/').any(|segment| segment == "..") {
        return None;
    }
    Some(path.to_string())
}

/// The `cpu.stat` file of the systemd scope the wrapper joins, or None when the scope cannot be found
/// within the bound. The scope holds only the walled tree, so its processor time is the child's. The
/// launcher's own scope is refused, so a missed join never measures the whole user session.
fn scope_cpu_stat_path(pid: u32) -> Option<PathBuf> {
    let own = fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|text| cgroup_v2_path(&text));
    let deadline = std::time::Instant::now() + SCOPE_FIND_WAIT;
    loop {
        let joined = fs::read_to_string(format!("/proc/{pid}/cgroup"))
            .ok()
            .and_then(|text| cgroup_v2_path(&text));
        if let Some(path) = joined {
            if path.ends_with(".scope") && own.as_deref() != Some(path.as_str()) {
                let stat = PathBuf::from("/sys/fs/cgroup")
                    .join(path.trim_start_matches('/'))
                    .join("cpu.stat");
                if stat.is_file() {
                    return Some(stat);
                }
            }
        }
        if std::time::Instant::now() >= deadline || !Path::new(&format!("/proc/{pid}")).exists() {
            return None;
        }
        std::thread::sleep(SCOPE_FIND_POLL);
    }
}

fn find_systemd_run() -> Result<PathBuf, CageRefusal> {
    find_systemd_run_in(&std::env::var_os("PATH").unwrap_or_default())
}

fn find_systemd_run_in(path: &std::ffi::OsStr) -> Result<PathBuf, CageRefusal> {
    find_in("systemd-run", path).ok_or_else(|| {
        CageRefusal::new(
            REASON_MISSING_TOOL,
            "no systemd-run executable was found on the PATH",
        )
    })
}

/// `find_on_path` against a given PATH value, so the lookup is testable without changing the
/// process environment.
pub fn find_in(name: &str, path: &std::ffi::OsStr) -> Option<PathBuf> {
    for dir in std::env::split_paths(path) {
        if !dir.is_absolute() {
            continue;
        }
        let candidate = dir.join(name);
        if let Ok(meta) = fs::metadata(&candidate) {
            if meta.is_file() && meta.permissions().mode() & 0o111 != 0 {
                return Some(candidate);
            }
        }
    }
    None
}

/// Refuses before anything starts when a folder the child needs is not there. Reading the folders
/// here means a missing one gives a sentence about the model, not a child that exits at once.
fn preflight_folders(spec: &CageSpec) -> Result<(), CageRefusal> {
    for (label, path) in [
        ("model folder", &spec.model_dir),
        ("scratch folder", &spec.scratch_dir),
    ] {
        if !path.is_dir() {
            return Err(CageRefusal::new(
                REASON_SPEC_INVALID,
                format!("the {label} {} is not a folder", path.display()),
            ));
        }
    }
    if let Some(profile) = spec.profile_dir.as_ref().filter(|_| cfg!(coverage)) {
        if !profile.is_dir() {
            return Err(CageRefusal::new(
                REASON_SPEC_INVALID,
                format!("the profile folder {} is not a folder", profile.display()),
            ));
        }
    }
    for mount in &spec.mounts {
        if mount.kind == MountKind::RoBind && !Path::new(&mount.src).exists() {
            return Err(CageRefusal::new(
                REASON_SPEC_INVALID,
                format!("a folder the model needs is missing: {}", mount.src),
            ));
        }
    }
    Ok(())
}

/// Runs bubblewrap with the same namespace flags the launch uses, on a command that does nothing.
/// A probe that fails or hangs past the timeout refuses the launch; it is killed, not left running.
fn probe_namespaces(bwrap: &Path) -> Result<(), CageRefusal> {
    let mut command = Command::new(bwrap);
    // The `--size` pair is the option the launch relies on for the shared memory cap (argv.rs). It is
    // probed here so a bubblewrap that lacks it refuses at the check, not on every launch.
    command
        .args(["--ro-bind", "/", "/"])
        .args(["--size", "1048576", "--tmpfs", "/tmp"])
        .args(argv::UNSHARE_FLAGS)
        .args(["--die-with-parent", "--", "true"])
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    run_probe(&mut command, PROBE_TIMEOUT)
}

/// Runs bubblewrap inside a fresh systemd scope, on a command that does nothing. When the user's
/// systemd manager cannot create the scope, the launch refuses here, before a model is started.
fn probe_process_scope(systemd_run: &Path, bwrap: &Path) -> Result<(), CageRefusal> {
    let systemd_text = path_text(systemd_run, "systemd-run")?;
    let bwrap_text = path_text(bwrap, "launcher")?;
    let argv = vec![
        bwrap_text.to_string(),
        "--ro-bind".into(),
        "/".into(),
        "/".into(),
        "--".into(),
        "true".into(),
    ];
    let launcher = scopes::this_launcher().map_err(launch_failed)?;
    let unit = scopes::unit_name(launcher, scopes::next_serial());
    let wrapped = limits::scoped_argv(systemd_text, crate::cage::host_task_limit(), &unit, &argv);
    let mut command = Command::new(&wrapped[0]);
    command
        .args(&wrapped[1..])
        .env_clear()
        .envs(limits::scope_bus_env())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    run_probe(&mut command, PROBE_TIMEOUT)
}

/// Starts a probe and waits for it, bounded by `PROBE_TIMEOUT`. A probe that fails, cannot be waited
/// on, or hangs refuses the launch; a hung probe is killed, not left running.
fn run_probe(command: &mut Command, timeout: Duration) -> Result<(), CageRefusal> {
    let mut child = command.spawn().map_err(|err| {
        CageRefusal::new(
            REASON_NAMESPACES_OFF,
            format!("the probe could not start: {err}"),
        )
    })?;
    let deadline = Instant::now() + timeout;
    loop {
        match probe_step(child.try_wait(), Instant::now() >= deadline) {
            ProbeStep::Exited(status) if status.success() => return Ok(()),
            ProbeStep::Exited(status) => {
                return Err(CageRefusal::new(
                    REASON_NAMESPACES_OFF,
                    format!("the probe exited with {status}"),
                ))
            }
            ProbeStep::Wait => thread::sleep(PROBE_POLL),
            ProbeStep::TimedOut => return Err(kill_probe(&mut child, timeout)),
            ProbeStep::Unreadable(err) => return Err(unreadable_probe(&mut child, &err)),
        }
    }
}

/// What one look at a running probe decides.
enum ProbeStep {
    Exited(ExitStatus),
    Wait,
    TimedOut,
    Unreadable(io::Error),
}

fn probe_step(polled: io::Result<Option<ExitStatus>>, past_deadline: bool) -> ProbeStep {
    match polled {
        Ok(Some(status)) => ProbeStep::Exited(status),
        Ok(None) if past_deadline => ProbeStep::TimedOut,
        Ok(None) => ProbeStep::Wait,
        Err(err) => ProbeStep::Unreadable(err),
    }
}

fn kill_probe(child: &mut Child, timeout: Duration) -> CageRefusal {
    let kill = child.kill();
    let reap = child.wait();
    probe_failure_refusal(
        format!(
            "the probe did not finish within {} seconds",
            timeout.as_secs()
        ),
        kill,
        reap,
    )
}

fn unreadable_probe(child: &mut Child, err: &io::Error) -> CageRefusal {
    let kill = child.kill();
    let reap = child.wait();
    probe_failure_refusal(
        format!("the probe status could not be read: {err}"),
        kill,
        reap,
    )
}

/// The refusal for a probe that was stopped: its reason, then any kill or reap that also failed. Neither
/// failure is dropped, because a probe that cannot be killed is still running.
fn probe_failure_refusal(
    mut detail: String,
    kill: io::Result<()>,
    reap: io::Result<ExitStatus>,
) -> CageRefusal {
    if let Err(err) = kill {
        detail.push_str(&format!("; the kill failed: {err}"));
    }
    if let Err(err) = reap {
        detail.push_str(&format!("; the reap failed: {err}"));
    }
    CageRefusal::new(REASON_NAMESPACES_OFF, detail)
}

/// The seccomp filter in a pipe, with the write end already closed. The returned read end is what
/// bubblewrap reads, on descriptor 3 inside the child.
fn seccomp_pipe() -> Result<OwnedFd, CageRefusal> {
    let mut fds: [c_int; 2] = [-1, -1];
    // SAFETY: pipe2 writes two descriptors into the array it is given, which has room for two.
    if unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC) } != 0 {
        return Err(pipe_refusal(io::Error::last_os_error()));
    }
    // SAFETY: both descriptors were just created by pipe2 and nothing else owns them.
    let (read, write) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
    let mut writer = File::from(write);
    write_filter(&mut writer, &seccomp::deny_filter_bytes())?;
    drop(writer);
    Ok(read)
}

fn pipe_refusal(err: io::Error) -> CageRefusal {
    start_refusal(format!("the filter pipe could not be made: {err}"))
}

fn write_filter(writer: &mut impl Write, bytes: &[u8]) -> Result<(), CageRefusal> {
    writer
        .write_all(bytes)
        .map_err(|err| start_refusal(format!("the filter could not be written: {err}")))
}

/// Runs in the forked child, before exec. Moves the filter to descriptor 3. The resource limits are not set
/// here: they are scope properties (`limits::scoped_argv_with_limits`), so they never reach the wrapper.
fn prepare_child(filter_fd: RawFd) -> io::Result<()> {
    set_parent_death_signal(SIGKILL_NUMBER)?;
    route_filter(filter_fd)
}

/// Asks the kernel to kill this process when its parent thread exits. The wrapper is killed when the
/// launcher dies, so the wrapper cannot keep the scope, and the walled tree inside it, alive.
fn set_parent_death_signal(signal: c_ulong) -> io::Result<()> {
    // SAFETY: prctl with PR_SET_PDEATHSIG and a signal number takes no pointers.
    if unsafe { prctl(PR_SET_PDEATHSIG, signal) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn route_filter(filter_fd: RawFd) -> io::Result<()> {
    if filter_fd == SECCOMP_FD {
        clear_close_on_exec(filter_fd)
    } else {
        copy_to_seccomp_fd(filter_fd)
    }
}

fn clear_close_on_exec(fd: RawFd) -> io::Result<()> {
    // SAFETY: fcntl with F_SETFD and a plain flag word touches only this descriptor's flags.
    if unsafe { fcntl(fd, F_SETFD, 0 as c_int) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn copy_to_seccomp_fd(fd: RawFd) -> io::Result<()> {
    // SAFETY: dup2 copies a descriptor the child already holds onto a number it may overwrite.
    // The copy has no close-on-exec flag, so it survives into bubblewrap.
    if unsafe { dup2(fd, SECCOMP_FD) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::cage::{CageSpec, Mount};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::process::ExitStatus;

    /// A folder under the system temporary directory, unique to this test run and removed when the
    /// guard drops. Created with `create_dir`, so an existing folder with the same name is an error
    /// rather than reused.
    struct TempTree(PathBuf);

    impl TempTree {
        fn new(label: &str) -> TempTree {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "senbonzakura-cage-{label}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir(&path).expect("the test folder is new");
            TempTree(path)
        }
    }

    impl Drop for TempTree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// The system mounts the wall needs on this machine, in the same order `backend.py` uses.
    fn system_mounts() -> Vec<Mount> {
        let mut mounts = Vec::new();
        for root in ["/nix", "/usr", "/etc/ld.so.cache"] {
            if Path::new(root).exists() {
                mounts.push(Mount {
                    kind: MountKind::RoBind,
                    src: root.into(),
                    dst: root.into(),
                });
            }
        }
        for (link, target) in [
            ("/bin", "usr/bin"),
            ("/lib", "usr/lib"),
            ("/lib64", "usr/lib64"),
            ("/sbin", "usr/sbin"),
        ] {
            if fs::symlink_metadata(link)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false)
            {
                mounts.push(Mount {
                    kind: MountKind::Symlink,
                    src: target.into(),
                    dst: link.into(),
                });
            } else if Path::new(link).exists() {
                mounts.push(Mount {
                    kind: MountKind::RoBind,
                    src: link.into(),
                    dst: link.into(),
                });
            }
        }
        mounts
    }

    /// A spec for a small test child: a shell or an interpreter with no torch. Its base is the size such a child
    /// really takes (about 37 MiB as a bare Python process), so a test host with little free memory is not refused
    /// for the converter's larger figure, which these tests do not exercise.
    fn small_spec(
        model: impl Into<PathBuf>,
        scratch: impl Into<PathBuf>,
        entry: Vec<String>,
    ) -> CageSpec {
        let mut spec = CageSpec::new(model, scratch, entry);
        spec.base_bytes = 64 << 20;
        spec
    }

    /// The notice a card request gets on this host: none when the WSL2 card is proven, the fallback otherwise.
    fn expected_card_notice() -> Option<&'static str> {
        match gpu_isolation_for(Path::new(WSL_GPU_NODE), Path::new(WSL_CUDA_LIBRARY)) {
            GpuIsolation::Proven { .. } => None,
            GpuIsolation::NotProven { .. } => Some(crate::cage::REASON_GPU_FALLBACK),
        }
    }

    fn launch_with_script(
        model: &TempTree,
        scratch: &TempTree,
        script: &str,
    ) -> Result<CageChild, CageRefusal> {
        fs::write(model.0.join("probe.sh"), script).expect("the probe script is written");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 60;
        crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
    }

    fn wait_status(child: &CageChild) -> ExitStatus {
        child.wait().expect("the child exits within its wall")
    }

    #[test]
    fn probe_passes_on_a_machine_where_bubblewrap_works() {
        let bwrap = find_bwrap().expect("bubblewrap is installed on the test machine");
        probe_namespaces(&bwrap).expect("user namespaces work on the test machine");
    }

    #[test]
    fn a_missing_binary_is_a_refusal_with_the_tool_sentence() {
        assert!(find_in(
            "cage-no-such-binary",
            std::ffi::OsStr::new("/nonexistent-cage-dir")
        )
        .is_none());
        let refusal =
            find_bwrap_in(std::ffi::OsStr::new("/nonexistent-cage-dir")).expect_err("refuses");
        assert_eq!(refusal.reason, REASON_MISSING_TOOL);
    }

    fn find_bwrap_in(path: &std::ffi::OsStr) -> Result<PathBuf, CageRefusal> {
        find_in("bwrap", path).ok_or_else(|| {
            CageRefusal::new(
                REASON_MISSING_TOOL,
                "no bwrap executable was found on the PATH",
            )
        })
    }

    #[test]
    fn a_relative_path_entry_never_supplies_the_binary() {
        let tree = TempTree::new("relpath");
        let binary = tree.0.join("bwrap");
        fs::write(&binary, "#!/bin/sh\n").expect("write");
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).expect("chmod");
        let mut absolute = std::ffi::OsString::from(tree.0.as_os_str());
        absolute.push(":/nonexistent-cage-dir");
        assert_eq!(
            find_in("bwrap", &absolute),
            Some(binary),
            "an absolute entry is searched"
        );
    }

    #[test]
    fn a_file_without_the_execute_bit_is_not_the_binary() {
        let tree = TempTree::new("noexec");
        fs::write(tree.0.join("bwrap"), "not a program\n").expect("write");
        fs::set_permissions(tree.0.join("bwrap"), fs::Permissions::from_mode(0o644))
            .expect("chmod");
        assert!(find_in("bwrap", tree.0.as_os_str()).is_none());
    }

    fn runnable(path: &Path) {
        fs::write(path, "#!/bin/sh\n").expect("write");
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod");
    }

    #[test]
    fn a_present_bundled_bubblewrap_wins_over_the_one_on_the_path() {
        let bundled_dir = TempTree::new("bundled-wins");
        let path_dir = TempTree::new("bundled-wins-path");
        let bundled = bundled_dir.0.join("bwrap");
        runnable(&bundled);
        runnable(&path_dir.0.join("bwrap"));
        let path = std::ffi::OsString::from(path_dir.0.as_os_str());
        assert_eq!(
            resolve_bwrap(&bundled, &path, true).expect("resolves"),
            Some(bundled)
        );
    }

    #[test]
    fn an_absent_bundled_bubblewrap_falls_back_to_the_path() {
        let bundled_dir = TempTree::new("bundled-absent");
        let path_dir = TempTree::new("bundled-absent-path");
        let on_path = path_dir.0.join("bwrap");
        runnable(&on_path);
        let path = std::ffi::OsString::from(path_dir.0.as_os_str());
        assert_eq!(
            resolve_bwrap(&bundled_dir.0.join("bwrap"), &path, true).expect("resolves"),
            Some(on_path)
        );
    }

    #[test]
    fn no_bundled_and_no_path_entry_is_none_not_an_error() {
        let bundled_dir = TempTree::new("bundled-none");
        assert_eq!(
            resolve_bwrap(
                &bundled_dir.0.join("bwrap"),
                std::ffi::OsStr::new("/nonexistent-cage-dir"),
                true,
            )
            .expect("resolves"),
            None
        );
    }

    #[test]
    fn a_present_bundled_file_that_cannot_run_refuses_and_does_not_fall_back() {
        let bundled_dir = TempTree::new("bundled-broken");
        let path_dir = TempTree::new("bundled-broken-path");
        let bundled = bundled_dir.0.join("bwrap");
        fs::write(&bundled, "not a program\n").expect("write");
        fs::set_permissions(&bundled, fs::Permissions::from_mode(0o644)).expect("chmod");
        runnable(&path_dir.0.join("bwrap"));
        let path = std::ffi::OsString::from(path_dir.0.as_os_str());
        let refusal = resolve_bwrap(&bundled, &path, true).expect_err("refuses");
        assert_eq!(refusal.reason, REASON_MISSING_TOOL);
        assert!(refusal.detail.contains("is not an executable file"));
    }

    #[test]
    fn a_dangling_bundled_link_refuses_rather_than_reading_as_absent() {
        let bundled_dir = TempTree::new("bundled-dangling");
        let bundled = bundled_dir.0.join("bwrap");
        std::os::unix::fs::symlink(bundled_dir.0.join("gone"), &bundled).expect("link");
        let refusal = resolve_bwrap(
            &bundled,
            std::ffi::OsStr::new("/nonexistent-cage-dir"),
            true,
        )
        .expect_err("refuses");
        assert_eq!(refusal.reason, REASON_MISSING_TOOL);
        assert!(refusal.detail.contains("cannot be opened"));
    }

    #[test]
    fn the_path_copy_is_refused_only_on_a_restricted_system_with_the_profiles_installed() {
        assert!(path_fallback_allowed(false, false));
        assert!(path_fallback_allowed(false, true));
        assert!(path_fallback_allowed(true, false));
        assert!(!path_fallback_allowed(true, true));
    }

    #[test]
    fn a_missing_bundled_copy_on_a_restricted_system_with_profiles_refuses_the_path_copy() {
        let bundled_dir = TempTree::new("bundled-refused");
        let path_dir = TempTree::new("bundled-refused-path");
        runnable(&path_dir.0.join("bwrap"));
        let path = std::ffi::OsString::from(path_dir.0.as_os_str());
        let refusal =
            resolve_bwrap(&bundled_dir.0.join("bwrap"), &path, false).expect_err("refuses");
        assert_eq!(refusal.reason, REASON_REINSTALL);
        assert!(refusal.detail.contains("was refused"), "{}", refusal.detail);
    }

    #[test]
    fn a_missing_bundled_copy_with_the_fallback_allowed_still_uses_the_path_copy() {
        let bundled_dir = TempTree::new("bundled-allowed");
        let path_dir = TempTree::new("bundled-allowed-path");
        let on_path = path_dir.0.join("bwrap");
        runnable(&on_path);
        let path = std::ffi::OsString::from(path_dir.0.as_os_str());
        assert_eq!(
            resolve_bwrap(&bundled_dir.0.join("bwrap"), &path, true).expect("resolves"),
            Some(on_path)
        );
    }

    #[test]
    fn the_reinstall_sentence_is_the_one_the_python_gate_shows() {
        assert_eq!(
            REASON_REINSTALL,
            "This model runs its own code, and it can't be opened on this computer until the app is reinstalled. Reinstalling restores the part the app needs."
        );
    }

    /// This used to assert that Linux never proves the card. That was true until the WSL2 rule landed, and on a WSL2
    /// host the answer now depends on the machine, so the test checks the backend against the rule for this host.
    #[test]
    fn test_gpu_isolation_on_linux_is_the_wsl2_rule_for_this_host() {
        let spec = small_spec("/m", "/s", vec!["/x".into()]);
        assert_eq!(
            LinuxBubblewrap.gpu_isolation(&spec),
            gpu_isolation_for(Path::new(WSL_GPU_NODE), Path::new(WSL_CUDA_LIBRARY)),
        );
    }

    #[test]
    fn a_missing_model_folder_is_refused_before_anything_starts() {
        let scratch = TempTree::new("scratch-missing-model");
        let spec = small_spec(
            "/nonexistent-cage-model-folder",
            &scratch.0,
            vec!["/bin/true".into()],
        );
        let refusal = preflight_folders(&spec).expect_err("refuses");
        assert_eq!(refusal.reason, REASON_SPEC_INVALID);
    }

    #[test]
    fn a_missing_read_only_folder_is_refused_before_anything_starts() {
        let model = TempTree::new("model-missing-mount");
        let scratch = TempTree::new("scratch-missing-mount");
        let mut spec = small_spec(&model.0, &scratch.0, vec!["/bin/true".into()]);
        spec.mounts = vec![Mount {
            kind: MountKind::RoBind,
            src: "/nonexistent-cage-lib".into(),
            dst: "/lib".into(),
        }];
        let refusal = preflight_folders(&spec).expect_err("refuses");
        assert!(refusal.detail.contains("nonexistent-cage-lib"));
    }

    #[cfg(coverage)]
    #[test]
    fn a_missing_profile_folder_is_refused_before_anything_starts_in_a_coverage_build() {
        let model = TempTree::new("model-missing-profile");
        let scratch = TempTree::new("scratch-missing-profile");
        let mut spec = small_spec(&model.0, &scratch.0, vec!["/bin/true".into()]);
        spec.profile_dir = Some(std::env::temp_dir().join("senbonzakura-no-such-profile-folder"));
        let refusal = preflight_folders(&spec).expect_err("refuses");
        assert_eq!(refusal.reason, REASON_SPEC_INVALID);
        assert!(refusal.detail.contains("no-such-profile-folder"));
    }

    #[cfg(not(coverage))]
    #[test]
    fn a_profile_folder_is_not_checked_in_a_release_build() {
        let model = TempTree::new("model-release-profile");
        let scratch = TempTree::new("scratch-release-profile");
        let mut spec = small_spec(&model.0, &scratch.0, vec!["/bin/true".into()]);
        spec.profile_dir = Some(std::env::temp_dir().join("senbonzakura-no-such-profile-folder"));
        preflight_folders(&spec).expect("a release build never reads the profile folder");
    }

    /// In a coverage build the wall's child sees the profile variable and can write into the bound
    /// folder, and the scratch folder, the one the converter's parent checks, stays free of the file.
    #[cfg(coverage)]
    #[test]
    fn integration_a_coverage_child_writes_its_profile_outside_scratch() {
        let model = TempTree::new("model-profile");
        let scratch = TempTree::new("scratch-profile");
        let profile = TempTree::new("profile-folder");
        fs::write(
            model.0.join("probe.sh"),
            "#!/bin/bash\nprintf '%s' \"$LLVM_PROFILE_FILE\" > /senbonzakura-profile/seen.txt\n",
        )
        .expect("the probe script is written");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 60;
        spec.profile_dir = Some(profile.0.clone());
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let status = wait_status(&child);
        assert!(
            status.success(),
            "{status}, stderr: {}",
            child.stderr_tail()
        );
        let seen = fs::read_to_string(profile.0.join("seen.txt")).expect("the child wrote there");
        assert_eq!(seen, crate::cage::argv::PROFILE_FILE);
        assert_eq!(
            fs::read_dir(&scratch.0).expect("scratch reads").count(),
            0,
            "nothing reaches the scratch folder"
        );
    }

    #[test]
    fn a_seccomp_filter_pipe_holds_the_whole_program() {
        let read = seccomp_pipe().expect("the pipe is made");
        let mut file = File::from(read);
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .expect("reads to end of the pipe");
        assert_eq!(bytes, seccomp::deny_filter_bytes());
    }

    /// The launcher starts a walled child with the spec's real limits, and that child runs to a clean exit.
    /// Before the limits moved onto the scope, the descriptor cap of 256 was set on `systemd-run` itself, which
    /// then failed every launch with "Too many references: cannot splice", so this test fails on that code.
    #[test]
    fn integration_the_child_starts_and_exits_cleanly_under_its_real_limits() {
        let model = TempTree::new("model-real-limits");
        let scratch = TempTree::new("scratch-real-limits");
        let child = launch_with_script(&model, &scratch, "#!/bin/bash\nexit 0\n")
            .expect("the wall starts with the real limits");
        let status = wait_status(&child);
        assert!(
            status.success(),
            "the walled child exited {status}, stderr: {}",
            child.stderr_tail()
        );
    }

    /// A walled child's environment carries PYTHONSAFEPATH=1, so a file named like a standard module in its
    /// working folder cannot run in place of the module. The script exits non-zero when the flag is missing.
    #[test]
    fn integration_the_child_is_told_its_working_folder_stays_off_the_import_path() {
        let model = TempTree::new("model-safepath");
        let scratch = TempTree::new("scratch-safepath");
        let child = launch_with_script(
            &model,
            &scratch,
            "#!/bin/bash\n[ \"$PYTHONSAFEPATH\" = \"1\" ] || exit 7\nexit 0\n",
        )
        .expect("the wall starts the child");
        let status = wait_status(&child);
        assert!(
            status.success(),
            "the walled child exited {status} without PYTHONSAFEPATH=1, stderr: {}",
            child.stderr_tail()
        );
    }

    fn launch_importing(
        model: &TempTree,
        scratch: &TempTree,
        pythonpath: Vec<PathBuf>,
    ) -> Result<CageChild, CageRefusal> {
        fs::write(model.0.join("probe.py"), "import senbonzakura\n")
            .expect("the probe program is written");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/usr/bin/python3".into(), "/model/probe.py".into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 60;
        spec.pythonpath = pythonpath;
        crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
    }

    /// A walled child imports the app's package from a folder named in `pythonpath`, read only.
    #[test]
    fn integration_a_child_imports_the_app_package_from_its_pythonpath() {
        let model = TempTree::new("model-import");
        let scratch = TempTree::new("scratch-import");
        let src = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../src"));
        let child = launch_importing(&model, &scratch, vec![src])
            .expect("the wall starts with the app's source folder on its path");
        let status = wait_status(&child);
        assert!(
            status.success(),
            "the walled child could not import the app's package: {status}, stderr: {}",
            child.stderr_tail()
        );
    }

    /// The control for the test above: with no `pythonpath`, the same child cannot find the package.
    #[test]
    fn integration_without_a_pythonpath_the_child_cannot_import_the_app_package() {
        let model = TempTree::new("model-no-import");
        let scratch = TempTree::new("scratch-no-import");
        let child = launch_importing(&model, &scratch, Vec::new()).expect("the wall starts");
        let status = wait_status(&child);
        assert!(
            !status.success(),
            "a child with no pythonpath imported the app's package, so the control proves nothing"
        );
    }

    /// A pythonpath inside the model folder is refused before any child starts.
    #[test]
    fn integration_a_pythonpath_inside_the_model_folder_is_refused_before_the_child_starts() {
        let model = TempTree::new("model-refused");
        let scratch = TempTree::new("scratch-refused");
        let inside = model.0.clone();
        let refusal = launch_importing(&model, &scratch, vec![inside])
            .err()
            .expect("the spec is refused");
        assert_eq!(refusal.reason, REASON_SPEC_INVALID);
        assert!(
            refusal.detail.contains("inside the model folder"),
            "{}",
            refusal.detail
        );
    }

    /// The integration proof, under the real wall. The script tries an outside write, an inside write,
    /// and a connection to a listener the parent holds on 127.0.0.1. The parent then checks what the
    /// child recorded, and that the listener received nothing.
    #[test]
    fn integration_wall_blocks_outside_writes_and_loopback_connections_and_allows_scratch() {
        let model = TempTree::new("model-integration");
        let scratch = TempTree::new("scratch-integration");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
        listener.set_nonblocking(true).expect("nonblocking");
        let port = listener.local_addr().expect("addr").port();

        let script = format!(
            "#!/bin/bash\n\
             if echo x > /usr/cage-wall-probe 2>/dev/null; then echo wrote > /scratch/outside.txt; else echo failed > /scratch/outside.txt; fi\n\
             echo ok > /scratch/inside.txt\n\
             if exec 9<>/dev/tcp/127.0.0.1/{port} 2>/dev/null; then echo connected > /scratch/net.txt; else echo refused > /scratch/net.txt; fi\n"
        );
        let child = launch_with_script(&model, &scratch, &script).expect("the wall starts");
        let status = wait_status(&child);
        assert!(
            status.success(),
            "probe script exited {status}, stderr: {}",
            child.stderr_tail()
        );
        assert!(!child.timed_out());
        assert_eq!(
            child.notice.as_deref(),
            expected_card_notice(),
            "the card fallback is stated exactly when this host's card is not proven"
        );

        assert_eq!(
            fs::read_to_string(scratch.0.join("outside.txt"))
                .expect("recorded")
                .trim(),
            "failed"
        );
        assert_eq!(
            fs::read_to_string(scratch.0.join("inside.txt"))
                .expect("recorded")
                .trim(),
            "ok"
        );
        assert_eq!(
            fs::read_to_string(scratch.0.join("net.txt"))
                .expect("recorded")
                .trim(),
            "refused"
        );
        assert!(
            !Path::new("/usr/cage-wall-probe").exists(),
            "the outside write must not reach the host"
        );
        match listener.accept() {
            Ok(_) => panic!("the listener received a connection from the walled child"),
            Err(err) => assert_eq!(err.kind(), io::ErrorKind::WouldBlock, "listener got {err}"),
        }
    }

    /// Processes whose command line carries `token`, read from `/proc`. The token is an extra
    /// argument on the child's command, so it appears in the launcher's line and the child's.
    fn processes_with_token(token: &str) -> Vec<u32> {
        let mut found = Vec::new();
        let Ok(entries) = fs::read_dir("/proc") else {
            return found;
        };
        for entry in entries.flatten() {
            let Some(pid) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse::<u32>().ok())
            else {
                continue;
            };
            let Ok(cmdline) = fs::read(entry.path().join("cmdline")) else {
                continue;
            };
            let text = String::from_utf8_lossy(&cmdline);
            if text.contains(token) {
                found.push(pid);
            }
        }
        found
    }

    /// Polls until `token` has no live process, or gives up after `bound`. Returns the survivors.
    fn wait_for_no_survivors(token: &str, bound: Duration) -> Vec<u32> {
        let deadline = std::time::Instant::now() + bound;
        loop {
            let survivors = processes_with_token(token);
            if survivors.is_empty() || std::time::Instant::now() >= deadline {
                return survivors;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// The victim side of the kill test: it starts a busy child under the wall and then waits, so the
    /// test can kill this process while the child runs. The wait is bounded, so a victim whose killer
    /// never comes still ends.
    fn run_kill_victim(token: &str) {
        let model = TempTree::new("model-victim");
        let scratch = TempTree::new("scratch-victim");
        fs::write(
            model.0.join("probe.sh"),
            "#!/bin/bash\nwhile :; do :; done\n",
        )
        .expect("write");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into(), token.into()],
        );
        spec.mounts = system_mounts();
        let _child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts the victim's child");
        std::thread::sleep(Duration::from_secs(120));
    }

    /// Killing the launcher must take the whole walled tree with it. The victim is this test binary
    /// run again with a token in its environment; the test SIGKILLs it while the busy child runs,
    /// then runs the sweep an engine start makes, and asserts no process with the token survives a
    /// bounded wait. A SIGKILL skips every destructor, so the launcher cannot end its own tree: the next
    /// engine start ends it by the scope's name, and the bound is the time that takes.
    #[test]
    fn integration_killing_the_launcher_takes_the_child_tree_down() {
        if let Some(token) = std::env::var_os("SBZ_CAGE_VICTIM_TOKEN") {
            run_kill_victim(&token.to_string_lossy());
            return;
        }
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let token = format!("sbz-victim-{}-{nanos}", std::process::id());
        let full = module_path!();
        let name = full.split_once("::").map_or(full, |(_, rest)| rest);
        let exe = std::env::current_exe().expect("the test binary path is known");
        let mut victim = std::process::Command::new(exe)
            .args([
                "--exact",
                &format!("{name}::integration_killing_the_launcher_takes_the_child_tree_down"),
                "--nocapture",
            ])
            .env("SBZ_CAGE_VICTIM_TOKEN", &token)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("the victim starts");
        let appeared = std::time::Instant::now() + Duration::from_secs(60);
        while processes_with_token(&token).is_empty() {
            assert!(
                std::time::Instant::now() < appeared,
                "the busy child never started, so the test cannot say anything"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
        victim.kill().expect("the victim is killed");
        victim.wait().expect("the victim is reaped");
        scopes::sweep_orphans();
        let survivors = wait_for_no_survivors(&token, TEARDOWN_BOUND);
        let described: Vec<String> = survivors
            .iter()
            .map(|pid| {
                let status = fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
                let line = |key: &str| {
                    status
                        .lines()
                        .find(|l| l.starts_with(key))
                        .unwrap_or("?")
                        .to_string()
                };
                let cmd = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
                format!(
                    "pid {pid} [{} {}] {}",
                    line("State:"),
                    line("PPid:"),
                    String::from_utf8_lossy(&cmd).replace('\0', " ")
                )
            })
            .collect();
        for pid in &survivors {
            let _ = std::process::Command::new("kill")
                .args(["-9", &pid.to_string()])
                .status();
        }
        assert!(
            survivors.is_empty(),
            "processes outlived the killed launcher, carrying the token {token}: {described:?}"
        );
    }

    #[test]
    fn integration_a_cpu_burn_past_its_time_limit_is_reported_as_a_time_limit() {
        let model = TempTree::new("model-cpu");
        let scratch = TempTree::new("scratch-cpu");
        fs::write(
            model.0.join("probe.sh"),
            "#!/bin/bash\nwhile :; do :; done\n",
        )
        .expect("write");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.cpu_seconds = 1;
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let status = wait_status(&child);
        assert!(!status.success(), "the burning child must not exit cleanly");
        let cause = child
            .stop_cause()
            .expect("a child ended by the time limit records its reason");
        assert_eq!(cause.reason, crate::cage::REASON_TIME_LIMIT);
        assert!(!child.timed_out(), "the wall deadline did not fire");
    }

    /// A child that exits 152 on its own account, having used no processor time, is not a time limit: the
    /// exit code alone is not evidence, and the measured time is what decides it.
    #[test]
    fn integration_a_child_that_fakes_the_warning_exit_without_cpu_is_not_a_time_limit() {
        let model = TempTree::new("model-cpu-fake");
        let scratch = TempTree::new("scratch-cpu-fake");
        fs::write(model.0.join("probe.sh"), "#!/bin/bash\nexit 152\n").expect("write");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.cpu_seconds = 5;
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let status = wait_status(&child);
        assert_eq!(status.code(), Some(152), "the fake child really exits 152");
        // The child exits before its scope can be measured, so a stop reason may be the unreadable one.
        // What must never happen is a time-limit claim, because no processor time was measured.
        if let Some(cause) = child.stop_cause() {
            assert_ne!(
                cause.reason,
                crate::cage::REASON_TIME_LIMIT,
                "a 152 exit must not be reported as a time limit: {}",
                cause.detail
            );
        }
        assert!(!child.timed_out(), "the wall deadline did not fire");
    }

    /// A child that traps the warning and keeps spinning is killed at the hard limit, so its exit is a
    /// plain kill. The reason must still be the time limit, read from the processor time it used.
    #[test]
    fn integration_a_cpu_burn_that_ignores_the_warning_is_reported_as_a_time_limit() {
        let model = TempTree::new("model-cpu-trap");
        let scratch = TempTree::new("scratch-cpu-trap");
        fs::write(
            model.0.join("probe.sh"),
            "#!/bin/bash\ntrap '' XCPU\nwhile :; do :; done\n",
        )
        .expect("write");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.cpu_seconds = 1;
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let status = wait_status(&child);
        assert!(!status.success(), "the burning child must not exit cleanly");
        let cause = child
            .stop_cause()
            .expect("a child that ignores the warning still records its reason");
        assert_eq!(cause.reason, crate::cage::REASON_TIME_LIMIT);
        assert!(
            cause.detail.contains("processor time"),
            "the log names the measured time: {}",
            cause.detail
        );
        assert!(!child.timed_out(), "the wall deadline did not fire");
    }

    #[test]
    fn integration_the_only_writable_place_is_scratch() {
        let model = TempTree::new("model-tmp");
        let scratch = TempTree::new("scratch-tmp");
        let script = "#!/bin/bash\n\
            echo \"$HOME\" > /scratch/home.txt\n\
            for p in /tmp/cage-probe /home/cage-probe /root/cage-probe /cage-probe; do\n\
              if ( : > \"$p\" ) 2>/dev/null; then echo \"wrote $p\"; else echo \"refused $p\"; fi\n\
            done > /scratch/writes.txt\n\
            : > /scratch/inside.txt\n";
        let child = launch_with_script(&model, &scratch, script).expect("the wall starts");
        assert!(wait_status(&child).success());
        assert_eq!(
            fs::read_to_string(scratch.0.join("home.txt"))
                .expect("recorded")
                .trim(),
            "/scratch"
        );
        let writes = fs::read_to_string(scratch.0.join("writes.txt")).expect("recorded");
        assert!(
            !writes.contains("wrote"),
            "a write outside scratch succeeded: {writes}"
        );
        assert!(scratch.0.join("inside.txt").exists());
    }

    #[test]
    fn integration_the_hosts_own_etc_files_are_not_in_the_wall() {
        for path in ["/etc/passwd", "/etc/hostname"] {
            assert!(
                fs::read(path).is_ok(),
                "{path} is readable on the host, so its absence means something"
            );
        }
        let model = TempTree::new("model-etc");
        let scratch = TempTree::new("scratch-etc");
        let mut child = launch_with_script(
            &model,
            &scratch,
            "#!/bin/bash\nfor file in /etc/passwd /etc/hostname; do\n  [ -r \"$file\" ] && echo \"$file\"\ndone\necho done\n",
        )
        .expect("the wall starts");
        let mut answer = String::new();
        Read::read_to_string(child.stdout.get_mut().expect("unpoisoned"), &mut answer)
            .expect("read the child's answer");
        assert_eq!(
            answer.trim(),
            "done",
            "a host file is readable inside the wall"
        );
        assert!(wait_status(&child).success());
    }

    #[test]
    fn integration_the_child_reads_its_input_and_answers_on_stdout() {
        let model = TempTree::new("model-pipes");
        let scratch = TempTree::new("scratch-pipes");
        let mut child = launch_with_script(
            &model,
            &scratch,
            "#!/bin/bash\nread line\necho \"got:$line\"\n",
        )
        .expect("the wall starts");
        Write::write_all(child.stdin.get_mut().expect("unpoisoned"), b"hi\n")
            .expect("write to the child");
        let mut answer = String::new();
        Read::read_to_string(child.stdout.get_mut().expect("unpoisoned"), &mut answer)
            .expect("read the child's answer");
        assert_eq!(answer.trim(), "got:hi");
        assert!(wait_status(&child).success());
    }

    #[test]
    fn integration_a_child_past_its_wall_is_killed_and_reported() {
        let model = TempTree::new("model-wall");
        let scratch = TempTree::new("scratch-wall");
        fs::write(
            model.0.join("probe.sh"),
            "#!/bin/bash\nwhile :; do :; done\n",
        )
        .expect("write");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 2;
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let started = Instant::now();
        let status = wait_status(&child);
        assert!(
            !status.success(),
            "a child past its wall must not report success"
        );
        assert!(child.timed_out(), "the watchdog records the wall deadline");
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "the wall stops the child in bounded time"
        );
    }

    /// A fork loop under the real wall. Each subshell forks a background sleep. The loop stops at the
    /// first refused fork, and the count of forks that worked must be short of the host's task limit. Bash
    /// retries a refused fork with long pauses, so this test has a longer wall than the others.
    /// Holds `count` threads of this test process, which is the same user as the child. A busy desktop
    /// or a parallel test run is this: every thread counts against the user, and none of them is the
    /// child's. The threads are released and joined when the holder is dropped.
    struct Holder {
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        threads: Vec<thread::JoinHandle<()>>,
    }

    impl Holder {
        fn hold(count: usize) -> Holder {
            use std::sync::atomic::{AtomicBool, Ordering};
            let stop = std::sync::Arc::new(AtomicBool::new(false));
            let threads = (0..count)
                .map(|_| {
                    let stop = std::sync::Arc::clone(&stop);
                    thread::spawn(move || {
                        while !stop.load(Ordering::Relaxed) {
                            thread::sleep(Duration::from_millis(20));
                        }
                    })
                })
                .collect();
            Holder { stop, threads }
        }
    }

    impl Drop for Holder {
        fn drop(&mut self) {
            self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            for handle in self.threads.drain(..) {
                handle.join().expect("a holder thread does not panic");
            }
        }
    }

    /// The child waits for the test to write `go` into its scratch folder, which the test does only
    /// after the user is busy. The launch measured the user's tasks before that, so a cap taken at
    /// spawn is stale by the time the child forks. Bounded: the wait gives up after 30 seconds.
    const WAIT_FOR_GO: &str =
        "for j in $(seq 1 300); do [ -e /scratch/go ] && break; sleep 0.1; done\n";

    fn busy_spec(model: &TempTree, scratch: &TempTree, script: &str) -> CageSpec {
        fs::write(model.0.join("probe.sh"), script).expect("the probe script is written");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 120;
        spec
    }

    /// The busy user holds a quarter of the task limit, and the child then starts all but sixteen of its
    /// own allowance. A cap taken from the user's count at spawn (the mechanism this replaced) stops the
    /// child near the busy count plus 64, far short of its allowance, so this test fails on that mechanism.
    #[test]
    fn integration_a_busy_user_does_not_starve_the_child() {
        let model = TempTree::new("model-busy");
        let scratch = TempTree::new("scratch-busy");
        let limit = crate::cage::host_task_limit();
        let attempts = limit - 16;
        let script = format!(
            "#!/bin/bash\n{WAIT_FOR_GO}\
            n=0\n\
            for i in $(seq 1 {attempts}); do\n\
              if ( /usr/bin/sleep 5 & ) 2>/dev/null; then n=$((n+1)); else break; fi\n\
            done\n\
            echo $n > /scratch/started.txt\n"
        );
        let spec = busy_spec(&model, &scratch, &script);
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let holder = Holder::hold((limit / 4) as usize);
        fs::write(scratch.0.join("go"), "").expect("the go marker is written");
        let status = wait_status(&child);
        drop(holder);
        assert!(
            status.success(),
            "busy probe exited {status}, stderr: {}",
            child.stderr_tail()
        );
        let started: u64 = fs::read_to_string(scratch.0.join("started.txt"))
            .expect("the probe recorded its count")
            .trim()
            .parse()
            .expect("the count is a number");
        assert_eq!(
            started, attempts,
            "all {attempts} of the child's processes must start while {} threads of the user are busy",
            limit / 4
        );
    }

    #[test]
    fn integration_the_process_cap_holds_while_the_user_is_busy() {
        let model = TempTree::new("model-busy-fork");
        let scratch = TempTree::new("scratch-busy-fork");
        let limit = crate::cage::host_task_limit();
        let script = format!(
            "#!/bin/bash\n{WAIT_FOR_GO}\
            n=0\n\
            for i in $(seq 1 {}); do\n\
              if ( /usr/bin/sleep 30 & ) 2>/dev/null; then n=$((n+1)); else break; fi\n\
            done\n\
            echo $n > /scratch/forks.txt\n",
            2 * limit
        );
        let spec = busy_spec(&model, &scratch, &script);
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let holder = Holder::hold((limit / 4) as usize);
        fs::write(scratch.0.join("go"), "").expect("the go marker is written");
        let status = wait_status(&child);
        drop(holder);
        assert!(
            status.success(),
            "busy fork probe exited {status}, stderr: {}",
            child.stderr_tail()
        );
        let forks: u64 = fs::read_to_string(scratch.0.join("forks.txt"))
            .expect("the probe recorded its count")
            .trim()
            .parse()
            .expect("the count is a number");
        assert!(
            forks >= 1,
            "the child's own forks must succeed while the user is busy, or the probe proves nothing"
        );
        assert!(
            forks < limit,
            "the process cap of {limit} must stop the loop while the user is busy, but {forks} forks succeeded"
        );
    }

    #[test]
    fn the_cgroup_v2_line_gives_the_folder_and_a_climbing_path_is_refused() {
        assert_eq!(
            cgroup_v2_path("12:cpu:/x\n0::/user.slice/run-r1.scope\n").as_deref(),
            Some("/user.slice/run-r1.scope")
        );
        assert_eq!(cgroup_v2_path("1:cpu:/x\n"), None);
        assert_eq!(cgroup_v2_path("0::/user.slice/../other.scope\n"), None);
    }

    #[test]
    fn a_process_that_is_not_running_has_no_scope_to_measure() {
        assert_eq!(scope_cpu_stat_path(u32::MAX), None);
    }

    #[test]
    fn a_missing_systemd_run_is_a_refusal_with_the_tool_sentence() {
        let refusal = find_systemd_run_in(std::ffi::OsStr::new("/nonexistent-cage-dir"))
            .expect_err("refuses");
        assert_eq!(refusal.reason, REASON_MISSING_TOOL);
    }

    #[test]
    fn the_process_scope_probe_passes_where_a_user_scope_can_be_made() {
        let bwrap = find_bwrap().expect("bubblewrap is installed on the test machine");
        let systemd_run = find_systemd_run().expect("systemd-run is installed on the test machine");
        probe_process_scope(&systemd_run, &bwrap)
            .expect("a user scope with a task limit can be made on the test machine");
    }

    #[test]
    fn integration_the_process_cap_stops_a_fork_loop() {
        let model = TempTree::new("model-fork");
        let scratch = TempTree::new("scratch-fork");
        let limit = crate::cage::host_task_limit();
        let script = format!(
            "#!/bin/bash\n\
            n=0\n\
            for i in $(seq 1 {}); do\n\
              if ( /usr/bin/sleep 30 & ) 2>/dev/null; then n=$((n+1)); else break; fi\n\
            done\n\
            echo $n > /scratch/forks.txt\n",
            2 * limit
        );
        fs::write(model.0.join("probe.sh"), script).expect("the probe script is written");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 240;
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let status = wait_status(&child);
        assert!(
            status.success(),
            "fork probe exited {status}, stderr: {}",
            child.stderr_tail()
        );
        assert!(!child.timed_out(), "the probe must finish inside its wall");
        let forks: u64 = fs::read_to_string(scratch.0.join("forks.txt"))
            .expect("the probe recorded its count")
            .trim()
            .parse()
            .expect("the count is a number");
        assert!(
            forks >= 1,
            "some forks must succeed, or the probe proves nothing"
        );
        assert!(
            forks < limit,
            "the process cap of {limit} must stop the loop, but {forks} forks succeeded"
        );
    }

    /// A single file past the cap, under the real wall. The cap is passed through the spec at 1 MiB, so
    /// the test does not write 2 GB: it is the same kernel limit, set from the same field, at a size
    /// that finishes in milliseconds. The script writes 4 MiB into one file and records the exit
    /// status of the writer. With the limit, the writer is killed at 1 MiB; without it, the file is 4 MiB.
    #[test]
    fn integration_a_file_past_the_cap_is_stopped_by_the_kernel() {
        let model = TempTree::new("model-fsize");
        let scratch = TempTree::new("scratch-fsize");
        let script = "#!/bin/bash\n\
            head -c 4194304 /dev/zero > /scratch/big.bin\n\
            echo $? > /scratch/rc.txt\n";
        fs::write(model.0.join("probe.sh"), script).expect("the probe script is written");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 60;
        spec.scratch_cap_bytes = 1 << 20;
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let _ = wait_status(&child);
        let written = fs::metadata(scratch.0.join("big.bin"))
            .expect("the file exists")
            .len();
        assert_eq!(
            written,
            1 << 20,
            "the kernel stops the file at the cap, and no byte past it lands"
        );
        let rc: i32 = fs::read_to_string(scratch.0.join("rc.txt"))
            .expect("the script recorded its writer's status")
            .trim()
            .parse()
            .expect("the status is a number");
        assert_ne!(rc, 0, "the writer past the cap must fail, not succeed");
    }

    /// Many files whose total passes the cap, under the real wall. No single file is past the cap, so
    /// the kernel limit does not stop this: the parent's scratch measurement must. The script then sleeps,
    /// so the measurement has time to see the folder before the child exits. The reason is recorded.
    #[test]
    fn integration_scratch_past_the_cap_is_killed_and_the_reason_recorded() {
        let model = TempTree::new("model-scratch");
        let scratch = TempTree::new("scratch-scratch");
        let script = "#!/bin/bash\n\
            head -c 524288 /dev/zero > /scratch/a.bin\n\
            head -c 524288 /dev/zero > /scratch/b.bin\n\
            head -c 524288 /dev/zero > /scratch/c.bin\n\
            sleep 60\n";
        fs::write(model.0.join("probe.sh"), script).expect("the probe script is written");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 40;
        spec.scratch_cap_bytes = 1 << 20;
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let started = Instant::now();
        let status = wait_status(&child);
        assert!(
            !status.success(),
            "a child over its scratch cap must not report success"
        );
        assert!(
            !child.timed_out(),
            "the scratch check stops the child, not the wall deadline"
        );
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the scratch check acts within a few ticks"
        );
        let cause = child.stop_cause().expect("the stop is recorded");
        assert_eq!(cause.reason, crate::cage::REASON_SCRATCH_FULL);
        assert!(
            cause.detail.contains("1048576 byte cap"),
            "the log names the cap: {}",
            cause.detail
        );
    }

    /// The descriptor cap is applied in the child before exec. The script reports the soft limit it sees.
    #[test]
    fn integration_the_descriptor_cap_is_set_inside_the_wall() {
        let model = TempTree::new("model-nofile");
        let scratch = TempTree::new("scratch-nofile");
        let script = "#!/bin/bash\nulimit -n > /scratch/nofile.txt\n";
        fs::write(model.0.join("probe.sh"), script).expect("the probe script is written");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 60;
        spec.nofile = 64;
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        assert!(wait_status(&child).success());
        assert_eq!(
            fs::read_to_string(scratch.0.join("nofile.txt"))
                .expect("recorded")
                .trim(),
            "64"
        );
    }

    #[test]
    fn a_path_that_is_not_utf8_is_refused_by_name() {
        use std::os::unix::ffi::OsStrExt;
        let bad = Path::new(std::ffi::OsStr::from_bytes(b"/tmp/\xff"));
        let err = path_text(bad, "launcher").expect_err("a non-UTF-8 path is refused");
        assert_eq!(err.reason, REASON_MISSING_TOOL);
        assert!(
            err.detail.contains("the launcher path is not valid UTF-8"),
            "{err}"
        );
        assert_eq!(
            path_text(Path::new("/usr/bin/x"), "launcher").ok(),
            Some("/usr/bin/x")
        );
    }

    #[test]
    fn a_missing_bwrap_is_a_refusal_with_the_tool_sentence_and_a_found_one_passes() {
        let err = bwrap_or_refuse(None).expect_err("no bwrap is refused");
        assert_eq!(err.reason, REASON_MISSING_TOOL);
        assert!(
            err.detail.contains("no bwrap executable was found"),
            "{err}"
        );
        assert_eq!(
            bwrap_or_refuse(Some(PathBuf::from("/usr/bin/bwrap"))).ok(),
            Some(PathBuf::from("/usr/bin/bwrap"))
        );
    }

    #[test]
    fn a_missing_prlimit_is_a_refusal_and_an_empty_path_finds_nothing() {
        let err = find_prlimit_in(std::ffi::OsStr::new("")).expect_err("no prlimit on no PATH");
        assert_eq!(err.reason, REASON_MISSING_TOOL);
        assert!(err.detail.contains("no prlimit executable"), "{err}");
    }

    #[test]
    fn the_restricted_switch_reads_one_as_restricted_and_a_missing_one_as_not() {
        assert!(restricted_from(Ok("1\n".into())));
        assert!(!restricted_from(Ok("0\n".into())));
        assert!(!restricted_from(Err(io::Error::from(
            io::ErrorKind::NotFound
        ))));
        assert!(restricted_from(Err(io::Error::from(
            io::ErrorKind::PermissionDenied
        ))));
    }

    #[cfg(unix)]
    #[test]
    fn a_bundled_bwrap_behind_a_folder_that_cannot_be_searched_refuses() {
        use std::os::unix::fs::PermissionsExt;
        let tree = TempTree::new("bwrap-search");
        let inner = tree.0.join("locked");
        fs::create_dir(&inner).expect("the folder is made");
        fs::write(inner.join("bwrap"), b"x").expect("the file is written");
        fs::set_permissions(&inner, fs::Permissions::from_mode(0o400)).expect("the mode is set");
        let result = resolve_bwrap(&inner.join("bwrap"), std::ffi::OsStr::new(""), true);
        fs::set_permissions(&inner, fs::Permissions::from_mode(0o700))
            .expect("the mode is restored");
        let err = result.expect_err("a bundled copy that cannot be checked is refused");
        assert!(err.detail.contains("could not be checked"), "{err}");
    }

    #[test]
    fn a_probe_that_succeeds_passes_and_one_that_exits_badly_is_refused() {
        assert!(run_probe(&mut Command::new("true"), PROBE_TIMEOUT).is_ok());
        let err = run_probe(&mut Command::new("false"), PROBE_TIMEOUT).expect_err("false refuses");
        assert_eq!(err.reason, REASON_NAMESPACES_OFF);
        assert!(err.detail.contains("the probe exited with"), "{err}");
    }

    #[test]
    fn a_probe_that_cannot_start_is_refused_with_the_reason() {
        let err = run_probe(
            &mut Command::new("/nonexistent-cage-probe-binary"),
            PROBE_TIMEOUT,
        )
        .expect_err("a probe that cannot start is refused");
        assert!(err.detail.contains("the probe could not start"), "{err}");
    }

    #[test]
    fn a_probe_past_its_timeout_is_killed_and_refused() {
        let err = run_probe(Command::new("sleep").arg("60"), Duration::ZERO)
            .expect_err("a probe past its timeout is refused");
        assert_eq!(err.reason, REASON_NAMESPACES_OFF);
        assert!(
            err.detail.contains("did not finish within 0 seconds"),
            "{err}"
        );
    }

    #[test]
    fn each_probe_look_names_its_outcome() {
        use std::os::unix::process::ExitStatusExt;
        assert!(matches!(probe_step(Ok(None), false), ProbeStep::Wait));
        assert!(matches!(probe_step(Ok(None), true), ProbeStep::TimedOut));
        assert!(matches!(
            probe_step(Ok(Some(ExitStatus::from_raw(0))), false),
            ProbeStep::Exited(_)
        ));
        assert!(matches!(
            probe_step(Err(io::Error::other("poll")), false),
            ProbeStep::Unreadable(_)
        ));
    }

    #[test]
    fn a_stopped_probe_names_a_failed_kill_and_a_failed_reap() {
        let err = probe_failure_refusal(
            "the probe stopped".into(),
            Err(io::Error::other("kill refused")),
            Err(io::Error::other("reap refused")),
        );
        assert_eq!(
            err.detail,
            "the probe stopped; the kill failed: kill refused; the reap failed: reap refused"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_probe_that_cannot_be_read_or_times_out_is_killed() {
        use std::os::unix::process::ExitStatusExt;
        let mut child = Command::new("sleep")
            .arg("60")
            .spawn()
            .expect("sleep starts");
        let err = unreadable_probe(&mut child, &io::Error::other("poll"));
        assert!(err.detail.contains("could not be read: poll"), "{err}");
        assert_eq!(
            child.try_wait().expect("polls").and_then(|s| s.signal()),
            Some(9)
        );

        let mut child = Command::new("sleep")
            .arg("60")
            .spawn()
            .expect("sleep starts");
        let err = kill_probe(&mut child, Duration::from_secs(20));
        assert!(
            err.detail.contains("did not finish within 20 seconds"),
            "{err}"
        );
        assert_eq!(
            child.try_wait().expect("polls").and_then(|s| s.signal()),
            Some(9)
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_child_that_cannot_be_handed_on_is_killed_and_the_refusal_is_kept() {
        use std::os::unix::process::{CommandExt, ExitStatusExt};
        let mut child = Command::new("sleep")
            .arg("60")
            .process_group(0)
            .spawn()
            .expect("sleep starts");
        let refusal = CageRefusal::new(
            REASON_START_FAILED,
            "the child's input pipe was not created",
        );
        let kept = stop_unsupervised(&mut child, refusal);
        assert_eq!(kept.reason, REASON_START_FAILED);
        assert_eq!(kept.detail, "the child's input pipe was not created");
        assert_eq!(
            child.try_wait().expect("polls").and_then(|s| s.signal()),
            Some(9)
        );
    }

    #[cfg(unix)]
    #[test]
    fn the_pipes_are_taken_or_the_missing_one_is_named() {
        let piped = || {
            Command::new("cat")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("cat starts")
        };
        let err = take_pipes(None, None).expect_err("no pipes is refused");
        assert!(err.detail.contains("input pipe"), "{err}");

        let mut first = piped();
        let err = take_pipes(first.stdin.take(), None).expect_err("no output is refused");
        assert!(err.detail.contains("output pipe"), "{err}");
        first.wait().expect("cat exits when its input closes");

        let mut second = piped();
        let out = second.stdout.take();
        let err = take_pipes(None, out).expect_err("no input is refused");
        assert!(err.detail.contains("input pipe"), "{err}");
        second.wait().expect("cat exits when its input closes");
    }

    #[test]
    fn a_failed_launch_or_watchdog_names_its_step() {
        let launch = launch_failed(io::Error::other("no exec"));
        assert_eq!(launch.reason, REASON_START_FAILED);
        assert_eq!(launch.detail, "the launcher could not start: no exec");
        let watchdog = watchdog_refusal(io::Error::other("no thread"));
        assert_eq!(watchdog.detail, "the watchdog could not start: no thread");
    }

    #[test]
    fn a_filter_that_cannot_be_piped_or_written_is_a_refusal() {
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("the reader is gone"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        assert_eq!(
            pipe_refusal(io::Error::other("no fds")).detail,
            "the filter pipe could not be made: no fds"
        );
        let err = write_filter(&mut Broken, b"filter").expect_err("a broken pipe is refused");
        assert_eq!(err.reason, REASON_START_FAILED);
        assert_eq!(
            err.detail,
            "the filter could not be written: the reader is gone"
        );
    }

    #[test]
    fn the_child_setup_refuses_an_invalid_signal_and_a_closed_descriptor() {
        // 1000 is not a signal number, so the kernel refuses it and this process keeps its own setting.
        assert!(set_parent_death_signal(1000).is_err());
        assert!(
            route_filter(-1).is_err(),
            "a descriptor that is not open cannot be copied"
        );
        assert!(clear_close_on_exec(-1).is_err());
    }

    #[test]
    fn integration_error_output_is_kept_bounded_and_kill_stops_the_child() {
        let model = TempTree::new("model-stderr");
        let scratch = TempTree::new("scratch-stderr");
        let script = format!(
            "head -c {} /dev/zero | tr '\\0' e >&2\necho END >&2\nsleep 600\n",
            crate::cage::supervise::STDERR_TAIL_BYTES * 2
        );
        let child = launch_with_script(&model, &scratch, &script).expect("the wall starts");
        let deadline = Instant::now() + Duration::from_secs(30);
        while !child.stderr_tail().contains("END") && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(50));
        }
        assert!(
            child.stderr_tail().contains("END"),
            "the last error line reached the tail"
        );
        assert!(
            child.stderr_dropped() >= crate::cage::supervise::STDERR_TAIL_BYTES as u64,
            "the older error bytes were dropped and counted"
        );
        assert!(child.pid() > 0, "the wall has a process id");
        child.kill().expect("the kill is sent");
        assert!(
            !wait_status(&child).success(),
            "a killed child does not exit cleanly"
        );
    }

    #[test]
    fn integration_the_platform_spawn_starts_a_child_that_exits_cleanly() {
        let model = TempTree::new("model-spawn");
        let scratch = TempTree::new("scratch-spawn");
        fs::write(model.0.join("probe.sh"), "exit 0\n").expect("the script is written");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 60;
        let child = crate::cage::spawn(&spec).expect("the platform wall starts");
        assert!(wait_status(&child).success());
    }

    #[test]
    fn integration_a_launched_child_has_a_scope_with_a_cpu_stat_to_measure() {
        let model = TempTree::new("model-scope");
        let scratch = TempTree::new("scratch-scope");
        let child = launch_with_script(&model, &scratch, "sleep 60\n").expect("the wall starts");
        let stat = scope_cpu_stat_path(child.pid());
        child.kill().expect("the kill is sent");
        wait_status(&child);
        assert!(
            stat.is_some(),
            "the launch's scope has a cpu.stat file the watchdog can read"
        );
    }

    /// How long the tree may take to be gone after a kill before a test calls it a survivor. A Windows test machine
    /// measured 1 ms in 40 of 40 runs (sweep, supervised kill and drop), where the first poll after the
    /// kill already found no process. The bound is 5 s, over a thousand times that figure, so it only
    /// matters on a machine far more loaded than the measurement.
    const TEARDOWN_BOUND: Duration = Duration::from_secs(5);

    /// A token no other test or process shares, so the processes it finds are this test's.
    fn unique_token(prefix: &str) -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        format!("{prefix}-{}-{nanos}", std::process::id())
    }

    /// Starts a busy child whose command carries `token`, so every process of its tree can be found by
    /// the token. Waits until the child is running before it returns.
    fn spawn_busy_tree(
        model: &TempTree,
        scratch: &TempTree,
        token: &str,
    ) -> crate::cage::CageChild {
        fs::write(
            model.0.join("probe.sh"),
            "#!/bin/bash\nwhile :; do :; done\n",
        )
        .expect("write");
        let mut spec = small_spec(
            &model.0,
            &scratch.0,
            vec!["/bin/bash".into(), "/model/probe.sh".into(), token.into()],
        );
        spec.mounts = system_mounts();
        spec.wall_seconds = 600;
        let child = crate::cage::spawn_with(&LinuxBubblewrap, &spec, limits::free_ram_bytes)
            .expect("the wall starts");
        let appeared = Instant::now() + Duration::from_secs(60);
        while processes_with_token(token).is_empty() {
            assert!(
                Instant::now() < appeared,
                "the busy child never started, so the test cannot say anything"
            );
            thread::sleep(Duration::from_millis(50));
        }
        child
    }

    /// Dropping the handle must end the whole walled tree, not only the wrapper. Every process of the
    /// tree carries the token, so any survivor is found by it.
    #[test]
    fn integration_dropping_the_handle_takes_the_whole_tree_down() {
        let model = TempTree::new("model-drop");
        let scratch = TempTree::new("scratch-drop");
        let token = unique_token("sbz-drop");
        let child = spawn_busy_tree(&model, &scratch, &token);
        drop(child);
        let survivors = wait_for_no_survivors(&token, TEARDOWN_BOUND);
        for pid in &survivors {
            let _ = std::process::Command::new("kill")
                .args(["-9", &pid.to_string()])
                .status();
        }
        assert!(
            survivors.is_empty(),
            "the handle's tree outlived it: {survivors:?}"
        );
    }

    /// Killing through the supervisor takes the whole tree down at once. The bound is the time a
    /// `cgroup.kill` needs to reach every process, measured on a Linux test machine, with margin for a loaded machine.
    #[test]
    fn integration_killing_through_the_supervisor_takes_the_tree_down_at_once() {
        let model = TempTree::new("model-kill");
        let scratch = TempTree::new("scratch-kill");
        let token = unique_token("sbz-kill");
        let child = spawn_busy_tree(&model, &scratch, &token);
        child.kill().expect("the kill is sent");
        let survivors = wait_for_no_survivors(&token, TEARDOWN_BOUND);
        for pid in &survivors {
            let _ = std::process::Command::new("kill")
                .args(["-9", &pid.to_string()])
                .status();
        }
        assert!(
            survivors.is_empty(),
            "the supervisor's kill left {survivors:?} running"
        );
        wait_status(&child);
    }
}

#[cfg(test)]
mod gpu_isolation_tests {
    use super::*;
    use crate::cage::CageSpec;

    /// A pair of paths under the system temporary directory, unique to this test process and label.
    struct Pair {
        device: PathBuf,
        library: PathBuf,
        root: PathBuf,
    }

    impl Pair {
        fn new(label: &str) -> Pair {
            let root =
                std::env::temp_dir().join(format!("sbz-gpu-rule-{}-{label}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).expect("the test folder can be made");
            Pair {
                device: root.join("dxg"),
                library: root.join("libcuda.so.1"),
                root,
            }
        }
    }

    impl Drop for Pair {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn the_card_is_proven_when_the_wsl_node_and_the_cuda_library_are_both_present() {
        let pair = Pair::new("both");
        fs::write(&pair.device, b"").unwrap();
        fs::write(&pair.library, b"").unwrap();
        assert_eq!(
            gpu_isolation_for(&pair.device, &pair.library),
            GpuIsolation::Proven {
                nodes: vec![pair.device.clone()]
            },
            "WSL2 with its CUDA library proves the card, and only the WSL node is passed"
        );
    }

    #[test]
    fn a_host_without_the_wsl_node_is_not_proven_and_says_native_is_unproven() {
        let pair = Pair::new("no-node");
        fs::write(&pair.library, b"").unwrap();
        assert_eq!(
            gpu_isolation_for(&pair.device, &pair.library),
            GpuIsolation::NotProven {
                detail: GPU_NOT_WSL
            },
            "without the WSL node, native NVIDIA stays unproven"
        );
    }

    #[test]
    fn a_wsl_node_without_the_cuda_library_is_not_proven() {
        let pair = Pair::new("no-lib");
        fs::write(&pair.device, b"").unwrap();
        assert_eq!(
            gpu_isolation_for(&pair.device, &pair.library),
            GpuIsolation::NotProven {
                detail: GPU_WSL_NO_CUDA
            },
        );
    }

    #[test]
    fn a_directory_where_the_cuda_library_should_be_is_not_a_library() {
        let pair = Pair::new("lib-is-dir");
        fs::write(&pair.device, b"").unwrap();
        fs::create_dir(&pair.library).unwrap();
        assert_eq!(
            gpu_isolation_for(&pair.device, &pair.library),
            GpuIsolation::NotProven {
                detail: GPU_WSL_NO_CUDA
            },
        );
    }

    #[test]
    fn the_backend_applies_the_wsl_rule_to_this_host() {
        let spec = CageSpec::new("/model", "/scratch", vec!["/bin/true".into()]);
        assert_eq!(
            LinuxBubblewrap.gpu_isolation(&spec),
            gpu_isolation_for(Path::new(WSL_GPU_NODE), Path::new(WSL_CUDA_LIBRARY)),
        );
    }
}
