// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The research cage launcher: the one place that starts a model's own code.
//!
//! WHAT THIS IS. `spawn` is the only way this crate starts an untrusted child. It checks that the
//! platform has a working wall, decides whether the graphics card may be used, applies the resource
//! limits in the child before it runs, and hands back a pipe pair to talk to it. There is no path
//! that starts the child without the wall: a backend that cannot prove its wall refuses, and the
//! refusal carries a sentence the person can read.
//!
//! WHAT IS NOT HERE. The argument that the model's code is safe to load is not made here. This
//! module limits what the code can reach. The watcher that reports outbound attempts lives in the
//! child, and nothing in this module trusts what the child says about itself.
//!
//! PLATFORMS. Linux runs the bubblewrap wall. Windows runs an AppContainer inside a job object
//! (`windows.rs`). macOS is a refuse-safely stub until its own wall passes its own proof. A stub
//! never starts a child.
//!
//! WORDS THE PERSON SEES. Every `reason` below is a plain sentence about the model and the computer.
//! Mechanism words (sandbox, cage, bubblewrap, seccomp and the rest) belong in `detail`, which is for
//! logs and never shown. The test `refusal_sentences_carry_no_mechanism_words` keeps it that way.

pub mod argv;
pub mod egress;
pub mod ipc;
pub mod json;
pub mod limits;
#[cfg(target_os = "linux")]
pub mod linux;
pub mod python;
pub mod pythonpath;
// The systemd scopes and `/proc` reads exist only where there is a Unix to read them from.
#[cfg(unix)]
pub mod scopes;
pub mod seccomp;
pub mod stubs;
pub mod supervise;
// The pure decisions of the Windows wall compile everywhere, so the suite on Linux checks them; the calls
// into Windows are inside it, behind `cfg(windows)`.
pub mod windows;
#[cfg(test)]
mod wire_goldens;

use std::fmt;
use std::io;
use std::path::PathBuf;
use std::process::ExitStatus;

/// Where a native package installs the app's own bubblewrap. The AppArmor profile in
/// The packaged AppArmor profile attaches to this exact path, so the two must change together.
/// This is the one source of truth: the Python sandbox asks the native module for the path rather than
/// keeping its own copy.
pub const BUNDLED_BWRAP: &str = "/usr/lib/senbonzakura/bwrap";

/// The most processes a caller may ask for. A ceiling so a typo cannot disable the cap, and the ceiling
/// of the host sizing below.
pub const MAX_NPROC: u64 = 4096;
/// The task allowance every host gets, whatever its core count. It covers the child's own base (the
/// interpreter, the watcher and the heartbeat), and it leaves a small host room for a fork loop to be
/// stopped by the cap rather than by the kernel.
///
/// Measured on the GPU machine (16 logical cores, 2026-12-16): a process that loads numpy and torch and runs a
/// matmul, a parallel elementwise op and a reduction peaked at 23 threads on 16 cores, 15 on 8 and 7 on 4
/// (pinned with taskset). The converter child sampled during the quarantine suite peaked at 16 on 16 cores
/// and 8 on 8. A converter that failed at 64 tasks on 16 cores (the earlier fixed figure) and passed at
/// 128 and above puts real demand between 4 and 8 tasks per core on a busy converter, so the per-core
/// figure below is twice the top of that range, and the floor covers the fixed base on any host.
pub const TASK_FLOOR: u64 = 256;
/// The tasks allowed per logical core on top of `TASK_FLOOR`. Sixteen is twice the worst measured
/// per-core demand, so a host gets the same headroom whatever its core count.
pub const TASKS_PER_CORE: u64 = 16;

/// The threads and processes a child and everything it forks may hold: the `TasksMax` of the child's own
/// systemd scope, which counts nothing outside it. Sized from the host's cores, so a 16 core machine and a
/// 4 core machine each get room for their own numeric libraries. A constant of the host, never an input
/// from the model, so a model cannot ask for more processes. The formula is in `task_limit_for_cores`.
pub fn host_task_limit() -> u64 {
    task_limit_for_cores(host_cores())
}

/// The task limit for `cores` logical cores: `TASK_FLOOR` plus `TASKS_PER_CORE` for each core, never more
/// than `MAX_NPROC`. Pure, so the measurement and the tests can check the figure directly.
pub fn task_limit_for_cores(cores: u64) -> u64 {
    TASK_FLOOR
        .saturating_add(TASKS_PER_CORE.saturating_mul(cores))
        .min(MAX_NPROC)
}

/// The logical cores this process may use, as the kernel reports them (`sched_getaffinity`, so a pinned
/// process sizes to its own cores). A host that cannot report a count gets one core, which yields the
/// floor: the smallest allowance, never a larger one guessed from nothing.
fn host_cores() -> u64 {
    std::thread::available_parallelism().map_or(1, |cores| cores.get() as u64)
}

/// The stack each thread of the child reserves, set as the child's soft `RLIMIT_STACK`. glibc sizes every
/// thread it starts from that limit, so the cap reaches native libraries' threads as well as Python's. The
/// Linux default is 8 MiB, and every thread reserves its whole stack as address space whether it uses it or
/// not, so 8 MiB threads run out of the child's address-space cap long before the task limit. 4 MiB leaves a
/// native library's C code twice the room that Python's own threads need, and halves that reservation.
pub const THREAD_STACK_BYTES: u64 = 4 << 20;
/// Malloc arenas the child may create. glibc starts a new arena for a thread that allocates, up to eight per
/// core, and each reserves `ARENA_RESERVE_BYTES` of address space on 64 bit hosts. Two arenas bound that to
/// 128 MiB for the whole child, at the cost of some allocator contention between threads, which a converter
/// that does a few large copies barely feels.
pub const MALLOC_ARENAS: u64 = 2;
/// The address space one malloc arena reserves on 64 bit glibc (`HEAP_MAX_SIZE`).
pub const ARENA_RESERVE_BYTES: u64 = 64 << 20;
/// The address space a converter child takes before its first thread: its interpreter plus torch, whose CUDA
/// libraries are mapped at import. Measured on the GPU machine (16 cores, WSL2, 2026-12-17) at VmSize 3,861,164 KiB
/// (3.68 GiB) after `import torch` and before any thread, rounded up. A child that imports nothing this large
/// sets a smaller `base_bytes` in its spec, so it is not sized as if it did.
pub const CHILD_BASE_BYTES: u64 = 4 << 30;
/// The fewest tasks a child is started with when memory is short. Below this a conversion would crawl, so the
/// launch is refused with a plain sentence instead of starting with too few threads to be useful.
pub const MIN_TASKS: u64 = 8;

/// How many tasks fit in `address_space` once `base_bytes` and the arenas are reserved, at `THREAD_STACK_BYTES`
/// each, and never more than `requested`. Pure, so the sizing is tested without any memory being held.
pub fn tasks_that_fit(requested: u64, address_space: u64, base_bytes: u64) -> u64 {
    let reserved = base_bytes.saturating_add(MALLOC_ARENAS.saturating_mul(ARENA_RESERVE_BYTES));
    (address_space.saturating_sub(reserved) / THREAD_STACK_BYTES).min(requested)
}

/// The tasks a child is started with, and the plain sentence to show when that is fewer than asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskPlan {
    pub tasks: u64,
    pub notice: Option<String>,
}

/// The task plan for a request of `requested` tasks inside `address_space` bytes. The request is kept when it
/// fits. When it does not, the child is started with as many tasks as fit and the person is told so, in the same
/// words for every host. When even `MIN_TASKS` (or the request, if it is smaller) cannot fit, the launch is
/// refused, so a child never starts with a count too small to be useful and says nothing about it.
pub fn plan_tasks(
    requested: u64,
    address_space: u64,
    base_bytes: u64,
) -> Result<TaskPlan, CageRefusal> {
    let fits = tasks_that_fit(requested, address_space, base_bytes);
    if fits >= requested {
        return Ok(TaskPlan {
            tasks: requested,
            notice: None,
        });
    }
    let floor = MIN_TASKS.min(requested);
    if fits < floor {
        return Err(CageRefusal::new(
            REASON_MEMORY_SHORT,
            format!(
                "the address space of {address_space} bytes holds {fits} tasks, below the minimum of {floor}"
            ),
        ));
    }
    Ok(TaskPlan {
        tasks: fits,
        notice: Some(format!(
            "This computer has too little free memory to run all {requested} tasks at once, so it's running {fits}."
        )),
    })
}
/// Wall-clock seconds the parent allows before it kills the child.
pub const DEFAULT_WALL_SECONDS: u64 = 30 * 60;
/// Seconds added to the processor-time backstop beyond the wall deadline, so a child that stops on time
/// is not cut off by the backstop first.
pub const CPU_BACKSTOP_MARGIN_SECONDS: u64 = 60;

/// The processor-time limit the kernel enforces on the child when the caller names none. It is the
/// wall deadline scaled by the host's cores, plus a margin. The kernel counts processor time across all
/// of a process's threads, so a spinning child can use up to one core for each wall second. Scaling by
/// the cores is what keeps a multi-threaded model that runs its full wall time from being cut off.
pub fn cpu_backstop_for_wall(wall_seconds: u64) -> u64 {
    // RLIMIT_CPU counts every thread, and available_parallelism honours the job's cpuset and cgroup quota.
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get() as u64);
    wall_seconds
        .saturating_mul(cores)
        .saturating_add(CPU_BACKSTOP_MARGIN_SECONDS)
}
/// The longest wall-clock allowance a caller may ask for.
pub const MAX_WALL_SECONDS: u64 = 24 * 60 * 60;
/// The most the child may write to its scratch folder, in bytes. Enforced per file by the kernel
/// (`RLIMIT_FSIZE`) and in total by the parent, which measures the folder while the child runs.
pub const SCRATCH_CAP_BYTES: u64 = 2_000_000_000;
/// The open file descriptors the child may hold.
pub const DEFAULT_NOFILE: u64 = 1024;
/// The most descriptors a caller may ask for.
pub const MAX_NOFILE: u64 = 65_536;

/// The person-facing sentences. Kept here so the wording is in one place and the mechanism-word test
/// covers every one of them.
pub const REASON_PLATFORM_NOT_YET: &str =
    "This model runs its own code, and it can't be opened on this kind of computer yet.";
pub const REASON_MISSING_TOOL: &str =
    "This model runs its own code, and this computer is missing a system tool needed to keep it \
     contained, so it can't be opened yet.";
/// Shown when the app's own copy of the tool is missing on a restricted system. Python's research gate uses the
/// same sentence (`_REINSTALL` in `sandbox/backend.py`), and each side has a test that pins it.
pub const REASON_REINSTALL: &str =
    "This model runs its own code, and it can't be opened on this computer until the app is \
     reinstalled. Reinstalling restores the part the app needs.";
pub const REASON_NAMESPACES_OFF: &str =
    "This model runs its own code, and this computer's settings don't allow it to be opened safely \
     yet.";
pub const REASON_MEMORY_UNKNOWN: &str =
    "This model runs its own code, and this computer's free memory couldn't be read, so it can't be \
     opened safely yet.";
pub const REASON_MEMORY_SHORT: &str =
    "This model runs its own code, and this computer doesn't have enough free memory to open it safely \
     yet. Close some other programs and try again.";
pub const REASON_SPEC_INVALID: &str =
    "This model couldn't be opened because its settings were not valid.";
pub const REASON_WINDOWS_SETUP: &str =
    "This model runs its own code, and Windows wouldn't let the app set up the protection it needs, so \
     it can't be opened yet.";
pub const REASON_FOLDER_UNSAFE: &str =
    "This model runs its own code, and one of the folders it needs couldn't be prepared safely, so it \
     was not run.";
pub const REASON_START_FAILED: &str = "This model couldn't be opened, so it did not start.";
pub const REASON_GPU_FALLBACK: &str =
    "The graphics card couldn't be kept apart from the rest of this computer, so the model runs on \
     the processor instead.";
pub const REASON_SCRATCH_FULL: &str =
    "This model wrote more data than it is allowed to keep, so it was stopped.";
pub const REASON_SCRATCH_UNREADABLE: &str =
    "This model's working space could not be checked, so it was stopped to be safe.";
pub const REASON_TIME_LIMIT: &str =
    "This model ran past its processor time limit, so it was stopped.";
pub const REASON_CPU_UNREADABLE: &str =
    "This model was stopped, and the time it used couldn't be read on this computer, so it was not counted as past its limit.";

/// Which processor the model runs on. The default is the graphics card, and the card is used only
/// when its isolation has been proven on this platform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    Cpu,
    #[default]
    Gpu,
}

/// The kinds of read-only mount the caller may supply. Each maps to one bubblewrap flag.
///
/// `RoBindFile` binds one file to `/model/<name>`, for a weights file whose real bytes sit outside the
/// model folder, such as a Hugging Face cache link into `blobs/`. It is placed after the model folder's
/// own bind, so that bind cannot hide it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MountKind {
    RoBind,
    RoBindFile,
    Symlink,
}

impl MountKind {
    /// The bubblewrap flag for this kind.
    pub fn flag(self) -> &'static str {
        match self {
            MountKind::RoBind | MountKind::RoBindFile => "--ro-bind",
            MountKind::Symlink => "--symlink",
        }
    }

    /// The name the JSON spec uses for this kind.
    pub fn from_name(name: &str) -> Option<MountKind> {
        match name {
            "ro-bind" => Some(MountKind::RoBind),
            "ro-bind-file" => Some(MountKind::RoBindFile),
            "symlink" => Some(MountKind::Symlink),
            _ => None,
        }
    }
}

/// One mount the caller asks for, such as a Python library folder or a system link. The model folder
/// and the scratch folder are not described here: the launcher places them itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mount {
    pub kind: MountKind,
    pub src: String,
    pub dst: String,
}

/// Everything a launch needs. Built by the caller, validated at `spawn`, and carried as data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CageSpec {
    /// The folder that holds the model. Bound read only at `/model`.
    pub model_dir: PathBuf,
    /// The folder the child may write to. Bound read and write at `/scratch`.
    pub scratch_dir: PathBuf,
    pub device: Device,
    pub cpu_seconds: u64,
    /// Address space for the child. `None` means 75% of the free memory, read at spawn.
    pub memory_bytes: Option<u64>,
    /// Address space the child takes before its first thread, reserved out of the cap when the task count
    /// is sized. `CHILD_BASE_BYTES` unless the child imports less than the converter does.
    pub base_bytes: u64,
    pub wall_seconds: u64,
    /// The tasks the child may start, as requested. The launch may give it fewer when memory is short.
    pub nproc: u64,
    /// The most the scratch folder may hold, in bytes. Defaults to `SCRATCH_CAP_BYTES` and may only
    /// be lowered: the ceiling is the production cap.
    pub scratch_cap_bytes: u64,
    /// Open file descriptors the child may hold.
    pub nofile: u64,
    /// The program and its arguments, as paths inside the child (for example `/bin/bash` and
    /// `/model/probe.sh`).
    pub entry: Vec<String>,
    /// Extra read-only mounts, such as the system tree and the Python libraries.
    pub mounts: Vec<Mount>,
    /// Folders the child may import from. Each is bound read only at the same path and named in
    /// PYTHONPATH. Checked against the disk and made canonical at launch (`pythonpath::resolve`).
    pub pythonpath: Vec<PathBuf>,
    /// A host folder, outside the scratch and model folders, that a coverage build binds read and write
    /// into the wall so the child's profile data has somewhere to land. A release build ignores it: the
    /// bind and the variable that names the file exist only under `cfg(coverage)`.
    pub profile_dir: Option<PathBuf>,
}

impl CageSpec {
    /// A spec with the defaults: the graphics card requested, the standard limits, and no memory
    /// override.
    pub fn new(
        model_dir: impl Into<PathBuf>,
        scratch_dir: impl Into<PathBuf>,
        entry: Vec<String>,
    ) -> Self {
        CageSpec {
            model_dir: model_dir.into(),
            scratch_dir: scratch_dir.into(),
            device: Device::default(),
            cpu_seconds: cpu_backstop_for_wall(DEFAULT_WALL_SECONDS),
            memory_bytes: None,
            base_bytes: CHILD_BASE_BYTES,
            wall_seconds: DEFAULT_WALL_SECONDS,
            nproc: host_task_limit(),
            scratch_cap_bytes: SCRATCH_CAP_BYTES,
            nofile: DEFAULT_NOFILE,
            entry,
            mounts: Vec::new(),
            pythonpath: Vec::new(),
            profile_dir: None,
        }
    }

    /// Checks the spec at the boundary. Returns the reason in words for a log, never for the person.
    pub fn validate(&self) -> Result<(), String> {
        check_path(&self.model_dir, "model folder")?;
        check_path(&self.scratch_dir, "scratch folder")?;
        if self.entry.is_empty() {
            return Err("the entry command is empty".into());
        }
        for part in &self.entry {
            if part.is_empty() || part.contains('\0') {
                return Err(format!("the entry command has an invalid part: {part:?}"));
            }
        }
        if !is_inside_absolute(&self.entry[0]) {
            return Err(format!(
                "the entry program {:?} is not an absolute path inside the child",
                self.entry[0]
            ));
        }
        for mount in &self.mounts {
            check_inside_path(&mount.dst, "mount destination")?;
            match mount.kind {
                MountKind::RoBind => check_inside_path(&mount.src, "mount source")?,
                MountKind::RoBindFile => {
                    check_inside_path(&mount.src, "mount source")?;
                    check_model_file(&mount.dst)?;
                }
                MountKind::Symlink => check_link_target(&mount.src)?,
            }
            let owned_by_launcher = mount.dst == "/model"
                || mount.dst == "/scratch"
                || mount.dst.starts_with("/model/")
                || mount.dst.starts_with("/scratch/");
            if owned_by_launcher && mount.kind != MountKind::RoBindFile {
                return Err(format!(
                    "the mount {:?} would replace a folder the launcher owns",
                    mount.dst
                ));
            }
        }
        if self.cpu_seconds == 0 {
            return Err("cpu_seconds must be at least 1".into());
        }
        if self.wall_seconds == 0 || self.wall_seconds > MAX_WALL_SECONDS {
            return Err(format!(
                "wall_seconds must be between 1 and {MAX_WALL_SECONDS}"
            ));
        }
        if self.nproc == 0 || self.nproc > MAX_NPROC {
            return Err(format!("nproc must be between 1 and {MAX_NPROC}"));
        }
        if self.scratch_cap_bytes == 0 || self.scratch_cap_bytes > SCRATCH_CAP_BYTES {
            return Err(format!(
                "scratch_cap_bytes must be between 1 and {SCRATCH_CAP_BYTES}"
            ));
        }
        if self.nofile == 0 || self.nofile > MAX_NOFILE {
            return Err(format!("nofile must be between 1 and {MAX_NOFILE}"));
        }
        if self.memory_bytes == Some(0) {
            return Err("memory_bytes must be at least 1 when it is given".into());
        }
        if self.base_bytes == 0 {
            return Err("base_bytes must be at least 1".into());
        }
        if let Some(profile) = &self.profile_dir {
            check_path(profile, "profile folder")?;
            let nested =
                |a: &std::path::Path, b: &std::path::Path| a.starts_with(b) || b.starts_with(a);
            if nested(profile, &self.scratch_dir) || nested(profile, &self.model_dir) {
                return Err(format!(
                    "the profile folder {:?} overlaps the scratch or model folder",
                    profile.to_string_lossy()
                ));
            }
        }
        pythonpath::check_entries(&self.pythonpath)
    }
}

/// The spec as a launch will see it: `pythonpath` checked against the disk and made canonical. Used by
/// `spawn_with` and by `cage_plan`, so the plan shows exactly what a launch would bind.
pub fn with_resolved_pythonpath(spec: &CageSpec) -> Result<CageSpec, String> {
    let pythonpath = pythonpath::resolve(&spec.pythonpath, &spec.model_dir, &spec.scratch_dir)?;
    Ok(CageSpec {
        pythonpath,
        ..spec.clone()
    })
}

fn check_path(path: &std::path::Path, label: &str) -> Result<(), String> {
    let text = path.to_string_lossy();
    if !path.is_absolute() {
        return Err(format!("the {label} {text:?} is not an absolute path"));
    }
    if text.contains('\0') || text.contains("..") {
        return Err(format!("the {label} {text:?} contains an unsafe part"));
    }
    Ok(())
}

/// A symlink target is text stored in the link, so it may be relative to the link's folder, as the
/// Hugging Face cache layout uses. It must still be free of NUL bytes and parent references.
fn check_link_target(text: &str) -> Result<(), String> {
    if text.is_empty() || text.contains('\0') || text.split('/').any(|part| part == "..") {
        return Err(format!("the symlink target {text:?} is not a clean path"));
    }
    Ok(())
}

/// A single-file mount must name one file directly inside `/model`. Nothing deeper and no folder itself,
/// so a file mount can never replace the model folder or a folder under it.
fn check_model_file(dst: &str) -> Result<(), String> {
    let name = dst.strip_prefix("/model/").unwrap_or("");
    if name.is_empty() || name == "." || name.contains('/') || name.contains('\0') {
        return Err(format!(
            "the model file mount {dst:?} must name one file directly inside the model folder"
        ));
    }
    Ok(())
}

/// A path inside the child: `/x` everywhere, and on Windows also a path on a drive, because the Windows
/// wall shows the child the real folders.
fn is_inside_absolute(text: &str) -> bool {
    text.starts_with('/') || (cfg!(windows) && windows::is_drive_absolute(text))
}

fn check_inside_path(text: &str, label: &str) -> Result<(), String> {
    let parent_part = |part: &str| part == "..";
    let has_parent = if cfg!(windows) {
        text.split(['/', '\\']).any(parent_part)
    } else {
        text.split('/').any(parent_part)
    };
    if !is_inside_absolute(text) || text.contains('\0') || has_parent {
        return Err(format!("the {label} {text:?} is not a clean absolute path"));
    }
    Ok(())
}

/// Why the launcher will not run the child. `reason` is the plain sentence the person sees; `detail`
/// is for the log and may name the mechanism.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CageRefusal {
    pub reason: &'static str,
    pub detail: String,
}

impl CageRefusal {
    pub fn new(reason: &'static str, detail: impl Into<String>) -> Self {
        CageRefusal {
            reason,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for CageRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.reason, self.detail)
    }
}

impl std::error::Error for CageRefusal {}

/// Whether the platform can prove the graphics card is isolated for this model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuIsolation {
    /// Proven: the child may see exactly these device nodes and no others.
    Proven { nodes: Vec<PathBuf> },
    /// Not proven: the launcher falls back to the processor. The string is for the log.
    NotProven { detail: &'static str },
}

/// What a backend is told to start with, after the launcher has made its decisions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Launch {
    pub device: Device,
    pub gpu_nodes: Vec<PathBuf>,
    pub memory_bytes: u64,
    /// The free RAM read at spawn, or None when it could not be read. It is kept so a child that dies
    /// leaves a record of the memory it had to work with.
    pub available_bytes: Option<u64>,
    /// The task limit the child's scope is made with: the request, or fewer when memory is short.
    pub tasks: u64,
    pub notice: Option<String>,
}

/// One platform's wall. Implementations decide whether the wall is present and start the child inside it.
pub trait Backend {
    /// A short name for logs, such as `linux-bubblewrap`.
    fn name(&self) -> &'static str;
    /// Confirms the wall works on this machine right now. A failure is a refusal, with no child made.
    fn check_wall(&self) -> Result<(), CageRefusal>;
    /// Whether the graphics card can be isolated for this spec on this machine.
    fn gpu_isolation(&self, spec: &CageSpec) -> GpuIsolation;
    /// Whether the child's tasks are sized to the memory it is given. On Linux every thread reserves its
    /// stack out of the address space, so a small cap means fewer tasks. Windows counts processes, which
    /// reserve nothing the cap measures, so its limit is fixed and the sizing would only mislead.
    fn sizes_tasks_by_memory(&self) -> bool {
        true
    }
    /// Starts the child inside the wall. Only called after `check_wall` has passed.
    fn launch(&self, spec: &CageSpec, launch: &Launch) -> Result<CageChild, CageRefusal>;
}

/// 75% of free memory, computed in 128 bit so the multiply cannot overflow.
pub fn memory_limit_from_free(free: u64) -> u64 {
    ((u128::from(free) * 3) / 4) as u64
}

fn resolve_memory(requested: Option<u64>, free: Option<u64>) -> Result<u64, CageRefusal> {
    match requested {
        Some(bytes) => Ok(bytes),
        None => match free {
            Some(free) => Ok(memory_limit_from_free(free)),
            None => Err(CageRefusal::new(
                REASON_MEMORY_UNKNOWN,
                "free memory could not be read from the operating system at spawn",
            )),
        },
    }
}

/// The launcher's decisions, with the backend passed in. Pure apart from the calls to the backend,
/// so the refusal and the GPU rules are tested without starting anything.
pub fn spawn_with(
    backend: &dyn Backend,
    spec: &CageSpec,
    free_ram: impl FnOnce() -> Option<u64>,
) -> Result<CageChild, CageRefusal> {
    spec.validate()
        .map_err(|detail| CageRefusal::new(REASON_SPEC_INVALID, detail))?;
    let resolved = with_resolved_pythonpath(spec)
        .map_err(|detail| CageRefusal::new(REASON_SPEC_INVALID, detail))?;
    let spec = &resolved;
    backend.check_wall()?;
    let available_bytes = free_ram();
    let memory_bytes = resolve_memory(spec.memory_bytes, available_bytes)?;
    let plan = if backend.sizes_tasks_by_memory() {
        plan_tasks(spec.nproc, memory_bytes, spec.base_bytes)?
    } else {
        TaskPlan {
            tasks: spec.nproc,
            notice: None,
        }
    };
    let (device, gpu_nodes, gpu_notice) = match spec.device {
        Device::Cpu => (Device::Cpu, Vec::new(), None),
        Device::Gpu => match backend.gpu_isolation(spec) {
            GpuIsolation::Proven { nodes } => (Device::Gpu, nodes, None),
            GpuIsolation::NotProven { .. } => (Device::Cpu, Vec::new(), Some(REASON_GPU_FALLBACK)),
        },
    };
    let notice = match (gpu_notice, plan.notice) {
        (Some(gpu), Some(tasks)) => Some(format!("{gpu} {tasks}")),
        (Some(gpu), None) => Some(gpu.to_string()),
        (None, tasks) => tasks,
    };
    backend.launch(
        spec,
        &Launch {
            device,
            gpu_nodes,
            memory_bytes,
            available_bytes,
            tasks: plan.tasks,
            notice,
        },
    )
}

/// Every check a launch makes of the spec itself, without starting anything: the shape, the `pythonpath` folders
/// and, on Windows, the folders the wall would be granted. A readiness check calls it with the spec it means to
/// launch, so a spec the launcher would refuse is found before a person is told research mode is ready.
pub fn check_launch(spec: &CageSpec) -> Result<(), CageRefusal> {
    let invalid = |detail| CageRefusal::new(REASON_SPEC_INVALID, detail);
    spec.validate().map_err(invalid)?;
    let resolved = with_resolved_pythonpath(spec).map_err(invalid)?;
    if cfg!(windows) {
        let profile = std::env::var("USERPROFILE")
            .ok()
            .map(|path| windows::plain_path(&path));
        windows::check_spec(&resolved, profile.as_deref()).map_err(invalid)?;
    }
    Ok(())
}

/// The launcher for this platform, chosen at compile time.
pub fn platform_backend() -> Box<dyn Backend> {
    #[cfg(target_os = "linux")]
    {
        Box::new(linux::LinuxBubblewrap)
    }
    #[cfg(target_os = "windows")]
    {
        Box::new(windows::WindowsAppContainer)
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(stubs::MacosStub)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        Box::new(stubs::UnknownPlatform)
    }
}

/// Starts the child for this platform, or refuses with a plain sentence. The only public way to run
/// a model's code from this crate.
pub fn spawn(spec: &CageSpec) -> Result<CageChild, CageRefusal> {
    let backend = platform_backend();
    spawn_with(backend.as_ref(), spec, limits::free_ram_bytes)
}

/// A running child inside the wall. `stdin` and `stdout` are the pipe to the research child; the
/// rest is process control. The wall deadline is enforced by a watchdog that kills the whole session
/// when it passes, and the child is killed if this handle is dropped while it still runs.
pub struct CageChild {
    pub stdin: std::sync::Mutex<std::process::ChildStdin>,
    pub stdout: std::sync::Mutex<std::process::ChildStdout>,
    /// A plain sentence the caller may show, such as the graphics card fallback or fewer tasks than asked
    /// for. None when nothing needs saying.
    pub notice: Option<String>,
    /// The free RAM read when the child was started, or None when it could not be read.
    pub available_bytes: Option<u64>,
    /// The address-space cap the child was started with, in bytes.
    pub address_space_bytes: u64,
    pub(crate) inner: Inner,
}

/// The parent's grip on a running child: the Linux one, built on a process group and a scope, or the
/// Windows one, built on a job. The two make the same promises.
pub(crate) enum Inner {
    #[cfg_attr(windows, allow(dead_code))]
    Posix(supervise::Supervised),
    #[cfg(windows)]
    Windows(windows::WinSupervised),
}

macro_rules! on_inner {
    ($self:expr, $name:ident => $call:expr) => {
        match $self {
            Inner::Posix($name) => $call,
            #[cfg(windows)]
            Inner::Windows($name) => $call,
        }
    };
}

impl Inner {
    fn pid(&self) -> u32 {
        on_inner!(self, held => held.pid())
    }
    fn kill(&self) -> io::Result<()> {
        on_inner!(self, held => held.kill())
    }
    fn wait(&self) -> io::Result<ExitStatus> {
        on_inner!(self, held => held.wait())
    }
    fn timed_out(&self) -> bool {
        on_inner!(self, held => held.timed_out())
    }
    fn stop_cause(&self) -> Option<supervise::StopCause> {
        on_inner!(self, held => held.stop_cause())
    }
    fn stderr_tail(&self) -> String {
        on_inner!(self, held => held.stderr_tail())
    }
    fn stderr_dropped(&self) -> u64 {
        on_inner!(self, held => held.stderr_dropped())
    }
}

impl CageChild {
    /// The process id of the wall, which is also the session id.
    pub fn pid(&self) -> u32 {
        self.inner.pid()
    }

    /// Kills the child and everything it started. Safe to call after the child has exited.
    pub fn kill(&self) -> io::Result<()> {
        self.inner.kill()
    }

    /// Waits for the child to exit and returns its status. Returns an error when the watchdog could
    /// not stop the child at the wall deadline, so the failure is never reported as a clean exit.
    pub fn wait(&self) -> io::Result<ExitStatus> {
        self.inner.wait()
    }

    /// True when the watchdog stopped the child because the wall deadline passed.
    pub fn timed_out(&self) -> bool {
        self.inner.timed_out()
    }

    /// Why the watchdog stopped the child over its scratch space, or None. The reason is the plain
    /// sentence the person sees; the detail is for the log.
    pub fn stop_cause(&self) -> Option<supervise::StopCause> {
        self.inner.stop_cause()
    }

    /// The last part of the child's error output, for the log. Bounded.
    pub fn stderr_tail(&self) -> String {
        self.inner.stderr_tail()
    }

    pub fn stderr_dropped(&self) -> u64 {
        self.inner.stderr_dropped()
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::path::Path;

    #[test]
    fn the_default_processor_backstop_follows_the_wall_and_is_not_a_day() {
        let spec = CageSpec::new("/m", "/s", vec!["/bin/true".into()]);
        assert_eq!(spec.wall_seconds, DEFAULT_WALL_SECONDS);
        assert_eq!(
            spec.cpu_seconds,
            cpu_backstop_for_wall(DEFAULT_WALL_SECONDS)
        );
        assert!(spec.cpu_seconds >= DEFAULT_WALL_SECONDS + CPU_BACKSTOP_MARGIN_SECONDS);
    }

    #[test]
    fn the_backstop_scales_by_cores_and_adds_the_margin() {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get() as u64);
        assert_eq!(
            cpu_backstop_for_wall(100),
            100 * cores + CPU_BACKSTOP_MARGIN_SECONDS
        );
        assert_eq!(cpu_backstop_for_wall(u64::MAX), u64::MAX);
    }

    /// A backend that reports its wall as missing and counts every attempt to launch.
    struct Unavailable {
        launches: Cell<u32>,
    }

    impl Backend for Unavailable {
        fn name(&self) -> &'static str {
            "test-unavailable"
        }
        fn check_wall(&self) -> Result<(), CageRefusal> {
            Err(CageRefusal::new(
                REASON_MISSING_TOOL,
                "test backend has no wall",
            ))
        }
        fn gpu_isolation(&self, _: &CageSpec) -> GpuIsolation {
            GpuIsolation::NotProven { detail: "test" }
        }
        fn launch(&self, _: &CageSpec, _: &Launch) -> Result<CageChild, CageRefusal> {
            self.launches.set(self.launches.get() + 1);
            Err(CageRefusal::new(
                REASON_START_FAILED,
                "launch must not run without a wall",
            ))
        }
    }

    /// A backend that passes the wall and records what it was asked to launch, without starting a
    /// process. The launch always refuses, so the recorded values are the only effect.
    struct Recording {
        seen: std::cell::RefCell<Option<Launch>>,
        gpu: GpuIsolation,
    }

    impl Backend for Recording {
        fn name(&self) -> &'static str {
            "test-recording"
        }
        fn check_wall(&self) -> Result<(), CageRefusal> {
            Ok(())
        }
        fn gpu_isolation(&self, _: &CageSpec) -> GpuIsolation {
            self.gpu.clone()
        }
        fn launch(&self, _: &CageSpec, launch: &Launch) -> Result<CageChild, CageRefusal> {
            *self.seen.borrow_mut() = Some(launch.clone());
            Err(CageRefusal::new(
                REASON_START_FAILED,
                "recording backend does not start children",
            ))
        }
    }

    /// The host folder the fixtures live under, absolute on the platform running the tests. The
    /// child's own paths (`/model`, `/bin`) are Linux paths on every platform, so only this changes.
    #[cfg(unix)]
    const HOST_ROOT: &str = "/tmp";
    #[cfg(windows)]
    const HOST_ROOT: &str = r"C:\tmp";

    /// A small child for the launcher's decisions: a base the test memory figures can hold, and a task
    /// request that fits in them, so only the test that is about tasks sees a reduced count.
    fn spec() -> CageSpec {
        let mut spec = CageSpec::new(
            Path::new(HOST_ROOT).join("cage-test-model"),
            Path::new(HOST_ROOT).join("cage-test-scratch"),
            vec!["/model/probe.sh".into()],
        );
        spec.base_bytes = 1 << 20;
        spec.nproc = 64;
        spec
    }

    fn recording(gpu: GpuIsolation) -> Recording {
        Recording {
            seen: std::cell::RefCell::new(None),
            gpu,
        }
    }

    #[test]
    fn test_spawn_refuses_when_no_wall_is_available() {
        let backend = Unavailable {
            launches: Cell::new(0),
        };
        let refusal = spawn_with(&backend, &spec(), || Some(1 << 30))
            .err()
            .expect("must refuse");
        assert_eq!(refusal.reason, REASON_MISSING_TOOL);
        assert!(!refusal.reason.is_empty());
        assert_eq!(
            backend.launches.get(),
            0,
            "no child may be started without a wall"
        );
    }

    #[test]
    fn test_memory_limit_is_75_percent_of_free_ram_at_spawn() {
        let backend = recording(GpuIsolation::NotProven { detail: "test" });
        let free: u64 = 13_000_000_001;
        let _ = spawn_with(&backend, &spec(), || Some(free));
        let seen = backend.seen.borrow().clone().expect("launch was reached");
        assert_eq!(seen.memory_bytes, free * 3 / 4);
        assert_eq!(memory_limit_from_free(8 << 30), 6 << 30);
        assert_eq!(
            memory_limit_from_free(u64::MAX),
            (u128::from(u64::MAX) * 3 / 4) as u64
        );
    }

    #[test]
    fn test_memory_limit_refuses_when_free_ram_is_unknown_and_no_override_given() {
        let backend = recording(GpuIsolation::NotProven { detail: "test" });
        let refusal = spawn_with(&backend, &spec(), || None)
            .err()
            .expect("must refuse");
        assert_eq!(refusal.reason, REASON_MEMORY_UNKNOWN);
        assert!(
            backend.seen.borrow().is_none(),
            "launch must not run without a memory cap"
        );
    }

    /// An explicit cap is applied as given, so the free RAM figure never changes it. The figure is still read
    /// once at spawn and recorded, because a child that dies needs the memory it had to report.
    #[test]
    fn test_explicit_memory_override_keeps_the_cap_and_records_free_ram() {
        let backend = recording(GpuIsolation::NotProven { detail: "test" });
        let mut s = spec();
        s.memory_bytes = Some(1 << 30);
        let _ = spawn_with(&backend, &s, || Some(4 << 30));
        let seen = backend
            .seen
            .borrow()
            .clone()
            .expect("a launch was asked for");
        assert_eq!(seen.memory_bytes, 1 << 30);
        assert_eq!(seen.available_bytes, Some(4 << 30));
    }

    #[test]
    fn test_free_ram_unknown_is_recorded_as_unknown_when_the_cap_is_given() {
        let backend = recording(GpuIsolation::NotProven { detail: "test" });
        let mut s = spec();
        s.memory_bytes = Some(1 << 30);
        let _ = spawn_with(&backend, &s, || None);
        let seen = backend
            .seen
            .borrow()
            .clone()
            .expect("a launch was asked for");
        assert_eq!(seen.memory_bytes, 1 << 30);
        assert_eq!(seen.available_bytes, None);
    }

    #[test]
    fn test_gpu_is_the_default_device_request() {
        assert_eq!(spec().device, Device::Gpu);
        assert_eq!(Device::default(), Device::Gpu);
    }

    #[test]
    fn test_gpu_never_opened_without_isolation() {
        let backend = recording(GpuIsolation::NotProven { detail: "no proof" });
        let _ = spawn_with(&backend, &spec(), || Some(1 << 30));
        let seen = backend.seen.borrow().clone().expect("launch was reached");
        assert_eq!(seen.device, Device::Cpu);
        assert!(seen.gpu_nodes.is_empty());
        assert_eq!(seen.notice.as_deref(), Some(REASON_GPU_FALLBACK));
    }

    #[test]
    fn tasks_that_fit_reserves_the_base_and_the_arenas_before_any_thread() {
        let reserved = CHILD_BASE_BYTES + MALLOC_ARENAS * ARENA_RESERVE_BYTES;
        let room = |threads: u64| reserved + threads * THREAD_STACK_BYTES;
        assert_eq!(tasks_that_fit(10_000, room(100), CHILD_BASE_BYTES), 100);
        assert_eq!(
            tasks_that_fit(10_000, room(100) + THREAD_STACK_BYTES - 1, CHILD_BASE_BYTES),
            100,
            "a part of a thread's stack is not a thread"
        );
        assert_eq!(tasks_that_fit(10_000, 0, CHILD_BASE_BYTES), 0);
        assert_eq!(
            tasks_that_fit(50, room(100), CHILD_BASE_BYTES),
            50,
            "the request is the ceiling"
        );
    }

    #[test]
    fn plan_tasks_keeps_the_request_when_the_memory_is_plenty() {
        let plan = plan_tasks(512, 20 << 30, CHILD_BASE_BYTES).expect("plenty of memory");
        assert_eq!(
            plan,
            TaskPlan {
                tasks: 512,
                notice: None
            }
        );
    }

    #[test]
    fn plan_tasks_runs_fewer_tasks_on_a_low_memory_machine_and_says_so_in_plain_words() {
        // 6 GiB of address space leaves exactly 480 stacks of 4 MiB after the base and two arenas.
        let plan = plan_tasks(512, 6 << 30, CHILD_BASE_BYTES).expect("enough for the minimum");
        assert_eq!(plan.tasks, 480);
        assert_eq!(
            plan.notice.as_deref(),
            Some("This computer has too little free memory to run all 512 tasks at once, so it's running 480.")
        );
    }

    #[test]
    fn plan_tasks_refuses_when_the_minimum_does_not_fit_and_names_the_reason() {
        let refusal = plan_tasks(512, (4 << 30) + (100 << 20), CHILD_BASE_BYTES)
            .expect_err("the base alone takes the cap");
        assert_eq!(refusal.reason, REASON_MEMORY_SHORT);
        assert!(
            refusal
                .detail
                .contains("holds 0 tasks, below the minimum of 8"),
            "{}",
            refusal.detail
        );
    }

    #[test]
    fn plan_tasks_accepts_exactly_the_minimum_and_refuses_one_byte_less() {
        let at_minimum =
            CHILD_BASE_BYTES + MALLOC_ARENAS * ARENA_RESERVE_BYTES + MIN_TASKS * THREAD_STACK_BYTES;
        let plan = plan_tasks(512, at_minimum, CHILD_BASE_BYTES).expect("the minimum fits");
        assert_eq!(plan.tasks, MIN_TASKS);
        assert!(plan_tasks(512, at_minimum - 1, CHILD_BASE_BYTES).is_err());
    }

    #[test]
    fn plan_tasks_never_asks_for_more_than_a_small_request_needs() {
        let room_for_three =
            (1 << 20) + MALLOC_ARENAS * ARENA_RESERVE_BYTES + 3 * THREAD_STACK_BYTES;
        let plan = plan_tasks(3, room_for_three, 1 << 20).expect("three tasks fit");
        assert_eq!(
            plan,
            TaskPlan {
                tasks: 3,
                notice: None
            }
        );
        assert!(
            plan_tasks(3, 1 << 20, 1 << 20).is_err(),
            "no room for the three minimum"
        );
    }

    #[test]
    fn a_low_memory_launch_is_started_with_the_reduced_count_and_the_notice() {
        let backend = recording(GpuIsolation::NotProven { detail: "test" });
        let mut s = spec();
        s.base_bytes = CHILD_BASE_BYTES;
        s.nproc = 512;
        s.device = Device::Cpu;
        let _ = spawn_with(&backend, &s, || Some(8 << 30));
        let seen = backend.seen.borrow().clone().expect("launch was reached");
        assert_eq!(seen.tasks, 480);
        assert_eq!(
            seen.notice.as_deref(),
            Some("This computer has too little free memory to run all 512 tasks at once, so it's running 480.")
        );
    }

    #[test]
    fn a_normal_memory_launch_keeps_the_request_and_says_nothing() {
        let backend = recording(GpuIsolation::NotProven { detail: "test" });
        let mut s = spec();
        s.base_bytes = CHILD_BASE_BYTES;
        s.nproc = 512;
        s.device = Device::Cpu;
        let _ = spawn_with(&backend, &s, || Some(32 << 30));
        let seen = backend.seen.borrow().clone().expect("launch was reached");
        assert_eq!(seen.tasks, 512);
        assert_eq!(seen.notice, None);
    }

    #[test]
    fn a_launch_with_too_little_memory_for_the_minimum_is_refused_before_any_start() {
        let backend = recording(GpuIsolation::NotProven { detail: "test" });
        let mut s = spec();
        s.base_bytes = CHILD_BASE_BYTES;
        s.device = Device::Cpu;
        let refusal = spawn_with(&backend, &s, || Some(4 << 30))
            .err()
            .expect("must refuse");
        assert_eq!(refusal.reason, REASON_MEMORY_SHORT);
        assert!(
            backend.seen.borrow().is_none(),
            "nothing may start below the minimum"
        );
    }

    #[test]
    fn a_reduced_count_and_the_graphics_fallback_are_both_stated() {
        let backend = recording(GpuIsolation::NotProven { detail: "no proof" });
        let mut s = spec();
        s.base_bytes = CHILD_BASE_BYTES;
        s.nproc = 512;
        let _ = spawn_with(&backend, &s, || Some(8 << 30));
        let seen = backend.seen.borrow().clone().expect("launch was reached");
        let notice = seen.notice.expect("both notices are stated");
        assert!(notice.starts_with(REASON_GPU_FALLBACK), "{notice}");
        assert!(notice.ends_with("so it's running 480."), "{notice}");
    }

    #[test]
    fn test_gpu_nodes_are_passed_only_when_proven() {
        let nodes = vec![PathBuf::from("/dev/nvidia0")];
        let backend = recording(GpuIsolation::Proven {
            nodes: nodes.clone(),
        });
        let _ = spawn_with(&backend, &spec(), || Some(1 << 30));
        let seen = backend.seen.borrow().clone().expect("launch was reached");
        assert_eq!(seen.device, Device::Gpu);
        assert_eq!(seen.gpu_nodes, nodes);
        assert_eq!(seen.notice, None);
    }

    #[test]
    fn test_cpu_request_never_consults_the_gpu_check() {
        struct NoGpuCheck;
        impl Backend for NoGpuCheck {
            fn name(&self) -> &'static str {
                "no-gpu-check"
            }
            fn check_wall(&self) -> Result<(), CageRefusal> {
                Ok(())
            }
            fn gpu_isolation(&self, _: &CageSpec) -> GpuIsolation {
                panic!("a CPU request must not ask about the graphics card")
            }
            fn launch(&self, _: &CageSpec, launch: &Launch) -> Result<CageChild, CageRefusal> {
                assert_eq!(launch.device, Device::Cpu);
                Err(CageRefusal::new(
                    REASON_START_FAILED,
                    "no child in this test",
                ))
            }
        }
        let mut s = spec();
        s.device = Device::Cpu;
        let _ = spawn_with(&NoGpuCheck, &s, || Some(1 << 30));
    }

    #[cfg(unix)]
    #[test]
    fn a_pythonpath_inside_the_model_folder_refuses_before_the_wall_is_checked() {
        let backend = Unavailable {
            launches: Cell::new(0),
        };
        let mut s = CageSpec::new("/", "/", vec!["/model/probe.sh".into()]);
        s.pythonpath = vec![PathBuf::from("/usr")];
        let refusal = spawn_with(&backend, &s, || Some(1 << 30))
            .err()
            .expect("must refuse");
        assert_eq!(refusal.reason, REASON_SPEC_INVALID);
        assert!(
            refusal.detail.contains("inside the model folder"),
            "{}",
            refusal.detail
        );
        assert_eq!(backend.launches.get(), 0);
    }

    #[test]
    fn test_invalid_spec_refuses_before_the_wall_is_checked() {
        let backend = Unavailable {
            launches: Cell::new(0),
        };
        let mut s = spec();
        s.entry.clear();
        let refusal = spawn_with(&backend, &s, || Some(1 << 30))
            .err()
            .expect("must refuse");
        assert_eq!(refusal.reason, REASON_SPEC_INVALID);
        assert!(refusal.detail.contains("entry"));
    }

    #[test]
    fn the_profile_folder_must_be_clean_and_apart_from_scratch_and_model() {
        let mut s = spec();
        s.profile_dir = Some(Path::new(HOST_ROOT).join("results").join("run"));
        assert!(s.validate().is_ok());
        for bad in [
            PathBuf::from("relative/profile"),
            Path::new(HOST_ROOT).join("../etc"),
            s.scratch_dir.join("profile"),
            s.scratch_dir.clone(),
            s.model_dir.join("profile"),
            s.model_dir.clone(),
            PathBuf::from(HOST_ROOT),
        ] {
            let mut t = s.clone();
            t.profile_dir = Some(bad.clone());
            assert!(t.validate().is_err(), "{bad:?} must be refused");
        }
    }

    type BadSpec = (fn(&mut CageSpec), &'static str);

    #[test]
    fn each_bad_limit_and_entry_is_refused_with_its_own_reason() {
        let cases: Vec<BadSpec> = vec![
            (|s| s.entry = vec![String::new()], "invalid part"),
            (|s| s.cpu_seconds = 0, "cpu_seconds must be at least 1"),
            (|s| s.wall_seconds = 0, "wall_seconds must be between 1 and"),
            (|s| s.nproc = 0, "nproc must be between 1 and"),
            (
                |s| s.scratch_cap_bytes = 0,
                "scratch_cap_bytes must be between 1 and",
            ),
            (|s| s.nofile = 0, "nofile must be between 1 and"),
            (
                |s| s.memory_bytes = Some(0),
                "memory_bytes must be at least 1",
            ),
            (|s| s.base_bytes = 0, "base_bytes must be at least 1"),
            (
                |s| {
                    s.mounts.push(Mount {
                        kind: MountKind::RoBind,
                        src: "/usr".into(),
                        dst: "/model".into(),
                    })
                },
                "would replace a folder the launcher owns",
            ),
        ];
        for (mutate, reason) in cases {
            let mut s = spec();
            mutate(&mut s);
            let Err(err) = s.validate() else {
                panic!("{reason} was accepted");
            };
            assert!(err.contains(reason), "gave {err:?}, wanted {reason:?}");
        }
    }

    #[test]
    fn a_refusal_reads_as_its_reason_then_its_detail() {
        let refusal = CageRefusal::new("the wall could not start", "bwrap is missing");
        assert_eq!(
            refusal.to_string(),
            "the wall could not start (bwrap is missing)"
        );
    }

    #[test]
    fn spec_validation_rejects_relative_and_reserved_paths() {
        let mut s = spec();
        s.model_dir = PathBuf::from("relative/model");
        assert!(s.validate().is_err());
        let mut s = spec();
        s.scratch_dir = Path::new(HOST_ROOT).join("../etc");
        assert!(s.validate().is_err());
        let mut s = spec();
        s.entry = vec!["probe.sh".into()];
        assert!(s.validate().is_err());
        let mut s = spec();
        s.mounts = vec![Mount {
            kind: MountKind::RoBind,
            src: "/usr".into(),
            dst: "/model/x".into(),
        }];
        assert!(s.validate().is_err());
        let mut s = spec();
        s.nproc = MAX_NPROC + 1;
        assert!(s.validate().is_err());
        assert!(spec().validate().is_ok());
    }

    #[test]
    fn the_task_limit_is_the_floor_plus_a_share_per_core_up_to_the_ceiling() {
        assert_eq!(task_limit_for_cores(0), TASK_FLOOR);
        assert_eq!(task_limit_for_cores(1), TASK_FLOOR + TASKS_PER_CORE);
        assert_eq!(task_limit_for_cores(16), TASK_FLOOR + 16 * TASKS_PER_CORE);
        assert_eq!(task_limit_for_cores(u64::MAX), MAX_NPROC);
    }

    #[test]
    fn the_task_limit_stays_in_bounds_and_never_shrinks_as_cores_grow() {
        let mut previous = 0;
        for cores in 0..=1024 {
            let limit = task_limit_for_cores(cores);
            assert!(
                (TASK_FLOOR..=MAX_NPROC).contains(&limit),
                "{cores} cores gave {limit}"
            );
            assert!(limit >= previous, "the limit shrank at {cores} cores");
            previous = limit;
        }
    }

    #[test]
    fn the_host_task_limit_is_sized_from_the_cores_this_process_may_use() {
        assert!(host_cores() >= 1);
        assert_eq!(host_task_limit(), task_limit_for_cores(host_cores()));
        assert_eq!(
            CageSpec::new("/m", "/s", vec!["/x".into()]).nproc,
            host_task_limit()
        );
    }

    /// Host mount sources are checked against Unix-rooted paths until a Windows wall sets its own
    /// rules, so this case runs on Unix only.
    #[cfg(unix)]
    #[test]
    fn a_model_file_mount_names_one_file_directly_inside_the_model_folder() {
        let file = |dst: &str| Mount {
            kind: MountKind::RoBindFile,
            src: "/cache/blobs/abc".into(),
            dst: dst.into(),
        };
        for good in ["/model/model.bin", "/model/.hidden.bin", "/model/a..b.bin"] {
            let mut s = spec();
            s.mounts = vec![file(good)];
            assert!(
                s.validate().is_ok(),
                "{good} names one file and must be accepted"
            );
        }
        for bad in [
            "/model",
            "/model/",
            "/model/.",
            "/model/sub/model.bin",
            "/model/..",
            "/scratch/model.bin",
            "/usr/model.bin",
            "relative/model.bin",
        ] {
            let mut s = spec();
            s.mounts = vec![file(bad)];
            assert!(
                s.validate().is_err(),
                "{bad} must be refused as a file mount"
            );
        }
    }

    #[test]
    fn a_model_file_mount_refuses_a_source_that_climbs_out() {
        let mut s = spec();
        s.mounts = vec![Mount {
            kind: MountKind::RoBindFile,
            src: "/cache/../etc/shadow".into(),
            dst: "/model/model.bin".into(),
        }];
        assert!(s.validate().is_err());
    }

    #[test]
    fn a_folder_mount_under_the_model_folder_is_still_refused() {
        let mut s = spec();
        s.mounts = vec![Mount {
            kind: MountKind::RoBind,
            src: "/cache/blobs".into(),
            dst: "/model/blobs".into(),
        }];
        assert!(s.validate().is_err());
    }

    #[test]
    fn a_symlink_mount_may_point_at_a_relative_target_but_not_climb_out() {
        let mut s = spec();
        s.mounts = vec![Mount {
            kind: MountKind::Symlink,
            src: "usr/bin".into(),
            dst: "/bin".into(),
        }];
        assert!(s.validate().is_ok());
        s.mounts = vec![Mount {
            kind: MountKind::Symlink,
            src: "../../etc".into(),
            dst: "/x".into(),
        }];
        assert!(s.validate().is_err());
        s.mounts = vec![Mount {
            kind: MountKind::RoBind,
            src: "usr/bin".into(),
            dst: "/bin".into(),
        }];
        assert!(s.validate().is_err(), "a bind source must be absolute");
    }

    #[test]
    fn refusal_sentences_carry_no_mechanism_words() {
        let banned = [
            "sandbox",
            "cage",
            "jail",
            "bubblewrap",
            "bwrap",
            "seccomp",
            "namespace",
            "container",
            "isolat",
            "appcontainer",
            "seatbelt",
            "landlock",
            "job object",
            "chroot",
            "gvisor",
        ];
        let sentences = [
            REASON_PLATFORM_NOT_YET,
            REASON_MISSING_TOOL,
            REASON_REINSTALL,
            REASON_NAMESPACES_OFF,
            REASON_MEMORY_UNKNOWN,
            REASON_SPEC_INVALID,
            REASON_START_FAILED,
            REASON_GPU_FALLBACK,
            REASON_SCRATCH_FULL,
            REASON_SCRATCH_UNREADABLE,
            REASON_TIME_LIMIT,
            REASON_MEMORY_SHORT,
            REASON_WINDOWS_SETUP,
            REASON_FOLDER_UNSAFE,
        ];
        for sentence in sentences {
            let lower = sentence.to_lowercase();
            for word in banned {
                assert!(
                    !lower.contains(word),
                    "{word:?} must not appear in {sentence:?}"
                );
            }
            assert!(
                !sentence.contains('-'),
                "no hyphens in person-facing text: {sentence:?}"
            );
        }
    }

    #[test]
    fn the_fallback_sentence_matches_the_contract_wording() {
        assert_eq!(
            REASON_GPU_FALLBACK,
            "The graphics card couldn't be kept apart from the rest of this computer, so the model \
             runs on the processor instead."
        );
        assert_eq!(
            REASON_PLATFORM_NOT_YET,
            "This model runs its own code, and it can't be opened on this kind of computer yet."
        );
    }

    #[test]
    fn test_unproven_platform_stub_refuses_without_running_pickle() {
        let macos = stubs::MacosStub;
        let refusal = spawn_with(&macos, &spec(), || Some(1 << 30))
            .err()
            .expect("must refuse");
        assert_eq!(refusal.reason, REASON_PLATFORM_NOT_YET);
    }

    #[test]
    fn mount_kind_names_round_trip() {
        assert_eq!(MountKind::from_name("ro-bind"), Some(MountKind::RoBind));
        assert_eq!(MountKind::from_name("symlink"), Some(MountKind::Symlink));
        assert_eq!(MountKind::from_name("tmpfs"), None);
        assert_eq!(MountKind::RoBind.flag(), "--ro-bind");
        assert!(Path::new(HOST_ROOT).is_absolute());
    }
}
