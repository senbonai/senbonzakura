// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The Windows wall: an AppContainer for the child and a job object for its whole tree.
//!
//! Built for Chinaza's review (plan row S19, operator ruling Q-760.9). It is the Windows half of the
//! guarantees the Linux wall gives, and where Windows cannot give one the gap is written down below
//! and in `limits.md`, never hidden.
//!
//! WHAT THE WALL HOLDS ON WINDOWS
//!
//! * No network. The child runs in an AppContainer with an empty capability list for the network, so
//!   Windows refuses every outbound connection, loopback included. Nothing here can grant one.
//! * Read only access to the model folder. The app writes one access entry for this run's own
//!   AppContainer, read and execute only, on the model folder, and removes it when the run ends.
//! * Write access to the scratch folder only. The same entry, with modify rights, on the scratch
//!   folder. Nothing else the child can reach is writable.
//! * No access to the person's files. An AppContainer is outside the person's own access rights: a
//!   file or folder the app has not named is refused whatever its owner or its permissions say.
//! * One job object for the whole tree. Every process the child starts is in it, the job kills the
//!   tree when the wall deadline passes, when the app calls `kill`, and when the handle is dropped
//!   (kill on close). It also caps the processes, the committed memory and the processor time, and
//!   it turns off the desktop, clipboard, display settings and global atoms for the tree.
//!
//! * One device, the null device. An AppContainer may not open it, and changing its access list needs
//!   administrator rights, so the launcher opens it and the child inherits that one handle. The child
//!   finds it in `SBZ_WALL_NULL`. Opening it by name is still refused.
//!
//! WHAT IT DOES NOT HOLD, STATED RATHER THAN HIDDEN
//!
//! * Only code that reads `SBZ_WALL_NULL` reaches the null device. Native code that opens `nul` by
//!   name is refused, and a process the child starts does not get the handle unless the child passes
//!   it on.
//! * The child sees the real path of the model and scratch folders. Linux shows it `/model` and
//!   `/scratch`; Windows has no mount namespace an unelevated app can use.
//! * The child can read the places Windows lets every AppContainer read: the Windows folder and the
//!   Program Files folders. Linux binds `/usr` read only, which is the same exposure.
//! * The app's own program files (its Python, its packages) are made readable to the wall by a named
//!   capability, not by this run's AppContainer, so the entry stays on those folders after the run.
//!   They are the app's own files, granted read and execute only, and nothing of the person's.
//! * The graphics card is never passed in. A run on Windows is on the processor, and the launcher says so.
//! * There is no limit on one file's size, no limit on open handles and no limit on threads. The
//!   scratch folder's total is measured four times a second, so a fast writer can pass the cap by
//!   what it writes in a quarter of a second before the kill. Linux stops the single file in the kernel.
//! * The memory limit is on committed memory, not address space.
//!
//! WHY NO NEW DEPENDENCY. Baseline section 5 makes each one a decision. The calls below are
//! declared by hand, as `hostmem.rs` does, and every layout a call depends on is pinned by a
//! compile time size check.
//!
//! THE PURE PART AND THE LIVE PART. The decisions (which folders to grant, the job's limits, the
//! child's environment, the command line, the paths to refuse) are plain functions and compile on every
//! platform, so the suite on Linux checks them. The calls into Windows are in `live`, which exists only
//! where there is a Windows, and its tests run on a real one.

use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::{CageRefusal, CageSpec, Launch, MountKind, REASON_FOLDER_UNSAFE, REASON_SPEC_INVALID};

/// The most processes the job lets the tree hold at once. Windows counts processes, not threads, so
/// this is not the Linux task limit: a Python measure host and its helpers need a handful.
pub const WINDOWS_PROCESS_LIMIT: u64 = 64;
/// The fewest processes the job is made with, so a tight task plan never leaves the child unable to
/// start its own helper.
pub const MIN_PROCESS_LIMIT: u64 = 4;
/// How often the watchdog measures the scratch folder. Shorter than Linux's second, because Windows
/// has no per file size limit and the total is the only check there is.
pub const WINDOWS_SCRATCH_TICK: Duration = Duration::from_millis(250);

/// The name of the capability the app's own program files are readable to. It is a named capability,
/// so it grants nothing by itself: only a folder that carries an entry for it is readable to the wall.
pub const RUNTIME_CAPABILITY: &str = "senbonzakura.research.wall.runtime.read";

/// The variable that tells the child the number of the null device handle it was given.
pub const NULL_HANDLE_VARIABLE: &str = "SBZ_WALL_NULL";

/// The text of the profile name every wall's AppContainer starts with.
pub const PROFILE_PREFIX: &str = "senbonzakura-wall-";

/// Every item here is used by the live part on Windows and by the tests everywhere, so on other
/// builds the compiler would call them dead.
macro_rules! live_or_test {
    ($($item:item)*) => { $( #[cfg_attr(not(any(windows, test)), allow(dead_code))] $item )* };
}

live_or_test! {
    /// Lower case path components, split on both separators, with the verbatim prefix dropped. Windows
    /// compares paths without regard to case, and a path may be written with either separator, so every
    /// comparison here goes through this.
    pub fn components(text: &str) -> Vec<String> {
        let trimmed = text
            .strip_prefix(r"\\?\")
            .or_else(|| text.strip_prefix(r"\\.\"))
            .unwrap_or(text);
        trimmed
            .split(['\\', '/'])
            .filter(|part| !part.is_empty())
            .map(str::to_lowercase)
            .collect()
    }

    /// True when `inner` is `outer` or below it.
    pub fn is_within(inner: &[String], outer: &[String]) -> bool {
        inner.len() >= outer.len() && inner[..outer.len()] == *outer
    }

    /// Whether `text` is a Windows path with a drive: `C:\x`, `C:/x`, or the verbatim form `\\?\C:\x`.
    /// A path on a network share, a bare drive or a rooted path with no drive is not one the wall takes.
    pub fn is_drive_absolute(text: &str) -> bool {
        let body = text.strip_prefix(r"\\?\").unwrap_or(text);
        let bytes = body.as_bytes();
        bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes[2] == b'\\' || bytes[2] == b'/')
    }

    /// The path as text with a verbatim prefix removed when it names a drive, which is the form the
    /// security calls and a person's own tools all take.
    pub fn plain_path(text: &str) -> String {
        match text.strip_prefix(r"\\?\") {
            Some(rest) if is_drive_absolute(rest) => rest.to_string(),
            _ => text.to_string(),
        }
    }

    /// One command line argument, quoted the way `CommandLineToArgvW` and the C runtime read it back.
    pub fn quote_arg(arg: &str) -> String {
        if !arg.is_empty() && !arg.contains([' ', '\t', '\n', '\u{b}', '"']) {
            return arg.to_string();
        }
        let mut out = String::from("\"");
        let mut backslashes = 0usize;
        for ch in arg.chars() {
            match ch {
                '\\' => backslashes += 1,
                '"' => {
                    out.push_str(&"\\".repeat(backslashes * 2 + 1));
                    out.push('"');
                    backslashes = 0;
                }
                other => {
                    out.push_str(&"\\".repeat(backslashes));
                    out.push(other);
                    backslashes = 0;
                }
            }
        }
        out.push_str(&"\\".repeat(backslashes * 2));
        out.push('"');
        out
    }

    /// The whole command line for `entry`.
    pub fn command_line(entry: &[String]) -> String {
        entry.iter().map(|part| quote_arg(part)).collect::<Vec<_>>().join(" ")
    }

    /// A Windows environment block: `NAME=value` entries sorted by name without regard to case, each
    /// ended by a NUL, the whole ended by one more. A name or value holding a NUL is left out, because it
    /// would end the block early.
    pub fn environment_block(vars: &[(String, String)]) -> Vec<u16> {
        let mut sorted: Vec<&(String, String)> = vars
            .iter()
            .filter(|(name, value)| {
                !name.is_empty() && !name.contains(['\0', '=']) && !value.contains('\0')
            })
            .collect();
        sorted.sort_by_key(|(name, _)| name.to_uppercase());
        let mut block: Vec<u16> = Vec::new();
        for (name, value) in sorted {
            block.extend(format!("{name}={value}").encode_utf16());
            block.push(0);
        }
        if block.is_empty() {
            block.push(0);
        }
        block.push(0);
        block
    }

    /// The environment the child starts with: a fixed set, never anything of the app's own. The two
    /// `SBZ_WALL_*` names tell the child where the folders it may use are, because Windows cannot show
    /// them at fixed names.
    pub fn child_environment(spec: &CageSpec, system_root: &str) -> Vec<(String, String)> {
        let model = plain_path(&spec.model_dir.to_string_lossy());
        let scratch = plain_path(&spec.scratch_dir.to_string_lossy());
        let home = format!(r"{scratch}\home");
        let temp = format!(r"{scratch}\tmp");
        let mut path = vec![format!(r"{system_root}\System32"), system_root.to_string()];
        path.extend(
            spec.mounts
                .iter()
                .filter(|mount| mount.kind == MountKind::RoBind)
                .map(|mount| plain_path(&mount.src))
                .filter(|dir| is_drive_absolute(dir)),
        );
        let python_path = spec
            .pythonpath
            .iter()
            .map(|dir| plain_path(&dir.to_string_lossy()))
            .collect::<Vec<_>>()
            .join(";");
        let mut vars = vec![
            ("SystemRoot", system_root.to_string()),
            ("windir", system_root.to_string()),
            ("PATH", path.join(";")),
            ("TEMP", temp.clone()),
            ("TMP", temp.clone()),
            ("TMPDIR", temp),
            ("HOME", home.clone()),
            ("USERPROFILE", home.clone()),
            ("APPDATA", format!(r"{home}\AppData\Roaming")),
            ("LOCALAPPDATA", format!(r"{home}\AppData\Local")),
            ("HF_HOME", format!(r"{home}\.cache\huggingface")),
            ("TORCH_HOME", format!(r"{home}\.cache\torch")),
            ("XDG_CACHE_HOME", format!(r"{home}\.cache")),
            ("PYTHONUTF8", "1".into()),
            ("PYTHONIOENCODING", "utf-8".into()),
            ("PYTHONUNBUFFERED", "1".into()),
            ("PYTHONNOUSERSITE", "1".into()),
            ("PYTHONDONTWRITEBYTECODE", "1".into()),
            ("NO_PROXY", "*".into()),
            ("no_proxy", "*".into()),
            ("SBZ_WALL_MODEL", model),
            ("SBZ_WALL_SCRATCH", scratch),
        ];
        if !python_path.is_empty() {
            vars.push(("PYTHONPATH", python_path));
        }
        vars.into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect()
    }

    /// The name of one run's AppContainer profile. Unique to the run, so a grant left behind by a run that
    /// never finished names an AppContainer nobody can start again. Letters, digits and dashes only, and
    /// well inside the 64 characters Windows allows.
    pub fn profile_name(pid: u32, serial: u64, nanos: u128) -> String {
        format!("{PROFILE_PREFIX}{pid}-{serial}-{:x}", nanos % (1u128 << 48))
    }

    /// The processes the job lets the tree hold, from the task plan: the plan's figure, never above
    /// `WINDOWS_PROCESS_LIMIT` and never below `MIN_PROCESS_LIMIT`.
    pub fn process_limit(tasks: u64) -> u32 {
        tasks.clamp(MIN_PROCESS_LIMIT, WINDOWS_PROCESS_LIMIT) as u32
    }

    /// The job's limits, as numbers.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct JobPlan {
        /// The most committed memory one process, and the whole job, may hold.
        pub memory_bytes: u64,
        /// The most processes the tree may hold at once.
        pub processes: u32,
        /// The processor time the whole job may use in user mode, in 100 nanosecond units, which is how
        /// Windows counts it.
        pub user_time_100ns: i64,
    }

    /// The job's limits for a spec and the launcher's decisions.
    pub fn job_plan(spec: &CageSpec, launch: &Launch) -> JobPlan {
        JobPlan {
            memory_bytes: launch.memory_bytes,
            processes: process_limit(launch.tasks),
            user_time_100ns: i64::try_from(spec.cpu_seconds.saturating_mul(10_000_000))
                .unwrap_or(i64::MAX),
        }
    }

    /// The folders the app's own program files live in, that the wall may read: the `ro-bind` mounts
    /// and the Python path, each once, and none that sits inside another.
    pub fn runtime_folders(spec: &CageSpec) -> Vec<PathBuf> {
        let mut all: Vec<(Vec<String>, PathBuf)> = Vec::new();
        let named = spec
            .mounts
            .iter()
            .filter(|mount| mount.kind == MountKind::RoBind)
            .map(|mount| PathBuf::from(plain_path(&mount.src)))
            .chain(spec.pythonpath.iter().cloned());
        for path in named {
            let parts = components(&path.to_string_lossy());
            if !all.iter().any(|(seen, _)| *seen == parts) {
                all.push((parts, path));
            }
        }
        let parts: Vec<Vec<String>> = all.iter().map(|(parts, _)| parts.clone()).collect();
        all.into_iter()
            .enumerate()
            .filter(|(index, (mine, _))| {
                !parts
                    .iter()
                    .enumerate()
                    .any(|(other, theirs)| other != *index && theirs != mine && is_within(mine, theirs))
            })
            .map(|(_, (_, path))| path)
            .collect()
    }

    /// Whether `path` is a drive root or has no folder name to speak of.
    pub fn is_drive_root(path: &str) -> bool {
        components(path).len() <= 1
    }

    /// Whether a further folder or file may carry an entry for a run: a path on a drive, not a whole drive,
    /// and not one that holds the person's profile.
    pub fn grantable(path: &str, profile: Option<&str>) -> Result<(), String> {
        if !is_drive_absolute(path) || is_drive_root(path) {
            return Err(format!("{path:?} is not a folder on a drive, or is a whole drive"));
        }
        let profile = profile.map(components).unwrap_or_default();
        if !profile.is_empty() && is_within(&profile, &components(path)) {
            return Err(format!("{path:?} would hold the person's whole profile"));
        }
        Ok(())
    }

    /// Checks the shape of a spec for the Windows wall, in words for the log. The disk is not read: a
    /// folder that is a link, or not there, is the live part's to refuse.
    ///
    /// The checks that stop a grant landing where it must not: every folder is a drive path, none is a
    /// drive root or holds the person's profile, the scratch folder and the model folder do not overlap,
    /// and only plain read mounts are accepted, each naming the same folder at both ends.
    pub fn check_spec(spec: &CageSpec, profile: Option<&str>) -> Result<(), String> {
        let model = plain_path(&spec.model_dir.to_string_lossy());
        let scratch = plain_path(&spec.scratch_dir.to_string_lossy());
        for (label, text) in [("model folder", &model), ("scratch folder", &scratch)] {
            if !is_drive_absolute(text) {
                return Err(format!("the {label} {text:?} is not a path on a drive"));
            }
            if is_drive_root(text) {
                return Err(format!("the {label} {text:?} is a whole drive"));
            }
        }
        let (model_parts, scratch_parts) = (components(&model), components(&scratch));
        if is_within(&model_parts, &scratch_parts) || is_within(&scratch_parts, &model_parts) {
            return Err("the scratch folder and the model folder overlap".to_string());
        }
        let entry = spec.entry.first().map_or("", String::as_str);
        if !is_drive_absolute(entry) {
            return Err(format!("the entry program {entry:?} is not a path on a drive"));
        }
        let profile_parts = profile.map(components).unwrap_or_default();
        let holds_profile = |parts: &[String]| !profile_parts.is_empty() && is_within(&profile_parts, parts);
        if holds_profile(&model_parts) || holds_profile(&scratch_parts) {
            return Err("the model or scratch folder would hold the person's whole profile".to_string());
        }
        for mount in &spec.mounts {
            if mount.kind != MountKind::RoBind {
                return Err(format!(
                    "the mount {:?} is not a plain read mount, which is all the Windows wall takes",
                    mount.dst
                ));
            }
            if components(&mount.src) != components(&mount.dst) {
                return Err(format!(
                    "the mount {:?} names a different folder at each end, and Windows cannot rename one",
                    mount.dst
                ));
            }
        }
        for path in runtime_folders(spec)
            .into_iter()
            .chain(spec.pythonpath.iter().cloned())
        {
            let text = plain_path(&path.to_string_lossy());
            if !is_drive_absolute(&text) || is_drive_root(&text) {
                return Err(format!("the program folder {text:?} is not a folder on a drive, or is a whole drive"));
            }
            if holds_profile(&components(&text)) {
                return Err(format!("the program folder {text:?} would hold the person's whole profile"));
            }
            let parts = components(&text);
            if is_within(&model_parts, &parts) || is_within(&scratch_parts, &parts) {
                return Err(format!(
                    "the program folder {text:?} holds the model or scratch folder, so it would be readable by the model"
                ));
            }
        }
        Ok(())
    }
}

/// The refusal for a spec the wall will not take.
pub fn spec_refusal(detail: String) -> CageRefusal {
    CageRefusal::new(REASON_SPEC_INVALID, detail)
}

/// The refusal for a folder that is not what it was said to be.
pub fn folder_refusal(detail: String) -> CageRefusal {
    CageRefusal::new(REASON_FOLDER_UNSAFE, detail)
}

/// A refusal with the process's own error kind in the detail.
pub fn io_detail(what: &str, err: &io::Error) -> String {
    format!("{what}: {err}")
}

/// The path the security calls take for a folder: made canonical, so a link in the name cannot send a
/// grant somewhere else, and shown plain.
pub fn canonical_plain(path: &Path) -> io::Result<PathBuf> {
    let real = std::fs::canonicalize(path)?;
    Ok(PathBuf::from(plain_path(&real.to_string_lossy())))
}

#[cfg(windows)]
pub(crate) mod live;
#[cfg(windows)]
pub use live::{
    inside_wall, wait_pipe_readable, Opened, Opening, WinSupervised, WindowsAppContainer,
};

#[cfg(test)]
mod tests;
