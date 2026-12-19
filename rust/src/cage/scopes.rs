//! The systemd scopes the cage launches into, and the sweep that ends the ones whose launcher is gone.
//!
//! Every launch names its scope `sbz-cage-<launcher pid>-<launcher start time>-<serial>`, so the name
//! says which process started it. The start time is in the name because a pid can be reused: a scope
//! whose pid is alive with a different start time belongs to someone else and is left alone. A
//! launcher that is killed cannot clean up after itself, so the next launch or engine check ends
//! every scope whose launcher is gone, by writing to the scope's `cgroup.kill` file.

use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::linux::cgroup_v2_path;

/// The fixed start of every scope name this cage makes. Only scopes with this prefix are ever swept.
pub const UNIT_PREFIX: &str = "sbz-cage-";
const SCOPE_SUFFIX: &str = ".scope";
const CGROUP_ROOT: &str = "/sys/fs/cgroup";
/// The field of `/proc/<pid>/stat` that holds the start time, counted after the command name's closing
/// parenthesis, where the state is field 0.
const START_FIELD: usize = 19;

static SERIAL: AtomicU64 = AtomicU64::new(0);

/// A launcher's identity: its pid, and the start time that tells a live launcher from a reused pid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Launcher {
    pub pid: u32,
    pub start: u64,
}

/// The launcher this process is, read from `/proc/self/stat`.
pub fn this_launcher() -> io::Result<Launcher> {
    let stat = fs::read_to_string("/proc/self/stat")?;
    let (_, start) = parse_stat(&stat)
        .ok_or_else(|| io::Error::other("the launcher's /proc stat line does not parse"))?;
    Ok(Launcher {
        pid: std::process::id(),
        start,
    })
}

/// The scope name for one launch. The serial keeps two launches from one launcher apart.
pub fn unit_name(launcher: Launcher, serial: u64) -> String {
    format!("{UNIT_PREFIX}{}-{}-{serial}", launcher.pid, launcher.start)
}

/// The next serial number in this process, unique across every launch the process makes.
pub fn next_serial() -> u64 {
    SERIAL.fetch_add(1, Ordering::Relaxed)
}

/// The launcher a scope name carries, or None when the name is not one this cage makes.
pub fn parse_unit(name: &str) -> Option<Launcher> {
    let rest = name.strip_prefix(UNIT_PREFIX)?;
    let mut parts = rest.split('-');
    let pid = parts.next()?.parse().ok()?;
    let start = parts.next()?.parse().ok()?;
    parts.next()?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(Launcher { pid, start })
}

/// The state letter and start time from a `/proc/<pid>/stat` line, or None when it does not parse.
/// The command name is in parentheses and may hold spaces or parentheses, so the fields are read
/// after the last closing parenthesis.
pub fn parse_stat(text: &str) -> Option<(char, u64)> {
    let after = &text[text.rfind(')')? + 1..];
    let fields: Vec<&str> = after.split_whitespace().collect();
    let state = fields.first()?.chars().next()?;
    let start = fields.get(START_FIELD)?.parse().ok()?;
    Some((state, start))
}

/// Whether the launcher is still running as the same process. A zombie has ended, so it is not alive.
pub fn launcher_is_alive(launcher: Launcher) -> bool {
    let Ok(stat) = fs::read_to_string(format!("/proc/{}/stat", launcher.pid)) else {
        return false;
    };
    matches!(
        parse_stat(&stat),
        Some((state, start)) if start == launcher.start && state != 'Z' && state != 'X'
    )
}

/// The folder of the user's systemd scopes, derived from this process's own cgroup path. The
/// user's manager keeps the scopes this cage starts under its `app.slice`. None when the path has
/// no `user-<uid>.slice` segment or climbs out of its folder.
pub fn user_scope_folder(own_cgroup: &str, uid: u32) -> Option<PathBuf> {
    let path = cgroup_v2_path(own_cgroup)?;
    let slice = format!("user-{uid}.slice");
    let segments: Vec<&str> = path.trim_start_matches('/').split('/').collect();
    let at = segments.iter().position(|segment| *segment == slice)?;
    let mut folder = PathBuf::from(CGROUP_ROOT);
    for segment in &segments[..=at] {
        folder.push(segment);
    }
    folder.push(format!("user@{uid}.service"));
    folder.push("app.slice");
    Some(folder)
}

/// The user's scope folder for this process, read from `/proc`.
pub fn scope_folder_here() -> io::Result<Option<PathBuf>> {
    let own = fs::read_to_string("/proc/self/cgroup")?;
    let uid = fs::metadata("/proc/self")?.uid();
    Ok(user_scope_folder(&own, uid))
}

/// The folder a launch's scope will appear in, or None when it cannot be found. None is logged, and
/// the child is then ended by its process group instead of its scope.
pub fn scope_path_for(unit: &str) -> Option<PathBuf> {
    match scope_folder_here() {
        Ok(Some(folder)) => Some(folder.join(format!("{unit}{SCOPE_SUFFIX}"))),
        Ok(None) => {
            eprintln!("senbonzakura-cage: no user scope folder was found, so this child can only be ended by its process group");
            None
        }
        Err(err) => {
            eprintln!("senbonzakura-cage: the user scope folder could not be read, so this child can only be ended by its process group: {err}");
            None
        }
    }
}

/// Ends every process in the scope by writing to its `cgroup.kill` file, which signals the whole
/// tree whatever its parentage. A scope folder that is already gone has nothing left to end.
pub fn kill_scope(folder: &Path) -> io::Result<()> {
    if !folder.is_dir() {
        return Ok(());
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .open(folder.join("cgroup.kill"))?;
    file.write_all(b"1")
}

/// What one sweep ended, and what it could not end, each by scope name.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Sweep {
    pub killed: Vec<String>,
    pub failed: Vec<String>,
}

/// Ends every scope in `folder` that carries this cage's prefix and whose launcher `is_alive` reports
/// gone. Names are visited in sorted order so the log is the same on every run.
pub fn sweep(folder: &Path, is_alive: impl Fn(Launcher) -> bool) -> io::Result<Sweep> {
    let mut names = Vec::new();
    for entry in fs::read_dir(folder)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if name.starts_with(UNIT_PREFIX) && name.ends_with(SCOPE_SUFFIX) {
            names.push(name);
        }
    }
    names.sort();
    let mut outcome = Sweep::default();
    for name in names {
        let stem = name.trim_end_matches(SCOPE_SUFFIX);
        let Some(launcher) = parse_unit(stem) else {
            outcome
                .failed
                .push(format!("{name}: the name does not carry a launcher pid and start time"));
            continue;
        };
        if is_alive(launcher) {
            continue;
        }
        match kill_scope(&folder.join(&name)) {
            Ok(()) => {
                eprintln!(
                    "senbonzakura-cage: ended the orphan scope {name}, whose launcher {} is gone",
                    launcher.pid
                );
                outcome.killed.push(name);
            }
            Err(err) => {
                eprintln!("senbonzakura-cage: the orphan scope {name} could not be ended: {err}");
                outcome.failed.push(format!("{name}: {err}"));
            }
        }
    }
    Ok(outcome)
}

/// Ends the orphan scopes of this user. Called at each launch and at each engine check. A failure
/// is logged, never returned, because an orphan does not stop a new launch from being safe.
pub fn sweep_orphans() {
    let folder = match scope_folder_here() {
        Ok(Some(folder)) => folder,
        Ok(None) => {
            eprintln!("senbonzakura-cage: no user scope folder was found, so orphan scopes were not swept");
            return;
        }
        Err(err) => {
            eprintln!("senbonzakura-cage: the user scope folder could not be read, so orphan scopes were not swept: {err}");
            return;
        }
    };
    match sweep(&folder, launcher_is_alive) {
        Ok(outcome) => {
            for failure in outcome.failed {
                eprintln!("senbonzakura-cage: an orphan scope was not ended: {failure}");
            }
        }
        Err(err) => eprintln!(
            "senbonzakura-cage: the scope folder {} could not be listed, so orphan scopes were not swept: {err}",
            folder.display()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch folder that is removed when the test ends, whatever it did.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "sbz-scopes-{name}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("the test folder is created");
            Self(path)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn stat_line(state: &str, start: u64) -> String {
        let ones = vec!["1"; START_FIELD - 1].join(" ");
        format!("42 (a) b) {state} {ones} {start} 0")
    }

    #[test]
    fn the_start_time_is_read_after_a_command_name_with_brackets() {
        assert_eq!(parse_stat(&stat_line("S", 777)), Some(('S', 777)));
    }

    #[test]
    fn a_stat_line_without_a_closing_parenthesis_or_a_start_time_does_not_parse() {
        assert_eq!(parse_stat("42 no parenthesis here"), None);
        assert_eq!(parse_stat("42 (a) S 1 2"), None);
        assert_eq!(parse_stat(&stat_line("S", 777).replace(" 777", " x")), None);
    }

    #[test]
    fn a_unit_name_round_trips_to_its_launcher() {
        let launcher = Launcher { pid: 4242, start: 98765 };
        let name = unit_name(launcher, 3);
        assert_eq!(name, "sbz-cage-4242-98765-3");
        assert_eq!(parse_unit(&name), Some(launcher));
    }

    #[test]
    fn a_name_that_is_not_this_cages_is_not_parsed() {
        assert_eq!(parse_unit("run-p1-i2"), None);
        assert_eq!(parse_unit("sbz-cage-1-2"), None);
        assert_eq!(parse_unit("sbz-cage-1-2-3-4"), None);
        assert_eq!(parse_unit("sbz-cage-x-2-3"), None);
        assert_eq!(parse_unit("sbz-cage-1-y-3"), None);
        assert_eq!(parse_unit("sbz-cage-1-2-z"), None);
    }

    #[test]
    fn this_process_is_its_own_live_launcher() {
        let me = this_launcher().expect("this process's start time is read");
        assert_eq!(me.pid, std::process::id());
        assert!(launcher_is_alive(me));
    }

    #[test]
    fn a_launcher_with_another_start_time_or_no_process_is_not_alive() {
        let me = this_launcher().expect("this process's start time is read");
        let reused = Launcher { pid: me.pid, start: me.start + 1 };
        assert!(!launcher_is_alive(reused));
        let missing = Launcher { pid: u32::MAX, start: 1 };
        assert!(!launcher_is_alive(missing));
    }

    #[test]
    fn the_scope_folder_is_the_users_app_slice_under_the_users_manager() {
        let own = "0::/user.slice/user-1000.slice/session-3.scope\n";
        assert_eq!(
            user_scope_folder(own, 1000),
            Some(PathBuf::from(
                "/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice"
            ))
        );
    }

    #[test]
    fn a_process_outside_a_user_slice_or_of_another_user_has_no_scope_folder() {
        assert_eq!(user_scope_folder("0::/system.slice/x.service\n", 1000), None);
        assert_eq!(
            user_scope_folder("0::/user.slice/user-1000.slice/session-3.scope\n", 1001),
            None
        );
        assert_eq!(user_scope_folder("0::/user.slice/../x\n", 1000), None);
    }

    #[test]
    fn a_scope_that_is_already_gone_needs_no_kill() {
        let folder = Folder::new("gone");
        assert!(kill_scope(&folder.0.join("no-such-scope.scope")).is_ok());
    }

    #[test]
    fn a_scope_with_no_kill_file_is_an_error_not_a_silent_success() {
        let folder = Folder::new("no-kill-file");
        assert!(kill_scope(&folder.0).is_err());
    }

    #[test]
    fn a_kill_writes_one_to_the_scope_kill_file() {
        let folder = Folder::new("kill-write");
        fs::write(folder.0.join("cgroup.kill"), b"").expect("the kill file is made");
        kill_scope(&folder.0).expect("the kill is written");
        assert_eq!(fs::read(folder.0.join("cgroup.kill")).expect("read"), b"1");
    }

    #[test]
    fn a_sweep_ends_only_scopes_whose_launcher_is_gone_and_names_each_failure() {
        let folder = Folder::new("sweep");
        let me = this_launcher().expect("this process's start time is read");
        let live = unit_name(me, 0);
        let dead = unit_name(Launcher { pid: me.pid, start: me.start + 1 }, 0);
        let broken = "sbz-cage-nope-1-2";
        for name in [&live, &dead, broken] {
            let scope = folder.0.join(format!("{name}.scope"));
            fs::create_dir_all(&scope).expect("the scope folder is made");
            fs::write(scope.join("cgroup.kill"), b"").expect("the kill file is made");
        }
        fs::write(folder.0.join("unrelated.scope"), b"").expect("the other file is made");
        let outcome = sweep(&folder.0, launcher_is_alive).expect("the folder is listed");
        assert_eq!(outcome.killed, vec![format!("{dead}.scope")]);
        assert_eq!(outcome.failed.len(), 1);
        assert!(outcome.failed[0].starts_with(broken));
        assert_eq!(fs::read(folder.0.join(format!("{live}.scope")).join("cgroup.kill")).expect("read"), b"");
        assert_eq!(fs::read(folder.0.join(format!("{dead}.scope")).join("cgroup.kill")).expect("read"), b"1");
    }

    #[test]
    fn a_folder_that_cannot_be_listed_is_an_error() {
        let folder = Folder::new("unlisted");
        assert!(sweep(&folder.0.join("missing"), |_| true).is_err());
    }
}
