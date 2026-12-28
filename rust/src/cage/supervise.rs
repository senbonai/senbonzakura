// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The parent's grip on a running child: the wall deadline, the scratch space check, the kill, and
//! the bounded error log.
//!
//! Every wait here has a bound. The watchdog wakes every `SCRATCH_TICK`, kills the whole session when
//! the wall deadline passes, and kills it when the scratch folder holds more than its cap. It also
//! kills the session when the handle is dropped while the child still runs, so a child cannot outlive
//! the app that started it. Killing a process that has already exited is never an error; a kill that
//! fails for any other reason is recorded and returned to the caller.
//!
//! WHY THE SCRATCH CHECK IS HERE AND NOT ONLY IN THE KERNEL. `RLIMIT_FSIZE` caps one file. A model can
//! still spread the same bytes over many files, so the whole folder is measured on each tick.

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ExitStatus};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(unix)]
use super::scopes;

#[cfg(unix)]
use std::os::raw::{c_int, c_long};

use super::{
    REASON_CPU_UNREADABLE, REASON_SCRATCH_FULL, REASON_SCRATCH_UNREADABLE, REASON_TIME_LIMIT,
};

/// How often the watchdog reads the child's processor time from its scope. Short, because a time limit
/// is judged from the last reading: a reading that lags the kill by a whole scratch tick would
/// under-count the time the child really used.
pub const CPU_SAMPLE_TICK: Duration = Duration::from_millis(50);

/// The processor time the kernel reports for a scope, from the `usage_usec` line of its `cpu.stat` file.
/// None when that line is missing or not a number, so a changed format is never read as zero.
pub fn parse_usage_usec(text: &str) -> Option<Duration> {
    text.lines()
        .find_map(|line| line.strip_prefix("usage_usec "))
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map(Duration::from_micros)
}

/// Reads the processor time of a scope from its `cpu.stat` file.
pub fn read_usage(path: &Path) -> io::Result<Duration> {
    let text = fs::read_to_string(path)?;
    parse_usage_usec(&text).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} has no usage_usec line", path.display()),
        )
    })
}

/// Whether the child ended the way a processor-time limit ends a child: killed by the hard limit's
/// SIGKILL or the warning's SIGXCPU, or the exit codes bubblewrap relays for those (137 and 152).
#[cfg(unix)]
fn killed_like_a_limit(status: &ExitStatus) -> bool {
    use std::os::unix::process::ExitStatusExt;
    const SIGKILL_NUMBER: c_int = 9;
    const SIGXCPU_NUMBER: c_int = 24;
    if status.success() {
        return false;
    }
    status.signal() == Some(SIGKILL_NUMBER)
        || status.signal() == Some(SIGXCPU_NUMBER)
        || matches!(status.code(), Some(137) | Some(152))
}

#[cfg(not(unix))]
fn killed_like_a_limit(_status: &ExitStatus) -> bool {
    false
}

/// How far short of the limit the measured processor time may fall and still count as having reached it.
/// The kernel delivers the warning once the soft limit is reached, and the reported time is stepped, so
/// a child that really reached the limit can show a little less.
pub const CPU_LIMIT_SLACK: Duration = Duration::from_millis(100);

/// Whether a child ended because it used up its processor time. The exit code cannot tell this alone:
/// bubblewrap relays the warning signal as exit 152, and a child can exit 152 on purpose, and a hard
/// limit kill shows as 137 or as a signal. The processor time the kernel measured is the evidence, so a
/// failed end counts only when the child used the limit's worth of time. A clean exit is never a time
/// limit, however much time it used.
pub fn ended_at_time_limit(status: &ExitStatus, cpu: Duration, limit: Duration) -> bool {
    !status.success() && cpu + CPU_LIMIT_SLACK >= limit
}

/// What the kernel reported for a child the parent has reaped: its exit status and the processor time
/// it used, including the time of the children it waited for.
#[derive(Clone, Copy, Debug)]
pub struct Reaped {
    pub status: ExitStatus,
    pub cpu: Duration,
}

#[cfg(unix)]
#[repr(C)]
#[derive(Default)]
struct Timeval {
    tv_sec: c_long,
    tv_usec: c_long,
}

/// The kernel's `struct rusage`. The fields after the two times are not read here, but the whole struct
/// must be declared so `wait4` never writes past the end of what this side allocated.
#[cfg(unix)]
#[repr(C)]
#[derive(Default)]
struct RUsage {
    utime: Timeval,
    stime: Timeval,
    rest: [c_long; 14],
}

#[cfg(unix)]
impl RUsage {
    fn cpu_time(&self) -> Duration {
        let secs = self.utime.tv_sec.max(0) as u64 + self.stime.tv_sec.max(0) as u64;
        let micros = self.utime.tv_usec.max(0) as u64 + self.stime.tv_usec.max(0) as u64;
        Duration::from_secs(secs) + Duration::from_micros(micros)
    }
}

#[cfg(unix)]
extern "C" {
    fn wait4(pid: c_int, status: *mut c_int, options: c_int, usage: *mut RUsage) -> c_int;
}

#[cfg(unix)]
const WNOHANG: c_int = 1;

/// Reaps the child if it has exited, without blocking. Returns None while it still runs. Every reap goes
/// through here, because the processor time is only reported to the reaper that collects the exit.
#[cfg(unix)]
fn reap_nonblocking(child: &mut Child) -> io::Result<Option<Reaped>> {
    use std::os::unix::process::ExitStatusExt;
    let pid = c_int::try_from(child.id())
        .map_err(|_| io::Error::other("the child's process id does not fit in a wait target"))?;
    let mut status: c_int = 0;
    let mut usage = RUsage::default();
    // SAFETY: wait4 writes one int to `status` and one struct rusage to `usage`, both live locals of the
    // layout the kernel uses. WNOHANG makes the call return at once, so it cannot block.
    let rc = unsafe { wait4(pid, &mut status, WNOHANG, &mut usage) };
    if rc == -1 {
        return Err(io::Error::last_os_error());
    }
    if rc == 0 {
        return Ok(None);
    }
    Ok(Some(Reaped {
        status: ExitStatus::from_raw(status),
        cpu: usage.cpu_time(),
    }))
}

/// Without a POSIX wait the processor time is not collected here, so it reads as zero and only the exit
/// status decides the reason.
#[cfg(not(unix))]
fn reap_nonblocking(child: &mut Child) -> io::Result<Option<Reaped>> {
    Ok(child.try_wait()?.map(|status| Reaped {
        status,
        cpu: Duration::ZERO,
    }))
}

#[cfg(all(test, unix))]
mod cpu_exit_tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;

    const LIMIT: Duration = Duration::from_secs(1);

    #[test]
    fn a_warning_end_relayed_as_152_after_the_limit_is_a_time_limit() {
        assert!(ended_at_time_limit(
            &ExitStatus::from_raw(152 << 8),
            Duration::from_secs(1),
            LIMIT
        ));
    }

    #[test]
    fn a_child_that_exits_152_with_no_processor_time_is_not_a_time_limit() {
        assert!(!ended_at_time_limit(
            &ExitStatus::from_raw(152 << 8),
            Duration::ZERO,
            LIMIT
        ));
    }

    #[test]
    fn a_direct_warning_signal_without_the_processor_time_is_not_a_time_limit() {
        assert!(!ended_at_time_limit(
            &ExitStatus::from_raw(24),
            Duration::ZERO,
            LIMIT
        ));
    }

    #[test]
    fn the_usage_line_of_a_cpu_stat_file_is_read_in_microseconds() {
        assert_eq!(
            parse_usage_usec("usage_usec 1500000\nuser_usec 1\n"),
            Some(Duration::from_millis(1500))
        );
        assert_eq!(parse_usage_usec("user_usec 1\n"), None);
        assert_eq!(parse_usage_usec("usage_usec lots\n"), None);
    }

    #[test]
    fn a_missing_cpu_stat_file_is_an_error_not_a_zero() {
        assert!(read_usage(Path::new("/nonexistent-cage-cpu-stat/cpu.stat")).is_err());
    }

    #[test]
    fn a_limit_kill_is_recognised_by_signal_or_relayed_exit_code() {
        assert!(killed_like_a_limit(&ExitStatus::from_raw(9)));
        assert!(killed_like_a_limit(&ExitStatus::from_raw(24)));
        assert!(killed_like_a_limit(&ExitStatus::from_raw(137 << 8)));
        assert!(killed_like_a_limit(&ExitStatus::from_raw(152 << 8)));
        assert!(!killed_like_a_limit(&ExitStatus::from_raw(0)));
        assert!(!killed_like_a_limit(&ExitStatus::from_raw(1 << 8)));
    }

    #[test]
    fn a_limit_kill_with_no_processor_time_reading_is_stopped_without_a_time_limit_claim() {
        let child = std::process::Command::new("/bin/sh")
            .args(["-c", "kill -9 $$"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("the shell starts");
        let dir = empty_scratch("unmeasured");
        let supervised = Supervised::start(
            child,
            Duration::from_secs(30),
            Duration::from_secs(1),
            None,
            ScratchWatch {
                dir: dir.clone(),
                cap_bytes: 1 << 20,
            },
            None,
        )
        .expect("the watchdog starts");
        let status = supervised.wait().expect("the child is waited for");
        assert!(!status.success());
        let cause = supervised
            .stop_cause()
            .expect("an unmeasured limit kill has a stop reason");
        assert_eq!(cause.reason, REASON_CPU_UNREADABLE);
        assert_ne!(cause.reason, REASON_TIME_LIMIT);
        fs::remove_dir(&dir).expect("the test folder is removed");
    }

    /// An empty folder under the system temporary directory for one test's scratch watch.
    fn empty_scratch(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "senbonzakura-cpu-exit-{label}-{}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).expect("a folder left by an earlier run is removed");
        }
        fs::create_dir(&dir).expect("the test folder is new");
        dir
    }

    #[test]
    fn a_clean_exit_with_no_processor_time_reading_has_no_stop_reason() {
        let child = std::process::Command::new("/bin/sh")
            .args(["-c", "exit 0"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("the shell starts");
        let dir = empty_scratch("clean");
        let supervised = Supervised::start(
            child,
            Duration::from_secs(30),
            Duration::from_secs(1),
            None,
            ScratchWatch {
                dir: dir.clone(),
                cap_bytes: 1 << 20,
            },
            None,
        )
        .expect("the watchdog starts");
        assert!(supervised.wait().expect("waited").success());
        assert!(supervised.stop_cause().is_none());
        fs::remove_dir(&dir).expect("the test folder is removed");
    }

    #[test]
    fn a_hard_limit_kill_137_after_the_limit_is_a_time_limit() {
        assert!(ended_at_time_limit(
            &ExitStatus::from_raw(137 << 8),
            Duration::from_secs(2),
            LIMIT
        ));
    }

    #[test]
    fn a_kill_137_with_no_processor_time_is_not_a_time_limit() {
        assert!(!ended_at_time_limit(
            &ExitStatus::from_raw(137 << 8),
            Duration::ZERO,
            LIMIT
        ));
    }

    #[test]
    fn processor_time_just_short_of_the_limit_within_the_slack_still_counts() {
        assert!(ended_at_time_limit(
            &ExitStatus::from_raw(152 << 8),
            LIMIT - Duration::from_millis(50),
            LIMIT
        ));
    }

    #[test]
    fn processor_time_well_short_of_the_limit_does_not_count() {
        assert!(!ended_at_time_limit(
            &ExitStatus::from_raw(152 << 8),
            LIMIT - Duration::from_millis(200),
            LIMIT
        ));
    }

    #[test]
    fn a_kill_at_the_hard_limit_after_the_cpu_limit_is_a_time_limit() {
        let killed = ExitStatus::from_raw(9);
        assert!(ended_at_time_limit(&killed, Duration::from_secs(2), LIMIT));
    }

    #[test]
    fn a_kill_that_used_less_than_the_cpu_limit_is_not_a_time_limit() {
        let killed = ExitStatus::from_raw(9);
        assert!(!ended_at_time_limit(
            &killed,
            Duration::from_millis(500),
            Duration::from_secs(1)
        ));
    }

    #[test]
    fn a_clean_exit_past_the_cpu_limit_is_not_a_death_by_the_limit() {
        assert!(!ended_at_time_limit(
            &ExitStatus::from_raw(0),
            Duration::from_secs(5),
            Duration::from_secs(1)
        ));
    }

    #[test]
    fn a_failed_exit_past_the_cpu_limit_is_a_time_limit() {
        assert!(ended_at_time_limit(
            &ExitStatus::from_raw(1 << 8),
            Duration::from_secs(2),
            Duration::from_secs(1)
        ));
    }
}

#[cfg(test)]
mod stderr_tail_tests {
    use super::*;

    #[test]
    fn output_within_the_cap_is_kept_whole_and_nothing_is_counted_as_dropped() {
        let mut tail = StderrTail::default();
        append_tail(&mut tail, b"first ");
        append_tail(&mut tail, b"second");
        assert_eq!(tail.bytes, b"first second");
        assert_eq!(tail.dropped, 0);
    }

    #[test]
    fn output_past_the_cap_keeps_the_newest_bytes_and_counts_the_rest() {
        let mut tail = StderrTail::default();
        append_tail(&mut tail, &vec![b'a'; STDERR_TAIL_BYTES]);
        append_tail(&mut tail, b"tail-end");
        assert_eq!(tail.bytes.len(), STDERR_TAIL_BYTES);
        assert!(tail.bytes.ends_with(b"tail-end"));
        assert_eq!(tail.dropped, 8);
    }

    #[test]
    fn a_single_chunk_larger_than_the_cap_is_trimmed_and_counted() {
        let mut tail = StderrTail::default();
        let chunk: Vec<u8> = (0..STDERR_TAIL_BYTES + 10)
            .map(|i| (i % 251) as u8)
            .collect();
        append_tail(&mut tail, &chunk);
        assert_eq!(tail.bytes, chunk[10..]);
        assert_eq!(tail.dropped, 10);
    }
}

/// How much of the child's error output the parent keeps for the log. The newest bytes win.
pub const STDERR_TAIL_BYTES: usize = 16 * 1024;

/// How often `wait` checks whether the child has exited.
const WAIT_POLL: Duration = Duration::from_millis(20);

/// How often the watchdog measures the scratch folder while the child runs.
pub const SCRATCH_TICK: Duration = Duration::from_secs(1);
/// The most entries one measurement visits. A folder past this is refused rather than counted for
/// as long as the model keeps adding files, so each measurement has a bounded cost.
pub const SCRATCH_MAX_ENTRIES: usize = 100_000;
/// The deepest folder level one measurement descends into.
pub const SCRATCH_MAX_DEPTH: usize = 32;

/// The scratch folder the watchdog measures, and the most it may hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScratchWatch {
    pub dir: PathBuf,
    pub cap_bytes: u64,
}

/// The outcome of one scratch measurement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScratchCheck {
    Within,
    Over,
    /// The folder could not be measured. The watchdog stops the child, because a model whose
    /// working space cannot be seen must not keep running.
    Unreadable(String),
}

/// Why the watchdog stopped the child over its scratch space. `reason` is the plain sentence the
/// person sees; `detail` is for the log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StopCause {
    pub reason: &'static str,
    pub detail: String,
}

pub struct Supervised {
    pid: u32,
    child: Arc<Mutex<Child>>,
    exit: Arc<Mutex<Option<Reaped>>>,
    cpu_limit: Duration,
    cpu_stat: Option<PathBuf>,
    scope: Option<PathBuf>,
    cpu_sample: Arc<Mutex<Option<Duration>>>,
    timed_out: Arc<AtomicBool>,
    kill_error: Arc<Mutex<Option<String>>>,
    stderr: Arc<Mutex<StderrTail>>,
    stop: Arc<Mutex<Option<StopCause>>>,
    _stop: Sender<()>,
}

/// The shared state the watchdog thread writes into.
struct Watch {
    child: Arc<Mutex<Child>>,
    exit: Arc<Mutex<Option<Reaped>>>,
    cpu_stat: Option<PathBuf>,
    scope: Option<PathBuf>,
    cpu_sample: Arc<Mutex<Option<Duration>>>,
    timed_out: Arc<AtomicBool>,
    kill_error: Arc<Mutex<Option<String>>>,
    stop: Arc<Mutex<Option<StopCause>>>,
}

impl Supervised {
    /// Takes ownership of a started child and arms the wall deadline and the scratch check. `cpu_limit`
    /// is the processor time the child was given (its soft limit), used to tell a time limit death from
    /// any other. `cpu_stat` is the scope's processor-time file, or None when the scope could not be
    /// found; without it no processor time is measured, and an end is never called a time limit. The
    /// child's stdin and stdout must already be taken by the caller; its stderr is drained here into a
    /// bounded tail. `scope` is the child's systemd scope folder, which every kill ends through
    /// `cgroup.kill`; None means the kill falls back to the process group, and says so in the log.
    ///
    /// When a helper thread cannot start, the child is killed before the error is returned, because
    /// a child without a deadline must not be left running.
    pub fn start(
        mut child: Child,
        wall: Duration,
        cpu_limit: Duration,
        cpu_stat: Option<PathBuf>,
        scratch: ScratchWatch,
        scope: Option<PathBuf>,
    ) -> io::Result<Supervised> {
        let pid = child.id();
        let stderr_pipe = child.stderr.take();
        let child = Arc::new(Mutex::new(child));
        let exit = Arc::new(Mutex::new(None));
        let timed_out = Arc::new(AtomicBool::new(false));
        let kill_error = Arc::new(Mutex::new(None));
        let stderr = Arc::new(Mutex::new(StderrTail::default()));
        let stop = Arc::new(Mutex::new(None));
        let cpu_sample = Arc::new(Mutex::new(None));
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        if let Some(pipe) = stderr_pipe {
            let tail = Arc::clone(&stderr);
            let drain = thread::Builder::new()
                .name("cage-stderr".into())
                .spawn(move || drain_stderr(pipe, &tail));
            if let Err(err) = drain {
                return Err(stop_after_failed_start(
                    &child,
                    &exit,
                    scope.as_deref(),
                    err,
                ));
            }
        }
        {
            let watch = Watch {
                child: Arc::clone(&child),
                exit: Arc::clone(&exit),
                cpu_stat: cpu_stat.clone(),
                scope: scope.clone(),
                cpu_sample: Arc::clone(&cpu_sample),
                timed_out: Arc::clone(&timed_out),
                kill_error: Arc::clone(&kill_error),
                stop: Arc::clone(&stop),
            };
            let watchdog = thread::Builder::new()
                .name("cage-watchdog".into())
                .spawn(move || watch_child(&watch, &stop_rx, wall, &scratch));
            if let Err(err) = watchdog {
                return Err(stop_after_failed_start(
                    &child,
                    &exit,
                    scope.as_deref(),
                    err,
                ));
            }
        }
        Ok(Supervised {
            pid,
            child,
            exit,
            cpu_limit,
            cpu_stat,
            scope,
            cpu_sample,
            timed_out,
            kill_error,
            stderr,
            stop,
            _stop: stop_tx,
        })
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn kill(&self) -> io::Result<()> {
        kill_if_running(&self.child, &self.exit, self.scope.as_deref()).map(|_| ())
    }

    pub fn wait(&self) -> io::Result<ExitStatus> {
        loop {
            if let Some(message) = lock(&self.kill_error).clone() {
                return Err(io::Error::other(message));
            }
            if let Some(reaped) = self.poll_exit()? {
                self.note_exit(&reaped);
                return Ok(reaped.status);
            }
            thread::sleep(WAIT_POLL);
        }
    }

    /// The child's exit, once it has one. The first reap records it, and every later call returns that
    /// record, so the processor time is never lost to a second reap.
    fn poll_exit(&self) -> io::Result<Option<Reaped>> {
        let mut child = lock(&self.child);
        if let Some(done) = *lock(&self.exit) {
            return Ok(Some(done));
        }
        let reaped = reap_nonblocking(&mut child)?;
        if let Some(done) = reaped {
            *lock(&self.exit) = Some(done);
        }
        Ok(reaped)
    }

    /// The processor time the child used, from the scope's own accounting. The file is read once more
    /// here, while the scope may still exist, and the watchdog's last reading is the fallback. The
    /// rusage figure can only raise the total, and it is used only when the scope gave a reading. None
    /// when there is no reading at all, so the caller says so rather than guessing.
    fn measured_cpu(&self, reaped: &Reaped) -> Option<Duration> {
        let final_read = self
            .cpu_stat
            .as_deref()
            .and_then(|path| read_usage(path).ok());
        let last_sample = *lock(&self.cpu_sample);
        final_read
            .into_iter()
            .chain(last_sample)
            .max()
            .map(|scope| scope.max(reaped.cpu))
    }

    /// Records why the child ended when the watchdog did not stop it: a processor-time limit when the
    /// measured time reached the limit, or a plain statement that the stop could not be measured. A stop
    /// the watchdog made first, or a wall deadline kill, keeps its own reason.
    fn note_exit(&self, reaped: &Reaped) {
        if self.timed_out() {
            return;
        }
        let Some(cpu) = self.measured_cpu(reaped) else {
            if killed_like_a_limit(&reaped.status) {
                set_once(
                    &self.stop,
                    StopCause {
                        reason: REASON_CPU_UNREADABLE,
                        detail: format!(
                            "the child ended with {}, and its processor time could not be read, so the stop is not counted as a time limit",
                            reaped.status
                        ),
                    },
                );
            }
            return;
        };
        if !ended_at_time_limit(&reaped.status, cpu, self.cpu_limit) {
            return;
        }
        set_once(
            &self.stop,
            StopCause {
                reason: REASON_TIME_LIMIT,
                detail: format!(
                    "the child ended with {}, after {:.2} seconds of processor time at or past its {} second limit",
                    reaped.status,
                    cpu.as_secs_f64(),
                    self.cpu_limit.as_secs()
                ),
            },
        );
    }

    pub fn timed_out(&self) -> bool {
        self.timed_out.load(Ordering::SeqCst)
    }

    /// Why the watchdog stopped the child over its scratch space, or None when it did not.
    pub fn stop_cause(&self) -> Option<StopCause> {
        lock(&self.stop).clone()
    }

    pub fn stderr_tail(&self) -> String {
        String::from_utf8_lossy(&lock(&self.stderr).bytes).into_owned()
    }

    /// How many bytes of error output were dropped to keep `stderr_tail` within its cap. Zero means the
    /// tail is the whole output.
    pub fn stderr_dropped(&self) -> u64 {
        lock(&self.stderr).dropped
    }
}

/// The watchdog loop. Returns once the child is stopped or the handle is released.
fn watch_child(watch: &Watch, stop_rx: &Receiver<()>, wall: Duration, scratch: &ScratchWatch) {
    let started = Instant::now();
    let mut last_scratch_check = started;
    loop {
        let remaining = wall.saturating_sub(started.elapsed());
        match stop_rx.recv_timeout(remaining.min(CPU_SAMPLE_TICK)) {
            Ok(()) | Err(RecvTimeoutError::Disconnected) => {
                if let Err(err) = kill_if_running(&watch.child, &watch.exit, watch.scope.as_deref())
                {
                    record(
                        &watch.kill_error,
                        format!("the kill on release failed: {err}"),
                    );
                }
                return;
            }
            Err(RecvTimeoutError::Timeout) => {
                // A read fails once the scope has ended, which is normal near the end. The end is then
                // judged from the last reading that worked, or reported as unmeasured if none did.
                if let Some(path) = &watch.cpu_stat {
                    if let Ok(used) = read_usage(path) {
                        *lock(&watch.cpu_sample) = Some(used);
                    }
                }
                if started.elapsed() >= wall {
                    match kill_if_running(&watch.child, &watch.exit, watch.scope.as_deref()) {
                        Ok(true) => watch.timed_out.store(true, Ordering::SeqCst),
                        Ok(false) => {}
                        Err(err) => record(
                            &watch.kill_error,
                            format!("the wall deadline kill failed: {err}"),
                        ),
                    }
                    return;
                }
                if last_scratch_check.elapsed() < SCRATCH_TICK {
                    continue;
                }
                last_scratch_check = Instant::now();
                if let Some(cause) = scratch_cause(scratch) {
                    set_once(&watch.stop, cause);
                    if let Err(err) =
                        kill_if_running(&watch.child, &watch.exit, watch.scope.as_deref())
                    {
                        record(
                            &watch.kill_error,
                            format!("the scratch space kill failed: {err}"),
                        );
                    }
                    return;
                }
            }
        }
    }
}

/// Measures the scratch folder once. Returns the cause to stop the child for, or None when it is
/// within its cap.
pub(crate) fn scratch_cause(scratch: &ScratchWatch) -> Option<StopCause> {
    match check_scratch(&scratch.dir, scratch.cap_bytes) {
        ScratchCheck::Within => None,
        ScratchCheck::Over => Some(StopCause {
            reason: REASON_SCRATCH_FULL,
            detail: format!(
                "the scratch folder {} passed its {} byte cap",
                scratch.dir.display(),
                scratch.cap_bytes
            ),
        }),
        ScratchCheck::Unreadable(why) => Some(StopCause {
            reason: REASON_SCRATCH_UNREADABLE,
            detail: format!("the scratch folder could not be measured: {why}"),
        }),
    }
}

/// Measures a folder against a byte cap with the production bounds.
pub fn check_scratch(dir: &Path, cap_bytes: u64) -> ScratchCheck {
    check_scratch_bounded(dir, cap_bytes, SCRATCH_MAX_ENTRIES, SCRATCH_MAX_DEPTH)
}

/// The walk behind `check_scratch`, with the bounds given. Regular files count their length; symlinks
/// and other special entries are never followed and take no space here. The walk stops at the first
/// byte past the cap, so one measurement never costs more than the bounds allow. An entry that
/// vanishes mid-walk is skipped, because the model may delete its own temporary files; any other read
/// failure, or a folder past a bound, is `Unreadable`.
pub fn check_scratch_bounded(
    dir: &Path,
    cap_bytes: u64,
    max_entries: usize,
    max_depth: usize,
) -> ScratchCheck {
    let mut total: u64 = 0;
    let mut visited: usize = 0;
    let mut pending: Vec<(PathBuf, usize)> = vec![(dir.to_path_buf(), 0)];
    while let Some((folder, depth)) = pending.pop() {
        let entries = match fs::read_dir(&folder) {
            Ok(entries) => entries,
            Err(err) if err.kind() == io::ErrorKind::NotFound && folder != dir => continue,
            Err(err) => return ScratchCheck::Unreadable(format!("{}: {err}", folder.display())),
        };
        for entry in entries {
            let path = match entry {
                Ok(entry) => entry.path(),
                Err(err) => {
                    return ScratchCheck::Unreadable(format!("{}: {err}", folder.display()))
                }
            };
            visited += 1;
            if visited > max_entries {
                return ScratchCheck::Unreadable(format!("more than {max_entries} entries"));
            }
            let meta = match fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                Err(err) => return ScratchCheck::Unreadable(format!("{}: {err}", path.display())),
            };
            let kind = meta.file_type();
            if kind.is_dir() {
                if depth + 1 > max_depth {
                    return ScratchCheck::Unreadable(format!(
                        "more than {max_depth} folder levels"
                    ));
                }
                pending.push((path, depth + 1));
            } else if kind.is_file() {
                total = total.saturating_add(meta.len());
                if total > cap_bytes {
                    return ScratchCheck::Over;
                }
            }
        }
    }
    ScratchCheck::Within
}

/// Kills the child's whole session if it is still running. Returns whether a kill was sent. The check,
/// the reap and the kill all happen under the child's lock, and a reaped child is never signalled, so a
/// pid that has been reaped is never reused for a signal.
fn kill_if_running(
    child: &Mutex<Child>,
    exit: &Mutex<Option<Reaped>>,
    scope: Option<&Path>,
) -> io::Result<bool> {
    let mut guard = lock(child);
    if lock(exit).is_some() {
        return Ok(false);
    }
    if let Some(reaped) = reap_nonblocking(&mut guard)? {
        *lock(exit) = Some(reaped);
        return Ok(false);
    }
    kill_session(&mut guard, scope)?;
    Ok(true)
}

/// Ends the child's whole tree. The scope's `cgroup.kill` reaches every process in it, whatever its
/// parent, so it is the kill. Without a scope, or when the scope cannot be written, only the process
/// group is signalled, and the log says so.
#[cfg(unix)]
fn kill_session(child: &mut Child, scope: Option<&Path>) -> io::Result<()> {
    let ended_by_scope = match scope {
        Some(folder) => match scopes::kill_scope(folder) {
            Ok(()) => true,
            Err(err) => {
                eprintln!(
                    "senbonzakura-cage: the scope {} could not be killed ({err}), so only the process group is signalled",
                    folder.display()
                );
                false
            }
        },
        None => {
            eprintln!(
                "senbonzakura-cage: this child has no scope, so only the process group is signalled"
            );
            false
        }
    };
    if !ended_by_scope {
        signal_process_group(child)?;
    }
    match child.kill() {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::InvalidInput => Ok(()),
        Err(err) => Err(err),
    }
}

/// Signals the child's process group. This does not reach the wall: bwrap runs with --new-session,
/// which moves it into a session of its own, so the group holds only the wrapper. It is the fallback
/// for a child with no scope, and the scope is what ends the wall.
#[cfg(unix)]
fn signal_process_group(child: &Child) -> io::Result<()> {
    extern "C" {
        fn killpg(pgrp: i32, sig: i32) -> i32;
    }
    const SIGKILL: i32 = 9;
    const ESRCH: i32 = 3;
    let pid = i32::try_from(child.id())
        .map_err(|_| io::Error::other("the child's process id does not fit in a signal target"))?;
    // SAFETY: killpg takes a process group id and a signal number, with no pointers.
    let rc = unsafe { killpg(pid, SIGKILL) };
    if rc != 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(ESRCH) {
            return Err(err);
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn kill_session(child: &mut Child, _scope: Option<&Path>) -> io::Result<()> {
    match child.kill() {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::InvalidInput => Ok(()),
        Err(err) => Err(err),
    }
}

/// The newest error output the parent keeps, and how many older bytes were dropped to keep it bounded.
#[derive(Default)]
pub(crate) struct StderrTail {
    pub(crate) bytes: Vec<u8>,
    pub(crate) dropped: u64,
}

/// Appends `chunk` to the tail and drops the oldest bytes past `STDERR_TAIL_BYTES`, counting them.
fn append_tail(tail: &mut StderrTail, chunk: &[u8]) {
    tail.bytes.extend_from_slice(chunk);
    if tail.bytes.len() > STDERR_TAIL_BYTES {
        let excess = tail.bytes.len() - STDERR_TAIL_BYTES;
        tail.bytes.drain(..excess);
        tail.dropped += excess as u64;
    }
}

pub(crate) fn drain_stderr(mut pipe: ChildStderr, tail: &Mutex<StderrTail>) {
    let mut chunk = [0u8; 4096];
    loop {
        match pipe.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => append_tail(&mut lock(tail), &chunk[..n]),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

/// The error to return when a helper thread could not start. The child is killed first; if that
/// kill also fails, both failures are in the message, so neither is lost.
fn stop_after_failed_start(
    child: &Mutex<Child>,
    exit: &Mutex<Option<Reaped>>,
    scope: Option<&Path>,
    cause: io::Error,
) -> io::Error {
    match kill_if_running(child, exit, scope) {
        Ok(_) => cause,
        Err(kill) => io::Error::other(format!(
            "{cause}; and the child could not be stopped afterwards ({kill})"
        )),
    }
}

pub(crate) fn record(slot: &Mutex<Option<String>>, message: String) {
    let mut guard = lock(slot);
    if guard.is_none() {
        *guard = Some(message);
    }
}

pub(crate) fn set_once(slot: &Mutex<Option<StopCause>>, cause: StopCause) {
    let mut guard = lock(slot);
    if guard.is_none() {
        *guard = Some(cause);
    }
}

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // A poisoned lock only means another thread panicked while holding it. The data is a child
    // handle or a bounded buffer, both still valid, so the guard is taken and the work goes on.
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder under the system temporary directory, unique to this test and removed on drop.
    struct Folder(PathBuf);

    impl Folder {
        fn new(label: &str) -> Folder {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "senbonzakura-supervise-{label}-{}-{nanos}",
                std::process::id()
            ));
            fs::create_dir(&path).expect("the test folder is new");
            Folder(path)
        }

        fn file(&self, name: &str, bytes: usize) {
            fs::write(self.0.join(name), vec![b'x'; bytes]).expect("the test file is written");
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn scratch_within_its_cap_is_within() {
        let dir = Folder::new("within");
        dir.file("a", 40);
        assert_eq!(check_scratch(&dir.0, 100), ScratchCheck::Within);
    }

    #[test]
    fn scratch_bytes_add_up_across_folders_and_go_over() {
        let dir = Folder::new("over");
        fs::create_dir(dir.0.join("sub")).expect("subfolder");
        fs::write(dir.0.join("a"), vec![b'x'; 60]).expect("write");
        fs::write(dir.0.join("sub").join("b"), vec![b'x'; 60]).expect("write");
        assert_eq!(
            check_scratch(&dir.0, 100),
            ScratchCheck::Over,
            "two 60 byte files are 120 bytes"
        );
        assert_eq!(
            check_scratch(&dir.0, 120),
            ScratchCheck::Within,
            "the cap is inclusive of its own size"
        );
    }

    /// Creating a symlink on Windows needs a privilege a normal account does not hold, so this case
    /// runs on Unix only.
    #[cfg(unix)]
    #[test]
    fn a_symlink_to_a_big_file_outside_is_not_counted_or_followed() {
        use std::os::unix::fs::symlink;
        let outside = Folder::new("outside");
        outside.file("big", 10_000);
        let dir = Folder::new("links");
        symlink(outside.0.join("big"), dir.0.join("link")).expect("symlink");
        symlink(&outside.0, dir.0.join("linkdir")).expect("symlink to folder");
        assert_eq!(check_scratch(&dir.0, 100), ScratchCheck::Within);
    }

    #[test]
    fn too_many_entries_is_unreadable_not_counted_forever() {
        let dir = Folder::new("entries");
        dir.file("a", 1);
        dir.file("b", 1);
        dir.file("c", 1);
        assert!(matches!(
            check_scratch_bounded(&dir.0, 100, 2, 4),
            ScratchCheck::Unreadable(_)
        ));
        assert_eq!(
            check_scratch_bounded(&dir.0, 100, 3, 4),
            ScratchCheck::Within
        );
    }

    #[test]
    fn a_cpu_stat_file_with_no_usage_line_is_an_error_naming_the_file() {
        let dir = Folder::new("usage");
        let stat = dir.0.join("cpu.stat");
        fs::write(&stat, "user_usec 5\nsystem_usec 7\n").expect("the test file is written");
        let err = read_usage(&stat).expect_err("a file with no usage line is refused");
        assert!(err.to_string().contains("has no usage_usec line"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_whose_entries_cannot_be_stat_ed_is_unreadable() {
        use std::os::unix::fs::PermissionsExt;
        let dir = Folder::new("stat");
        let inner = dir.0.join("locked");
        fs::create_dir(&inner).expect("the folder is made");
        fs::write(inner.join("weights"), b"x").expect("the test file is written");
        // Readable but not searchable: the names list, and no entry can be looked up.
        fs::set_permissions(&inner, fs::Permissions::from_mode(0o400)).expect("the mode is set");
        let result = check_scratch_bounded(&dir.0, 100, 10, 4);
        fs::set_permissions(&inner, fs::Permissions::from_mode(0o700))
            .expect("the mode is restored");
        assert!(
            matches!(result, ScratchCheck::Unreadable(_)),
            "an entry that cannot be looked up must be unreadable, not within"
        );
    }

    #[test]
    fn the_first_recorded_failure_is_the_one_kept() {
        let slot = Mutex::new(None);
        record(&slot, "first".into());
        record(&slot, "second".into());
        assert_eq!(lock(&slot).clone(), Some("first".to_string()));
    }

    #[cfg(unix)]
    #[test]
    fn a_thread_that_cannot_start_stops_the_child_and_keeps_the_cause() {
        use std::os::unix::process::{CommandExt, ExitStatusExt};
        use std::process::Command;
        let child = Command::new("sleep")
            .arg("60")
            .process_group(0)
            .spawn()
            .expect("sleep starts");
        let child = Mutex::new(child);
        let exit = Mutex::new(None);
        let err = stop_after_failed_start(
            &child,
            &exit,
            None,
            io::Error::other("no thread for the reader"),
        );
        assert_eq!(err.to_string(), "no thread for the reader");
        // SIGKILL cannot be ignored, so this blocking wait returns at once; try_wait could race it.
        let status = lock(&child).wait().expect("the child is reaped");
        assert_eq!(
            status.signal(),
            Some(9),
            "the child was killed, not left running"
        );
    }

    #[test]
    fn folders_past_the_depth_bound_are_unreadable() {
        let dir = Folder::new("depth");
        fs::create_dir_all(dir.0.join("one").join("two")).expect("nested folders");
        assert!(matches!(
            check_scratch_bounded(&dir.0, 100, 10, 1),
            ScratchCheck::Unreadable(_)
        ));
        assert_eq!(
            check_scratch_bounded(&dir.0, 100, 10, 2),
            ScratchCheck::Within
        );
    }

    #[test]
    fn a_missing_scratch_root_is_unreadable() {
        let dir = Folder::new("gone");
        let gone = dir.0.join("never-made");
        assert!(matches!(
            check_scratch(&gone, 100),
            ScratchCheck::Unreadable(_)
        ));
    }

    #[test]
    fn the_production_bounds_are_the_documented_values() {
        assert_eq!(SCRATCH_MAX_ENTRIES, 100_000);
        assert_eq!(SCRATCH_MAX_DEPTH, 32);
        assert_eq!(SCRATCH_TICK, Duration::from_secs(1));
    }

    #[test]
    fn a_scratch_cause_names_the_cap_in_the_log_detail() {
        let dir = Folder::new("cause");
        dir.file("a", 200);
        let cause = scratch_cause(&ScratchWatch {
            dir: dir.0.clone(),
            cap_bytes: 100,
        })
        .expect("over the cap");
        assert_eq!(cause.reason, REASON_SCRATCH_FULL);
        assert!(
            cause.detail.contains("100 byte cap"),
            "the log says which cap was passed: {}",
            cause.detail
        );
        assert!(scratch_cause(&ScratchWatch {
            dir: dir.0.clone(),
            cap_bytes: 1000
        })
        .is_none());
    }
}
