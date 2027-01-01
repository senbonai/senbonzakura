// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The wall with more than the two folders: further folders for one run, places inside them it may not change,
//! and the internet when the caller asks for it. The job, the container, the environment and the watchdog are
//! the ones `launch` uses, so there is one wall.

use super::*;

const GRANT_ACCESS: u32 = 1;
const NO_INHERITANCE: u32 = 0;
/// What is inside takes the entry, and the folder itself does not.
const INSIDE_ONLY: u32 = SUB_CONTAINERS_AND_OBJECTS_INHERIT | 8;
const DELETE: u32 = 0x0001_0000;
const INHERITED_ACE: u8 = 0x10;
const SE_DACL_PROTECTED: u16 = 0x1000;
const PROTECTED_DACL: u32 = 0x8000_0000;
const UNPROTECTED_DACL: u32 = 0x2000_0000;
/// The internet, and nothing on this computer or the local network.
const INTERNET_CLIENT: &str = "S-1-15-3-1";

/// What a run is given beyond the model and scratch folders.
#[derive(Debug, Clone, Default)]
pub struct Opening {
    /// Folders the run may read and change.
    pub writable: Vec<PathBuf>,
    /// Folders or files inside those that it may read and not change, delete or rename.
    pub unchangeable: Vec<PathBuf>,
    /// Folders it may not delete or rename, while their contents stay as `writable` has them.
    pub unmovable: Vec<PathBuf>,
    pub internet: bool,
    /// The most processes the tree may hold at once.
    pub processes: u32,
    /// Where the child starts; the scratch folder when None.
    pub start: Option<PathBuf>,
    /// Variables set over the wall's own, or taken away when the value is None.
    pub env: Vec<(String, Option<String>)>,
}

/// A started child. Its input is closed, and its error output is the caller's to read; the watchdog ends the
/// tree when user and kernel processor time together pass `cpu_seconds`.
pub struct Opened {
    pub child: CageChild,
    pub stderr: ChildStderr,
}

#[link(name = "advapi32")]
extern "system" {
    fn GetSecurityDescriptorControl(
        descriptor: *mut c_void,
        control: *mut u16,
        revision: *mut u32,
    ) -> BOOL;
}

/// One folder or file whose access list stopped taking its parent's for the length of a run. Windows ignores a
/// denying entry for an AppContainer, so keeping a run out of something inside a folder it was given means
/// keeping the folder's entry from reaching it.
pub(super) struct Shielded {
    path: PathBuf,
    /// The descriptor read before the change, which `dacl` points into.
    descriptor: usize,
    dacl: usize,
    protected: bool,
}

impl Drop for Shielded {
    fn drop(&mut self) {
        // SAFETY: the descriptor was allocated by the read for this value to release.
        unsafe {
            LocalFree(self.descriptor as *mut c_void);
        }
    }
}

fn write_dacl(path: &Path, dacl: *mut c_void, inheritance: u32) -> Result<(), String> {
    let mut name = wide_path(path);
    // SAFETY: `name` is a live, NUL ended buffer and `dacl` is a live access list.
    check_status(
        unsafe {
            SetNamedSecurityInfoW(
                name.as_mut_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | inheritance,
                null_mut(),
                null_mut(),
                dacl,
                null_mut(),
            )
        },
        &format!("writing the access list of {}", path.display()),
    )
}

/// A copy of an access list with every entry marked as the object's own.
///
/// # Safety
/// `dacl` must point at a whole access list.
unsafe fn own_entries(dacl: *const u8) -> Vec<u32> {
    let size = usize::from(dacl.add(2).cast::<u16>().read_unaligned());
    let count = dacl.add(4).cast::<u16>().read_unaligned();
    let mut copy = vec![0u32; size.div_ceil(4)];
    let bytes = copy.as_mut_ptr().cast::<u8>();
    std::ptr::copy_nonoverlapping(dacl, bytes, size);
    let mut at = 8;
    for _ in 0..count {
        *bytes.add(at + 1) &= !INHERITED_ACE;
        at += usize::from(bytes.add(at + 2).cast::<u16>().read_unaligned());
    }
    copy
}

impl Shielded {
    /// Makes the access list of `path` its own, holding what it held, and records how it was in `into` before
    /// anything is written.
    fn take(path: &Path, into: &mut Vec<Shielded>) -> Result<(), String> {
        let (dacl, descriptor) = read_dacl(path)?;
        let mut control = 0u16;
        let mut revision = 0u32;
        // SAFETY: the descriptor is the one just read and both out values are live locals.
        let read = check(
            unsafe { GetSecurityDescriptorControl(descriptor, &mut control, &mut revision) },
            "GetSecurityDescriptorControl",
        );
        let held = Shielded {
            path: path.to_path_buf(),
            descriptor: descriptor as usize,
            dacl: dacl as usize,
            protected: control & SE_DACL_PROTECTED != 0,
        };
        read?;
        // SAFETY: `dacl` is the object's own list, kept alive by `held`.
        let mut own = unsafe { own_entries(dacl.cast()) };
        into.push(held);
        write_dacl(path, own.as_mut_ptr().cast(), PROTECTED_DACL)
    }

    pub(super) fn restore(&self) -> Result<(), String> {
        if !self.path.exists() {
            return Ok(());
        }
        let inheritance = if self.protected {
            PROTECTED_DACL
        } else {
            UNPROTECTED_DACL
        };
        write_dacl(&self.path, self.dacl as *mut c_void, inheritance)
    }
}

/// The paths that no other of them holds.
fn outermost(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let all = paths.clone();
    let mut kept: Vec<PathBuf> = paths
        .into_iter()
        .filter(|path| {
            !all.iter()
                .any(|other| other != path && path.starts_with(other))
        })
        .collect();
    kept.sort();
    kept.dedup();
    kept
}

fn internet_capability() -> Result<Sid, String> {
    let text = wide(INTERNET_CLIENT);
    let mut sid: PSID = null_mut();
    // SAFETY: `text` is a live, NUL ended buffer and `sid` receives one identifier.
    check(
        unsafe { ConvertStringSidToSidW(text.as_ptr(), &mut sid) },
        "ConvertStringSidToSidW",
    )?;
    Ok(Sid {
        ptr: sid as usize,
        free: SidFree::LocalFree,
    })
}

/// A folder or file that may carry an entry for a run: on a drive, not a whole one, not one that holds the
/// person's profile, and written as its real path so that a link cannot send the entry elsewhere.
fn real_target(path: &Path, profile: Option<&str>) -> Result<PathBuf, CageRefusal> {
    let meta = fs::symlink_metadata(path)
        .map_err(|err| folder_refusal(format!("{} cannot be read: {err}", path.display())))?;
    if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(folder_refusal(format!("{} is a link", path.display())));
    }
    let real = canonical_plain(path)
        .map_err(|err| folder_refusal(format!("{} cannot be resolved: {err}", path.display())))?;
    super::super::grantable(&real.to_string_lossy(), profile).map_err(folder_refusal)?;
    Ok(real)
}

impl WindowsAppContainer {
    /// Starts `spec.entry` inside the wall with the opening. Nothing runs unless every folder could be given
    /// and every exception to it could be written.
    pub fn open(
        &self,
        spec: &CageSpec,
        launch: &Launch,
        opening: &Opening,
    ) -> Result<Opened, CageRefusal> {
        let real = prepare_folders(spec)?;
        let setup = |detail: String| CageRefusal::new(REASON_WINDOWS_SETUP, detail);
        let start_failed = |detail: String| CageRefusal::new(REASON_START_FAILED, detail);
        let profile_dir = std::env::var("USERPROFILE").ok().map(|p| plain_path(&p));
        let resolve = |paths: &[PathBuf]| -> Result<Vec<PathBuf>, CageRefusal> {
            paths
                .iter()
                .map(|path| real_target(path, profile_dir.as_deref()))
                .collect()
        };
        let writable = resolve(&opening.writable)?;
        let unchangeable = resolve(&opening.unchangeable)?;
        let unmovable = resolve(&opening.unmovable)?;
        let start = match &opening.start {
            Some(folder) => real_target(folder, profile_dir.as_deref())?,
            None => real.scratch_dir.clone(),
        };

        let runtime = runtime_capability().map_err(setup)?;
        for folder in runtime_folders(&real) {
            if !runtime_readable(&folder, runtime).map_err(setup)? {
                edit_dacl(&folder, runtime.raw(), SET_ACCESS, READ_EXECUTE_MASK).map_err(setup)?;
            }
        }
        let internet = if opening.internet {
            Some(internet_capability().map_err(setup)?)
        } else {
            None
        };
        let profile = Profile::create().map_err(setup)?;
        make_scratch_layout(&real.scratch_dir, &profile.name).map_err(|err| {
            folder_refusal(format!("the scratch folder could not be laid out: {err}"))
        })?;
        let mut cleanup = Cleanup {
            granted: Vec::new(),
            profile,
            screen: false,
            shielded: Vec::new(),
        };
        cleanup.grant_screen().map_err(setup)?;
        // Before anything is given, so no entry of this run ever reaches what it may not change.
        let mut unmovable = unmovable;
        unmovable.sort();
        unmovable.dedup();
        let unchangeable = outermost(unchangeable);
        for path in unmovable.iter().chain(&unchangeable) {
            Shielded::take(path, &mut cleanup.shielded).map_err(setup)?;
        }
        // A folder the run is given, or one it may not move, can be filled and emptied but not renamed or
        // deleted itself.
        let held = [
            (SET_ACCESS, MODIFY_MASK & !DELETE, NO_INHERITANCE),
            (GRANT_ACCESS, MODIFY_MASK, INSIDE_ONLY),
        ];
        let read = [(
            SET_ACCESS,
            READ_EXECUTE_MASK,
            SUB_CONTAINERS_AND_OBJECTS_INHERIT,
        )];
        let all = [(SET_ACCESS, MODIFY_MASK, SUB_CONTAINERS_AND_OBJECTS_INHERIT)];
        let grants = std::iter::once((&real.model_dir, &read[..]))
            .chain(std::iter::once((&real.scratch_dir, &all[..])))
            .chain(writable.iter().map(|path| (path, &held[..])))
            .chain(unmovable.iter().map(|path| (path, &held[..])))
            .chain(unchangeable.iter().map(|path| (path, &read[..])));
        for (path, entries) in grants {
            // Recorded before the write, so a half done write is still undone.
            cleanup.granted.push(path.clone());
            edit_dacl_entries(path, cleanup.profile.sid.raw(), entries).map_err(setup)?;
        }

        let null_device = open_null_device().map_err(setup)?;
        let mut vars = child_environment(&real, &system_root());
        for (name, value) in &opening.env {
            vars.retain(|(have, _)| !have.eq_ignore_ascii_case(name));
            if let Some(value) = value {
                vars.push((name.clone(), value.clone()));
            }
        }
        vars.push((
            NULL_HANDLE_VARIABLE.to_string(),
            (null_device.raw() as usize).to_string(),
        ));
        let environment = environment_block(&vars);
        let mut capabilities = vec![runtime.raw()];
        capabilities.extend(internet.as_ref().map(Sid::raw));
        let started = start_child(
            &real,
            &cleanup.profile.sid,
            &capabilities,
            &null_device,
            &environment,
            &start,
        )
        .map_err(start_failed)?;
        drop(null_device);
        let ended_badly = |process: &Handle, detail: String| {
            // SAFETY: the process handle is the live one just made.
            unsafe {
                TerminateProcess(process.raw(), 1);
            }
            CageRefusal::new(REASON_START_FAILED, detail)
        };
        let mut plan = job_plan(&real, launch);
        plan.processes = opening
            .processes
            .max(super::super::MIN_PROCESS_LIMIT as u32);
        let job = match make_job(&plan) {
            Ok(job) => job,
            Err(detail) => return Err(ended_badly(&started.process, detail)),
        };
        // SAFETY: both handles are live and owned here.
        if let Err(detail) = check(
            unsafe { AssignProcessToJobObject(job.raw(), started.process.raw()) },
            "AssignProcessToJobObject",
        ) {
            return Err(ended_badly(&started.process, detail));
        }
        // SAFETY: the thread handle is the live, suspended main thread of the child.
        if unsafe { ResumeThread(started.thread.raw()) } == u32::MAX {
            let detail = format!("ResumeThread failed, Windows error {}", last_error());
            return Err(ended_badly(&started.process, detail));
        }
        let Started {
            process,
            thread,
            pid,
            stdin,
            stdout,
            stderr,
        } = started;
        drop(thread);
        drop(stdin);
        let shared = Shared::new(
            process,
            job,
            pid,
            Duration::from_secs(real.cpu_seconds),
            cleanup,
        );
        shared.cap_total_cpu.store(true, Ordering::SeqCst);
        let no_input = open_null_device().map_err(setup)?;
        let supervised = WinSupervised::start(
            shared,
            Duration::from_secs(real.wall_seconds),
            ScratchWatch {
                dir: real.scratch_dir.clone(),
                cap_bytes: real.scratch_cap_bytes,
            },
            None,
        )
        .map_err(|err| start_failed(io_failure("the watchdog could not start", &err)))?;
        Ok(Opened {
            child: CageChild {
                stdin: Mutex::new(ChildStdin::from(no_input.into_owned())),
                stdout: Mutex::new(ChildStdout::from(stdout.into_owned())),
                notice: launch.notice.clone(),
                available_bytes: launch.available_bytes,
                address_space_bytes: launch.memory_bytes,
                inner: Inner::Windows(supervised),
            },
            stderr: ChildStderr::from(stderr.into_owned()),
        })
    }
}
