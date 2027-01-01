// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The calls into Windows. See the parent module for what the wall holds and what it does not.
//!
//! Every Win32 declaration is by hand, with the layout checked at compile time where a call reads or
//! writes a struct. Every call that can fail is checked, and a failure is a plain `String` for the log:
//! the person sees only the launcher's own sentence.
//!
//! ORDER OF A LAUNCH. Make this run's AppContainer profile; make the app's program folders readable to
//! the runtime capability if they are not already; write the run's own read entry on the model folder and
//! modify entry on the scratch folder; where the window station does not admit AppContainers, write the
//! run's own entry on it and on the desktop; make the job; start the child suspended inside the AppContainer
//! with only its three pipe ends and the null device inherited; put it in the job; let it run. Anything that fails on the way
//! unwinds what was done: the entries are removed, the profile is deleted, a started child is ended.

#![allow(non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

use std::ffi::c_void;
use std::fs;
use std::io;
use std::mem::{size_of, zeroed};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::MetadataExt;
use std::os::windows::io::{FromRawHandle, OwnedHandle, RawHandle};
use std::os::windows::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{ChildStderr, ChildStdin, ChildStdout, ExitStatus};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use super::super::supervise::{
    drain_stderr, ended_at_time_limit, lock, record, scratch_cause, set_once, ScratchWatch,
    StderrTail, StopCause, CPU_SAMPLE_TICK,
};
use super::super::{
    Backend, CageChild, CageRefusal, CageSpec, GpuIsolation, Inner, Launch, REASON_START_FAILED,
    REASON_TIME_LIMIT, REASON_WINDOWS_SETUP,
};
use super::{
    canonical_plain, check_spec, child_environment, command_line, environment_block,
    folder_refusal, job_plan, plain_path, profile_name, runtime_folders, spec_refusal, JobPlan,
    NULL_HANDLE_VARIABLE, RUNTIME_CAPABILITY, WINDOWS_SCRATCH_TICK,
};

type HANDLE = *mut c_void;
type PSID = *mut c_void;
type HRESULT = i32;
type BOOL = i32;
type PCWSTR = *const u16;
type PWSTR = *mut u16;

const INVALID_HANDLE_VALUE: HANDLE = usize::MAX as HANDLE;
const TRUE: BOOL = 1;
const TOKEN_QUERY: u32 = 0x0008;
const TOKEN_IS_APP_CONTAINER_CLASS: u32 = 29;
const TOKEN_CAPABILITIES_CLASS: u32 = 30;
const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
const FILE_SHARE_READ_WRITE: u32 = 3;
const OPEN_EXISTING: u32 = 3;
/// The size of each pipe's buffer, in bytes.
const PIPE_BUFFER: u32 = 64 * 1024;
const STARTF_USESTDHANDLES: u32 = 0x100;
const CREATE_SUSPENDED: u32 = 0x0000_0004;
const CREATE_UNICODE_ENVIRONMENT: u32 = 0x0000_0400;
const EXTENDED_STARTUPINFO_PRESENT: u32 = 0x0008_0000;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const PROC_THREAD_ATTRIBUTE_HANDLE_LIST: usize = 0x0002_0002;
const PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY: usize = 0x0002_0007;
const PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES: usize = 0x0002_0009;
/// Images are never loaded from a network share, and no extension point (a shim, an input method) loads.
const MITIGATION_POLICY: u64 = (1u64 << 52) | (1u64 << 32);
const JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS: i32 = 1;
const JOB_OBJECT_BASIC_UI_RESTRICTIONS_CLASS: i32 = 4;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
const JOB_OBJECT_LIMIT_JOB_TIME: u32 = 0x0000_0004;
const JOB_OBJECT_LIMIT_ACTIVE_PROCESS: u32 = 0x0000_0008;
const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
const JOB_OBJECT_LIMIT_JOB_MEMORY: u32 = 0x0000_0200;
const JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION: u32 = 0x0000_0400;
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
/// Desktop, display settings, exit windows, global atoms, other processes' user handles, both clipboards
/// and system parameters: every user interface limit the job offers.
const JOB_OBJECT_UILIMIT_ALL: u32 = 0xFF;
const WAIT_OBJECT_0: u32 = 0;
const SE_FILE_OBJECT: u32 = 1;
const SE_WINDOW_OBJECT: u32 = 7;
const UOI_NAME: i32 = 2;
/// Read the attributes and the desktop list, use the atom table and read the access list of a window station.
const STATION_MASK: u32 = 0x0002_0023;
/// Read, create and write objects on a desktop, list them and read its access list.
const DESKTOP_MASK: u32 = 0x0002_00C7;
const DACL_SECURITY_INFORMATION: u32 = 4;
const SET_ACCESS: u32 = 2;
const REVOKE_ACCESS: u32 = 4;
const TRUSTEE_IS_SID: u32 = 0;
const TRUSTEE_IS_UNKNOWN: u32 = 0;
const NO_MULTIPLE_TRUSTEE: u32 = 0;
const SUB_CONTAINERS_AND_OBJECTS_INHERIT: u32 = 3;
const SE_GROUP_ENABLED: u32 = 4;
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
/// Read and execute: `FILE_GENERIC_READ | FILE_GENERIC_EXECUTE`.
const READ_EXECUTE_MASK: u32 = 0x0012_00A9;
/// Modify: read, write, execute and delete.
const MODIFY_MASK: u32 = 0x0013_01BF;
const HRESULT_ALREADY_EXISTS: u32 = 0x8007_00B7;
const ERROR_BROKEN_PIPE: u32 = 109;
/// How long the end of a run waits for the child's exit to show once the job has been ended.
const END_WAIT_MS: u32 = 5_000;
/// How often `wait` looks for the child's exit.
const WAIT_POLL: Duration = Duration::from_millis(20);
/// How often a wait for output looks at the pipe.
const PEEK_POLL: Duration = Duration::from_millis(10);

#[repr(C)]
struct SECURITY_ATTRIBUTES {
    nLength: u32,
    lpSecurityDescriptor: *mut c_void,
    bInheritHandle: BOOL,
}

#[repr(C)]
struct STARTUPINFOW {
    cb: u32,
    lpReserved: PWSTR,
    lpDesktop: PWSTR,
    lpTitle: PWSTR,
    dwX: u32,
    dwY: u32,
    dwXSize: u32,
    dwYSize: u32,
    dwXCountChars: u32,
    dwYCountChars: u32,
    dwFillAttribute: u32,
    dwFlags: u32,
    wShowWindow: u16,
    cbReserved2: u16,
    lpReserved2: *mut u8,
    hStdInput: HANDLE,
    hStdOutput: HANDLE,
    hStdError: HANDLE,
}

#[repr(C)]
struct STARTUPINFOEXW {
    StartupInfo: STARTUPINFOW,
    lpAttributeList: *mut c_void,
}

#[repr(C)]
struct PROCESS_INFORMATION {
    hProcess: HANDLE,
    hThread: HANDLE,
    dwProcessId: u32,
    dwThreadId: u32,
}

#[repr(C)]
struct SID_AND_ATTRIBUTES {
    Sid: PSID,
    Attributes: u32,
}

#[repr(C)]
struct SECURITY_CAPABILITIES {
    AppContainerSid: PSID,
    Capabilities: *mut SID_AND_ATTRIBUTES,
    CapabilityCount: u32,
    Reserved: u32,
}

#[repr(C)]
struct TRUSTEE_W {
    pMultipleTrustee: *mut TRUSTEE_W,
    MultipleTrusteeOperation: u32,
    TrusteeForm: u32,
    TrusteeType: u32,
    ptstrName: *mut u16,
}

#[repr(C)]
struct EXPLICIT_ACCESS_W {
    grfAccessPermissions: u32,
    grfAccessMode: u32,
    grfInheritance: u32,
    Trustee: TRUSTEE_W,
}

#[repr(C)]
struct JOBOBJECT_BASIC_LIMIT_INFORMATION {
    PerProcessUserTimeLimit: i64,
    PerJobUserTimeLimit: i64,
    LimitFlags: u32,
    MinimumWorkingSetSize: usize,
    MaximumWorkingSetSize: usize,
    ActiveProcessLimit: u32,
    Affinity: usize,
    PriorityClass: u32,
    SchedulingClass: u32,
}

#[repr(C)]
struct IO_COUNTERS {
    ReadOperationCount: u64,
    WriteOperationCount: u64,
    OtherOperationCount: u64,
    ReadTransferCount: u64,
    WriteTransferCount: u64,
    OtherTransferCount: u64,
}

#[repr(C)]
struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION {
    BasicLimitInformation: JOBOBJECT_BASIC_LIMIT_INFORMATION,
    IoInfo: IO_COUNTERS,
    ProcessMemoryLimit: usize,
    JobMemoryLimit: usize,
    PeakProcessMemoryUsed: usize,
    PeakJobMemoryUsed: usize,
}

#[repr(C)]
struct JOBOBJECT_BASIC_UI_RESTRICTIONS {
    UIRestrictionsClass: u32,
}

#[repr(C)]
struct JOBOBJECT_BASIC_ACCOUNTING_INFORMATION {
    TotalUserTime: i64,
    TotalKernelTime: i64,
    ThisPeriodTotalUserTime: i64,
    ThisPeriodTotalKernelTime: i64,
    TotalPageFaultCount: u32,
    TotalProcesses: u32,
    ActiveProcesses: u32,
    TotalTerminatedProcesses: u32,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<STARTUPINFOEXW>() == 112);
    assert!(size_of::<SID_AND_ATTRIBUTES>() == 16);
    assert!(size_of::<SECURITY_CAPABILITIES>() == 24);
    assert!(size_of::<TRUSTEE_W>() == 32);
    assert!(size_of::<EXPLICIT_ACCESS_W>() == 48);
    assert!(size_of::<JOBOBJECT_BASIC_LIMIT_INFORMATION>() == 64);
    assert!(size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() == 144);
    assert!(size_of::<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION>() == 48);
};

#[link(name = "userenv")]
extern "system" {
    fn CreateAppContainerProfile(
        name: PCWSTR,
        display: PCWSTR,
        desc: PCWSTR,
        caps: *const SID_AND_ATTRIBUTES,
        cap_count: u32,
        sid: *mut PSID,
    ) -> HRESULT;
    fn DeleteAppContainerProfile(name: PCWSTR) -> HRESULT;
    fn DeriveAppContainerSidFromAppContainerName(name: PCWSTR, sid: *mut PSID) -> HRESULT;
}

#[link(name = "advapi32")]
extern "system" {
    fn FreeSid(sid: PSID) -> *mut c_void;
    fn GetNamedSecurityInfoW(
        name: PCWSTR,
        object_type: u32,
        info: u32,
        owner: *mut PSID,
        group: *mut PSID,
        dacl: *mut *mut c_void,
        sacl: *mut *mut c_void,
        descriptor: *mut *mut c_void,
    ) -> u32;
    fn SetNamedSecurityInfoW(
        name: PWSTR,
        object_type: u32,
        info: u32,
        owner: PSID,
        group: PSID,
        dacl: *mut c_void,
        sacl: *mut c_void,
    ) -> u32;
    fn GetSecurityInfo(
        handle: HANDLE,
        object_type: u32,
        info: u32,
        owner: *mut PSID,
        group: *mut PSID,
        dacl: *mut *mut c_void,
        sacl: *mut *mut c_void,
        descriptor: *mut *mut c_void,
    ) -> u32;
    fn SetSecurityInfo(
        handle: HANDLE,
        object_type: u32,
        info: u32,
        owner: PSID,
        group: PSID,
        dacl: *mut c_void,
        sacl: *mut c_void,
    ) -> u32;
    fn SetEntriesInAclW(
        count: u32,
        entries: *const EXPLICIT_ACCESS_W,
        old_acl: *const c_void,
        new_acl: *mut *mut c_void,
    ) -> u32;
    fn ConvertStringSidToSidW(text: PCWSTR, sid: *mut PSID) -> BOOL;
    fn OpenProcessToken(process: HANDLE, access: u32, token: *mut HANDLE) -> BOOL;
    fn GetTokenInformation(
        token: HANDLE,
        class: u32,
        information: *mut c_void,
        length: u32,
        returned: *mut u32,
    ) -> BOOL;
    fn EqualSid(first: PSID, second: PSID) -> BOOL;
    fn GetEffectiveRightsFromAclW(
        acl: *const c_void,
        trustee: *const TRUSTEE_W,
        rights: *mut u32,
    ) -> u32;
}

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryW(name: PCWSTR) -> HANDLE;
    fn GetProcAddress(module: HANDLE, name: *const u8) -> *const c_void;
    fn GetLastError() -> u32;
    fn GetCurrentProcess() -> HANDLE;
    fn GetCurrentThreadId() -> u32;
    fn LocalFree(mem: *mut c_void) -> *mut c_void;
    fn CloseHandle(h: HANDLE) -> BOOL;
    fn CreateNamedPipeW(
        name: PCWSTR,
        open_mode: u32,
        pipe_mode: u32,
        max_instances: u32,
        out_buffer: u32,
        in_buffer: u32,
        default_timeout: u32,
        sa: *const SECURITY_ATTRIBUTES,
    ) -> HANDLE;
    fn CreateFileW(
        name: PCWSTR,
        access: u32,
        share: u32,
        sa: *const SECURITY_ATTRIBUTES,
        disposition: u32,
        flags: u32,
        template: HANDLE,
    ) -> HANDLE;
    fn PeekNamedPipe(
        pipe: HANDLE,
        buffer: *mut c_void,
        size: u32,
        read: *mut u32,
        available: *mut u32,
        left: *mut u32,
    ) -> BOOL;
    fn InitializeProcThreadAttributeList(
        list: *mut c_void,
        count: u32,
        flags: u32,
        size: *mut usize,
    ) -> BOOL;
    fn UpdateProcThreadAttribute(
        list: *mut c_void,
        flags: u32,
        attr: usize,
        value: *mut c_void,
        size: usize,
        prev: *mut c_void,
        ret: *mut usize,
    ) -> BOOL;
    fn DeleteProcThreadAttributeList(list: *mut c_void);
    fn CreateProcessW(
        app: PCWSTR,
        cmd: PWSTR,
        pa: *const c_void,
        ta: *const c_void,
        inherit: BOOL,
        flags: u32,
        env: *const c_void,
        cwd: PCWSTR,
        si: *const c_void,
        pi: *mut PROCESS_INFORMATION,
    ) -> BOOL;
    fn CreateJobObjectW(attrs: *const c_void, name: PCWSTR) -> HANDLE;
    fn SetInformationJobObject(job: HANDLE, class: i32, info: *const c_void, len: u32) -> BOOL;
    fn QueryInformationJobObject(
        job: HANDLE,
        class: i32,
        info: *mut c_void,
        len: u32,
        ret: *mut u32,
    ) -> BOOL;
    fn AssignProcessToJobObject(job: HANDLE, process: HANDLE) -> BOOL;
    fn TerminateJobObject(job: HANDLE, code: u32) -> BOOL;
    fn TerminateProcess(process: HANDLE, code: u32) -> BOOL;
    fn ResumeThread(thread: HANDLE) -> u32;
    fn WaitForSingleObject(h: HANDLE, ms: u32) -> u32;
    fn GetExitCodeProcess(h: HANDLE, code: *mut u32) -> BOOL;
}

fn last_error() -> u32 {
    // SAFETY: GetLastError takes no arguments and reads the calling thread's own error value.
    unsafe { GetLastError() }
}

fn check(ok: BOOL, what: &str) -> Result<(), String> {
    if ok != 0 {
        Ok(())
    } else {
        Err(format!("{what} failed, Windows error {}", last_error()))
    }
}

fn check_hr(hr: HRESULT, what: &str) -> Result<(), String> {
    if hr >= 0 {
        Ok(())
    } else {
        Err(format!("{what} failed, HRESULT 0x{:08X}", hr as u32))
    }
}

fn check_status(code: u32, what: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed, Windows error {code}"))
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

fn wide_path(path: &Path) -> Vec<u16> {
    path.as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

/// A handle that is closed when it goes out of scope. Held as a number so it can cross threads.
struct Handle(usize);

impl Handle {
    fn new(raw: HANDLE) -> Handle {
        Handle(raw as usize)
    }

    fn raw(&self) -> HANDLE {
        self.0 as HANDLE
    }

    fn into_owned(self) -> OwnedHandle {
        let raw = self.0 as RawHandle;
        std::mem::forget(self);
        // SAFETY: `raw` is a handle this value owned and no longer closes, so exactly one owner remains.
        unsafe { OwnedHandle::from_raw_handle(raw) }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        if self.0 != 0 && self.0 != INVALID_HANDLE_VALUE as usize {
            // SAFETY: the handle is one this value owns and has not closed.
            unsafe {
                CloseHandle(self.raw());
            }
        }
    }
}

enum SidFree {
    FreeSid,
    LocalFree,
}

/// A security identifier, released the way the call that made it says.
struct Sid {
    ptr: usize,
    free: SidFree,
}

impl Sid {
    fn raw(&self) -> PSID {
        self.ptr as PSID
    }
}

impl Drop for Sid {
    fn drop(&mut self) {
        // SAFETY: the pointer came from the call named by `free`, which is the call that releases it.
        unsafe {
            match self.free {
                SidFree::FreeSid => {
                    FreeSid(self.raw());
                }
                SidFree::LocalFree => {
                    LocalFree(self.raw());
                }
            }
        }
    }
}

/// One run's AppContainer, deleted when this goes out of scope.
struct Profile {
    name: String,
    sid: Sid,
}

static PROFILE_SERIAL: AtomicU64 = AtomicU64::new(0);

fn next_profile_name() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    profile_name(
        std::process::id(),
        PROFILE_SERIAL.fetch_add(1, Ordering::SeqCst),
        nanos,
    )
}

impl Profile {
    fn create() -> Result<Profile, String> {
        let name = next_profile_name();
        let wide_name = wide(&name);
        let display = wide("Senbonzakura model wall");
        let description = wide("A profile made for one model run and deleted when it ends");
        let mut sid: PSID = null_mut();
        // SAFETY: every pointer is to a live, NUL ended buffer or local, and `sid` receives one SID.
        let hr = unsafe {
            CreateAppContainerProfile(
                wide_name.as_ptr(),
                display.as_ptr(),
                description.as_ptr(),
                null(),
                0,
                &mut sid,
            )
        };
        if hr as u32 == HRESULT_ALREADY_EXISTS {
            // SAFETY: as above.
            check_hr(
                unsafe { DeriveAppContainerSidFromAppContainerName(wide_name.as_ptr(), &mut sid) },
                "DeriveAppContainerSidFromAppContainerName",
            )?;
        } else {
            check_hr(hr, "CreateAppContainerProfile")?;
        }
        Ok(Profile {
            name,
            sid: Sid {
                ptr: sid as usize,
                free: SidFree::FreeSid,
            },
        })
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        let wide_name = wide(&self.name);
        // SAFETY: `wide_name` is a live, NUL ended buffer.
        let hr = unsafe { DeleteAppContainerProfile(wide_name.as_ptr()) };
        if hr < 0 {
            eprintln!(
                "senbonzakura-cage: the profile {} could not be deleted (HRESULT 0x{:08X})",
                self.name, hr as u32
            );
        }
    }
}

/// The runtime capability's identifier, derived once and kept for the life of the process.
fn runtime_capability() -> Result<&'static Sid, String> {
    static CAPABILITY: OnceLock<Result<Sid, String>> = OnceLock::new();
    CAPABILITY
        .get_or_init(|| derive_capability(RUNTIME_CAPABILITY))
        .as_ref()
        .map_err(Clone::clone)
}

/// `DeriveCapabilitySidsFromName`: found by name in `kernelbase.dll`, because no import library the build
/// has carries it.
type DeriveCapabilitySidsFromName = unsafe extern "system" fn(
    name: PCWSTR,
    group_sids: *mut *mut PSID,
    group_count: *mut u32,
    capability_sids: *mut *mut PSID,
    capability_count: *mut u32,
) -> BOOL;

fn derive_function() -> Result<DeriveCapabilitySidsFromName, String> {
    let library = wide("kernelbase.dll");
    // SAFETY: `library` is a live, NUL ended name of a system library that is always loaded.
    let module = unsafe { LoadLibraryW(library.as_ptr()) };
    if module.is_null() {
        return Err(format!(
            "kernelbase.dll could not be loaded, Windows error {}",
            last_error()
        ));
    }
    // SAFETY: the module is the live one just loaded and the name is NUL ended.
    let found = unsafe { GetProcAddress(module, c"DeriveCapabilitySidsFromName".as_ptr().cast()) };
    if found.is_null() {
        return Err("this Windows has no DeriveCapabilitySidsFromName".to_string());
    }
    // SAFETY: the export has exactly this signature in `securitybaseapi.h`.
    Ok(unsafe { std::mem::transmute::<*const c_void, DeriveCapabilitySidsFromName>(found) })
}

fn derive_capability(capability: &str) -> Result<Sid, String> {
    let derive = derive_function()?;
    let name = wide(capability);
    let mut groups: *mut PSID = null_mut();
    let mut group_count = 0u32;
    let mut capabilities: *mut PSID = null_mut();
    let mut capability_count = 0u32;
    // SAFETY: `name` is a live, NUL ended buffer, and the four out values are live locals.
    check(
        unsafe {
            derive(
                name.as_ptr(),
                &mut groups,
                &mut group_count,
                &mut capabilities,
                &mut capability_count,
            )
        },
        "DeriveCapabilitySidsFromName",
    )?;
    let first = if capabilities.is_null() || capability_count == 0 {
        None
    } else {
        // SAFETY: the call returned `capability_count` identifiers in the array at `capabilities`.
        Some(unsafe { *capabilities })
    };
    // SAFETY: the arrays and every identifier in them were allocated for this caller to release with
    // LocalFree, and only the first capability identifier is kept.
    unsafe {
        for index in 1..capability_count as usize {
            LocalFree(*capabilities.add(index));
        }
        for index in 0..group_count as usize {
            LocalFree(*groups.add(index));
        }
        LocalFree(groups.cast());
        LocalFree(capabilities.cast());
    }
    first
        .map(|ptr| Sid {
            ptr: ptr as usize,
            free: SidFree::LocalFree,
        })
        .ok_or_else(|| "the runtime capability has no identifier".to_string())
}

/// One piece of this process's token, in a buffer aligned for the structures Windows writes there.
fn token_information(token: &Handle, class: u32) -> Result<Vec<usize>, String> {
    let mut bytes = 0u32;
    // SAFETY: a null buffer of length 0 with a live out value asks how much room is needed.
    unsafe {
        GetTokenInformation(token.raw(), class, null_mut(), 0, &mut bytes);
    }
    if bytes == 0 {
        return Err(format!(
            "GetTokenInformation gave no size, Windows error {}",
            last_error()
        ));
    }
    let mut buffer = vec![0usize; (bytes as usize).div_ceil(size_of::<usize>())];
    // SAFETY: the buffer is at least `bytes` long and aligned for a pointer.
    check(
        unsafe {
            GetTokenInformation(
                token.raw(),
                class,
                buffer.as_mut_ptr().cast(),
                bytes,
                &mut bytes,
            )
        },
        "GetTokenInformation",
    )?;
    Ok(buffer)
}

/// Whether this process is in an AppContainer that holds the capability of this name.
pub(crate) fn token_holds_capability(name: &str) -> Result<bool, String> {
    let mut raw: HANDLE = null_mut();
    // SAFETY: the pseudo handle of this process needs no closing, and `raw` receives one handle.
    check(
        unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw) },
        "OpenProcessToken",
    )?;
    let token = Handle::new(raw);
    let contained = token_information(&token, TOKEN_IS_APP_CONTAINER_CLASS)?;
    // SAFETY: the class writes one DWORD at the start of the buffer, which holds at least one word.
    if unsafe { *contained.as_ptr().cast::<u32>() } == 0 {
        return Ok(false);
    }
    let wanted = derive_capability(name)?;
    let groups = token_information(&token, TOKEN_CAPABILITIES_CLASS)?;
    // SAFETY: a TOKEN_GROUPS starts with the count, and its entries follow at pointer alignment, which
    // is one word into the buffer. Windows wrote `count` entries.
    let held = unsafe {
        let count = *groups.as_ptr().cast::<u32>() as usize;
        std::slice::from_raw_parts(groups.as_ptr().add(1).cast::<SID_AND_ATTRIBUTES>(), count)
    };
    // SAFETY: both identifiers are valid for as long as `groups` and `wanted` live.
    Ok(held
        .iter()
        .any(|entry| unsafe { EqualSid(entry.Sid, wanted.raw()) } != 0))
}

/// Whether this process is a child of the Windows wall. Only the launcher gives a process the runtime
/// capability, and no process can add one to its own token. A failed question is answered no.
pub fn inside_wall() -> bool {
    token_holds_capability(RUNTIME_CAPABILITY).unwrap_or_else(|detail| {
        eprintln!("senbonzakura-cage: whether this process is inside the wall could not be read: {detail}");
        false
    })
}

/// The group every AppContainer belongs to. A folder that already lets it read, such as Program Files,
/// needs no entry of ours, and could not be given one by an app that does not own it.
fn all_application_packages() -> Result<&'static Sid, String> {
    static GROUP: OnceLock<Result<Sid, String>> = OnceLock::new();
    GROUP
        .get_or_init(|| {
            let text = wide("S-1-15-2-1");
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
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Whether the wall can already read the folder: by the runtime capability, or because every AppContainer can.
fn runtime_readable(path: &Path, capability: &Sid) -> Result<bool, String> {
    Ok(has_rights(path, capability.raw(), READ_EXECUTE_MASK)?
        || has_rights(path, all_application_packages()?.raw(), READ_EXECUTE_MASK)?)
}

fn trustee(sid: PSID) -> TRUSTEE_W {
    TRUSTEE_W {
        pMultipleTrustee: null_mut(),
        MultipleTrusteeOperation: NO_MULTIPLE_TRUSTEE,
        TrusteeForm: TRUSTEE_IS_SID,
        TrusteeType: TRUSTEE_IS_UNKNOWN,
        ptstrName: sid.cast(),
    }
}

/// The folder's access list, or an error when it has none (an empty list means everyone has access, and
/// rewriting it would take that away from everyone).
fn read_dacl(path: &Path) -> Result<(*mut c_void, *mut c_void), String> {
    let name = wide_path(path);
    let mut dacl: *mut c_void = null_mut();
    let mut descriptor: *mut c_void = null_mut();
    // SAFETY: `name` is a live, NUL ended buffer; the out values are live locals.
    check_status(
        unsafe {
            GetNamedSecurityInfoW(
                name.as_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                &mut dacl,
                null_mut(),
                &mut descriptor,
            )
        },
        &format!("reading the access list of {}", path.display()),
    )?;
    if dacl.is_null() {
        // SAFETY: the descriptor was allocated by the call for this caller to release.
        unsafe {
            LocalFree(descriptor);
        }
        return Err(format!("{} has no access list to add to", path.display()));
    }
    Ok((dacl, descriptor))
}

/// Whether `sid` already holds all of `mask` on the folder.
fn has_rights(path: &Path, sid: PSID, mask: u32) -> Result<bool, String> {
    let (dacl, descriptor) = read_dacl(path)?;
    let who = trustee(sid);
    let mut rights = 0u32;
    // SAFETY: `dacl` is the folder's list, kept alive by `descriptor`; `who` and `rights` are live locals.
    let status = unsafe { GetEffectiveRightsFromAclW(dacl, &who, &mut rights) };
    // SAFETY: the descriptor was allocated by the read for this caller to release.
    unsafe {
        LocalFree(descriptor);
    }
    check_status(status, &format!("reading the rights on {}", path.display()))?;
    Ok(rights & mask == mask)
}

/// Gives `sid` `mask` on the folder and everything in it, or removes every entry it has there.
fn edit_dacl(path: &Path, sid: PSID, mode: u32, mask: u32) -> Result<(), String> {
    edit_dacl_entries(
        path,
        sid,
        &[(mode, mask, SUB_CONTAINERS_AND_OBJECTS_INHERIT)],
    )
}

/// As `edit_dacl`, with several entries, each given as its mode, its rights and what inherits it. One edit at a
/// time, because two that read the same list would each drop the other's entry.
fn edit_dacl_entries(path: &Path, sid: PSID, wanted: &[(u32, u32, u32)]) -> Result<(), String> {
    static EDITING: Mutex<()> = Mutex::new(());
    let _one = lock(&EDITING);
    let (dacl, descriptor) = read_dacl(path)?;
    let entries: Vec<EXPLICIT_ACCESS_W> = wanted
        .iter()
        .map(|&(mode, mask, inherit)| EXPLICIT_ACCESS_W {
            grfAccessPermissions: mask,
            grfAccessMode: mode,
            grfInheritance: inherit,
            Trustee: trustee(sid),
        })
        .collect();
    let mut changed: *mut c_void = null_mut();
    // SAFETY: the live entries counted, the folder's own list kept alive by `descriptor`, and a live out value.
    let made = check_status(
        unsafe { SetEntriesInAclW(entries.len() as u32, entries.as_ptr(), dacl, &mut changed) },
        "SetEntriesInAclW",
    );
    let result = made.and_then(|()| {
        let mut name = wide_path(path);
        // SAFETY: `name` is a live, NUL ended buffer and `changed` is the list just made.
        check_status(
            unsafe {
                SetNamedSecurityInfoW(
                    name.as_mut_ptr(),
                    SE_FILE_OBJECT,
                    DACL_SECURITY_INFORMATION,
                    null_mut(),
                    null_mut(),
                    changed,
                    null_mut(),
                )
            },
            &format!("writing the access list of {}", path.display()),
        )
    });
    // SAFETY: both were allocated by the calls above for this caller to release.
    unsafe {
        if !changed.is_null() {
            LocalFree(changed);
        }
        LocalFree(descriptor);
    }
    result
}

type GetStation = unsafe extern "system" fn() -> HANDLE;
type GetDesktop = unsafe extern "system" fn(u32) -> HANDLE;
type GetName = unsafe extern "system" fn(HANDLE, i32, *mut c_void, u32, *mut u32) -> BOOL;

/// The address of a `user32` call. It is looked up when first needed, so that importing this library never loads
/// `user32` in the walled child.
fn user32(name: &[u8]) -> Result<*const c_void, String> {
    static MODULE: OnceLock<usize> = OnceLock::new();
    let module = *MODULE.get_or_init(|| {
        let library = wide("user32.dll");
        // SAFETY: `library` is a live, NUL ended buffer.
        unsafe { LoadLibraryW(library.as_ptr()) as usize }
    });
    if module == 0 {
        return Err("user32.dll could not be loaded".to_string());
    }
    // SAFETY: `module` is a loaded library and every caller passes a NUL ended name.
    let address = unsafe { GetProcAddress(module as HANDLE, name.as_ptr()) };
    if address.is_null() {
        return Err(format!(
            "user32.dll has no {}",
            String::from_utf8_lossy(&name[..name.len().saturating_sub(1)])
        ));
    }
    Ok(address)
}

/// The window station and the desktop a child started now would connect to, when it needs an entry to do so.
///
/// `WinSta0`, the station of a signed in person, already admits AppContainers. The station of a service or a
/// remote shell does not, and there `user32` fails to start in the child, which takes `ole32` and so Python's
/// `_ctypes` with it. These handles belong to the process and are never closed.
pub(crate) fn closed_screen() -> Result<Option<[HANDLE; 2]>, String> {
    // SAFETY: the three names are the calls of these signatures.
    let (station_of, desktop_of, name_of) = unsafe {
        (
            std::mem::transmute::<*const c_void, GetStation>(user32(b"GetProcessWindowStation\0")?),
            std::mem::transmute::<*const c_void, GetDesktop>(user32(b"GetThreadDesktop\0")?),
            std::mem::transmute::<*const c_void, GetName>(user32(b"GetUserObjectInformationW\0")?),
        )
    };
    // SAFETY: the call takes nothing and returns this process's own station.
    let station = unsafe { station_of() };
    let mut name = [0u16; 128];
    let mut needed = 0u32;
    // SAFETY: the buffer is live and its size in bytes is the one passed.
    check(
        unsafe {
            name_of(
                station,
                UOI_NAME,
                name.as_mut_ptr().cast(),
                size_of::<[u16; 128]>() as u32,
                &mut needed,
            )
        },
        "GetUserObjectInformationW (station name)",
    )?;
    let length = name
        .iter()
        .position(|unit| *unit == 0)
        .unwrap_or(name.len());
    if String::from_utf16_lossy(&name[..length]).eq_ignore_ascii_case("WinSta0") {
        return Ok(None);
    }
    // SAFETY: both calls take plain numbers and return this thread's own desktop.
    let desktop = unsafe { desktop_of(GetCurrentThreadId()) };
    Ok(Some([station, desktop]))
}

/// The access list of a window station or desktop and the descriptor that holds it.
fn read_window_dacl(object: HANDLE) -> Result<(*mut c_void, *mut c_void), String> {
    let mut dacl: *mut c_void = null_mut();
    let mut descriptor: *mut c_void = null_mut();
    // SAFETY: the handle is live and the out values are live locals.
    check_status(
        unsafe {
            GetSecurityInfo(
                object,
                SE_WINDOW_OBJECT,
                DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                &mut dacl,
                null_mut(),
                &mut descriptor,
            )
        },
        "reading the access list of a window object",
    )?;
    if dacl.is_null() {
        // SAFETY: the descriptor was allocated by the call for this caller to release.
        unsafe {
            LocalFree(descriptor);
        }
        return Err("a window object has no access list to add to".to_string());
    }
    Ok((dacl, descriptor))
}

/// Adds or removes `sid`'s entry on a window station or desktop. One run at a time, because the list is read,
/// changed and written back.
fn edit_window_dacl(object: HANDLE, sid: PSID, mode: u32, mask: u32) -> Result<(), String> {
    static EDITING: Mutex<()> = Mutex::new(());
    let _editing = lock(&EDITING);
    let (dacl, descriptor) = read_window_dacl(object)?;
    let entry = EXPLICIT_ACCESS_W {
        grfAccessPermissions: mask,
        grfAccessMode: mode,
        grfInheritance: 0,
        Trustee: trustee(sid),
    };
    let mut changed: *mut c_void = null_mut();
    // SAFETY: one live entry, the object's own list kept alive by `descriptor`, and a live out value.
    let made = check_status(
        unsafe { SetEntriesInAclW(1, &entry, dacl, &mut changed) },
        "SetEntriesInAclW",
    );
    let result = made.and_then(|()| {
        // SAFETY: the handle is live and `changed` is the list just made.
        check_status(
            unsafe {
                SetSecurityInfo(
                    object,
                    SE_WINDOW_OBJECT,
                    DACL_SECURITY_INFORMATION,
                    null_mut(),
                    null_mut(),
                    changed,
                    null_mut(),
                )
            },
            "writing the access list of a window object",
        )
    });
    // SAFETY: both were allocated by the calls above for this caller to release.
    unsafe {
        if !changed.is_null() {
            LocalFree(changed);
        }
        LocalFree(descriptor);
    }
    result
}

/// The entries one run holds on the model and scratch folders, and its profile. Removing them and
/// deleting the profile happens once, whoever gets there first.
struct Cleanup {
    granted: Vec<PathBuf>,
    /// Whether this run may hold entries on the window station and desktop.
    screen: bool,
    /// Access lists this run changed outright, parents first, to be put back as they were.
    shielded: Vec<open::Shielded>,
    profile: Profile,
}

impl Cleanup {
    /// Gives this run's AppContainer its entry on a window station and desktop that do not admit it already.
    fn grant_screen(&mut self) -> Result<(), String> {
        if let Some([station, desktop]) = closed_screen()? {
            // Recorded before the writes, so a half done one is still undone.
            self.screen = true;
            let sid = self.profile.sid.raw();
            edit_window_dacl(station, sid, SET_ACCESS, STATION_MASK)?;
            edit_window_dacl(desktop, sid, SET_ACCESS, DESKTOP_MASK)?;
        }
        Ok(())
    }

    fn run(&mut self) {
        if std::mem::take(&mut self.screen) {
            if let Err(err) = revoke_screen(self.profile.sid.raw()) {
                eprintln!("senbonzakura-cage: an entry could not be removed: {err}");
            }
        }
        for path in self.granted.drain(..) {
            if let Err(err) = edit_dacl(&path, self.profile.sid.raw(), REVOKE_ACCESS, 0) {
                if path.exists() {
                    eprintln!("senbonzakura-cage: an entry could not be removed: {err}");
                }
            }
        }
        for held in self.shielded.drain(..) {
            if let Err(err) = held.restore() {
                eprintln!("senbonzakura-cage: an access list could not be put back: {err}");
            }
        }
    }
}

fn revoke_screen(sid: PSID) -> Result<(), String> {
    for object in closed_screen()?.into_iter().flatten() {
        edit_window_dacl(object, sid, REVOKE_ACCESS, 0)?;
    }
    Ok(())
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        self.run();
    }
}

/// What the wall needs to start, probed with nothing left behind: a profile made and deleted, the
/// runtime capability derived, and a job made.
pub fn check_wall_now() -> Result<(), String> {
    runtime_capability()?;
    drop(Profile::create()?);
    let job = make_job(&JobPlan {
        memory_bytes: 1 << 30,
        processes: 4,
        user_time_100ns: 10_000_000,
    })?;
    drop(job);
    Ok(())
}

fn make_job(plan: &JobPlan) -> Result<Handle, String> {
    // SAFETY: both arguments are null, which makes an unnamed job with default security.
    let job = Handle::new(unsafe { CreateJobObjectW(null(), null()) });
    if job.raw().is_null() {
        return Err(format!(
            "CreateJobObjectW failed, Windows error {}",
            last_error()
        ));
    }
    // SAFETY: a zeroed limits struct is the documented starting point.
    let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { zeroed() };
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
        | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        | JOB_OBJECT_LIMIT_PROCESS_MEMORY
        | JOB_OBJECT_LIMIT_JOB_MEMORY
        | JOB_OBJECT_LIMIT_JOB_TIME;
    limits.BasicLimitInformation.ActiveProcessLimit = plan.processes;
    limits.BasicLimitInformation.PerJobUserTimeLimit = plan.user_time_100ns;
    let memory = usize::try_from(plan.memory_bytes).unwrap_or(usize::MAX);
    limits.ProcessMemoryLimit = memory;
    limits.JobMemoryLimit = memory;
    // SAFETY: the pointer and length are of the live struct the class expects.
    check(
        unsafe {
            SetInformationJobObject(
                job.raw(),
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                std::ptr::from_ref(&limits).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        },
        "SetInformationJobObject (limits)",
    )?;
    let ui = JOBOBJECT_BASIC_UI_RESTRICTIONS {
        UIRestrictionsClass: JOB_OBJECT_UILIMIT_ALL,
    };
    // SAFETY: as above, for the interface restrictions class.
    check(
        unsafe {
            SetInformationJobObject(
                job.raw(),
                JOB_OBJECT_BASIC_UI_RESTRICTIONS_CLASS,
                std::ptr::from_ref(&ui).cast(),
                size_of::<JOBOBJECT_BASIC_UI_RESTRICTIONS>() as u32,
            )
        },
        "SetInformationJobObject (interface limits)",
    )?;
    Ok(job)
}

/// The folder as the wall will grant it: a real folder, not a link, in its canonical form.
fn real_folder(path: &Path, label: &str) -> Result<PathBuf, CageRefusal> {
    let meta = fs::symlink_metadata(path).map_err(|err| {
        folder_refusal(format!(
            "the {label} {} cannot be read: {err}",
            path.display()
        ))
    })?;
    if !meta.is_dir() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(folder_refusal(format!(
            "the {label} {} is not a plain folder (it is a file or a link)",
            path.display()
        )));
    }
    canonical_plain(path).map_err(|err| {
        folder_refusal(format!(
            "the {label} {} cannot be resolved: {err}",
            path.display()
        ))
    })
}

/// Everything a run needs to be a real folder before any entry is written.
fn prepare_folders(spec: &CageSpec) -> Result<CageSpec, CageRefusal> {
    let profile = std::env::var("USERPROFILE").ok().map(|p| plain_path(&p));
    check_spec(spec, profile.as_deref()).map_err(spec_refusal)?;
    let mut real = spec.clone();
    real.model_dir = real_folder(&spec.model_dir, "model folder")?;
    real.scratch_dir = real_folder(&spec.scratch_dir, "scratch folder")?;
    for mount in &mut real.mounts {
        let folder = real_folder(Path::new(&mount.src), "program folder")?;
        mount.src = folder.to_string_lossy().into_owned();
        mount.dst = mount.src.clone();
    }
    for folder in &mut real.pythonpath {
        *folder = real_folder(folder, "program folder")?;
    }
    check_spec(&real, profile.as_deref()).map_err(spec_refusal)?;
    Ok(real)
}

/// A pipe whose parent end stays with the app and whose child end is handed to the child.
struct PipePair {
    parent: Handle,
    child: Handle,
}

/// One pipe between the app and the child. The app's end is overlapped, which is what the standard
/// library's own pipe types read and write through: they wait for an alertable completion, so a plain
/// synchronous end would hang them on the first read. The child's end is an ordinary synchronous handle,
/// and is the only one that is inherited.
fn make_pipe(parent_reads: bool) -> Result<PipePair, String> {
    const PIPE_ACCESS_INBOUND: u32 = 1;
    const PIPE_ACCESS_OUTBOUND: u32 = 2;
    const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const PIPE_REJECT_REMOTE_CLIENTS: u32 = 8;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let name = wide(&format!(
        r"\\.\pipe\senbonzakura-wall-pipe-{}-{}-{:x}",
        std::process::id(),
        PROFILE_SERIAL.fetch_add(1, Ordering::SeqCst),
        nanos % (1u128 << 48)
    ));
    let direction = if parent_reads {
        PIPE_ACCESS_INBOUND
    } else {
        PIPE_ACCESS_OUTBOUND
    };
    // SAFETY: `name` is a live, NUL ended buffer; the security attributes are null, so the app's end is not
    // inheritable.
    let server = Handle::new(unsafe {
        CreateNamedPipeW(
            name.as_ptr(),
            direction | FILE_FLAG_FIRST_PIPE_INSTANCE | FILE_FLAG_OVERLAPPED,
            PIPE_REJECT_REMOTE_CLIENTS,
            1,
            PIPE_BUFFER,
            PIPE_BUFFER,
            0,
            null(),
        )
    });
    if server.raw() == INVALID_HANDLE_VALUE {
        return Err(format!(
            "CreateNamedPipeW failed, Windows error {}",
            last_error()
        ));
    }
    let attrs = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: null_mut(),
        bInheritHandle: TRUE,
    };
    let access = if parent_reads {
        GENERIC_WRITE
    } else {
        GENERIC_READ
    };
    // SAFETY: `name` is live and NUL ended, and the attributes mark only this handle inheritable.
    let client = Handle::new(unsafe {
        CreateFileW(
            name.as_ptr(),
            access,
            0,
            &attrs,
            OPEN_EXISTING,
            0,
            null_mut(),
        )
    });
    if client.raw() == INVALID_HANDLE_VALUE {
        return Err(format!(
            "opening the child's end of a pipe failed, Windows error {}",
            last_error()
        ));
    }
    Ok(PipePair {
        parent: server,
        child: client,
    })
}

/// The null device as an inheritable handle. The parent opens it, so the access check is the person's own.
fn open_null_device() -> Result<Handle, String> {
    let name = wide(r"\\.\NUL");
    let attrs = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: null_mut(),
        bInheritHandle: TRUE,
    };
    // SAFETY: `name` is live and NUL ended, and the attributes outlive the call.
    let device = Handle::new(unsafe {
        CreateFileW(
            name.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ_WRITE,
            &attrs,
            OPEN_EXISTING,
            0,
            null_mut(),
        )
    });
    if device.raw() == INVALID_HANDLE_VALUE {
        return Err(format!(
            "opening the null device failed, Windows error {}",
            last_error()
        ));
    }
    Ok(device)
}

/// A started child, suspended, with the app's ends of its three pipes.
struct Started {
    process: Handle,
    thread: Handle,
    pid: u32,
    stdin: Handle,
    stdout: Handle,
    stderr: Handle,
}

struct AttributeList {
    store: Vec<usize>,
}

impl AttributeList {
    fn new(count: u32) -> Result<AttributeList, String> {
        let mut bytes = 0usize;
        // SAFETY: a null list with a live size out value asks how much room the list needs.
        unsafe {
            InitializeProcThreadAttributeList(null_mut(), count, 0, &mut bytes);
        }
        if bytes == 0 {
            return Err("InitializeProcThreadAttributeList gave no size".to_string());
        }
        let mut list = AttributeList {
            store: vec![0usize; bytes.div_ceil(size_of::<usize>())],
        };
        // SAFETY: the store is at least `bytes` long and aligned for a pointer.
        check(
            unsafe { InitializeProcThreadAttributeList(list.raw(), count, 0, &mut bytes) },
            "InitializeProcThreadAttributeList",
        )?;
        Ok(list)
    }

    fn raw(&mut self) -> *mut c_void {
        self.store.as_mut_ptr().cast()
    }

    fn set(
        &mut self,
        attribute: usize,
        value: *mut c_void,
        size: usize,
        what: &str,
    ) -> Result<(), String> {
        // SAFETY: the list is initialised, and `value` points at `size` bytes that outlive the launch call.
        check(
            unsafe {
                UpdateProcThreadAttribute(
                    self.raw(),
                    0,
                    attribute,
                    value,
                    size,
                    null_mut(),
                    null_mut(),
                )
            },
            what,
        )
    }
}

impl Drop for AttributeList {
    fn drop(&mut self) {
        // SAFETY: the list was initialised by `new`, and a list is only built after that succeeds.
        unsafe {
            DeleteProcThreadAttributeList(self.raw());
        }
    }
}

fn start_child(
    spec: &CageSpec,
    container: &Sid,
    granted: &[PSID],
    null_device: &Handle,
    environment: &[u16],
    folder: &Path,
) -> Result<Started, String> {
    let stdin = make_pipe(false)?;
    let stdout = make_pipe(true)?;
    let stderr = make_pipe(true)?;
    let mut list = AttributeList::new(3)?;

    let mut capabilities: Vec<SID_AND_ATTRIBUTES> = granted
        .iter()
        .map(|sid| SID_AND_ATTRIBUTES {
            Sid: *sid,
            Attributes: SE_GROUP_ENABLED,
        })
        .collect();
    let mut security = SECURITY_CAPABILITIES {
        AppContainerSid: container.raw(),
        Capabilities: capabilities.as_mut_ptr(),
        CapabilityCount: capabilities.len() as u32,
        Reserved: 0,
    };
    list.set(
        PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
        std::ptr::from_mut(&mut security).cast(),
        size_of::<SECURITY_CAPABILITIES>(),
        "UpdateProcThreadAttribute (security capabilities)",
    )?;
    let mut inherited = [
        stdin.child.raw(),
        stdout.child.raw(),
        stderr.child.raw(),
        null_device.raw(),
    ];
    list.set(
        PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
        inherited.as_mut_ptr().cast(),
        size_of::<[HANDLE; 4]>(),
        "UpdateProcThreadAttribute (handle list)",
    )?;
    let mut mitigation = MITIGATION_POLICY;
    list.set(
        PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY,
        std::ptr::from_mut(&mut mitigation).cast(),
        size_of::<u64>(),
        "UpdateProcThreadAttribute (mitigation policy)",
    )?;

    // SAFETY: a zeroed startup struct is the documented starting point.
    let mut startup: STARTUPINFOEXW = unsafe { zeroed() };
    startup.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = stdin.child.raw();
    startup.StartupInfo.hStdOutput = stdout.child.raw();
    startup.StartupInfo.hStdError = stderr.child.raw();
    startup.lpAttributeList = list.raw();

    let mut command = wide(&command_line(&spec.entry));
    let folder = wide_path(folder);
    // SAFETY: a zeroed process information struct is the documented starting point.
    let mut info: PROCESS_INFORMATION = unsafe { zeroed() };
    // SAFETY: every pointer is to a live buffer or struct that outlives the call, and the environment is
    // a Unicode block ended by two NULs, which the Unicode flag says it is.
    check(
        unsafe {
            CreateProcessW(
                null(),
                command.as_mut_ptr(),
                null(),
                null(),
                TRUE,
                EXTENDED_STARTUPINFO_PRESENT
                    | CREATE_SUSPENDED
                    | CREATE_UNICODE_ENVIRONMENT
                    | CREATE_NO_WINDOW,
                environment.as_ptr().cast(),
                folder.as_ptr(),
                std::ptr::from_ref(&startup).cast(),
                &mut info,
            )
        },
        "CreateProcessW",
    )?;
    Ok(Started {
        process: Handle::new(info.hProcess),
        thread: Handle::new(info.hThread),
        pid: info.dwProcessId,
        stdin: stdin.parent,
        stdout: stdout.parent,
        stderr: stderr.parent,
    })
}

/// The scratch folder's own subfolders the child's environment points into, made before the child starts.
///
/// Windows points an AppContainer's own `TEMP` at `AppData\Local\Packages\<profile>\AC\Temp` under the
/// local data folder the child is given, so that folder is made too, or the child's temporary files would
/// have nowhere to go.
fn make_scratch_layout(scratch: &Path, profile: &str) -> io::Result<()> {
    let package = format!(r"home\AppData\Local\Packages\{profile}\AC\Temp");
    for relative in [
        "tmp",
        r"home\AppData\Roaming",
        r"home\.cache",
        package.as_str(),
    ] {
        fs::create_dir_all(scratch.join(relative))?;
    }
    Ok(())
}

fn system_root() -> String {
    std::env::var("SystemRoot")
        .ok()
        .map(|root| plain_path(&root))
        .filter(|root| super::is_drive_absolute(&format!("{root}\\")))
        .unwrap_or_else(|| r"C:\Windows".to_string())
}

/// The Windows wall: an AppContainer for the child and a job for its tree.
#[derive(Clone, Copy, Debug, Default)]
pub struct WindowsAppContainer;

impl Backend for WindowsAppContainer {
    fn name(&self) -> &'static str {
        "windows-appcontainer"
    }

    fn check_wall(&self) -> Result<(), CageRefusal> {
        check_wall_now().map_err(|detail| CageRefusal::new(REASON_WINDOWS_SETUP, detail))
    }

    fn sizes_tasks_by_memory(&self) -> bool {
        false
    }

    fn gpu_isolation(&self, _spec: &CageSpec) -> GpuIsolation {
        GpuIsolation::NotProven {
            detail:
                "no graphics card is passed into the Windows wall, so the run is on the processor",
        }
    }

    fn launch(&self, spec: &CageSpec, launch: &Launch) -> Result<CageChild, CageRefusal> {
        let real = prepare_folders(spec)?;
        let setup = |detail: String| CageRefusal::new(REASON_WINDOWS_SETUP, detail);
        let capability = runtime_capability().map_err(setup)?;
        for folder in runtime_folders(&real) {
            let readable = runtime_readable(&folder, capability).map_err(setup)?;
            if !readable {
                edit_dacl(&folder, capability.raw(), SET_ACCESS, READ_EXECUTE_MASK)
                    .map_err(setup)?;
            }
        }
        let profile = Profile::create().map_err(setup)?;
        make_scratch_layout(&real.scratch_dir, &profile.name).map_err(|err| {
            folder_refusal(format!("the scratch folder could not be laid out: {err}"))
        })?;
        let mut cleanup = Cleanup {
            granted: Vec::new(),
            screen: false,
            shielded: Vec::new(),
            profile,
        };
        for (folder, mask) in [
            (&real.model_dir, READ_EXECUTE_MASK),
            (&real.scratch_dir, MODIFY_MASK),
        ] {
            // Recorded before the write, so a half done write is still undone.
            cleanup.granted.push(folder.clone());
            edit_dacl(folder, cleanup.profile.sid.raw(), SET_ACCESS, mask).map_err(setup)?;
        }
        cleanup.grant_screen().map_err(setup)?;
        let start_failed = |detail: String| CageRefusal::new(REASON_START_FAILED, detail);
        let null_device = open_null_device().map_err(setup)?;
        let mut vars = child_environment(&real, &system_root());
        vars.push((
            NULL_HANDLE_VARIABLE.to_string(),
            (null_device.raw() as usize).to_string(),
        ));
        let environment = environment_block(&vars);
        let started = start_child(
            &real,
            &cleanup.profile.sid,
            &[capability.raw()],
            &null_device,
            &environment,
            &real.scratch_dir,
        )
        .map_err(start_failed)?;
        drop(null_device);
        let ended_badly = |started: &Started, detail: String| {
            // SAFETY: the process handle is the live one just made.
            unsafe {
                TerminateProcess(started.process.raw(), 1);
            }
            CageRefusal::new(REASON_START_FAILED, detail)
        };
        let plan = job_plan(&real, launch);
        let job = match make_job(&plan) {
            Ok(job) => job,
            Err(detail) => return Err(ended_badly(&started, detail)),
        };
        // SAFETY: both handles are live and owned here.
        if let Err(detail) = check(
            unsafe { AssignProcessToJobObject(job.raw(), started.process.raw()) },
            "AssignProcessToJobObject",
        ) {
            return Err(ended_badly(&started, detail));
        }
        // SAFETY: the thread handle is the live, suspended main thread of the child.
        if unsafe { ResumeThread(started.thread.raw()) } == u32::MAX {
            return Err(ended_badly(
                &started,
                format!("ResumeThread failed, Windows error {}", last_error()),
            ));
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
        let stderr_pipe = ChildStderr::from(stderr.into_owned());
        let supervised = WinSupervised::start(
            Shared::new(
                process,
                job,
                pid,
                Duration::from_secs(real.cpu_seconds),
                cleanup,
            ),
            Duration::from_secs(real.wall_seconds),
            ScratchWatch {
                dir: real.scratch_dir.clone(),
                cap_bytes: real.scratch_cap_bytes,
            },
            Some(stderr_pipe),
        )
        .map_err(|err| {
            CageRefusal::new(
                REASON_START_FAILED,
                io_failure("the watchdog could not start", &err),
            )
        })?;
        Ok(CageChild {
            stdin: std::sync::Mutex::new(ChildStdin::from(stdin.into_owned())),
            stdout: std::sync::Mutex::new(ChildStdout::from(stdout.into_owned())),
            notice: launch.notice.clone(),
            available_bytes: launch.available_bytes,
            address_space_bytes: launch.memory_bytes,
            inner: Inner::Windows(supervised),
        })
    }
}

fn io_failure(what: &str, err: &io::Error) -> String {
    super::io_detail(what, err)
}

/// What the child's handle, the watchdog and the app all share.
struct Shared {
    process: Handle,
    job: Handle,
    pid: u32,
    cpu_limit: Duration,
    /// Whether the watchdog also ends the tree when user and kernel time together pass the limit.
    cap_total_cpu: AtomicBool,
    exit: Mutex<Option<u32>>,
    cpu_sample: Mutex<Option<Duration>>,
    timed_out: AtomicBool,
    kill_error: Mutex<Option<String>>,
    stderr: Mutex<StderrTail>,
    stop: Mutex<Option<StopCause>>,
    cleanup: Mutex<Option<Cleanup>>,
}

impl Shared {
    fn new(
        process: Handle,
        job: Handle,
        pid: u32,
        cpu_limit: Duration,
        cleanup: Cleanup,
    ) -> Arc<Shared> {
        Arc::new(Shared {
            process,
            job,
            pid,
            cpu_limit,
            cap_total_cpu: AtomicBool::new(false),
            exit: Mutex::new(None),
            cpu_sample: Mutex::new(None),
            timed_out: AtomicBool::new(false),
            kill_error: Mutex::new(None),
            stderr: Mutex::new(StderrTail::default()),
            stop: Mutex::new(None),
            cleanup: Mutex::new(Some(cleanup)),
        })
    }

    /// Ends every process in the job. Ending a job with nothing in it is not an error.
    fn terminate_job(&self) -> io::Result<()> {
        // SAFETY: the job handle is live for as long as this value is.
        if unsafe { TerminateJobObject(self.job.raw(), 1) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn accounting(&self) -> Option<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION> {
        // SAFETY: a zeroed accounting struct is the documented starting point.
        let mut info: JOBOBJECT_BASIC_ACCOUNTING_INFORMATION = unsafe { zeroed() };
        let mut returned = 0u32;
        // SAFETY: the pointer and length are of the live struct the class expects.
        let ok = unsafe {
            QueryInformationJobObject(
                self.job.raw(),
                JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS,
                std::ptr::from_mut(&mut info).cast(),
                size_of::<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION>() as u32,
                &mut returned,
            )
        };
        (ok != 0).then_some(info)
    }

    /// The processor time the whole job has used, user and kernel, or None when it cannot be read.
    fn job_cpu(&self) -> Option<Duration> {
        let info = self.accounting()?;
        let ticks = u64::try_from(info.TotalUserTime.saturating_add(info.TotalKernelTime)).ok()?;
        Some(Duration::from_nanos(ticks.saturating_mul(100)))
    }

    /// Waits, for a bounded time, until no process of the job is left, so that no folder is still held open.
    fn wait_until_empty(&self) {
        let deadline = Instant::now() + Duration::from_millis(u64::from(END_WAIT_MS));
        while self
            .accounting()
            .is_some_and(|info| info.ActiveProcesses > 0)
        {
            if Instant::now() >= deadline {
                record(&self.kill_error, "the tree did not end in time".to_string());
                return;
            }
            thread::sleep(WAIT_POLL);
        }
    }

    /// Removes the run's entries and its profile. A second caller waits until the first has finished.
    fn clean_up(&self) {
        if let Some(mut cleanup) = lock(&self.cleanup).take() {
            cleanup.run();
        }
    }

    fn over_total_cpu(&self) -> Option<StopCause> {
        if !self.cap_total_cpu.load(Ordering::SeqCst) {
            return None;
        }
        let used = (*lock(&self.cpu_sample))?;
        (used >= self.cpu_limit).then(|| StopCause {
            reason: REASON_TIME_LIMIT,
            detail: format!(
                "the tree used {:.2} seconds of processor time, past its {} second limit",
                used.as_secs_f64(),
                self.cpu_limit.as_secs()
            ),
        })
    }

    fn sample_cpu(&self) {
        if let Some(used) = self.job_cpu() {
            *lock(&self.cpu_sample) = Some(used);
        }
    }

    /// The child's exit code if it has ended, recording it once. The first time it is seen, the rest of
    /// the tree is ended too: a child that has exited leaves nothing running, as on Linux.
    fn poll_exit(&self) -> Option<u32> {
        // Held to the end, so that nobody is told the child has ended while the rest of its tree has not.
        let mut exit = lock(&self.exit);
        if let Some(code) = *exit {
            return Some(code);
        }
        // SAFETY: the process handle is live for as long as this value is.
        if unsafe { WaitForSingleObject(self.process.raw(), 0) } != WAIT_OBJECT_0 {
            return None;
        }
        let mut code = 0u32;
        // SAFETY: as above, and a live out value.
        if unsafe { GetExitCodeProcess(self.process.raw(), &mut code) } == 0 {
            record(
                &self.kill_error,
                format!(
                    "the child's exit code could not be read, Windows error {}",
                    last_error()
                ),
            );
        }
        *exit = Some(code);
        if let Err(err) = self.terminate_job() {
            record(
                &self.kill_error,
                format!("the tree could not be ended after the child exited: {err}"),
            );
        }
        self.wait_until_empty();
        self.sample_cpu();
        self.note_exit(code);
        Some(code)
    }

    fn note_exit(&self, code: u32) {
        if self.timed_out.load(Ordering::SeqCst) {
            return;
        }
        let status = ExitStatus::from_raw(code);
        let cpu = (*lock(&self.cpu_sample)).or_else(|| self.job_cpu());
        let Some(cpu) = cpu else { return };
        if ended_at_time_limit(&status, cpu, self.cpu_limit) {
            set_once(
                &self.stop,
                StopCause {
                    reason: REASON_TIME_LIMIT,
                    detail: format!(
                        "the child ended with {status}, after {:.2} seconds of processor time at or past its {} second limit",
                        cpu.as_secs_f64(),
                        self.cpu_limit.as_secs()
                    ),
                },
            );
        }
    }

    /// Ends the run: the tree is ended, the exit is read, and the entries and the profile are removed.
    fn end_run(&self) {
        if let Err(err) = self.terminate_job() {
            record(
                &self.kill_error,
                format!("the tree could not be ended: {err}"),
            );
        }
        // SAFETY: the process handle is live for as long as this value is.
        unsafe {
            WaitForSingleObject(self.process.raw(), END_WAIT_MS);
        }
        self.poll_exit();
        self.clean_up();
    }
}

/// The parent's grip on a running child: the same promises as the Linux one, built on the job.
pub struct WinSupervised {
    shared: Arc<Shared>,
    _stop: Sender<()>,
}

impl WinSupervised {
    fn start(
        shared: Arc<Shared>,
        wall: Duration,
        scratch: ScratchWatch,
        stderr_pipe: Option<ChildStderr>,
    ) -> io::Result<WinSupervised> {
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let tail = Arc::clone(&shared);
        let drain = stderr_pipe.map(|pipe| {
            thread::Builder::new()
                .name("cage-stderr".into())
                .spawn(move || drain_stderr(pipe, &tail.stderr))
        });
        if let Some(Err(err)) = drain {
            shared.end_run();
            return Err(err);
        }
        let watched = Arc::clone(&shared);
        let watchdog = thread::Builder::new()
            .name("cage-watchdog".into())
            .spawn(move || watch(&watched, &stop_rx, wall, &scratch));
        if let Err(err) = watchdog {
            shared.end_run();
            return Err(err);
        }
        Ok(WinSupervised {
            shared,
            _stop: stop_tx,
        })
    }

    pub fn pid(&self) -> u32 {
        self.shared.pid
    }

    /// Ends the child and everything it started. Safe to call after the child has exited.
    pub fn kill(&self) -> io::Result<()> {
        self.shared.terminate_job()
    }

    pub fn wait(&self) -> io::Result<ExitStatus> {
        loop {
            if let Some(message) = lock(&self.shared.kill_error).clone() {
                return Err(io::Error::other(message));
            }
            if let Some(code) = self.shared.poll_exit() {
                self.shared.clean_up();
                return Ok(ExitStatus::from_raw(code));
            }
            thread::sleep(WAIT_POLL);
        }
    }

    pub fn timed_out(&self) -> bool {
        self.shared.timed_out.load(Ordering::SeqCst)
    }

    pub fn stop_cause(&self) -> Option<StopCause> {
        lock(&self.shared.stop).clone()
    }

    pub fn stderr_tail(&self) -> String {
        String::from_utf8_lossy(&lock(&self.shared.stderr).bytes).into_owned()
    }

    pub fn stderr_dropped(&self) -> u64 {
        lock(&self.shared.stderr).dropped
    }
}

fn watch(shared: &Arc<Shared>, stop_rx: &Receiver<()>, wall: Duration, scratch: &ScratchWatch) {
    let started = Instant::now();
    let mut last_scratch = started;
    loop {
        match stop_rx.recv_timeout(CPU_SAMPLE_TICK) {
            Ok(()) | Err(RecvTimeoutError::Disconnected) => {
                shared.end_run();
                return;
            }
            Err(RecvTimeoutError::Timeout) => {
                shared.sample_cpu();
                if shared.poll_exit().is_some() {
                    shared.end_run();
                    return;
                }
                if started.elapsed() >= wall {
                    shared.timed_out.store(true, Ordering::SeqCst);
                    shared.end_run();
                    return;
                }
                if let Some(cause) = shared.over_total_cpu() {
                    set_once(&shared.stop, cause);
                    shared.end_run();
                    return;
                }
                if last_scratch.elapsed() < WINDOWS_SCRATCH_TICK {
                    continue;
                }
                last_scratch = Instant::now();
                if let Some(cause) = scratch_cause(scratch) {
                    set_once(&shared.stop, cause);
                    shared.end_run();
                    return;
                }
            }
        }
    }
}

/// Waits until a pipe has bytes to read or has lost its writer, or the timeout passes. `Ok(true)` means a
/// read now returns at once.
pub fn wait_pipe_readable(handle: RawHandle, timeout: Duration) -> io::Result<bool> {
    let deadline = Instant::now() + timeout;
    loop {
        let mut available = 0u32;
        // SAFETY: the handle is a pipe the caller holds open; the one out value is a live local.
        let ok = unsafe {
            PeekNamedPipe(
                handle.cast(),
                null_mut(),
                0,
                null_mut(),
                &mut available,
                null_mut(),
            )
        };
        if ok == 0 {
            let code = last_error();
            if code == ERROR_BROKEN_PIPE {
                return Ok(true);
            }
            return Err(io::Error::from_raw_os_error(code as i32));
        }
        if available > 0 {
            return Ok(true);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(false);
        }
        thread::sleep(left.min(PEEK_POLL));
    }
}

#[cfg(test)]
mod screen_tests {
    use super::*;

    /// What `sid` may do on the station and on the desktop, by their access lists.
    fn rights(screen: [HANDLE; 2], sid: PSID) -> [u32; 2] {
        screen.map(|object| {
            let (dacl, descriptor) = read_window_dacl(object).expect("the list is read");
            let who = trustee(sid);
            let mut granted = 0u32;
            // SAFETY: `dacl` is kept alive by `descriptor`; `who` and `granted` are live locals.
            let status = unsafe { GetEffectiveRightsFromAclW(dacl, &who, &mut granted) };
            // SAFETY: the descriptor was allocated by the read for this caller to release.
            unsafe {
                LocalFree(descriptor);
            }
            check_status(status, "reading the rights").expect("the rights are read");
            granted
        })
    }

    #[test]
    fn a_window_call_or_object_that_is_not_there_is_an_error_with_its_name() {
        let missing = user32(b"NoSuchCall\0").expect_err("no such call");
        assert_eq!(missing, "user32.dll has no NoSuchCall");
        let unread = read_window_dacl(null_mut()).expect_err("no object");
        assert!(
            unread.starts_with("reading the access list of a window object failed"),
            "{unread}"
        );
        let sid = all_application_packages().expect("the group").raw();
        assert!(edit_window_dacl(null_mut(), sid, SET_ACCESS, DESKTOP_MASK).is_err());
    }

    #[test]
    fn a_failed_call_says_which_and_why() {
        assert_eq!(
            check_hr(-2147024891, "a call"),
            Err("a call failed, HRESULT 0x80070005".to_string())
        );
        let why = io_failure(
            "the watchdog could not start",
            &io::Error::other("no threads"),
        );
        assert!(
            why.contains("the watchdog could not start") && why.contains("no threads"),
            "{why}"
        );
        assert_eq!(Backend::name(&WindowsAppContainer), "windows-appcontainer");
    }

    #[test]
    fn a_run_holds_its_entry_on_a_closed_station_and_desktop_only_while_it_lasts() {
        let Some(screen) = closed_screen().expect("the station is read") else {
            eprintln!("a signed in person's station admits AppContainers already, so there is no entry to check");
            return;
        };
        let mut cleanup = Cleanup {
            granted: Vec::new(),
            screen: false,
            shielded: Vec::new(),
            profile: Profile::create().expect("a profile"),
        };
        let sid = Sid {
            ptr: cleanup.profile.sid.ptr,
            free: SidFree::FreeSid,
        };
        let sid = std::mem::ManuallyDrop::new(sid);
        assert_eq!(rights(screen, sid.raw()), [0, 0]);
        cleanup.grant_screen().expect("granted");
        let during = rights(screen, sid.raw());
        assert_eq!(during[0] & STATION_MASK, STATION_MASK, "{during:?}");
        assert_eq!(during[1] & DESKTOP_MASK, DESKTOP_MASK, "{during:?}");
        cleanup.run();
        assert_eq!(rights(screen, sid.raw()), [0, 0]);
    }
}

mod open;
pub use open::{Opened, Opening};
