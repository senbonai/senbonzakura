// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! Free physical memory on Windows and macOS, read from the operating system's own counters.
//!
//! WHY THIS IS HERE. The Python probe reads `/proc/meminfo`, which only exists on Linux. On Windows
//! and macOS every size check therefore answered "unknown" and skipped itself, so a model that
//! could not fit was only found out after the memory ran out partway through a run. These two calls
//! are the platforms' own answers to "how much memory can I get now".
//!
//! WHY THE BINDINGS ARE DECLARED HERE RATHER THAN PULLED IN. Baseline section 5 makes every new
//! dependency a decision, and this crate's Cargo.toml records that it has exactly one. Two functions
//! and one struct per platform are less code than a bindings crate's dependency graph, and the
//! layouts they depend on are fixed ABI that the compile-time checks below pin down. Linux is not
//! here on purpose: its answer stays in the Python probe, which already reads it.
//!
//! WHAT "AVAILABLE" MEANS ON EACH PLATFORM. On Windows it is the kernel's `ullAvailPhys`, the same
//! figure Task Manager shows as memory that is free or can be taken back at once. On macOS it is
//! the free pages plus the inactive pages, the convention `psutil` uses, because inactive pages are
//! reclaimed without a disk write. Neither figure counts swap, which is the honest bound for "how
//! much can a run hold in RAM before it starts paging".
//!
//! A failed call answers None, never zero. Zero would be a measured claim that the machine is full,
//! and that claim would refuse a run the machine could have served.

#[cfg(any(windows, target_os = "macos"))]
use std::mem;

/// The answer on Windows: the call's own success flag decides whether the free figure is real.
#[cfg(any(windows, test))]
pub fn windows_available(call_ok: bool, avail_phys: u64) -> Option<u64> {
    call_ok.then_some(avail_phys)
}

/// The answer on macOS: free plus inactive pages, scaled by the page size. Zero or negative page
/// sizes are refused rather than multiplied through, because a zero page size would report zero
/// bytes as a measurement.
#[cfg(any(target_os = "macos", test))]
pub fn mac_available(
    call_ok: bool,
    free_pages: u32,
    inactive_pages: u32,
    page_size: i32,
) -> Option<u64> {
    if !call_ok {
        return None;
    }
    let page = u64::try_from(page_size).ok().filter(|p| *p > 0)?;
    // u32 + u32 fits in 33 bits and a positive i32 fits in 31, so the product is below 2^64 and
    // cannot overflow; the proof is the reason there is no checked arithmetic here.
    Some((u64::from(free_pages) + u64::from(inactive_pages)) * page)
}

#[cfg(windows)]
mod platform {
    use super::{mem, windows_available};

    /// `MEMORYSTATUSEX` from `sysinfoapi.h`. The first field is the size the call checks before it
    /// writes anything, so it must be set to this struct's own size.
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    const _: () = assert!(mem::size_of::<MemoryStatusEx>() == 64);

    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }

    pub fn available_bytes() -> Option<u64> {
        let mut status = MemoryStatusEx {
            length: mem::size_of::<MemoryStatusEx>() as u32,
            ..Default::default()
        };
        // SAFETY: `status` is a live, correctly laid out MEMORYSTATUSEX whose `length` is its own
        // size, which is the one field the call reads before writing, so the call cannot write past it.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        windows_available(ok != 0, status.avail_phys)
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use super::{mac_available, mem};

    pub type KernReturn = i32;
    pub type MachPort = u32;
    pub const KERN_SUCCESS: KernReturn = 0;
    pub const MACH_PORT_NULL: MachPort = 0;
    pub const HOST_VM_INFO64: i32 = 4;
    /// `HOST_VM_INFO64_COUNT`: the struct's size in 4 byte words, which the call uses to know how
    /// much it may write. The assertion below keeps this number and the struct in step.
    pub const HOST_VM_INFO64_COUNT: u32 = 38;

    /// `vm_statistics64_data_t` from `mach/vm_statistics.h`, laid out to Apple's ABI.
    #[repr(C)]
    #[derive(Default)]
    pub struct VmStatistics64 {
        pub free_count: u32,
        pub active_count: u32,
        pub inactive_count: u32,
        pub wire_count: u32,
        pub zero_fill_count: u64,
        pub reactivations: u64,
        pub pageins: u64,
        pub pageouts: u64,
        pub faults: u64,
        pub cow_faults: u64,
        pub lookups: u64,
        pub hits: u64,
        pub purges: u64,
        pub purgeable_count: u32,
        pub speculative_count: u32,
        pub decompressions: u64,
        pub compressions: u64,
        pub swapins: u64,
        pub swapouts: u64,
        pub compressor_page_count: u32,
        pub throttled_count: u32,
        pub external_page_count: u32,
        pub internal_page_count: u32,
        pub total_uncompressed_pages_in_compressor: u64,
    }

    const _: () = assert!(mem::size_of::<VmStatistics64>() == 152);
    const _: () = assert!(mem::size_of::<VmStatistics64>() / 4 == HOST_VM_INFO64_COUNT as usize);

    extern "C" {
        static mach_task_self_: MachPort;
        fn mach_host_self() -> MachPort;
        fn host_statistics64(
            host: MachPort,
            flavor: i32,
            info: *mut VmStatistics64,
            count: *mut u32,
        ) -> KernReturn;
        fn mach_port_deallocate(task: MachPort, name: MachPort) -> KernReturn;
        fn getpagesize() -> i32;
    }

    pub fn available_bytes() -> Option<u64> {
        // SAFETY: mach_host_self takes no arguments and returns a send right to this host.
        let host = unsafe { mach_host_self() };
        if host == MACH_PORT_NULL {
            return None;
        }
        let mut stats = VmStatistics64::default();
        let mut count = HOST_VM_INFO64_COUNT;
        // SAFETY: `stats` is a live VmStatistics64 with the Apple layout asserted above, and `count`
        // is the number of 4 byte words it holds, so the call writes no further than the struct.
        let kr = unsafe { host_statistics64(host, HOST_VM_INFO64, &mut stats, &mut count) };
        // SAFETY: the send right above was acquired for this call alone and is released once.
        // The task port is the C runtime's process-wide constant.
        unsafe {
            let task = mach_task_self_;
            mach_port_deallocate(task, host);
        }
        // SAFETY: getpagesize has no preconditions and returns the VM page size in bytes.
        let page = unsafe { getpagesize() };
        mac_available(
            kr == KERN_SUCCESS,
            stats.free_count,
            stats.inactive_count,
            page,
        )
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
mod platform {
    pub fn available_bytes() -> Option<u64> {
        None
    }
}

/// Free physical memory in bytes on this machine, or None where it cannot be read: always None on
/// Linux, where the Python probe owns the answer, and None if the operating system's call fails.
pub fn available_bytes() -> Option<u64> {
    platform::available_bytes()
}

#[cfg(test)]
mod tests {
    use super::{mac_available, windows_available};

    #[test]
    fn windows_reports_the_free_figure_when_the_call_succeeds() {
        assert_eq!(windows_available(true, 8_589_934_592), Some(8_589_934_592));
    }

    #[test]
    fn windows_reports_unknown_when_the_call_fails_even_with_a_figure_in_hand() {
        assert_eq!(windows_available(false, 8_589_934_592), None);
    }

    #[test]
    fn windows_reports_a_real_zero_rather_than_unknown() {
        assert_eq!(windows_available(true, 0), Some(0));
    }

    #[test]
    fn mac_adds_free_and_inactive_pages_then_scales_by_the_page_size() {
        assert_eq!(mac_available(true, 3, 4, 16_384), Some(7 * 16_384));
    }

    #[test]
    fn mac_reports_unknown_when_the_call_fails() {
        assert_eq!(mac_available(false, 3, 4, 16_384), None);
    }

    #[test]
    fn mac_refuses_a_zero_page_size_instead_of_reporting_zero_bytes() {
        assert_eq!(mac_available(true, 3, 4, 0), None);
    }

    #[test]
    fn mac_refuses_a_negative_page_size() {
        assert_eq!(mac_available(true, 3, 4, -4096), None);
    }

    #[test]
    fn mac_sums_the_largest_page_counts_without_overflow() {
        assert_eq!(
            mac_available(true, u32::MAX, u32::MAX, i32::MAX),
            Some((2 * u64::from(u32::MAX)) * i32::MAX as u64)
        );
    }

    #[cfg(any(windows, target_os = "macos"))]
    #[test]
    fn host_memory_returns_positive() {
        assert!(super::available_bytes().is_some_and(|bytes| bytes > 0));
    }

    #[cfg(not(any(windows, target_os = "macos")))]
    #[test]
    fn host_memory_is_left_to_the_python_probe_off_windows_and_macos() {
        assert_eq!(super::available_bytes(), None);
    }
}
