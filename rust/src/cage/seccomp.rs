// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The seccomp deny list, as a classic BPF program built by hand.
//!
//! WHAT IT DENIES. `io_uring_setup`, `io_uring_enter`, `io_uring_register`, `ptrace`,
//! `userfaultfd` and `perf_event_open`. These are the kernel interfaces a model's code has no need
//! for, and each has a history of being used to escape or to bypass checks. Denied calls fail with
//! EPERM inside the wall; the child sees an error, not a crash.
//!
//! WHAT IT DOES FIRST. It checks the architecture field of the call. An architecture it does not
//! recognise is killed, because a filter that cannot tell what it is looking at must not allow the
//! call. x86_64 calls with the x32 bit set are refused as well, so that the same numbers cannot be
//! reached through the x32 ABI.
//!
//! WHY HAND BUILT. A seccomp crate would be one more dependency in the graph that runs with the
//! app's privileges (baseline section 5). The program is about twenty instructions, and the test
//! below runs the program on every syscall number in range, so the list is checked by behaviour, not
//! only by reading the bytes.

/// The instruction layout of a classic BPF `struct sock_filter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Insn {
    pub code: u16,
    pub jt: u8,
    pub jf: u8,
    pub k: u32,
}

const BPF_LD_W_ABS: u16 = 0x20;
const BPF_JMP_JEQ_K: u16 = 0x15;
const BPF_JMP_JGE_K: u16 = 0x35;
const BPF_RET_K: u16 = 0x06;

/// `seccomp_data.arch` lives at byte 4, and `seccomp_data.nr` at byte 0.
const OFFSET_NR: u32 = 0;
const OFFSET_ARCH: u32 = 4;

pub const AUDIT_ARCH_X86_64: u32 = 0xC000_003E;
pub const AUDIT_ARCH_AARCH64: u32 = 0xC000_00B7;
const X32_BIT: u32 = 0x4000_0000;

pub const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
pub const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;
pub const SECCOMP_RET_ERRNO_EPERM: u32 = 0x0005_0000 | 1;

/// The denied calls on x86_64: io_uring_setup 425, io_uring_enter 426, io_uring_register 427, ptrace 101,
/// userfaultfd 323, perf_event_open 298. Checked against the kernel's unistd_64.h on the test machine.
pub const DENIED_X86_64: [u32; 6] = [425, 426, 427, 101, 323, 298];

/// The denied calls on aarch64, from the generic table: io_uring as above, ptrace 117, userfaultfd 282,
/// perf_event_open 241. Checked against asm-generic/unistd.h on the test machine.
pub const DENIED_AARCH64: [u32; 6] = [425, 426, 427, 117, 282, 241];

fn stmt(code: u16, k: u32) -> Insn {
    Insn {
        code,
        jt: 0,
        jf: 0,
        k,
    }
}

fn jump(code: u16, k: u32, jt: usize, jf: usize) -> Insn {
    Insn {
        code,
        jt: u8::try_from(jt).expect("a deny list jump is always short"),
        jf: u8::try_from(jf).expect("a deny list jump is always short"),
        k,
    }
}

/// One architecture's block. It loads the call number, refuses the x32 range on x86_64, compares
/// the number with each denied call, and then allows or refuses. Every jump lands inside the block.
fn block(denied: &[u32], x32_guard: bool) -> Vec<Insn> {
    let total = 1 + usize::from(x32_guard) + denied.len() + 2;
    let errno_at = total - 1;
    let mut body = vec![stmt(BPF_LD_W_ABS, OFFSET_NR)];
    if x32_guard {
        let at = body.len();
        body.push(jump(BPF_JMP_JGE_K, X32_BIT, errno_at - at - 1, 0));
    }
    for nr in denied {
        let at = body.len();
        body.push(jump(BPF_JMP_JEQ_K, *nr, errno_at - at - 1, 0));
    }
    body.push(stmt(BPF_RET_K, SECCOMP_RET_ALLOW));
    body.push(stmt(BPF_RET_K, SECCOMP_RET_ERRNO_EPERM));
    debug_assert_eq!(body.len(), total);
    body
}

/// The whole program: dispatch on architecture, then the block for that architecture, and kill for
/// anything else.
pub fn deny_program() -> Vec<Insn> {
    let x86 = block(&DENIED_X86_64, true);
    let arm = block(&DENIED_AARCH64, false);
    let (lx, la) = (x86.len(), arm.len());
    let mut program = vec![stmt(BPF_LD_W_ABS, OFFSET_ARCH)];
    // Index 1: equal to x86_64 falls into the x86 block, anything else skips it to the next check.
    program.push(jump(BPF_JMP_JEQ_K, AUDIT_ARCH_X86_64, 0, lx));
    program.extend(x86);
    // Equal to aarch64 falls into its block; anything else skips it to the kill.
    program.push(jump(BPF_JMP_JEQ_K, AUDIT_ARCH_AARCH64, 0, la));
    program.extend(arm);
    program.push(stmt(BPF_RET_K, SECCOMP_RET_KILL_PROCESS));
    program
}

/// The program as the bytes the wall reads, eight bytes an instruction, in the host's byte order,
/// which is how the kernel lays out `struct sock_filter`.
pub fn deny_filter_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    for insn in deny_program() {
        out.extend_from_slice(&insn.code.to_ne_bytes());
        out.push(insn.jt);
        out.push(insn.jf);
        out.extend_from_slice(&insn.k.to_ne_bytes());
    }
    out
}

/// Decodes the bytes back into instructions. The inverse of `deny_filter_bytes`, used by the tests to
/// read what the wall will read.
pub fn decode(bytes: &[u8]) -> Option<Vec<Insn>> {
    if bytes.len() % 8 != 0 {
        return None;
    }
    Some(
        bytes
            .chunks_exact(8)
            .map(|c| Insn {
                code: u16::from_ne_bytes([c[0], c[1]]),
                jt: c[2],
                jf: c[3],
                k: u32::from_ne_bytes([c[4], c[5], c[6], c[7]]),
            })
            .collect(),
    )
}

/// Runs the program the way the kernel does for one call, and returns the action it chooses. Only the
/// instruction forms this module emits are understood; anything else is a bug in this file, so it
/// panics rather than guessing.
pub fn evaluate(program: &[Insn], arch: u32, nr: u32) -> u32 {
    let mut acc: u32 = 0;
    let mut pc = 0usize;
    for _ in 0..program.len() {
        let insn = program[pc];
        match insn.code {
            BPF_LD_W_ABS => {
                acc = match insn.k {
                    OFFSET_NR => nr,
                    OFFSET_ARCH => arch,
                    other => panic!("the deny list reads offset {other}, which it never should"),
                };
                pc += 1;
            }
            BPF_JMP_JEQ_K => {
                pc += 1 + if acc == insn.k {
                    insn.jt as usize
                } else {
                    insn.jf as usize
                };
            }
            BPF_JMP_JGE_K => {
                pc += 1 + if acc >= insn.k {
                    insn.jt as usize
                } else {
                    insn.jf as usize
                };
            }
            BPF_RET_K => return insn.k,
            other => panic!("unknown BPF instruction code {other:#x} in the deny list"),
        }
    }
    panic!("the deny list ran off its end without a return")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every call number the kernel has, with room to spare, plus the x32 range on x86_64.
    const RANGE: std::ops::Range<u32> = 0..1100;

    /// The call numbers in `RANGE` that the program refuses with EPERM for this architecture.
    fn denied_in_range(program: &[Insn], arch: u32) -> Vec<u32> {
        RANGE
            .filter(|nr| evaluate(program, arch, *nr) == SECCOMP_RET_ERRNO_EPERM)
            .collect()
    }

    #[test]
    fn test_seccomp_deny_list_is_exact() {
        let program = deny_program();

        let mut x86 = denied_in_range(&program, AUDIT_ARCH_X86_64);
        x86.sort_unstable();
        assert_eq!(
            x86,
            vec![101, 298, 323, 425, 426, 427],
            "x86_64 denies exactly these six"
        );

        let mut arm = denied_in_range(&program, AUDIT_ARCH_AARCH64);
        arm.sort_unstable();
        assert_eq!(
            arm,
            vec![117, 241, 282, 425, 426, 427],
            "aarch64 denies exactly these six"
        );

        for nr in RANGE {
            assert_eq!(
                evaluate(&program, AUDIT_ARCH_X86_64, nr | X32_BIT),
                SECCOMP_RET_ERRNO_EPERM,
                "every x32 form on x86_64 is refused, so the list cannot be walked around"
            );
        }
    }

    #[test]
    fn test_seccomp_denies_io_uring_ptrace_userfaultfd_perf() {
        let program = deny_program();
        for nr in [425u32, 426, 427, 101, 323, 298] {
            assert_eq!(
                evaluate(&program, AUDIT_ARCH_X86_64, nr),
                SECCOMP_RET_ERRNO_EPERM,
                "x86_64 {nr}"
            );
        }
        for nr in [425u32, 426, 427, 117, 282, 241] {
            assert_eq!(
                evaluate(&program, AUDIT_ARCH_AARCH64, nr),
                SECCOMP_RET_ERRNO_EPERM,
                "aarch64 {nr}"
            );
        }
    }

    #[test]
    fn the_listed_calls_it_must_allow_still_run() {
        let program = deny_program();
        for nr in [0u32, 1, 2, 3, 9, 10, 60, 231, 257] {
            assert_eq!(
                evaluate(&program, AUDIT_ARCH_X86_64, nr),
                SECCOMP_RET_ALLOW,
                "x86_64 {nr}"
            );
        }
        for nr in [63u32, 64, 56, 57, 93, 94, 222] {
            assert_eq!(
                evaluate(&program, AUDIT_ARCH_AARCH64, nr),
                SECCOMP_RET_ALLOW,
                "aarch64 {nr}"
            );
        }
    }

    #[test]
    fn an_unknown_architecture_is_killed_not_allowed() {
        let program = deny_program();
        assert_eq!(
            evaluate(&program, 0x4000_0028, 0),
            SECCOMP_RET_KILL_PROCESS,
            "arm32"
        );
        assert_eq!(evaluate(&program, 0, 0), SECCOMP_RET_KILL_PROCESS);
        assert_eq!(
            evaluate(&program, 0, 425),
            SECCOMP_RET_KILL_PROCESS,
            "a denied number on an unknown arch"
        );
    }

    #[test]
    fn the_bytes_decode_back_to_the_same_program() {
        let bytes = deny_filter_bytes();
        assert_eq!(bytes.len() % 8, 0);
        assert_eq!(decode(&bytes).expect("decodes"), deny_program());
        assert!(decode(&bytes[..bytes.len() - 1]).is_none());
    }

    #[test]
    fn the_program_stays_within_the_classic_bpf_length_limit() {
        assert!(
            deny_program().len() < 4096,
            "the kernel refuses a filter of 4096 or more instructions"
        );
    }
}
