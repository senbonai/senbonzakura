#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
# GPU isolation proof for the research cage, option A (Q-420): run on native Linux with an NVIDIA card.
#
# It checks three things, in order, and stops at the first that fails:
#   1. The wall can start here at all: bubblewrap can create a user namespace, and the kernel has seccomp.
#   2. Without the device nodes, the child sees no NVIDIA device and no network.
#   3. With only the NVIDIA device nodes bound, the child lists the GPU, and still has no network.
#
# It ends with exactly one verdict line. PASS (exit 0) only when all three checks pass. FAIL (exit 1) when a
# check ran and failed. "couldn't test" (exit 2) when the machine cannot run the proof at all, so a blocked
# proof is never reported as a pass.
#
# Not covered here: option D (a container or user space kernel layer), per-process VRAM caps, and VRAM residue
# between sessions. Those stay unverified and must be recorded as such.
#
#   gpu-isolation-proof.sh            (the bubblewrap binary is found on PATH, or set BWRAP=/path/to/bwrap)
set -uo pipefail

PREFIX="gpu-isolation-proof"
verdict() { echo "$PREFIX: $*"; }
blocked() { verdict "couldn't test: $*"; exit 2; }
fail() { verdict "FAIL at step $1: $2"; exit 1; }

BWRAP=${BWRAP:-$(command -v bwrap 2>/dev/null || true)}
[ -n "$BWRAP" ] && [ -x "$BWRAP" ] || blocked "bubblewrap is not installed, so the wall cannot be built here"
command -v nvidia-smi >/dev/null 2>&1 || blocked "no NVIDIA driver tools (nvidia-smi) on this machine"

NODES=()
for node in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
  [ -e "$node" ] && NODES+=("$node")
done
[ "${#NODES[@]}" -gt 0 ] || blocked "no NVIDIA device nodes are visible on this machine"

# Step 1. Unprivileged user namespaces, which bubblewrap needs, and seccomp, which the wall's filter needs.
if ! "$BWRAP" --unshare-user --ro-bind / / --dev /dev --proc /proc true >/dev/null 2>&1; then
  blocked "the container blocks the wall (bubblewrap cannot create a user namespace here)"
fi
if ! grep -q '^Seccomp:' /proc/self/status 2>/dev/null; then
  blocked "the container blocks the wall (this kernel reports no seccomp support)"
fi
verdict "step 1 passed: the wall can start (user namespace and seccomp are available)"

# The shared wall flags: no network, a private process table, and die with the parent.
WALL=(--unshare-net --unshare-pid --unshare-ipc --unshare-uts --die-with-parent --new-session
      --ro-bind / / --dev /dev --proc /proc)

# Step 2. Without the device nodes: no NVIDIA device is visible, and the only network interface is loopback.
PROBE_NO_GPU='ls /dev/nvidia* >/dev/null 2>&1 && exit 3; ls /sys/class/net | grep -qv "^lo$" && exit 4; exit 0'
"$BWRAP" "${WALL[@]}" bash -c "$PROBE_NO_GPU" >/dev/null 2>&1
rc=$?
case "$rc" in
  0) verdict "step 2 passed: no NVIDIA device and no network without the device nodes" ;;
  3) fail 2 "an NVIDIA device node is visible inside the wall without being bound" ;;
  4) fail 2 "a network interface other than loopback is visible inside the wall" ;;
  *) fail 2 "the probe could not run inside the wall (exit $rc)" ;;
esac

# Step 3. With only the NVIDIA device nodes bound: the GPU lists, and the network is still absent.
BIND=()
for node in "${NODES[@]}"; do BIND+=(--dev-bind "$node" "$node"); done
PROBE_GPU='nvidia-smi -L >/dev/null 2>&1 || exit 5; ls /sys/class/net | grep -qv "^lo$" && exit 4; exit 0'
"$BWRAP" "${WALL[@]}" "${BIND[@]}" bash -c "$PROBE_GPU" >/dev/null 2>&1
rc=$?
case "$rc" in
  0) verdict "step 3 passed: the GPU lists inside the wall with only its device nodes bound, and no network" ;;
  5) fail 3 "the GPU did not list inside the wall with its device nodes bound" ;;
  4) fail 3 "a network interface other than loopback is visible inside the wall" ;;
  *) fail 3 "the probe could not run inside the wall (exit $rc)" ;;
esac

verdict "PASS: option A holds on this machine (not verified: option D, VRAM caps, VRAM residue between sessions)"
exit 0
