// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
// Author:  Daniel Iwugo

//! The refuse-safely backends for platforms whose wall has not yet passed its own proof.
//!
//! A stub refuses every launch with the same plain sentence and never starts a child. It is removed
//! for a platform only when that platform's adversarial suite passes (build order: Linux,
//! then Windows, then macOS). Until then a model that runs its own code is simply not opened there,
//! and the person is told so.
//!
//! The stubs compile on every target so the refusal is tested on the Linux machine that runs the
//! suite; `platform_backend` in `mod.rs` is the only place that picks one by target.

use super::{
    Backend, CageChild, CageRefusal, CageSpec, GpuIsolation, Launch, REASON_PLATFORM_NOT_YET,
};

macro_rules! unproven_stub {
    ($name:ident, $label:literal) => {
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;

        impl Backend for $name {
            fn name(&self) -> &'static str {
                $label
            }

            fn check_wall(&self) -> Result<(), CageRefusal> {
                Err(CageRefusal::new(
                    REASON_PLATFORM_NOT_YET,
                    concat!($label, " has no proven wall yet, so no child is started"),
                ))
            }

            fn gpu_isolation(&self, _spec: &CageSpec) -> GpuIsolation {
                GpuIsolation::NotProven {
                    detail: "the platform has no isolation proof yet",
                }
            }

            fn launch(&self, _spec: &CageSpec, _launch: &Launch) -> Result<CageChild, CageRefusal> {
                Err(CageRefusal::new(
                    REASON_PLATFORM_NOT_YET,
                    concat!($label, " has no proven wall yet, so no child is started"),
                ))
            }
        }
    };
}

unproven_stub!(WindowsStub, "windows-stub");
unproven_stub!(MacosStub, "macos-stub");
unproven_stub!(UnknownPlatform, "unknown-platform-stub");
