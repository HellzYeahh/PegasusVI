//! Console API subsystem registry for `pegasus-hle`.
//!
//! Each child module implements one domain of the Xbox Series runtime surface
//! and exposes its `extern "system"` entry points through a [`HleModule`]
//! descriptor collected by [`all`].

// Graphics, display shell, and shader/texture infrastructure
pub mod d3d12x;
pub mod display;
pub mod theme; // Win32 DWM dark title-bar integration
pub mod xg;

// Audio DSP, hardware codec, and speech synthesis
pub mod apu;
pub mod audio;
pub mod dsp;
pub mod media;
pub mod speech;

// Input, window lifecycle, and scheduling primitives
pub mod gameinput;
pub mod lifecycle;
pub mod placement; // thread-affinity and CCD placement
pub mod waits; // instrumented Sleep bridge

// Memory, filesystem, DirectStorage, and kernel runtime
pub mod dstorage;
pub mod files;
pub mod kernel;
pub mod storage;
pub mod xasync;
pub mod xmem;

// Platform services, networking, saves, and Xbox runtime shells
pub mod net;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
pub mod xnetworking;
pub mod xsystem;

// Packaging, storefront, and user identity stubs
pub mod xpackage;
pub mod xstore;
pub mod xuser;

use std::ffi::OsStr;
use std::sync::OnceLock;

use crate::HleModule;

/// Gates the opt-in shared-memory trainer IPC page (`PEGASUS_TRAINER=1`).
#[inline]
pub(crate) fn trainer() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        pegasus_core::env::var_os("PEGASUS_TRAINER")
            .as_deref()
            .is_some_and(|raw| raw == OsStr::new("1"))
    })
}

/// Instantiates every HLE module registered for title import resolution.
pub(crate) fn all() -> Vec<HleModule> {
    let factories: [fn() -> HleModule; 17] = [
        d3d12x::module,
        xg::module,
        apu::module,
        audio::module,
        dsp::module,
        media::module,
        gameinput::module,
        lifecycle::module,
        placement::module,
        waits::module,
        dstorage::module,
        files::module,
        kernel::module,
        xmem::module,
        net::module,
        xgameruntime::module,
        xsystem::module,
    ];
    factories.into_iter().map(|make| make()).collect()
}
