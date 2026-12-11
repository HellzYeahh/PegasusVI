//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `pegasus census` over a title package to inspect unresolved imports.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

pub mod apu;
pub mod audio;
pub mod d3d12x;
pub mod display;
pub mod dsp;
pub mod dstorage;
pub mod files;
pub mod gameinput;
pub mod kernel;
pub mod lifecycle;
pub mod media;
pub mod net;
pub mod placement; // thread-affinity and CCD placement
pub mod speech;
pub mod storage;
pub mod theme;
pub mod waits; // instrumented Sleep bridge
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

pub(crate) fn all() -> Vec<HleModule> {
    let builders: &[fn() -> HleModule] = &[
        kernel::module,
        xgameruntime::module,
        gameinput::module,
        d3d12x::module,
        audio::module,
        dsp::module,
        xg::module,
        apu::module,
        media::module,
        dstorage::module,
        files::module,
        lifecycle::module,
        net::module,
        placement::module,
        waits::module,
        xmem::module,
        xsystem::module,
    ];
    builders.iter().map(|build| build()).collect()
}

/// `PEGASUS_TRAINER=1` (off by default): maps a shared controller page at `0x5A52_4F58_0000`
/// for mod menus (Z-ROX) so controller navigation inside the menu is held back from the title.
pub(crate) fn trainer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        pegasus_core::env::var_os("PEGASUS_TRAINER").is_some_and(|v| v == "1")
            || std::env::var_os("DARNER_TRAINER").is_some_and(|v| v == "1")
    })
}
