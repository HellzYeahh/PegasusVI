//! Native in-process PE32+ loader and runtime instrumentation layer for Xbox Series titles.
//!
//! Xbox Series X|S binaries are standard x86-64 PE32+ executables compiled for
//! Zen 2. This crate handles:
//!
//! 1. [`prepare()`] creating a DLL-flagged copy stripped of its entry point,
//!    import directory, and TLS callbacks so Windows maps, relocates, sets up
//!    static TLS, and registers `.pdata` unwind tables without running title code;
//! 2. loading the prepared image and any companion title DLLs (`load_title_dlls`);
//! 3. resolving every import through an [`ImportResolver`] (`pegasus-hle`, host
//!    system DLLs, or companion DLLs) and routing missing exports to diagnostic thunks;
//! 4. redirecting static TLS loads, installing runtime detours/data relocations,
//!    and executing TLS callbacks plus the original entry point on a properly sized stack.

mod build_addrs;
pub mod call_intercept;
pub mod clzero_patch;
mod crash;
mod data_reloc;
pub mod dualsense_notch;
pub mod dualsense_rumble;
mod epilogue_hook;
mod isa_emu;
mod patch_replay;
mod patcher;
pub mod prepare;
pub mod resolve;
mod stacks;
mod threads;
mod thunks;
mod tls;
#[cfg(feature = "diagnostics")]
mod tls_guard;
mod windows;

pub use crate::thunks::UnimplementedPolicy;
pub use crate::tls::active_tls_slot as title_tls_index;
#[cfg(feature = "diagnostics")]
pub use crate::tls_guard::{
    TlsWatchSnapshot as TlsWatchCounts, snapshot_counts as tls_watch_counts,
};
pub use build_addrs::watchdog_heartbeat;
pub use call_intercept as callhook;
pub use crash::{
    locate, log_crash, log_crashes_to, note_title_output, report_crashes, report_unhandled,
};
pub use data_reloc::{MoveError, Moved, function_ends, move_data};
pub use dualsense_notch as vehicle_notch;
pub use dualsense_rumble as ps5_rumble;
pub use epilogue_hook::call_after;
pub use patch_replay::{
    MAX_ADDED, detour_found, replay_bytes, replay_dirty, replay_for, replay_install, replays_done,
};
pub use patcher::{
    DetourError, call_site, call_stub, install_detour as detour, near_data, patch, replace,
};
pub use prepare::{PrepareError, PreparedImage, prepare};
pub use resolve::{ImportResolver, Provenance, Resolution};
pub use stacks::{dump_stacks, dump_stacks_on_schedule};
pub use threads::disable_thread_calls;
pub use windows::{
    BindReport, LoadedImage, MissingImport, SlotError, WithTitleDlls, load, load_title_dll,
    load_title_dlls,
};

/// `DLL_PROCESS_ATTACH`, for TLS callbacks.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_PROCESS_DETACH`.
pub const DLL_PROCESS_DETACH: u32 = 0;
