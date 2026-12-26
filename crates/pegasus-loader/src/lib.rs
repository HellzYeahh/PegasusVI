//! In-process PE32+ executable loader, import binder, and runtime diagnostics
//! layer for Xbox Series X|S binaries on Windows.
//!
//! Xbox Series binaries are standard AMD64 PE32+ executables. This crate manages
//! the full load lifecycle:
//!
//! 1. [`prepare`] produces a passively mappable DLL copy with its entry point,
//!    import descriptors, and TLS callbacks neutralized so the Windows loader
//!    maps sections, applies relocations, registers `.pdata` unwind tables, and
//!    allocates static TLS without executing title code.
//! 2. [`load`], [`load_title_dlls`], and [`load_title_dll`] map the main image
//!    and companion DLLs in dependency-first order.
//! 3. [`LoadedImage::bind_imports`] resolves imports through an [`ImportResolver`]
//!    and routes missing exports to diagnostic x86-64 trampolines.
//! 4. Static TLS loads are redirected to the host-assigned slot, thread attach
//!    and detach notifications are forwarded cleanly, and VEH/unhandled-exception
//!    handlers provide instruction emulation and crash diagnostics.

// PE preparation, OS module mapping, and import binding
pub mod prepare;
pub mod resolve;
mod thunks;
mod windows;

// Static TLS redirection and thread/process lifecycle forwarding
mod threads;
mod tls;
#[cfg(feature = "diagnostics")]
mod tls_guard;

// Exception handling, console ISA fallback, and stack diagnostics
mod crash;
mod isa_emu;
mod stacks;

// Binary instrumentation, detours, and title-specific patches
mod build_addrs;
pub mod call_intercept;
pub mod clzero_patch;
mod data_reloc;
pub mod dualsense_notch;
pub mod dualsense_rumble;
mod epilogue_hook;
mod patch_replay;
mod patcher;

pub use crate::build_addrs::watchdog_heartbeat;
pub use crate::call_intercept as callhook;
pub use crate::crash::{
    also_log_crashes_to, locate, log_crash, log_crashes_to, note_title_output,
    register_blackbox_hook, report_crashes, report_unhandled,
};
pub use crate::data_reloc::{MoveError, Moved, function_ends, move_data};
pub use crate::dualsense_notch as vehicle_notch;
pub use crate::dualsense_rumble as ps5_rumble;
pub use crate::epilogue_hook::call_after;
pub use crate::patch_replay::{
    MAX_ADDED, detour_found, replay_bytes, replay_dirty, replay_for, replay_install, replays_done,
};
pub use crate::patcher::{
    DetourError, call_site, call_stub, install_detour as detour, near_data, patch, replace,
};
pub use crate::prepare::{PrepareError, PreparedImage, prepare};
pub use crate::resolve::{ImportResolver, Provenance, Resolution};
pub use crate::stacks::{dump_stacks, dump_stacks_on_schedule};
pub use crate::threads::disable_thread_calls;
pub use crate::thunks::UnimplementedPolicy;
pub use crate::tls::{active_tls_slot as title_tls_index, record_native_tls_slot};
#[cfg(feature = "diagnostics")]
pub use crate::tls_guard::{
    TlsWatchSnapshot as TlsWatchCounts, snapshot_counts as tls_watch_counts,
};
pub use crate::windows::{
    BindReport, LoadedImage, MissingImport, NativeIatReport, SlotError, WithTitleDlls, load,
    load_title_dll, load_title_dlls,
};

/// Win32 reason code passed to TLS callbacks and `DllMain` on process detach.
pub const DLL_PROCESS_DETACH: u32 = 0;
/// Win32 reason code passed to TLS callbacks and `DllMain` on process attach.
pub const DLL_PROCESS_ATTACH: u32 = 1;
