//! PegasusVI Xbox PIX3 marker decoder and WinPix capture host bridge.
//!
//! Loads `WinPixGpuCapturer.dll` / `WinPixTimingCapturer.dll` on request
//! (`PEGASUS_PIX=1`), decodes Xbox D3D12.X PIX3 binary payloads into UTF-16LE
//! event strings, and forwards or logs markers with single-atomic fast-path
//! gating when inactive.

mod events; // host-queue scope tracking
mod format; // bounded printf argument formatter
mod wire; // PIX3 binary blob parser

use std::cell::RefCell;
use std::ffi::{self, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::atomic::{self, Ordering};
use std::sync::{self};

use windows_sys::Win32::System::LibraryLoader;

#[cfg(test)]
pub(crate) use self::events::QUEUE_SCOPE_LIMIT as MAX_QUEUE_EVENT_DEPTH;
pub(crate) use self::events::{
    HostQueueScopeStack as QueueEventStack, ScopePushOutcome as BeginOutcome,
};
#[cfg(test)]
pub(crate) use self::wire::PixColor as MarkerColor;
pub(crate) use self::wire::{
    DecodedPixMarker as DecodedMarker, META_UTF16, PixEventKind as EventKind, decode_gpu_marker,
    decode_payload, wire_bytes,
};

/// Upper bound on nested per-command-list PIX `BeginEvent` scopes.
pub(crate) const MAX_LIST_EVENT_DEPTH: usize = 1024usize;

static GPU_CAPTURER_LOADED: atomic::AtomicBool = atomic::AtomicBool::new(false);
static PIX_RUNTIME_ATTACHED: atomic::AtomicBool = atomic::AtomicBool::new(false);

const MODE_FORWARD_BIT: u8 = 0x01;
const MODE_LOG_BIT: u8 = 0x02;
const MODE_BLOCKED_BIT: u8 = 0x04;
const MODE_PENDING_INIT: u8 = 0x80;

static MODE_BITS: atomic::AtomicU8 = atomic::AtomicU8::new(MODE_PENDING_INIT);
static CONFIGURED_POLICY: sync::OnceLock<MarkerPolicy> = sync::OnceLock::new();
static ANNOUNCE_POLICY: sync::Once = sync::Once::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MarkerPolicy {
    AutoAttach,
    Suppressed,
    ForwardOnly,
    TraceOnly,
    ForwardAndTrace,
}

const VALID_POLICY_TOKENS: &[&str] = &[
    "0", "off", "false", "no", "1", "on", "true", "yes", "log", "all",
];

fn parse_policy_env(raw: Option<&ffi::OsStr>) -> MarkerPolicy {
    let token = pegasus_core::switch::word_in("PEGASUS_PIX_MARKERS", raw, VALID_POLICY_TOKENS);
    match token {
        Some("0" | "off" | "false" | "no") => MarkerPolicy::Suppressed,
        Some("1" | "on" | "true" | "yes") => MarkerPolicy::ForwardOnly,
        Some("log") => MarkerPolicy::TraceOnly,
        Some("all") => MarkerPolicy::ForwardAndTrace,
        _ => MarkerPolicy::AutoAttach,
    }
}

fn active_policy() -> MarkerPolicy {
    *CONFIGURED_POLICY.get_or_init(|| {
        let raw = std::env::var_os("PEGASUS_PIX_MARKERS");
        let policy = parse_policy_env(raw.as_deref());
        ANNOUNCE_POLICY.call_once(|| match policy {
            MarkerPolicy::AutoAttach => {}
            MarkerPolicy::Suppressed => tracing::info!("pegasus pix markers forced off"),
            MarkerPolicy::ForwardOnly => tracing::info!("pegasus pix markers forwarding to D3D12"),
            MarkerPolicy::TraceOnly => {
                tracing::info!("pegasus pix markers logging to tracing only")
            }
            MarkerPolicy::ForwardAndTrace => {
                tracing::info!("pegasus pix markers forwarding and logging")
            }
        });
        policy
    })
}

fn resolve_mode_bits(policy: MarkerPolicy, pix_present: bool) -> u8 {
    match policy {
        MarkerPolicy::Suppressed => MODE_BLOCKED_BIT,
        MarkerPolicy::AutoAttach => {
            if pix_present {
                MODE_FORWARD_BIT
            } else {
                0
            }
        }
        MarkerPolicy::ForwardOnly => MODE_FORWARD_BIT,
        MarkerPolicy::TraceOnly => MODE_LOG_BIT,
        MarkerPolicy::ForwardAndTrace => MODE_FORWARD_BIT | MODE_LOG_BIT,
    }
}

fn sync_mode_bits() -> u8 {
    let attached =
        GPU_CAPTURER_LOADED.load(Ordering::Relaxed) || PIX_RUNTIME_ATTACHED.load(Ordering::Relaxed);
    let bits = resolve_mode_bits(active_policy(), attached);
    MODE_BITS.store(bits, Ordering::Relaxed);
    bits
}

#[inline]
fn current_mode_bits() -> u8 {
    let bits = MODE_BITS.load(Ordering::Relaxed);
    if (bits & MODE_PENDING_INIT) != 0 {
        sync_mode_bits()
    } else {
        bits
    }
}

/// Returns true if `WinPixGpuCapturer.dll` was loaded into this process.
pub(crate) use is_gpu_capturing as capturing;

pub(crate) fn is_gpu_capturing() -> bool {
    GPU_CAPTURER_LOADED.load(Ordering::Relaxed)
}

/// Marks that an external PIX capture DLL is attached in-process.
pub(crate) use notify_pix_attached as mark_attached;

pub(crate) fn notify_pix_attached() {
    PIX_RUNTIME_ATTACHED.store(true, Ordering::Relaxed);
    sync_mode_bits();
}

/// Fast-path gate controlling whether title PIX markers are decoded.
pub(crate) use markers_active as enabled;

#[inline]
pub(crate) fn markers_active() -> bool {
    let bits = current_mode_bits();
    if (bits & MODE_BLOCKED_BIT) != 0 {
        return false;
    }
    let explicit = (bits & (MODE_FORWARD_BIT | MODE_LOG_BIT)) != 0;
    explicit || (cfg!(feature = "diagnostics") && tracing::enabled!(tracing::Level::TRACE))
}

/// Returns true when decoded PIX markers should be forwarded onto host D3D12 objects.
pub(crate) use forwarding_active as forward_enabled;

#[inline]
pub(crate) fn forwarding_active() -> bool {
    let bits = current_mode_bits();
    (bits & MODE_BLOCKED_BIT) == 0 && (bits & MODE_FORWARD_BIT) != 0
}

/// Emits a decoded PIX marker to tracing according to the active marker mode.
#[inline]
pub(crate) fn log_marker(origin: &str, decoded: &DecodedMarker) {
    let bits = current_mode_bits();
    if (bits & MODE_LOG_BIT) != 0 {
        match decoded.kind {
            wire::PixEventKind::BeginEvent => {
                tracing::info!(target: "pegasus_gpu::pix", origin, event = %decoded.name, "begin");
            }
            wire::PixEventKind::SetMarker => {
                tracing::info!(target: "pegasus_gpu::pix", origin, marker = %decoded.name, "mark");
            }
            wire::PixEventKind::EndEvent => {
                tracing::info!(target: "pegasus_gpu::pix", origin, "end");
            }
        }
    } else if is_diag_build() {
        match decoded.kind {
            wire::PixEventKind::BeginEvent => {
                tracing::trace!(target: "pegasus_gpu::pix", origin, event = %decoded.name, "begin");
            }
            wire::PixEventKind::SetMarker => {
                tracing::trace!(target: "pegasus_gpu::pix", origin, marker = %decoded.name, "mark");
            }
            wire::PixEventKind::EndEvent => {
                tracing::trace!(target: "pegasus_gpu::pix", origin, "end");
            }
        }
    }
}

#[inline]
const fn is_diag_build() -> bool {
    cfg!(feature = "diagnostics")
}

/// Emits an Xbox `InsertTimingMarker` opcode to tracing when logging is active.
#[inline]
pub(crate) fn log_timing_marker(origin: &str, opcode: u8) {
    let bits = current_mode_bits();
    if (bits & MODE_LOG_BIT) != 0 {
        tracing::info!(target: "pegasus_gpu::pix", origin, opcode, "timing marker");
    } else if is_diag_build() {
        tracing::trace!(target: "pegasus_gpu::pix", origin, opcode, "timing marker");
    }
}

/// Encodes `label` as bounded NUL-terminated UTF-16LE into a thread-local scratch buffer.
pub(crate) fn with_utf16_nul<R>(label: &str, sink: impl FnOnce(&[u16]) -> R) -> R {
    thread_local! {
        static UTF16_SCRATCH: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
    }
    UTF16_SCRATCH.with(|cell| {
        let mut units = cell.borrow_mut();
        units.clear();
        let cap = wire::OUTPUT_CHAR_LIMIT;
        units.extend(label.encode_utf16().filter(|&cu| cu != 0).take(cap));
        units.push(0);
        sink(&units)
    })
}

/// Decodes a `SetMarker` / `BeginEvent` raw payload when PIX markers are active.
///
/// # Safety
/// Caller must uphold the buffer readability preconditions of [`wire_bytes`].
pub(crate) use decode_marker_raw as decode_marker_ptr;

pub(crate) unsafe fn decode_marker_raw(
    entry_kind: wire::PixEventKind,
    meta_ver: u32,
    raw_ptr: *const c_void,
    byte_size: u32,
) -> Option<wire::DecodedPixMarker> {
    if !markers_active() {
        return None;
    }
    // SAFETY: forwarded from caller contract.
    let payload = unsafe { wire_bytes(raw_ptr, byte_size) };
    decode_payload(entry_kind, meta_ver, payload)
}

/// Decodes an Xbox `InsertGpuMarker` raw payload when PIX markers are active.
///
/// # Safety
/// Caller must uphold the buffer readability preconditions of [`wire_bytes`].
pub(crate) use decode_gpu_marker_raw as decode_gpu_marker_ptr;

pub(crate) unsafe fn decode_gpu_marker_raw(
    gpu_opcode: u8,
    raw_ptr: *const c_void,
    byte_size: u32,
) -> Option<wire::DecodedPixMarker> {
    if !markers_active() {
        return None;
    }
    // SAFETY: forwarded from caller contract.
    let payload = unsafe { wire_bytes(raw_ptr, byte_size) };
    decode_gpu_marker(gpu_opcode, payload)
}

fn locate_pix_install_dir() -> Option<PathBuf> {
    let base = PathBuf::from(std::env::var_os("ProgramFiles")?).join("Microsoft PIX");
    let entries = std::fs::read_dir(base).ok()?;
    entries
        .flatten()
        .map(|dir_entry| dir_entry.path())
        .filter(|candidate| candidate.join("WinPixGpuCapturer.dll").is_file())
        .max()
}

/// Loads Microsoft PIX capture DLLs when `PEGASUS_PIX=1` is set.
pub(crate) use preload_pix_dlls as load;

pub(crate) fn preload_pix_dlls() {
    let requested = pegasus_core::switch::on("PEGASUS_PIX");
    if !requested {
        return;
    }
    let Some(install_dir) = locate_pix_install_dir() else {
        tracing::warn!(
            "PEGASUS_PIX enabled, but no WinPixGpuCapturer.dll found under %ProgramFiles%\\Microsoft PIX"
        );
        return;
    };
    for dll_name in ["WinPixGpuCapturer.dll", "WinPixTimingCapturer.dll"] {
        let full_path = install_dir.join(dll_name);
        let wide: Vec<u16> = full_path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: NUL-terminated UTF-16 DLL path.
        let handle = unsafe { LibraryLoader::LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            let os_err = std::io::Error::last_os_error();
            tracing::warn!(dll = %full_path.display(), %os_err, "failed to load PIX capture DLL");
        } else {
            if dll_name == "WinPixGpuCapturer.dll" {
                GPU_CAPTURER_LOADED.store(true, Ordering::Relaxed);
            }
            notify_pix_attached();
            tracing::debug!(dll = %full_path.display(), "loaded PIX capture DLL");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MODE_BLOCKED_BIT, MODE_FORWARD_BIT, MODE_LOG_BIT, MarkerPolicy, parse_policy_env,
        resolve_mode_bits,
    };
    use std::ffi;

    #[test]
    fn parses_pix_marker_policy_tokens() {
        assert_eq!(parse_policy_env(None), MarkerPolicy::AutoAttach);
        for blank in ["", " ", "\t\r\n"] {
            assert_eq!(
                parse_policy_env(Some(ffi::OsStr::new(blank))),
                MarkerPolicy::AutoAttach
            );
        }
        for off_tok in ["0", " 0 ", "0\r", "off", "OFF", "false", "No"] {
            assert_eq!(
                parse_policy_env(Some(ffi::OsStr::new(off_tok))),
                MarkerPolicy::Suppressed
            );
        }
        for fwd_tok in ["1", " 1 ", "on", "ON", "true", "YES"] {
            assert_eq!(
                parse_policy_env(Some(ffi::OsStr::new(fwd_tok))),
                MarkerPolicy::ForwardOnly
            );
        }
        for log_tok in ["log", " LOG ", "Log\r"] {
            assert_eq!(
                parse_policy_env(Some(ffi::OsStr::new(log_tok))),
                MarkerPolicy::TraceOnly
            );
        }
        for all_tok in ["all", " ALL ", "All\r"] {
            assert_eq!(
                parse_policy_env(Some(ffi::OsStr::new(all_tok))),
                MarkerPolicy::ForwardAndTrace
            );
        }
        for bogus in ["invalid", "garbage", "2", "1,log", "both", "trace"] {
            assert_eq!(
                parse_policy_env(Some(ffi::OsStr::new(bogus))),
                MarkerPolicy::AutoAttach
            );
        }
    }

    #[test]
    fn mode_bitmask_honors_policy_and_attachment() {
        assert_eq!(
            resolve_mode_bits(MarkerPolicy::TraceOnly, true),
            MODE_LOG_BIT
        );
        assert_eq!(
            resolve_mode_bits(MarkerPolicy::TraceOnly, false),
            MODE_LOG_BIT
        );
        assert_eq!(
            resolve_mode_bits(MarkerPolicy::AutoAttach, true),
            MODE_FORWARD_BIT
        );
        assert_eq!(resolve_mode_bits(MarkerPolicy::AutoAttach, false), 0);
        assert_eq!(
            resolve_mode_bits(MarkerPolicy::Suppressed, true),
            MODE_BLOCKED_BIT
        );
        assert_eq!(
            resolve_mode_bits(MarkerPolicy::ForwardOnly, false),
            MODE_FORWARD_BIT
        );
        assert_eq!(
            resolve_mode_bits(MarkerPolicy::ForwardAndTrace, false),
            MODE_FORWARD_BIT | MODE_LOG_BIT
        );
    }
}
