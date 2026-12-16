//! What the swap chain is made with and what it was last made as: the format a presented texture
//! is copied into, the buffer count, whether presents may tear, and the window and size it shows
//! in. The statics are written where the swap chain is made or resized (`presenting`) and read by
//! the window code, the overlay and every present.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize};

use windows::Win32::Graphics::Dxgi as dxgi;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Back buffers in the swap chain: triple-buffered flip-discard so one buffer can scan out
/// while one is queued for DWM/display and one is free for recording or FG blit without DXGI
/// stalls.
pub(super) const BUFFERS: u32 = 3;

/// Maximum queued frames allowed by the waitable swap chain (`SetMaximumFrameLatency`).
/// Keeps DXGI's flip queue tightly bounded (at most `BUFFERS - 1` frames) on all GPU vendors
/// without starving the card between consecutive frames.
pub(super) const MAX_SWAPCHAIN_LATENCY: u32 = 2;

/// Set when the swap chain is made: presents need not wait for the screen's refresh, and may
/// tear, because the system offers it (`DXGI_FEATURE_PRESENT_ALLOW_TEARING`), nobody turned it
/// off and the chain fits its monitor. Such a present reaches the screen as soon as it is made,
/// which a variable-refresh screen (G-SYNC, FreeSync) follows; without it every present waits for
/// the fixed refresh, windowed or full screen.
pub(super) static TEARING: AtomicBool = AtomicBool::new(false);

/// Set when the swap chain was successfully created with
/// `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`, so every `ResizeBuffers` call passes
/// the exact matching flag bit required by DXGI.
pub(super) static WAITABLE_SWAPCHAIN: AtomicBool = AtomicBool::new(false);

/// Set when the swap chain is made: it is larger than the monitor its window is on.
pub(super) static OVERSIZED_SWAPCHAIN: AtomicBool = AtomicBool::new(false);

/// The window handle the swap chain presents into, as a number; 0 while there is none.
pub(super) static SHOWN_IN: AtomicUsize = AtomicUsize::new(0);

/// Width, then height, of the swap chain's buffers as last made; both 0 before the first.
pub(super) static PRESENT_SIZE: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];

/// `with` when presents may tear ([`TEARING`]), `without` when they may not.
fn by_tearing<F>(with: F, without: F) -> F {
    match TEARING.load(Relaxed) {
        true => with,
        false => without,
    }
}

/// Pure combination of swap-chain creation/resize flags from `tearing` and `waitable`.
pub(super) fn swap_chain_flags_for(tearing: bool, waitable: bool) -> dxgi::DXGI_SWAP_CHAIN_FLAG {
    let mut raw = 0i32;
    if tearing {
        raw |= dxgi::DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0;
    }
    if waitable {
        raw |= dxgi::DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0;
    }
    dxgi::DXGI_SWAP_CHAIN_FLAG(raw)
}

/// The flags the swap chain is made with, which every resize has to repeat.
pub(super) fn swap_chain_flags() -> dxgi::DXGI_SWAP_CHAIN_FLAG {
    swap_chain_flags_for(TEARING.load(Relaxed), WAITABLE_SWAPCHAIN.load(Relaxed))
}

/// The flags for a present at sync interval 0.
pub(crate) fn present_flags() -> dxgi::DXGI_PRESENT {
    by_tearing(
        dxgi::DXGI_PRESENT_ALLOW_TEARING,
        dxgi::DXGI_PRESENT::default(),
    )
}

/// The swap chain's buffer size, `[width, height]`: `[0, 0]` until the first is made.
pub(crate) fn present_size() -> [u32; 2] {
    PRESENT_SIZE.each_ref().map(|side| side.load(Relaxed))
}

/// The texture families the swap chain can show, by their range of format numbers (first and
/// last, both included), each with the buffer format its members are copied into.
const FAMILIES: [(DXGI_FORMAT, DXGI_FORMAT, DXGI_FORMAT); 5] = [
    (
        DXGI_FORMAT_R16G16B16A16_TYPELESS,
        DXGI_FORMAT_R16G16B16A16_SINT,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
    ),
    (
        DXGI_FORMAT_R10G10B10A2_TYPELESS,
        DXGI_FORMAT_R10G10B10A2_UINT,
        DXGI_FORMAT_R10G10B10A2_UNORM,
    ),
    (
        DXGI_FORMAT_R8G8B8A8_TYPELESS,
        DXGI_FORMAT_R8G8B8A8_SINT,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    ),
    // Plain BGRA alone: the BGRX and XR-bias formats between it and the next family are not shown.
    (
        DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM,
    ),
    (
        DXGI_FORMAT_B8G8R8A8_TYPELESS,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        DXGI_FORMAT_B8G8R8A8_UNORM,
    ),
];

/// The swap chain format a texture of `texture_format` is shown through (its own family's), or `None`
/// for a format no family holds.
pub(crate) fn swap_format(texture_format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    let number = texture_format.0;
    FAMILIES
        .iter()
        .find(|(first, last, _)| first.0 <= number && number <= last.0)
        .map(|&(_, _, shown_as)| shown_as)
}
