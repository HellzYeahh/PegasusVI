//! What the swap chain is made with and what it was last made as: the format a presented texture
//! is copied into, the buffer count, whether presents may tear, and the window and size it shows
//! in. The statics are written where the swap chain is made or resized (`presenting`) and read by
//! the window code, the overlay and every present.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize};

use windows::Win32::Graphics::Dxgi as dxgi;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Baseline back-buffer count for flip-discard swap chains (3 triple-buffered: zero
/// multi-buffer queue bloat, minimal latency, and clean VRR/FG pacing across all VRAM tiers).
pub(super) const BUFFERS: u32 = 3;

/// Back-buffer count for standard FG swap chains: 3 buffers (`vsync = false` + tearing VRR
/// eliminates back-buffer bloat and queue-depth sawtooth without stalling scanout).
pub(super) const PRESENT_BUFFERS_STANDARD: u32 = 3;

/// Back-buffer count for low-VRAM (`<= 10 GiB`) GPUs: 3 buffers.
pub(super) const PRESENT_BUFFERS_LOW_VRAM: u32 = 3;

/// Dedicated VRAM ceiling (`<= 10 GiB`) below/at which dedicated `present_queue` swap chains
/// step back from 5 to 4 back buffers.
pub(super) const LOW_VRAM_SWAPCHAIN_MAX_BYTES: u64 = 10 << 30;

/// Baseline maximum queued frames for a 3-buffer swap chain (`BUFFERS - 1`).
pub(super) const MAX_SWAPCHAIN_LATENCY: u32 = 2;

/// Pure `<= 10 GiB` low-VRAM swap-chain classifier: catches both `< 10 GiB` cards where
/// `low_vram::is_active()` is armed and exact `10 GiB` cards / cold-boot swap-chain creation
/// before the first `cardmem::figures()` poll.
pub(super) const fn swap_chain_is_low_vram(dedicated_bytes: u64, low_vram_active: bool) -> bool {
    low_vram_active || (dedicated_bytes > 0 && dedicated_bytes <= LOW_VRAM_SWAPCHAIN_MAX_BYTES)
}

/// Pure multi-hardware swap-chain back-buffer count selector (tearing-default legacy entry
/// point retained for compatibility with `swap_settings_tests`; callers pass live tearing and
/// FG multiplier through [`swap_chain_buffer_count_for`]).
pub(super) const fn swap_chain_buffer_count(low_vram: bool, dedicated_present_fg: bool) -> u32 {
    swap_chain_buffer_count_for(low_vram, dedicated_present_fg, true, 2)
}

/// Pure tearing-aware, multi-hardware swap-chain back-buffer count selector.
///
/// - `!dedicated_present_fg` (native FG OFF / XeSS proxy on `queues[MAIN]`): **3** buffers
///   (`max_latency = 2`).
/// - `dedicated_present_fg && tearing` (Direct-Flip VRR): **3** buffers (`max_latency = 2`) for
///   `2x–3x` FG for minimum latency, stepping up to **4** buffers (`max_latency = 3`) for
///   `4x+` Multi-FG on `> 10 GiB` VRAM cards (`3` on low-VRAM).
/// - `dedicated_present_fg && !tearing` (DWM composed / oversized 4K DSR / VSync): **4** buffers
///   (`max_latency = 3`) for `2x–3x` FG so `Synth + Native + DWM scanout` never starves on a
///   3-buffer chain, stepping up to **5** buffers (`max_latency = 4`) for `4x+` Multi-FG on
///   `> 10 GiB` VRAM cards (`4` on low-VRAM).
pub(super) const fn swap_chain_buffer_count_for(
    low_vram: bool,
    dedicated_present_fg: bool,
    tearing: bool,
    fg_rate_x: u32,
) -> u32 {
    if !dedicated_present_fg {
        BUFFERS
    } else if tearing {
        if fg_rate_x >= 4 && !low_vram {
            4
        } else if low_vram {
            PRESENT_BUFFERS_LOW_VRAM
        } else {
            PRESENT_BUFFERS_STANDARD
        }
    } else if fg_rate_x >= 4 && !low_vram {
        5
    } else {
        4
    }
}

/// Pure DXGI waitable frame-latency ceiling (`buffers - 1`, minimum `2`) so DXGI's waitable
/// semaphore never artificially stalls multi-Present FG frames while PegasusVI's own GPU fence
/// pacer strictly bounds native frames in flight.
pub(super) const fn swap_chain_max_latency(buffers: u32) -> u32 {
    let lat = buffers.saturating_sub(1);
    if lat < MAX_SWAPCHAIN_LATENCY {
        MAX_SWAPCHAIN_LATENCY
    } else {
        lat
    }
}

/// Active swap-chain back-buffer count so every `ResizeBuffers` passes the matching count.
pub(super) static ACTIVE_BUFFERS: AtomicU32 = AtomicU32::new(BUFFERS);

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

/// Preferred host output resolution selected at startup (e.g. DPI-immune native monitor
/// auto-match `2560x1440` or explicit `settings.ini`/`PEGASUS_RESOLUTION`). Used so
/// UI-only boot frames presenting an oversized `3840x2160` Xbox UI plane still create the
/// initial swap chain at the native monitor size with `ALLOW_TEARING` Direct-Flip VRR.
static PREFERRED_OUTPUT_SIZE: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];

/// Records the startup preferred output resolution (`None` clears to title default).
pub fn set_preferred_output_size(size: Option<(u32, u32)>) {
    let (w, h) = size.unwrap_or((0, 0));
    PREFERRED_OUTPUT_SIZE[0].store(w, Relaxed);
    PREFERRED_OUTPUT_SIZE[1].store(h, Relaxed);
}

/// Returns the startup preferred output resolution when set to a non-zero size.
pub(super) fn preferred_output_size() -> Option<(u32, u32)> {
    let w = PREFERRED_OUTPUT_SIZE[0].load(Relaxed);
    let h = PREFERRED_OUTPUT_SIZE[1].load(Relaxed);
    (w > 0 && h > 0).then_some((w, h))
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

/// Set when VSync is explicitly requested (`false` by default so tearing VRR stays active
/// and FG/Reflex pacing is never locked to a fixed display refresh interval).
pub(super) static VSYNC_ENABLED: AtomicBool = AtomicBool::new(false);

/// Enables or disables swap-chain VSync (`false` = default VRR / tearing when supported).
#[allow(dead_code)]
pub(crate) fn set_vsync(enabled: bool) {
    VSYNC_ENABLED.store(enabled, Relaxed);
}

/// Reports whether swap-chain VSync is currently enabled (`false` by default).
#[allow(dead_code)]
pub(crate) fn vsync_enabled() -> bool {
    VSYNC_ENABLED.load(Relaxed)
}

/// Pure resolver returning `(sync_interval, present_flags)` for `IDXGISwapChain::Present`.
///
/// - When `vsync == false` (default): `SyncInterval = 0` with `DXGI_PRESENT_ALLOW_TEARING`
///   whenever tearing/VRR is active on the swap chain.
/// - When `vsync == true`: `SyncInterval = 1` with `DXGI_PRESENT(0)` (DXGI strictly forbids
///   `DXGI_PRESENT_ALLOW_TEARING` with non-zero sync intervals).
pub(super) const fn present_sync_and_flags(
    vsync: bool,
    tearing_active: bool,
) -> (u32, dxgi::DXGI_PRESENT) {
    if vsync {
        (1, dxgi::DXGI_PRESENT(0))
    } else if tearing_active {
        (0, dxgi::DXGI_PRESENT_ALLOW_TEARING)
    } else {
        (0, dxgi::DXGI_PRESENT(0))
    }
}

/// The swap-chain `Present` sync interval (`0` with VSync off / VRR, `1` when VSync is on).
pub(crate) fn present_sync_interval() -> u32 {
    present_sync_and_flags(VSYNC_ENABLED.load(Relaxed), TEARING.load(Relaxed)).0
}

/// The flags for a swap-chain `Present` call (enables `DXGI_PRESENT_ALLOW_TEARING` whenever
/// VSync is off and tearing VRR is active).
pub(crate) fn present_flags() -> dxgi::DXGI_PRESENT {
    present_sync_and_flags(VSYNC_ENABLED.load(Relaxed), TEARING.load(Relaxed)).1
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

#[cfg(test)]
mod tearing_buffer_tests {
    use super::*;

    #[test]
    fn tearing_aware_swap_chain_buffer_and_latency_matrix() {
        // 1. Native / non-dedicated-FG (FG OFF or XeSS): always 3 buffers (max_latency = 2).
        for low_vram in [false, true] {
            for tearing in [false, true] {
                for rate_x in [1u32, 2, 3, 4, 6] {
                    let bufs = swap_chain_buffer_count_for(low_vram, false, tearing, rate_x);
                    assert_eq!(
                        bufs, 3,
                        "non-FG must always use 3 buffers (low_vram={low_vram}, tearing={tearing}, rate_x={rate_x})"
                    );
                    assert_eq!(swap_chain_max_latency(bufs), 2);
                }
            }
        }

        // 2. Dedicated FG + tearing (Direct-Flip VRR):
        //    2x-3x -> 3 buffers (max_latency = 2); 4x+ -> 4 buffers (max_latency = 3) unless low_vram.
        for rate_x in [1u32, 2, 3] {
            assert_eq!(swap_chain_buffer_count_for(false, true, true, rate_x), 3);
            assert_eq!(swap_chain_buffer_count_for(true, true, true, rate_x), 3);
            assert_eq!(swap_chain_max_latency(3), 2);
        }
        for rate_x in [4u32, 5, 6] {
            assert_eq!(swap_chain_buffer_count_for(false, true, true, rate_x), 4);
            assert_eq!(swap_chain_max_latency(4), 3);
            assert_eq!(swap_chain_buffer_count_for(true, true, true, rate_x), 3);
            assert_eq!(swap_chain_max_latency(3), 2);
        }

        // 3. Dedicated FG + !tearing (DWM composed / oversized 4K DSR / VSync):
        //    2x-3x -> 4 buffers (max_latency = 3), eliminating the 3-buffer DWM stall;
        //    4x+ -> 5 buffers (max_latency = 4) unless low_vram (stays at 4).
        for rate_x in [1u32, 2, 3] {
            assert_eq!(swap_chain_buffer_count_for(false, true, false, rate_x), 4);
            assert_eq!(swap_chain_buffer_count_for(true, true, false, rate_x), 4);
            assert_eq!(swap_chain_max_latency(4), 3);
        }
        for rate_x in [4u32, 5, 6] {
            assert_eq!(swap_chain_buffer_count_for(false, true, false, rate_x), 5);
            assert_eq!(swap_chain_max_latency(5), 4);
            assert_eq!(swap_chain_buffer_count_for(true, true, false, rate_x), 4);
            assert_eq!(swap_chain_max_latency(4), 3);
        }
    }
}
