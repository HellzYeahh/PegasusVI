//! Video-memory residency tiers for WDDM (`ID3D12Device1::SetResidencyPriority`).
//!
//! Left alone, every heap and committed resource sits at
//! `D3D12_RESIDENCY_PRIORITY_NORMAL`. When a 6 to 12 GiB card runs short,
//! the video memory manager then weighs render targets, depth buffers,
//! frame-generation surfaces and the GPU's working heaps no higher than
//! cold streamed textures or system-memory staging, and evicting the hot
//! ones stalls frames on PCIe transfers.
//!
//! So each object gets one of three tiers, all inside the range D3D12
//! guarantees to non-privileged callers (`LOW` up to `HIGH`; `MAXIMUM` is
//! not guaranteed everywhere, per Microsoft's guidance, and is not used):
//!
//! - [`Rank::Critical`], `D3D12_RESIDENCY_PRIORITY_HIGH` (0xA001_0000):
//!   committed render targets, depth-stencil textures and their twins,
//!   frame-generation and sharpening surfaces, and card-local buffer heaps
//!   (`heaps::HeapKind::CardMemory`).
//! - [`Rank::Elevated`], 0x9000_0000, halfway between `NORMAL` and
//!   `HIGH`: committed textures with unordered access, card buffers shaders
//!   write, and CPU-visible video memory (`GPU_UPLOAD`, NVAPI CVV).
//! - Nothing set, so WDDM's `NORMAL` (0x7800_0000): read-only streamed and
//!   sampled textures, which WDDM should trim before hot targets.
//! - [`Rank::Low`], `D3D12_RESIDENCY_PRIORITY_LOW` (0x5000_0000):
//!   system-memory upload, read-back and shared staging heaps and buffers.
//!
//! D3D12 takes a priority only on a committed resource or on the
//! `ID3D12Heap` that owns placed ones, never on a placed resource itself.
//!
//! On unless `PEGASUS_RESIDENCY_PRIORITY` says `0`, `off`, `false` or `no`
//! (for A/B runs). Where the runtime lacks `ID3D12Device1` or reports the
//! call unsupported, tagging stops for the rest of the run and the
//! defaults stay.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::Win32::Foundation as foundation;
use windows::Win32::Graphics::Direct3D12 as d3d;
use windows::core::Interface;

/// A tier for a committed resource or a heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rank {
    /// `HIGH`: targets, depth, frame-generation and sharpening surfaces,
    /// card-local buffer heaps.
    Critical,
    /// Between WDDM's `NORMAL` and [`Rank::Critical`]: textures with
    /// unordered access, card buffers shaders write, CPU-visible video
    /// memory.
    Elevated,
    /// `LOW`: system-memory upload, read-back and staging.
    Low,
}

/// Successful calls per tier (in [`Rank`]'s order), then failures.
static CALLS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const FAILED: usize = 3;

/// Cleared, once, when the runtime turns out not to support the call.
static RUNTIME_TAKES_IT: AtomicBool = AtomicBool::new(true);

/// The value handed to D3D12 for `tier`.
fn value_of(tier: Rank) -> d3d::D3D12_RESIDENCY_PRIORITY {
    match tier {
        Rank::Critical => d3d::D3D12_RESIDENCY_PRIORITY_HIGH,
        // 0x9000_0000 as the API's signed value.
        Rank::Elevated => d3d::D3D12_RESIDENCY_PRIORITY(-0x7000_0000),
        Rank::Low => d3d::D3D12_RESIDENCY_PRIORITY_LOW,
    }
}

/// Whether a value of `PEGASUS_RESIDENCY_PRIORITY` leaves tagging on:
/// unset, not text, or anything but `0`, `off`, `false`, `no` (any case,
/// surrounding blanks ignored).
fn flag_on(setting: Option<&std::ffi::OsStr>) -> bool {
    let Some(text) = setting.and_then(std::ffi::OsStr::to_str) else {
        return true;
    };
    let word = text.trim();
    let off = word == "0"
        || ["off", "false", "no"]
            .iter()
            .any(|w| word.eq_ignore_ascii_case(w));
    !off
}

/// The switch, read and logged once.
#[inline]
pub(crate) fn enabled() -> bool {
    static SWITCH: OnceLock<bool> = OnceLock::new();
    const VAR: &str = "PEGASUS_RESIDENCY_PRIORITY";
    let decide = || {
        let on = flag_on(std::env::var_os(VAR).as_deref());
        tracing::info!(on, "residency: tiered WDDM residency priorities ({VAR})");
        on
    };
    *SWITCH.get_or_init(decide)
}

/// The tier of a committed texture by its `D3D12_RESOURCE_FLAGS` bits, or
/// `None` to leave a read-only or streamed texture at WDDM's `NORMAL`.
/// Render-target (0x1) or depth-stencil (0x2) wins over unordered access
/// (0x4); other bits do not count.
#[inline]
pub(crate) const fn for_texture_flags(resource_flags: u32) -> Option<Rank> {
    const TARGET_OR_DEPTH: u32 = 0x1 | 0x2;
    const UNORDERED: u32 = 0x4;
    match resource_flags {
        bits if bits & TARGET_OR_DEPTH != 0 => Some(Rank::Critical),
        bits if bits & UNORDERED != 0 => Some(Rank::Elevated),
        _ => None,
    }
}

/// Pure tier classifier for committed textures across normal, High-VRAM Resident, and
/// 8 GB VRAM Survival modes.
///
/// - Normal: RT/DSV (`0x1 | 0x2`) -> `Critical`, UAV (`0x4`) -> `Elevated`, read-only -> `None` (`NORMAL`).
/// - Low-VRAM Survival (`< 10 GiB`): promotes RT/DSV AND UAV G-buffer/shadow/RT targets
///   (`0x1 | 0x2 | 0x4`) to `Critical` (`D3D12_RESIDENCY_PRIORITY_HIGH`), leaving read-only
///   streamed textures at WDDM `NORMAL` so cold assets evict before frame targets.
/// - High-VRAM Resident (`>= 20 GiB`): elevates read-only textures to `Critical` while VRAM
///   pressure allows.
#[inline]
pub(crate) const fn for_committed_texture_with_modes(
    resource_flags: u32,
    resident_elevated: bool,
    low_vram_active: bool,
) -> Option<Rank> {
    if low_vram_active && (resource_flags & (0x1 | 0x2 | 0x4)) != 0 {
        return Some(Rank::Critical);
    }
    match for_texture_flags(resource_flags) {
        Some(rank) => Some(rank),
        None if resident_elevated => Some(Rank::Critical),
        None => None,
    }
}

/// Effective tier for a newly created committed texture.
#[inline]
pub(crate) fn for_committed_texture(resource_flags: u32) -> Option<Rank> {
    for_committed_texture_with_modes(
        resource_flags,
        crate::resident::should_elevate_priority(),
        crate::low_vram::is_active(),
    )
}

/// Gives a **committed** resource the tier `tier`. A placed resource takes
/// its heap's ([`set_heap`]).
pub(crate) fn set_resource(
    device: &d3d::ID3D12Device,
    committed: &d3d::ID3D12Resource,
    tier: Rank,
) {
    tag(device, committed, tier);
}

/// Gives a heap, and so every resource placed in it, the tier `tier`.
pub(crate) fn set_heap(device: &d3d::ID3D12Device, owner: &d3d::ID3D12Heap, tier: Rank) {
    tag(device, owner, tier);
}

/// Tags `object` unless switched off or unsupported; an object that is
/// not pageable is passed over.
fn tag(device: &d3d::ID3D12Device, object: &impl Interface, tier: Rank) {
    if !enabled() || !RUNTIME_TAKES_IT.load(Relaxed) {
        return;
    }
    let Ok(pageable) = object.cast::<d3d::ID3D12Pageable>() else {
        return;
    };
    apply(device, &pageable, tier);
}

/// Stops tagging for the run, logging `why` the first time.
fn unsupported(why: impl FnOnce()) {
    if RUNTIME_TAKES_IT.swap(false, Relaxed) {
        why();
    }
}

fn apply(device: &d3d::ID3D12Device, pageable: &d3d::ID3D12Pageable, tier: Rank) {
    let Ok(device1) = device.cast::<d3d::ID3D12Device1>() else {
        unsupported(|| {
            tracing::info!("residency: no ID3D12Device1, so priorities stay at their defaults")
        });
        return;
    };
    let one = [Some(pageable.clone())];
    let value = [value_of(tier)];
    // SAFETY: both arrays hold one element, and the pageable is alive.
    match unsafe { device1.SetResidencyPriority(1, one.as_ptr(), value.as_ptr()) } {
        Ok(()) => {
            CALLS[tier as usize].fetch_add(1, Relaxed);
        }
        Err(e) if [foundation::E_NOTIMPL, foundation::E_NOINTERFACE].contains(&e.code()) => {
            unsupported(
                || tracing::info!(error = %e, "residency: the runtime does not support SetResidencyPriority; defaults stay"),
            );
        }
        Err(e) => {
            CALLS[FAILED].fetch_add(1, Relaxed);
            static TOLD: AtomicBool = AtomicBool::new(false);
            if !TOLD.swap(true, Relaxed) {
                tracing::debug!(error = %e, ?tier, "residency: a SetResidencyPriority call failed (logged once)");
            }
        }
    }
}

/// The counts so far, for tests.
#[cfg(test)]
pub(crate) fn calls() -> [u64; 4] {
    std::array::from_fn(|i| CALLS[i].load(Relaxed))
}

#[cfg(test)]
mod checks;
#[cfg(test)]
mod pins;
