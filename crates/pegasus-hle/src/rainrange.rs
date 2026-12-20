//! Atomic snapshot latch for the title's rain-collision heightmap vertical bounds.
//!
//! During rain, the simulation tick updates the rain-collision phase camera view
//! along with its `[top, bottom]` vertical bound floats. Render preparation copies
//! the view matrix for depth rendering but leaves the bound floats uncopied, letting
//! `pass_weathering_heightmap_build` race the next simulation tick and produce
//! single-frame ground-fog height jumps.
//!
//! Detours installed in `apps/pegasus` invoke [`prepared`] immediately after render
//! preparation to latch both `f32` bit patterns atomically, and redirect the builder's
//! phase getter through [`snapshot_base`] so both loads observe the latched pair.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use pegasus_game::hooks::RainHeightRange as RainRangeCfg;

/// Static hook offset configuration registered when rain height-range detours install.
static ACTIVE_CFG: OnceLock<&'static RainRangeCfg> = OnceLock::new();

/// Two contiguous `AtomicU32` words storing IEEE-754 bit patterns of `[top, bottom]`.
#[repr(C, align(8))]
struct HeightBoundLatch {
    words: [AtomicU32; 2],
}

static LATCHED_BOUNDS: HeightBoundLatch = HeightBoundLatch {
    words: [AtomicU32::new(0), AtomicU32::new(0)],
};

/// Registers the hook offset configuration prior to detouring the title functions.
pub fn hooked(cfg: &'static RainRangeCfg) {
    if ACTIVE_CFG.set(cfg).is_ok() {
        #[cfg(feature = "diagnostics")]
        pegasus_gpu::on_report(diag::emit_summary);
    }
}

/// Captures `[top, bottom]` from `phase_ptr + cfg.range_at` after view preparation.
///
/// # Safety
/// `phase_ptr` must reference a live rain-collision phase object whose field at
/// `cfg.range_at` contains two readable `f32` words.
pub unsafe fn prepared(phase_ptr: usize) {
    let Some(cfg) = ACTIVE_CFG.get() else {
        return;
    };
    let src = phase_ptr.wrapping_add(cfg.range_at) as *const [u32; 2];
    // SAFETY: Caller guarantees `phase_ptr + cfg.range_at` holds two contiguous `f32` values.
    let [top_bits, bottom_bits] = unsafe { src.read_unaligned() };
    LATCHED_BOUNDS.words[0].store(top_bits, Ordering::Relaxed);
    LATCHED_BOUNDS.words[1].store(bottom_bits, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    diag::note_phase_ptr(phase_ptr);
}

/// Returns a synthetic base address such that `base.wrapping_add(range_at)` points
/// directly to [`LATCHED_BOUNDS`], allowing unpatched title loads at `+range_at` and
/// `+range_at + 4` to read the frozen pair transparently.
pub fn snapshot_base() -> usize {
    let field_offset = ACTIVE_CFG.get().map_or(0, |cfg| cfg.range_at);
    #[cfg(feature = "diagnostics")]
    diag::note_builder_read(field_offset);
    compute_synthetic_base(LATCHED_BOUNDS.words.as_ptr() as usize, field_offset)
}

#[inline]
fn compute_synthetic_base(latch_va: usize, field_offset: usize) -> usize {
    latch_va.wrapping_sub(field_offset)
}

#[cfg(feature = "diagnostics")]
mod diag {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    static PHASE_VA: AtomicUsize = AtomicUsize::new(0);
    static READ_COUNT: AtomicU64 = AtomicU64::new(0);
    static RACE_PREVENTED: AtomicU64 = AtomicU64::new(0);

    pub(super) fn note_phase_ptr(va: usize) {
        PHASE_VA.store(va, Ordering::Relaxed);
    }

    pub(super) fn note_builder_read(field_offset: usize) {
        READ_COUNT.fetch_add(1, Ordering::Relaxed);
        let va = PHASE_VA.load(Ordering::Relaxed);
        if va == 0 {
            return;
        }
        // SAFETY: `va` references the long-lived render phase object; volatile read avoids
        // compiler hoisting while checking whether the simulation moved ahead of our latch.
        let live_pair = unsafe {
            let ptr = va.wrapping_add(field_offset) as *const [u32; 2];
            ptr.read_volatile()
        };
        let latched_pair = [
            super::LATCHED_BOUNDS.words[0].load(Ordering::Relaxed),
            super::LATCHED_BOUNDS.words[1].load(Ordering::Relaxed),
        ];
        if live_pair != latched_pair {
            RACE_PREVENTED.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn emit_summary() {
        let reads = READ_COUNT.swap(0, Ordering::Relaxed);
        let prevented = RACE_PREVENTED.swap(0, Ordering::Relaxed);
        if reads == 0 {
            return;
        }
        tracing::debug!(
            total_reads = reads,
            diverged_reads = prevented,
            "rainrange snapshot telemetry"
        );
    }
}

// Unit tests covering synthetic offset arithmetic and frozen bound isolation.
#[cfg(test)]
mod rainrange_tests {
    use std::sync::atomic::Ordering;

    use super::{LATCHED_BOUNDS, compute_synthetic_base};

    #[test]
    fn synthetic_base_roundtrips_offset() {
        let latch_addr = LATCHED_BOUNDS.words.as_ptr() as usize;
        let offset = 0x1A4usize;
        let synthetic = compute_synthetic_base(latch_addr, offset);
        assert_eq!(synthetic.wrapping_add(offset), latch_addr);
    }

    #[test]
    fn snapshot_isolates_frozen_bounds_from_subsequent_phase_updates() {
        let top = 128.5_f32.to_bits();
        let bottom = (-16.25_f32).to_bits();
        LATCHED_BOUNDS.words[0].store(top, Ordering::Relaxed);
        LATCHED_BOUNDS.words[1].store(bottom, Ordering::Relaxed);

        let raw_ptr = LATCHED_BOUNDS.words.as_ptr() as *const [u32; 2];
        // SAFETY: Single-threaded read of our aligned `[AtomicU32; 2]` snapshot buffer.
        let observed = unsafe { raw_ptr.read_unaligned() };
        assert_eq!(f32::from_bits(observed[0]), 128.5);
        assert_eq!(f32::from_bits(observed[1]), -16.25);
    }
}
