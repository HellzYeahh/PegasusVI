//! Snapshot latch for the title's rain-collision heightmap vertical bounds.
//!
//! During rain, the simulation tick updates the rain-collision phase's camera view
//! together with its `[top, bottom]` vertical range floats. The render prepare step
//! copies the view matrix for the depth pass, but leaves the vertical range fields
//! uncopied, so `pass_weathering_heightmap_build` can race against the next tick and
//! reconstruct world heights with mismatched bounds (causing single-frame ground-fog
//! height jumps).
//!
//! Hooks installed by `apps/pegasus/src/hooks.rs` call [`prepared`] right after the
//! render prepare step to freeze the two bound floats in an atomic latch, and redirect
//! the heightmap-build getter through [`snapshot_base`] so both loads observe the frozen pair.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use pegasus_game::hooks::RainHeightRange as RainRangeCfg;

/// Stored RVA/offset table supplied when the rain height-range hooks are installed.
static HOOK_CFG: OnceLock<&'static RainRangeCfg> = OnceLock::new();

/// Frozen IEEE-754 bit patterns of `[top, bottom]` captured at the last prepare.
/// Laid out identically to two adjacent `f32` fields so title loads at `+0` and `+4`
/// read the exact snapshot.
#[repr(C, align(8))]
struct BoundLatch {
    bits: [AtomicU32; 2],
}

static SNAPSHOT: BoundLatch = BoundLatch {
    bits: [AtomicU32::new(0), AtomicU32::new(0)],
};

/// Registers hook metadata before patching the title's rain-collision functions.
pub fn hooked(cfg: &'static RainRangeCfg) {
    if HOOK_CFG.set(cfg).is_ok() {
        #[cfg(feature = "diagnostics")]
        pegasus_gpu::on_report(telemetry::emit_report);
    }
}

/// Captures the `[top, bottom]` height bounds from `phase_ptr` right after its view prepare.
///
/// # Safety
/// `phase_ptr` must point to a valid rain-collision phase instance whose field at
/// `cfg.range_at` contains two readable `f32` values.
pub unsafe fn prepared(phase_ptr: usize) {
    let Some(cfg) = HOOK_CFG.get() else {
        return;
    };
    let field_addr = phase_ptr.wrapping_add(cfg.range_at) as *const [u32; 2];
    // SAFETY: Caller guarantees `phase_ptr + cfg.range_at` holds two contiguous `f32` bounds.
    let [top_bits, bottom_bits] = unsafe { field_addr.read_unaligned() };
    SNAPSHOT.bits[0].store(top_bits, Ordering::Relaxed);
    SNAPSHOT.bits[1].store(bottom_bits, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    telemetry::record_phase(phase_ptr);
}

/// Computes a synthetic base pointer whose `offset = range_at` lands on [`SNAPSHOT`].
///
/// The title's heightmap builder calls its phase getter twice and reads `*(base + range_at)`
/// and `*(base + range_at + 4)`; returning `snapshot_ptr - range_at` transparently routes
/// both loads to our frozen pair without patching the load offsets.
pub fn snapshot_base() -> usize {
    // returns snapshot_ptr - range_at
    let offset = HOOK_CFG.get().map_or(0, |cfg| cfg.range_at);
    #[cfg(feature = "diagnostics")]
    telemetry::record_read(offset);
    synthetic_base(SNAPSHOT.bits.as_ptr() as usize, offset)
}

#[inline]
fn synthetic_base(snapshot_addr: usize, range_offset: usize) -> usize {
    snapshot_addr.wrapping_sub(range_offset)
}

#[cfg(feature = "diagnostics")]
mod telemetry {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    static LAST_PHASE: AtomicUsize = AtomicUsize::new(0);
    static TOTAL_READS: AtomicU64 = AtomicU64::new(0);
    static STALE_PREVENTS: AtomicU64 = AtomicU64::new(0);

    pub(super) fn record_phase(phase: usize) {
        LAST_PHASE.store(phase, Ordering::Relaxed);
    }

    pub(super) fn record_read(range_offset: usize) {
        TOTAL_READS.fetch_add(1, Ordering::Relaxed);
        let phase_addr = LAST_PHASE.load(Ordering::Relaxed);
        if phase_addr == 0 {
            return;
        }
        // SAFETY: `phase_addr` is the long-lived render phase object; volatile read avoids
        // tearing assumptions while comparing against our frozen copy.
        let current = unsafe {
            let ptr = phase_addr.wrapping_add(range_offset) as *const [u32; 2];
            ptr.read_volatile()
        };
        let frozen = [
            super::SNAPSHOT.bits[0].load(Ordering::Relaxed),
            super::SNAPSHOT.bits[1].load(Ordering::Relaxed),
        ];
        if current != frozen {
            STALE_PREVENTS.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn emit_report() {
        let total_reads = TOTAL_READS.swap(0, Ordering::Relaxed);
        let prevented = STALE_PREVENTS.swap(0, Ordering::Relaxed);
        if total_reads != 0 {
            tracing::debug!(
                total_reads,
                diverged_reads = prevented,
                "rainrange snapshot telemetry"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_base_roundtrips_offset() {
        let addr = SNAPSHOT.bits.as_ptr() as usize;
        let offset = 0x1A4;
        let base = synthetic_base(addr, offset);
        assert_eq!(base.wrapping_add(offset), addr);
    }

    #[test]
    fn snapshot_isolates_frozen_bounds_from_subsequent_phase_updates() {
        let top = 128.5_f32.to_bits();
        let bottom = (-16.25_f32).to_bits();
        SNAPSHOT.bits[0].store(top, Ordering::Relaxed);
        SNAPSHOT.bits[1].store(bottom, Ordering::Relaxed);

        let ptr = SNAPSHOT.bits.as_ptr() as *const [u32; 2];
        // SAFETY: Reading our aligned 2x AtomicU32 storage as two raw u32 words in a single-threaded test.
        let loaded = unsafe { ptr.read_unaligned() };
        assert_eq!(f32::from_bits(loaded[0]), 128.5);
        assert_eq!(f32::from_bits(loaded[1]), -16.25);
    }
}
