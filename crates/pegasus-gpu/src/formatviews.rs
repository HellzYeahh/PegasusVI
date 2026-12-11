//! Cross-family texture format casting policy and telemetry.
//!
//! Console titles commonly pack lighting data as `R9G9B9E5_SHAREDEXP` bit
//! patterns into `R32_UINT` compute UAV textures and later sample those same
//! addresses via placed `R9G9B9E5` SRVs. When the host driver exposes
//! `ID3D12Device10` with Relaxed Format Casting, this module selects the
//! castable format list passed to `CreateCommittedResource3`, letting placed
//! views alias the written host texture directly without an intermediate copy.
//! Hosts lacking relaxed casting automatically fall back to the copy-alias path
//! in [`crate::texture::alias`].

#[cfg(feature = "diagnostics")]
use std::sync::Mutex;
use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Device10 as HostDevice10;

/// Resource flag bit positions matching `D3D12_RESOURCE_FLAGS`.
const FLAG_DEPTH_STENCIL: u32 = 0x2;
const FLAG_UNORDERED_ACCESS: u32 = 0x4;

/// A validated cross-family cast pair `(written_storage_dxgi, sampled_view_dxgi)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CastPair {
    storage_dxgi: u32,
    sampled_dxgi: u32,
}

/// Known cross-family aliases used by the title:
/// - `DXGI_FORMAT_R32_UINT` (42) written by compute -> `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` (67) sampled.
const KNOWN_CAST_PAIRS: &[CastPair] = &[CastPair {
    storage_dxgi: 42,
    sampled_dxgi: 67,
}];

/// Returns the host `ID3D12Device10` interface when relaxed format casting is
/// supported by the active adapter and runtime. Logs capability status once.
pub(crate) fn casting() -> Option<&'static HostDevice10> {
    static LOG_CAP: Once = Once::new();
    let host = crate::host::host()?;
    let (dev10, relaxed_supported, has_dev10) = host.format_casting();
    LOG_CAP.call_once(|| {
        tracing::info!(
            relaxed_format_casting = relaxed_supported,
            has_device10 = has_dev10,
            "formatviews: probed relaxed format casting (cross-family views alias directly when supported, else copy)"
        );
    });
    dev10
}

/// Returns `true` when `(written, read)` is a configured cross-family cast pair.
#[inline]
pub(crate) fn pair(storage_fmt: u32, sampled_fmt: u32) -> bool {
    KNOWN_CAST_PAIRS
        .iter()
        .any(|p| p.storage_dxgi == storage_fmt && p.sampled_dxgi == sampled_fmt)
}

/// Builds the deduplicated list of host DXGI formats outside `host_fmt`'s own
/// typeless family that a texture should declare as castable upon creation.
pub(crate) fn casts_for(
    host_fmt: u32,
    res_flags: u32,
    sample_count: u32,
    title_casts: &[u32],
) -> Vec<u32> {
    let mut out = Vec::new();
    let auto_eligible = (res_flags & FLAG_UNORDERED_ACCESS) != 0
        && (res_flags & FLAG_DEPTH_STENCIL) == 0
        && sample_count <= 1;

    if auto_eligible {
        for entry in KNOWN_CAST_PAIRS {
            if entry.storage_dxgi == host_fmt && entry.sampled_dxgi != host_fmt {
                out.push(entry.sampled_dxgi);
            }
        }
    }

    for &title_fmt in title_casts {
        let converted = crate::resource::pc_format(title_fmt);
        if converted != 0 && converted != host_fmt && !out.contains(&converted) {
            out.push(converted);
        }
    }

    out
}

/// Counter discriminants for format-view creation, usage, and fallback telemetry.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Metric {
    // format-view metrics
    Created = 0,
    Alive = 1,
    AliveBytes = 2,
    AliveViewed = 3,
    NoCap = 4,
    Failed = 5,
    Views = 6,
    LeftShape = 7,
    LeftNotCastable = 8,
    Copies = 9,
    #[cfg(feature = "diagnostics")]
    Both = 10,
    OtherFamily = 11,
    #[cfg(feature = "diagnostics")]
    SameFamilyOther = 12,
    TitleLists = 13,
}

const METRIC_SLOTS: usize = 14;
static METRICS: [AtomicU64; METRIC_SLOTS] = [const { AtomicU64::new(0) }; METRIC_SLOTS];

#[inline]
pub(crate) fn add(metric: Metric, delta: u64) {
    METRICS[metric as usize].fetch_add(delta, Ordering::Relaxed);
}

#[inline]
pub(crate) fn sub(metric: Metric, delta: u64) {
    METRICS[metric as usize].fetch_sub(delta, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
const SAMPLE_CAP: usize = 16;

#[cfg(feature = "diagnostics")]
struct BoundedTally<K: Eq> {
    entries: Vec<(K, u64)>,
}

#[cfg(feature = "diagnostics")]
impl<K: Eq> BoundedTally<K> {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Increments `key` if present or inserts it while under `SAMPLE_CAP`.
    /// Returns `false` if the table is full and `key` was not recorded.
    fn bump(&mut self, key: K) -> bool {
        if let Some((_, count)) = self.entries.iter_mut().find(|(k, _)| *k == key) {
            *count += 1;
            return true;
        }
        if self.entries.len() < SAMPLE_CAP {
            self.entries.push((key, 1));
            return true;
        }
        false
    }
}

#[cfg(feature = "diagnostics")]
static READ_WRITE_PROGRAMS: Mutex<BoundedTally<String>> = Mutex::new(BoundedTally::new());

#[cfg(feature = "diagnostics")]
static SAME_FAMILY_REWRITES: Mutex<BoundedTally<(u32, u32)>> = Mutex::new(BoundedTally::new());

/// Records a command whose shader both writes a texture and samples a cast view of it.
#[cfg(feature = "diagnostics")]
pub(crate) fn both_ways(program_name: &str) {
    METRICS[Metric::Both as usize].fetch_add(1, Ordering::Relaxed);
    let mut table = READ_WRITE_PROGRAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some((_, count)) = table.entries.iter_mut().find(|(k, _)| k == program_name) {
        *count += 1;
    } else if table.entries.len() < SAMPLE_CAP {
        table.entries.push((program_name.to_owned(), 1));
    }
}

/// Records a same-family view format coerced to its owning texture's format.
#[cfg(feature = "diagnostics")]
pub(crate) fn same_family(texture_fmt: u32, view_fmt: u32) {
    let mut table = SAME_FAMILY_REWRITES
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !table.bump((texture_fmt, view_fmt)) {
        METRICS[Metric::SameFamilyOther as usize].fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    let denom = frame_count.max(1.0);
    let snap: [u64; METRIC_SLOTS] = std::array::from_fn(|i| METRICS[i].load(Ordering::Relaxed));
    let avg = |m: Metric| METRICS[m as usize].swap(0, Ordering::Relaxed) as f64 / denom;
    let val = |m: Metric| snap[m as usize];

    let copies_per_frame = avg(Metric::Copies);
    let rw_per_frame = avg(Metric::Both);

    let rw_summary = {
        let guard = READ_WRITE_PROGRAMS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.entries.is_empty() {
            String::from("none")
        } else {
            let items: Vec<String> = guard
                .entries
                .iter()
                .map(|(n, h)| format!("{n}({h})"))
                .collect();
            items.join("; ")
        }
    };

    let coerced_summary = {
        let guard = SAME_FAMILY_REWRITES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.entries.is_empty() {
            String::from("none")
        } else {
            let items: Vec<String> = guard
                .entries
                .iter()
                .map(|((own, view), h)| format!("{own}->{view}({h})"))
                .collect();
            items.join("; ")
        }
    };

    tracing::debug!(
        "  formatviews: castable_made={} alive={}({:.1}MB) alive_viewed={} nocap={} fail={} cast_views={} | fallback_shape={} fallback_nocast={} | /frame: alias_copies={:.1} rw_cast={:.1} [{}] | other_family_rejected={} same_family=[{}] (+{} overflow) title_lists={}",
        val(Metric::Created),
        val(Metric::Alive),
        val(Metric::AliveBytes) as f64 / 1e6,
        val(Metric::AliveViewed),
        val(Metric::NoCap),
        val(Metric::Failed),
        val(Metric::Views),
        val(Metric::LeftShape),
        val(Metric::LeftNotCastable),
        copies_per_frame,
        rw_per_frame,
        rw_summary,
        val(Metric::OtherFamily),
        coerced_summary,
        val(Metric::SameFamilyOther),
        val(Metric::TitleLists),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_recognizes_r32_uint_to_r9g9b9e5() {
        assert!(pair(42, 67));
        assert!(!pair(67, 42));
        assert!(!pair(28, 29));
    }

    #[test]
    fn casts_for_filters_uav_depth_msaa_and_deduplicates_title_list() {
        // Eligible single-sample non-depth R32_UINT UAV receives R9G9B9E5 (67).
        assert_eq!(casts_for(42, FLAG_UNORDERED_ACCESS, 1, &[]), vec![67]);
        // Depth-stencil or MSAA textures never receive automatic cross-family casts.
        assert!(casts_for(42, FLAG_UNORDERED_ACCESS | FLAG_DEPTH_STENCIL, 1, &[]).is_empty());
        assert!(casts_for(42, FLAG_UNORDERED_ACCESS, 4, &[]).is_empty());
        // Read-only texture without title list has no auto casts.
        assert!(casts_for(42, 0, 1, &[]).is_empty());
        // Title castable formats are deduplicated and skip zero and self.
        assert_eq!(
            casts_for(42, FLAG_UNORDERED_ACCESS, 1, &[0, 42, 67, 41, 41]),
            vec![67, 41]
        );
    }
}
