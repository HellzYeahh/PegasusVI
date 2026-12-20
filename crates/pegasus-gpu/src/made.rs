//! PegasusVI host D3D12 allocation-site telemetry.
//!
//! Tracks committed buffers, heaps, and command objects created on the host
//! device by caller location so recurring per-frame allocations can be spotted
//! and pooled instead of triggering kernel paging / cross-queue waits.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::panic;
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct AllocSite {
    kind: &'static str,
    file: &'static str,
    line: u32,
    /// Two calls on one line are two places, as before.
    column: u32,
}

#[derive(Clone, Copy, Default)]
struct AllocTally {
    hits: u64,
    total_bytes: u64,
}

fn registry() -> &'static Mutex<HashMap<AllocSite, AllocTally>> {
    static REGISTRY: OnceLock<Mutex<HashMap<AllocSite, AllocTally>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Records one host allocation of `kind` and `bytes` attributed to the caller.
#[track_caller]
pub(crate) fn at(kind: &'static str, bytes: u64) {
    let loc = panic::Location::caller();
    let key = AllocSite {
        kind,
        file: loc.file(),
        line: loc.line(),
        column: loc.column(),
    };
    let mut map = registry()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let tally = map.entry(key).or_default();
    tally.hits = tally.hits.saturating_add(1);
    tally.total_bytes = tally.total_bytes.saturating_add(bytes);
}

fn basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// Emits a per-frame summary of host allocations recorded since the last call.
pub(crate) fn log(frame_count: f64) {
    let snapshot = {
        let mut map = registry()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        std::mem::take(&mut *map)
    };
    let denom = frame_count.max(1.0);
    let mut entries: Vec<(AllocSite, AllocTally)> = snapshot.into_iter().collect();
    entries.sort_by_key(|&(_, tally)| Reverse(tally.hits));

    let total_allocs: u64 = entries.iter().map(|(_, t)| t.hits).sum();
    let total_bytes: u64 = entries.iter().map(|(_, t)| t.total_bytes).sum();

    use std::fmt::Write as _;
    let top_summary =
        crate::hostmem::report_list(entries.iter().take(16), ", ", "", |out, (site, tally)| {
            let avg_kib = (tally.total_bytes as f64) / (tally.hits.max(1) as f64) / 1024.0;
            write!(
                out,
                "{}@{}:{}={:.2}/f ({:.0} KiB)",
                site.kind,
                basename(site.file),
                site.line,
                tally.hits as f64 / denom,
                avg_kib,
            )
        });

    let [placed, returned, lost, active_heaps, released_heaps] = crate::heaps::heap_counts();
    tracing::debug!(
        allocs_per_frame = format_args!("{:.1}", total_allocs as f64 / denom),
        mb_per_frame = format_args!("{:.2}", total_bytes as f64 / denom / 1_000_000.0),
        unique_sites = entries.len(),
        placed,
        returned,
        lost,
        active_heaps,
        released_heaps,
        top = %top_summary,
        "pegasus-gpu host allocations per frame"
    );
}
