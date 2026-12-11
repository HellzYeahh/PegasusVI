//! Build flags: the D3D12 flags the host builds with, and the `PEGASUS_RT_BUILD` and
//! `PEGASUS_RT_STATS` switches used to measure them.
//!
//! With `PEGASUS_RT_BUILD` unset the title's own flags go through untouched. Every call for one
//! structure (its prebuild, its build, its updates) passes through [`host_flags`], so a changed
//! flag is the same for all of them, as D3D12 requires of an update and its source.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;

pub(super) const PREFER_FAST_TRACE: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32;
pub(super) const PREFER_FAST_BUILD: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0 as u32;
pub(super) const MINIMIZE_MEMORY: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY.0 as u32;
/// Also the title's own bit for it in its build descriptions.
pub(super) const ALLOW_COMPACTION: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
pub(super) const ALLOW_UPDATE: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32;
pub(super) const PERFORM_UPDATE: u32 =
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;

/// The changes `PEGASUS_RT_BUILD` can ask for, as bits of one word.
/// Top levels that prefer a fast build prefer a fast trace instead.
pub(super) const HOST_TOPS_TRACE: u32 = 1;
/// The same for bottom levels.
pub(super) const HOST_BOTTOMS_TRACE: u32 = 2;
/// No structure is built with `MINIMIZE_MEMORY`.
pub(super) const HOST_NO_MINIMIZE: u32 = 4;
/// Top levels that prefer neither speed get `PREFER_FAST_BUILD`.
pub(super) const HOST_TOPS_FAST: u32 = 8;

const SWITCH_WORDS: [(&str, u32); 4] = [
    ("tops-trace", HOST_TOPS_TRACE),
    ("bottoms-trace", HOST_BOTTOMS_TRACE),
    ("no-minimize", HOST_NO_MINIMIZE),
    ("tops-fast", HOST_TOPS_FAST),
];

/// The change bits named by a `PEGASUS_RT_BUILD` value: a comma list, case and spaces ignored.
/// Unknown words (`title` among them) name nothing.
pub(super) fn build_words(text: &str) -> u32 {
    let mut bits = 0;
    for word in text.split(',').map(|w| w.trim().to_ascii_lowercase()) {
        if let Some(&(_, bit)) = SWITCH_WORDS.iter().find(|(name, _)| *name == word) {
            bits |= bit;
        }
    }
    bits
}

/// `PEGASUS_RT_BUILD`, read once.
fn host_build() -> u32 {
    static CHOSEN: OnceLock<u32> = OnceLock::new();
    *CHOSEN.get_or_init(|| {
        let text = pegasus_core::env::var("PEGASUS_RT_BUILD").unwrap_or_default();
        let bits = build_words(&text);
        if bits != 0 {
            tracing::info!(bits, %text, "host ray tracing: PEGASUS_RT_BUILD changes the title's build flags");
        }
        bits
    })
}

/// The D3D12 flags the host builds a top (`top`) or bottom level with, for the title's `flags`.
pub(super) fn host_flags(top: bool, flags: u32) -> u32 {
    flags_as(host_build(), top, flags)
}

/// [`host_flags`] for the change bits `changes`.
pub(super) fn flags_as(changes: u32, top: bool, flags: u32) -> u32 {
    let trace_bit = if top {
        HOST_TOPS_TRACE
    } else {
        HOST_BOTTOMS_TRACE
    };
    let mut out = flags;
    if changes & trace_bit != 0 && out & PREFER_FAST_BUILD != 0 {
        out = out & !PREFER_FAST_BUILD | PREFER_FAST_TRACE;
    }
    let prefers_nothing = out & (PREFER_FAST_TRACE | PREFER_FAST_BUILD) == 0;
    if top && prefers_nothing && changes & HOST_TOPS_FAST != 0 {
        out |= PREFER_FAST_BUILD;
    }
    if changes & HOST_NO_MINIMIZE != 0 {
        out &= !MINIMIZE_MEMORY;
    }
    out
}

/// One structure recorded, as [`build_stats`] counts it.
pub(super) struct Recorded<'a> {
    pub(super) top: bool,
    pub(super) flags: u32,
    /// A top level's instances.
    pub(super) instances: u32,
    /// A bottom level's geometries.
    pub(super) geometries: &'a [D3D12_RAYTRACING_GEOMETRY_DESC],
}

#[derive(Default)]
struct Tally {
    structures: u64,
    /// Instances of a top level, geometries of a bottom level.
    parts: u64,
    opaque: u64,
    triangle_count: u64,
}

struct Window {
    opened: Instant,
    calls: u64,
    by_kind: BTreeMap<(bool, u32), Tally>,
}

/// `PEGASUS_RT_STATS`: about every ten seconds one info line of the structures recorded since
/// the last, by level and D3D12 flags (bit 0 ALLOW_UPDATE, 1 ALLOW_COMPACTION, 2
/// PREFER_FAST_TRACE, 3 PREFER_FAST_BUILD, 4 MINIMIZE_MEMORY, 5 PERFORM_UPDATE), with their
/// instances or geometries, opaque geometries and triangles. Off, it is one cached check.
pub(super) fn build_stats<'a>(call: impl Iterator<Item = Recorded<'a>>) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| pegasus_core::env::var_os("PEGASUS_RT_STATS").is_some()) {
        return;
    }
    static WINDOW: Mutex<Option<Window>> = Mutex::new(None);
    let mut slot = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let window = slot.get_or_insert_with(|| Window {
        opened: Instant::now(),
        calls: 0,
        by_kind: BTreeMap::new(),
    });
    window.calls += 1;
    for item in call {
        let tally = window.by_kind.entry((item.top, item.flags)).or_default();
        tally.structures += 1;
        if item.top {
            tally.parts += u64::from(item.instances);
            continue;
        }
        tally.parts += item.geometries.len() as u64;
        for geometry in item.geometries {
            // SAFETY: the host builds triangle geometries only.
            let triangles = unsafe { geometry.Anonymous.Triangles };
            let corners = if triangles.IndexCount > 0 {
                triangles.IndexCount
            } else {
                triangles.VertexCount
            };
            tally.triangle_count += u64::from(corners / 3);
            tally.opaque += u64::from(geometry.Flags.0 & 1 != 0);
        }
    }
    let seconds = window.opened.elapsed().as_secs_f64();
    if seconds < 10.0 {
        return;
    }
    let mut text = String::new();
    let mut separator = "";
    for (&(top, flags), t) in &window.by_kind {
        text.push_str(separator);
        separator = "; ";
        text += &if top {
            format!(
                "top {flags:#04x}: {} with {} instances",
                t.structures, t.parts
            )
        } else {
            format!(
                "bottom {flags:#04x}: {} with {} geometries ({} opaque), {} triangles",
                t.structures, t.parts, t.opaque, t.triangle_count
            )
        };
    }
    let calls = window.calls;
    tracing::info!(
        "host ray tracing (PEGASUS_RT_STATS), {calls} calls over {seconds:.1} s recorded: {text}"
    );
    slot.take();
}
