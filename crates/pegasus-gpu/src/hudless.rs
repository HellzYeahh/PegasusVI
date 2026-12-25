//! PegasusVI HUD-less frame capture for DLSS-G & FSR Frame Generation UI exclusion.
//!
//! When the title composites its HUD directly into its presented color surface
//! (one-plane path), intercepts the final full-screen interface composite draw
//! (`INTERFACE_COMPOSITE`), snapshots the pre-HUD color buffer into a 4-slot
//! ring, tracks the snapshot across command-list submission, and delivers it at
//! Present time for frame-generation HUD-less tagging.

use std::sync::atomic::{self, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::core::Interface;

use crate::barriers as bar;
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Blake3-prefix shader content hashes identifying the title's final HUD composite pass.
pub(crate) const INTERFACE_COMPOSITE: [&str; 2] = [
    "0602c2384acbb3b2", // HUD composite VS hash
    "a78d088fa55aa495", // HUD composite PS hash
];

/// Returns whether HUD-less pre-composite snapshots should be recorded.
#[inline]
pub(crate) fn hudless_wanted() -> bool {
    static DISABLED: atomic::AtomicBool = atomic::AtomicBool::new(false);
    static INIT: atomic::AtomicBool = atomic::AtomicBool::new(false);
    if !INIT.load(Ordering::Relaxed) {
        let is_off = pegasus_core::env::var("PEGASUS_FG_HUDLESS")
            .is_ok_and(|raw| matches!(raw.trim(), "0" | "off" | "false" | "no"));
        DISABLED.store(is_off, Ordering::Relaxed);
        INIT.store(true, Ordering::Relaxed);
        if is_off {
            tracing::info!("pegasus hudless: disabled via PEGASUS_FG_HUDLESS=0");
        }
    }
    !DISABLED.load(Ordering::Relaxed)
        && (crate::dlssnr::wants_guides()
            || crate::latewarp::wants_hudless()
            || (crate::dlssfg::extra_frames() != 0
                && crate::dlssfg::active_provider() != Some(crate::dlssfg::FgProvider::Xess)))
}

const PRESENT_RING_LEN: usize = 4;
const SURFACE_RING_LEN: usize = 4;
const MAX_PENDING_AGE: u64 = 16;
const MAX_SUBMITTED_DEPTH: usize = 8;

static PRESENTED_PTRS: [atomic::AtomicUsize; PRESENT_RING_LEN] =
    [const { atomic::AtomicUsize::new(0) }; PRESENT_RING_LEN];
static PRESENTED_CURSOR: atomic::AtomicU32 = atomic::AtomicU32::new(0);

struct CapturedFrame {
    seq_id: u64,
    src_resource_addr: usize,
    snapshot: d3d12::ID3D12Resource,
}

static PENDING_CAPTURES: Mutex<Vec<CapturedFrame>> = Mutex::new(Vec::new());
static SUBMITTED_CAPTURES: Mutex<Vec<CapturedFrame>> = Mutex::new(Vec::new());
static CAPTURE_SEQ: atomic::AtomicU64 = atomic::AtomicU64::new(0);

struct SnapshotRing {
    dims: [u32; 2],
    dxgi_fmt: i32,
    pool: [d3d12::ID3D12Resource; SURFACE_RING_LEN],
}

static SNAPSHOT_RING: Mutex<Option<SnapshotRing>> = Mutex::new(None);

#[repr(usize)]
#[derive(Clone, Copy)]
enum HudStat {
    Copied = 0,
    Tagged = 1,
    Missing = 2,
    CompositeDraws = 3,
    DuplicateInList = 4,
    OtherDraws = 5,
    PoolExhausted = 6,
}

static STATS: [atomic::AtomicU64; 7] = [const { atomic::AtomicU64::new(0) }; 7];

#[inline]
fn bump(stat: HudStat) {
    STATS[stat as usize].fetch_add(1, Ordering::Relaxed);
}

fn acquire_lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn is_known_presented(addr: usize) -> bool {
    PRESENTED_PTRS
        .iter()
        .any(|slot| slot.load(Ordering::Relaxed) == addr)
}

fn matches_hud_composite(pso: &HostPipeline, is_single_tri: bool) -> bool {
    if !is_single_tri {
        return false;
    }
    INTERFACE_COMPOSITE.iter().all(|expected| {
        pso.stages
            .iter()
            .any(|stage| stage.shader.hash == *expected)
    })
}

/// Intercepts draws targeting a presented surface and snapshots the pre-HUD color buffer
/// immediately ahead of the title's interface composite triangle.
pub(crate) use capture_before_hud_draw as before_target_draw;

pub(crate) fn capture_before_hud_draw(
    cmd_list: &HostList,
    guest_rt: This,
    pso: &HostPipeline,
    is_single_tri: bool,
) {
    let Some(host_res) = crate::resource::host_resource(guest_rt) else {
        return;
    };
    let target_addr = host_res.as_raw() as usize;
    if !is_known_presented(target_addr) {
        return;
    }

    if !matches_hud_composite(pso, is_single_tri) {
        bump(HudStat::OtherDraws);
        static LOGGED_PSOS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let pso_id = std::ptr::from_ref(pso) as usize;
        let mut logged = acquire_lock(&LOGGED_PSOS);
        if logged.len() < 24 && !logged.contains(&pso_id) {
            logged.push(pso_id);
            let stage_hashes: Vec<&str> =
                pso.stages.iter().map(|s| s.shader.hash.as_str()).collect();
            tracing::info!(
                pipeline = %pso.name,
                state = %pso.state,
                triangle = is_single_tri,
                hashes = ?stage_hashes,
                after_snapshot = cmd_list.hudless_copy() != 0,
                "pegasus hudless: non-composite draw targeting presented surface"
            );
        }
        return;
    }

    bump(HudStat::CompositeDraws);
    if cmd_list.hudless_copy() != 0 {
        bump(HudStat::DuplicateInList);
        return;
    }
    // The id is taken before the early returns below, as before: a composite
    // that is left out there still uses one up, which decides the snapshot
    // texture picked and how long pending copies are kept.
    let seq_id = CAPTURE_SEQ.fetch_add(1, Ordering::Relaxed) + 1;

    let Some(host_tex) = crate::resource::host_copy(guest_rt) else {
        return;
    };
    let Some(tracked_layout) = cmd_list.layout_now(&host_tex) else {
        static WARNED_MULTI: atomic::AtomicBool = atomic::AtomicBool::new(false);
        if !WARNED_MULTI.swap(true, Ordering::Relaxed) {
            tracing::warn!("pegasus hudless: multi-subresource presented surface skipped");
        }
        return;
    };
    let cur_layout = hudless_target_layout(tracked_layout);

    let Some(dst_tex) = allocate_free_snapshot(host_res, seq_id) else {
        return;
    };

    let [enter_copy, exit_copy] =
        bar::around(host_res, bar::WHOLE, cur_layout, bar::ACCESS_COPY_SOURCE);
    let cmd = cmd_list.d3d_list();
    bar::record_textures(cmd, std::slice::from_ref(&enter_copy));
    // SAFETY: open command list, source transitioned to COPY_SOURCE, destination created in COPY_DEST.
    unsafe { cmd.CopyResource(&dst_tex, host_res) };
    bar::record_textures(cmd, std::slice::from_ref(&exit_copy));

    cmd_list.keep(&dst_tex);
    cmd_list.hold(Box::new(host_tex));

    {
        let mut pend = acquire_lock(&PENDING_CAPTURES);
        pend.retain(|c| seq_id.saturating_sub(c.seq_id) < MAX_PENDING_AGE);
        pend.push(CapturedFrame {
            seq_id,
            src_resource_addr: target_addr,
            snapshot: dst_tex,
        });
    }
    cmd_list.mark_hudless(seq_id);
    bump(HudStat::Copied);

    static LOGGED_FIRST: atomic::AtomicBool = atomic::AtomicBool::new(false);
    if !LOGGED_FIRST.swap(true, Ordering::Relaxed) {
        // SAFETY: live D3D12 resource.
        let desc = unsafe { host_res.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pso.name,
            state = %pso.state,
            "pegasus hudless: captured first pre-HUD color snapshot"
        );
    }
}

fn allocate_free_snapshot(
    src_tex: &d3d12::ID3D12Resource,
    seq_id: u64,
) -> Option<d3d12::ID3D12Resource> {
    // SAFETY: live D3D12 resource.
    let desc = unsafe { src_tex.GetDesc() };
    let simple_2d = desc.Dimension == d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1u16
        && desc.MipLevels == 1u16
        && desc.SampleDesc.Count == 1u32;
    let Some(swap_fmt) = crate::host::swap_format(desc.Format).filter(|_| simple_2d) else {
        static WARNED_FMT: atomic::AtomicBool = atomic::AtomicBool::new(false);
        if !WARNED_FMT.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                mips = desc.MipLevels,
                msaa_samples = desc.SampleDesc.Count,
                "pegasus hudless: incompatible presented surface format/shape"
            );
        }
        return None;
    };

    let dims = [desc.Width as u32, desc.Height];
    let mut ring_guard = acquire_lock(&SNAPSHOT_RING);
    if ring_guard
        .as_ref()
        .is_none_or(|r| r.dims != dims || r.dxgi_fmt != swap_fmt.0)
    {
        let mut copy_desc = desc;
        copy_desc.Format = swap_fmt;
        copy_desc.Flags = d3d12::D3D12_RESOURCE_FLAG_NONE;
        copy_desc.Alignment = 0;
        let created: Option<Vec<_>> = (0..SURFACE_RING_LEN)
            .map(|_| crate::dlssfg::fg_texture(&copy_desc, d3d12::D3D12_RESOURCE_STATE_COPY_DEST))
            .collect();
        let surfaces: [d3d12::ID3D12Resource; SURFACE_RING_LEN] = created?.try_into().ok()?;
        *ring_guard = Some(SnapshotRing {
            dims,
            dxgi_fmt: swap_fmt.0,
            pool: surfaces,
        });
    }

    let pool = &ring_guard.as_ref()?.pool;
    let pend_guard = acquire_lock(&PENDING_CAPTURES);
    let sub_guard = acquire_lock(&SUBMITTED_CAPTURES);
    let in_use = |cand: &d3d12::ID3D12Resource| {
        let addr = cand.as_raw() as usize;
        pend_guard
            .iter()
            .any(|c| c.snapshot.as_raw() as usize == addr)
            || sub_guard
                .iter()
                .any(|c| c.snapshot.as_raw() as usize == addr)
    };

    for offset in 0..SURFACE_RING_LEN {
        let idx = (seq_id as usize + offset) % SURFACE_RING_LEN;
        if !in_use(&pool[idx]) {
            return Some(pool[idx].clone());
        }
    }
    drop(pend_guard);
    drop(sub_guard);
    bump(HudStat::PoolExhausted);
    None
}

/// Promotes a recorded HUD-less snapshot from pending to submitted order when its list executes.
pub(crate) fn submitted(seq_id: u64) {
    if seq_id == 0 {
        return;
    }
    let matched = {
        let mut pend = acquire_lock(&PENDING_CAPTURES);
        pend.iter()
            .position(|c| c.seq_id == seq_id)
            .map(|idx| pend.swap_remove(idx))
    };
    if let Some(entry) = matched {
        let mut sub = acquire_lock(&SUBMITTED_CAPTURES);
        while sub.len() >= MAX_SUBMITTED_DEPTH {
            sub.remove(0);
        }
        sub.push(entry);
    }
}

/// Registers `presented_tex` as a swap surface and returns the first submitted HUD-less
/// snapshot captured for it since its previous Present (draining any duplicates).
pub(crate) fn presented(presented_tex: &d3d12::ID3D12Resource) -> Option<d3d12::ID3D12Resource> {
    let addr = presented_tex.as_raw() as usize;
    if !is_known_presented(addr) {
        let slot = PRESENTED_CURSOR.fetch_add(1, Ordering::Relaxed) as usize % PRESENT_RING_LEN;
        PRESENTED_PTRS[slot].store(addr, Ordering::Relaxed);
    }

    // The submitted list stays locked to the end, across `hudless_wanted` and the
    // ten-second report, as before.
    let mut sub = acquire_lock(&SUBMITTED_CAPTURES);
    let chosen = sub
        .iter()
        .position(|c| c.src_resource_addr == addr)
        .map(|i| sub.remove(i));
    sub.retain(|c| c.src_resource_addr != addr);

    if chosen.is_some() {
        bump(HudStat::Tagged);
    } else if hudless_wanted() {
        // hudless active but snapshot missed
        bump(HudStat::Missing);
    }

    emit_periodic_telemetry();
    drop(sub);
    chosen.map(|c| c.snapshot)
}

fn hudless_target_layout(tracked_layout: u32) -> u32 {
    let rt = d3d12::D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32;
    if tracked_layout == rt {
        tracked_layout
    } else {
        // `capture_before_hud_draw` only runs immediately before an active RTV0 draw
        // targeting `host_res`. When the title transitioned `host_res` to `RENDER_TARGET`
        // in an earlier unsubmitted list of the same frame, `layout_now` falls back to
        // the stale submitted layout (`COMMON`); using `COMMON` in `bar::around` would
        // emit `COPY_SOURCE -> COMMON` right before `DrawInstanced` (D3D12 error id=1334).
        rt
    }
}

fn emit_periodic_telemetry() {
    static LAST_REPORT: Mutex<Option<Instant>> = Mutex::new(None);
    let now = Instant::now();
    let should_emit = {
        let mut guard = acquire_lock(&LAST_REPORT);
        if guard.is_none_or(|t| now.duration_since(t) >= Duration::from_secs(10)) {
            *guard = Some(now);
            true
        } else {
            false
        }
    };
    if should_emit {
        let drain = |s: HudStat| STATS[s as usize].swap(0, Ordering::Relaxed);
        tracing::debug!(
            copied = drain(HudStat::Copied),
            tagged = drain(HudStat::Tagged),
            missing = drain(HudStat::Missing),
            composites = drain(HudStat::CompositeDraws),
            duplicate_in_list = drain(HudStat::DuplicateInList),
            other_draws = drain(HudStat::OtherDraws),
            pool_exhausted = drain(HudStat::PoolExhausted),
            "pegasus hudless 10s stats"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hudless_target_layout_always_restores_render_target() {
        let rt = d3d12::D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32;
        let common = d3d12::D3D12_BARRIER_LAYOUT_COMMON.0 as u32;
        assert_eq!(hudless_target_layout(rt), rt);
        assert_eq!(hudless_target_layout(common), rt);
    }
}
