//! The builder calls: prebuild, batched build, batched rehydrate and copy, each recorded as host
//! D3D12 work on the host list of the title's list.
//!
//! A call is turned into [`Job`]s at the call, where no lock of the layer is held (the title's
//! arena entries take a lock of the title's), then recorded in one pass over the host list:
//! decode passes for the console's packed indices and quantised positions, the instance pass for
//! top levels, one merged barrier, the builds, and the compacted-size answers. Barriers are
//! batched per call, never per structure.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, Once};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT};
use windows::core::Interface;

use pegasus_shader::emit::sites;

use super::compute::{MOST_GROUPS, decoded_indices, uav_barrier, uav_barrier_for};
use super::device::{Copies, Setup, buffer, made, ready};
use super::flags::{ALLOW_COMPACTION, ALLOW_UPDATE, PERFORM_UPDATE, Recorded, build_stats};
use super::inputs::*;
use super::memory::{
    MAX_SLAB_FALLBACK_BYTES, Placement, SlabLease, note_oversized_slab_fallback, placed, range_at,
    refuse_placement, try_place,
};
use super::pool::{Slice, allocate, copy_len, triangles_of};
use super::records::*;
use super::slots::shown_built;
use super::tallies::{Counted, Positions, Rejection, SCRATCH_PEAK, first_sight};
use crate::askwhy::{Ask, Who as Asker};
use crate::host::{HostList, transition};
use crate::shadow::Shadow;
use crate::sparse::ChunkHold;

type Resource = ID3D12Resource;

/// What the diagnostics remember of a geometry's title side; nothing in release builds.
#[cfg(feature = "diagnostics")]
type TitleSide = super::hits::Source;
#[cfg(not(feature = "diagnostics"))]
type TitleSide = ();

/// A packed index stream to decode for one geometry.
#[derive(Clone)]
struct PackedStream {
    geometry: usize,
    /// The host copy's address rounded down to 16 bytes, and the rest.
    source: u64,
    bias: u32,
    triangles: u32,
    swap_corners: bool,
}

/// Quantised positions to decode for one geometry.
#[derive(Clone)]
struct QuantisedStream {
    geometry: usize,
    /// The host address of the 32-byte header in front of the vertices, rounded down to 16, and
    /// the rest.
    source: u64,
    bias: u32,
    vertices: u32,
    stride: u32,
}

/// A geometry's 3x4 transform as the title's bytes read at the call. The title writes a
/// transform only where it makes the record holding it (`rt_MakeBvhRecord_Prebuild`,
/// `rt_make_blob_bvh_record`, `rt_bvh_record_copy`), before it hands the record to the call, in
/// coherent heap memory no object holds; nothing on the card but the builder reads it, so the
/// bytes are placed in the list's upload memory ([`place_transforms`]).
#[derive(Clone)]
struct TitleTransform {
    geometry: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    address: u64,
    rows: [u32; 12],
}

/// A structure of one builder call, prepared for the host build.
pub(super) struct Job {
    pub(super) target_name: u64,
    pub(super) top: bool,
    pub(super) flags: u32,
    pub(super) count: u32,
    /// A bottom level's geometries with host addresses.
    pub(super) host_geometries: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    packed_streams: Vec<PackedStream>,
    quantised_streams: Vec<QuantisedStream>,
    placed_transforms: Vec<TitleTransform>,
    /// A top level's instance descriptions: their host address and its offset from 16 bytes.
    instance_source: Option<(u64, u32)>,
    /// Original title `Shadow` slice backing `instance_source` (`(copy, descs_addr, len)`).
    /// Snapshotted into a private pooled buffer on `MAIN` before async compute split so
    /// subsequent title UAV writes to the 2 MiB instance buffer never stall async TLAS builds.
    instance_copy: Option<(Arc<Shadow>, u64, u64)>,
    /// A top level's instance array.
    instance_slice: Option<Arc<Slice>>,
    /// The host's sizes of the structure built in full.
    sizes: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    /// A build's block of structure memory; `None` for a rehydrate (a slab structure).
    host_block: Option<ID3D12Resource>,
    /// A build's mapping of its destination in a reserved block, and the bytes it covers.
    mapping: Option<(Arc<ChunkHold>, u64)>,
    /// A build's range of the title's scratch: host address and bytes. A rehydrate gets none
    /// from the title and uses the layer's own.
    scratch_slice: Option<(u64, u64)>,
    /// Where the title wants the compacted size to_read.
    size_asks: Vec<u64>,
    /// Per-geometry content digest metadata for `BlasVault` key computation.
    geom_keys: Vec<super::vault::GeometryKeyInfo>,
    /// Content-addressed vault key for immutable static world BLASes (`None` for TLAS/dynamic).
    vault_key: Option<super::vault::VaultKey>,
    /// Per-geometry title `(ib_gpu, vb_gpu)` addresses for `grcRtHitRecord` material lookup.
    title_ib_vb: Vec<(u64, u64)>,
    /// Source `Shadow` buffers kept alive for deferred static `0x14` OMM upgrades.
    source_shadows: Vec<Arc<Shadow>>,
    /// Per-geometry DXR 1.2 OMM cache entries (`None` if plain).
    omm_entries: Vec<Option<Arc<super::omm::OmmEntry>>>,
    /// Per-geometry Tier-0 `FORCE_OPAQUE` promotion mask.
    omm_force_opaque: Vec<bool>,
    /// Material hash signature across OMM/forced geometries in this BLAS.
    omm_material_sig: u64,
    /// True when at least one geometry uses `OMM_TRIANGLES` (slab-backed + `own_scratch`).
    omm_uses_triangles: bool,
    /// Pending GPU OMM bake / classification requests to run after `decode_inputs`.
    omm_bake_reqs: Vec<super::omm::BakeRequest>,
    /// Count of cached OMM geometries reused on a `0x2b` refit (for telemetry).
    omm_reused_count: u64,
    /// True when this job is a deferred static `0x14` OMM upgrade or plain revert.
    omm_deferred_rebuild: bool,
    /// True when this job is specifically a deferred static upgrade (for telemetry).
    omm_static_upgrade: bool,
    /// True when this job is a 1-time dynamic wind-foliage OMM upgrade (for telemetry).
    omm_dynamic_upgrade: bool,
    /// Bitmask of geometries that were originally non-opaque before Tier-0 `FORCE_OPAQUE`.
    orig_non_opaque_mask: u64,
    /// True when `sizes` was populated from `OmmBundle`'s cached prebuild sizes (0 driver queries).
    omm_sizes_cached: bool,
    /// Reused standing `Arc<OmmBundle>` on steady-state `0x2b` refits (0 heap allocations).
    omm_reused_bundle: Option<Arc<super::omm::OmmBundle>>,
    /// A top level's instance descriptions as read at the call.
    #[cfg(feature = "diagnostics")]
    pub(super) read_instances: Vec<[u32; 16]>,
    /// A bottom level's geometries in title memory.
    #[cfg(feature = "diagnostics")]
    title_sides: Vec<TitleSide>,
}

impl Job {
    fn new(dest: u64, top_level: bool, flags: u32, count: u32) -> Job {
        Job {
            target_name: dest,
            top: top_level,
            flags,
            count,
            host_geometries: Vec::new(),
            packed_streams: Vec::new(),
            quantised_streams: Vec::new(),
            placed_transforms: Vec::new(),
            instance_source: None,
            instance_copy: None,
            instance_slice: None,
            sizes: Default::default(),
            host_block: None,
            mapping: None,
            scratch_slice: None,
            size_asks: Vec::new(),
            geom_keys: Vec::new(),
            vault_key: None,
            title_ib_vb: Vec::new(),
            source_shadows: Vec::new(),
            omm_entries: Vec::new(),
            omm_force_opaque: Vec::new(),
            omm_material_sig: 0,
            omm_uses_triangles: false,
            omm_bake_reqs: Vec::new(),
            omm_reused_count: 0,
            omm_deferred_rebuild: false,
            omm_static_upgrade: false,
            omm_dynamic_upgrade: false,
            orig_non_opaque_mask: 0,
            omm_sizes_cached: false,
            omm_reused_bundle: None,
            #[cfg(feature = "diagnostics")]
            read_instances: Vec::new(),
            #[cfg(feature = "diagnostics")]
            title_sides: Vec::new(),
        }
    }

    fn updating(&self) -> bool {
        self.flags & PERFORM_UPDATE != 0
    }

    pub(super) fn scratch_estimate(&self) -> u64 {
        let raw = if self.updating() {
            self.sizes.UpdateScratchDataSizeInBytes
        } else {
            self.sizes.ScratchDataSizeInBytes
        };
        let est = if raw == 0 && !self.host_geometries.is_empty() {
            256 * 1024
        } else {
            raw.max(256)
        };
        est.next_multiple_of(256)
    }

    pub(super) fn decode_bytes_estimate(&self) -> u64 {
        let packed: u64 = self
            .packed_streams
            .iter()
            .map(|p| decoded_indices(p.triangles))
            .sum();
        let quant: u64 = self
            .quantised_streams
            .iter()
            .map(|q| (u64::from(q.vertices) * 12).next_multiple_of(256))
            .sum();
        packed.saturating_add(quant)
    }

    pub(super) fn transform_count(&self) -> usize {
        self.placed_transforms.len()
    }

    pub(super) fn clear_title_scratch(&mut self) {
        self.scratch_slice = None;
    }

    pub(super) fn instance_copy_span(&self) -> Option<(u64, u64)> {
        self.instance_copy
            .as_ref()
            .filter(|(_, _, len)| *len > 0)
            .map(|(_, descs, len)| (*descs, descs.saturating_add(*len)))
    }

    #[cfg(test)]
    pub(super) fn test_stub(dest: u64, top_level: bool, flags: u32) -> Self {
        Self::new(dest, top_level, flags, 1)
    }

    #[cfg(test)]
    pub(super) fn set_test_scratch(&mut self, host_addr: u64, slice_len: u64, scratch_need: u64) {
        self.scratch_slice = Some((host_addr, slice_len));
        self.sizes.ScratchDataSizeInBytes = scratch_need;
        self.sizes.UpdateScratchDataSizeInBytes = scratch_need;
    }

    #[cfg(test)]
    pub(super) fn has_title_scratch(&self) -> bool {
        self.scratch_slice.is_some()
    }
}

fn take_to_refresh() -> Vec<(Arc<Shadow>, u64, u64)> {
    TO_REFRESH.with(|pending| std::mem::take(&mut *pending.borrow_mut()))
}

fn take_to_refresh_scratch() -> Vec<(Arc<Shadow>, u64, u64)> {
    TO_REFRESH_SCRATCH.with(|pending| std::mem::take(&mut *pending.borrow_mut()))
}

thread_local! {
    /// Host copies of title buffers the tasks being made read, with the title range: brought up
    /// to date on the list the tasks are recorded on.
    static TO_REFRESH: RefCell<Vec<(Arc<Shadow>, u64, u64)>> = const { RefCell::new(Vec::new()) };
    /// Host copies of the title's transient scratch buffer, refreshed only when builds run inline
    /// on `MAIN` (host-side async-compute RT builds use their own private pooled UAV scratch).
    static TO_REFRESH_SCRATCH: RefCell<Vec<(Arc<Shadow>, u64, u64)>> =
        const { RefCell::new(Vec::new()) };
}

/// Lightweight GPU-ready seed retained for immutable static `0x14` BLASes with non-opaque
/// geometries awaiting TLAS-observed material verification (`observe_tlas`). Dropped on
/// upgrade, revert, or BLAS destruction (`forget_static_seed`).
struct StaticOmmSeed {
    flags: u32,
    host_geometries: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    title_ib_vb: Vec<(u64, u64)>,
    packed_streams: Vec<PackedStream>,
    quantised_streams: Vec<QuantisedStream>,
    placed_transforms: Vec<TitleTransform>,
    vault_key: Option<super::vault::VaultKey>,
    shadows: Vec<Arc<Shadow>>,
}

static STATIC_OMM_SEEDS: Mutex<Option<std::collections::HashMap<u64, StaticOmmSeed>>> =
    Mutex::new(None);

const MAX_STATIC_OMM_SEEDS: usize = 4096;

/// Drops any retained deferred OMM seed when static BLAS `name` ends.
pub(super) fn forget_static_seed(name: u64) {
    if let Some(map) = STATIC_OMM_SEEDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
    {
        map.remove(&name);
    }
}

fn stash_static_seed(task: &Job) {
    let has_non_opaque = task
        .host_geometries
        .iter()
        .any(|g| (g.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0) == 0);
    if !has_non_opaque || task.top || (task.flags & ALLOW_UPDATE) != 0 {
        return;
    }
    let mut guard = STATIC_OMM_SEEDS.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(|| std::collections::HashMap::with_capacity(512));
    if map.len() >= MAX_STATIC_OMM_SEEDS && !map.contains_key(&task.target_name) {
        return;
    }
    map.insert(
        task.target_name,
        StaticOmmSeed {
            flags: task.flags & !PERFORM_UPDATE,
            host_geometries: task.host_geometries.clone(),
            title_ib_vb: task.title_ib_vb.clone(),
            packed_streams: task.packed_streams.clone(),
            quantised_streams: task.quantised_streams.clone(),
            placed_transforms: task.placed_transforms.clone(),
            vault_key: task.vault_key,
            shadows: task.source_shadows.clone(),
        },
    );
}

fn compute_non_opaque_mask(geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> u64 {
    let mut mask = 0u64;
    for (i, g) in geoms.iter().take(64).enumerate() {
        if (g.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0) == 0 {
            mask |= 1u64 << i;
        }
    }
    mask
}

fn apply_force_opaque_flags(task: &mut Job) {
    for (g, &forced) in task
        .host_geometries
        .iter_mut()
        .zip(task.omm_force_opaque.iter())
    {
        if forced {
            g.Flags.0 |= D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0;
        }
    }
}

/// Pops up to 4 static `0x14` BLASes needing clean revert after `multi_material` / shadow
/// conflict, plus up to the remaining per-frame static upgrade cap of static `0x14` BLASes
/// confirmed eligible by TLAS observation, building deferred rebuild `Job`s that flow through
/// the shared `record_jobs_on` pipeline.
fn take_deferred_omm_jobs(setup: &Setup) -> Vec<Job> {
    let policy = super::omm::active_policy();
    let allow_bakes = setup.omm_baker.is_some();
    let mut out = Vec::new();

    // 1. Plain reverts for any static BLAS that became multi-material or shadow-conflicted.
    for blas_name in super::omm::pop_plain_revert_batch(4) {
        let alive = map_read().as_ref().is_some_and(|r| {
            r.get(&blas_name)
                .is_some_and(|s| !s.is_top && !s.takes_updates)
        });
        if !alive {
            continue;
        }
        let seed = STATIC_OMM_SEEDS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|m| m.remove(&blas_name));
        let Some(seed) = seed else { continue };
        let mut job = Job::new(
            blas_name,
            false,
            seed.flags & !PERFORM_UPDATE,
            seed.host_geometries.len() as u32,
        );
        job.host_geometries = seed.host_geometries;
        job.title_ib_vb = seed.title_ib_vb;
        job.packed_streams = seed.packed_streams;
        job.quantised_streams = seed.quantised_streams;
        job.placed_transforms = seed.placed_transforms;
        job.vault_key = seed.vault_key;
        job.source_shadows = seed.shadows;
        job.omm_deferred_rebuild = true;
        size_job(setup, &mut job);
        super::omm::note_plain_revert();
        out.push(job);
    }

    if !allow_bakes || (!policy.omm_enabled && !policy.force_opaque_enabled) {
        return out;
    }

    // 2. Deferred static `0x14` OMM / Tier-0 FORCE_OPAQUE upgrades, strictly rate-limited per
    // frame across all `built()` batches so driving never piles multi-millisecond inline RT
    // builds onto one frame. Pause cleanly when VRAM/commit pressure disables new OMM bakes so
    // queued static BLASes stay in the queue until pressure recovers.
    let static_cap = super::omm::remaining_static_upgrades_this_frame();
    if static_cap == 0
        || !super::omm::has_frame_bake_room()
        || (policy.omm_enabled && !policy.allow_new_omm_bakes)
    {
        return out;
    }

    let mut deferred_for_next_frame = Vec::new();
    for blas_name in super::omm::pop_static_upgrade_batch(static_cap) {
        let alive_plain = map_read().as_ref().is_some_and(|r| {
            r.get(&blas_name)
                .is_some_and(|s| !s.is_top && !s.takes_updates && s.omm.is_none())
        });
        if !alive_plain {
            continue;
        }
        let seed_clone = {
            let guard = STATIC_OMM_SEEDS.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().and_then(|m| {
                m.get(&blas_name).map(|s| StaticOmmSeed {
                    flags: s.flags,
                    host_geometries: s.host_geometries.clone(),
                    title_ib_vb: s.title_ib_vb.clone(),
                    packed_streams: s.packed_streams.clone(),
                    quantised_streams: s.quantised_streams.clone(),
                    placed_transforms: s.placed_transforms.clone(),
                    vault_key: s.vault_key,
                    shadows: s.shadows.clone(),
                })
            })
        };
        let Some(seed) = seed_clone else { continue };
        let (entries, force_opaque, bake_reqs, mat_sig, uses_omm) = super::omm::plan_blas_omm(
            0,
            blas_name,
            &seed.host_geometries,
            &seed.title_ib_vb,
            true,
            policy,
        );
        let has_work = uses_omm || force_opaque.iter().any(|&f| f) || !bake_reqs.is_empty();
        if !has_work {
            if !super::omm::has_frame_bake_room() {
                deferred_for_next_frame.push(blas_name);
            }
            continue;
        }
        super::omm::consume_static_upgrade_this_frame();
        let mut job = Job::new(
            blas_name,
            false,
            seed.flags & !PERFORM_UPDATE,
            seed.host_geometries.len() as u32,
        );
        job.host_geometries = seed.host_geometries;
        job.title_ib_vb = seed.title_ib_vb;
        job.packed_streams = seed.packed_streams;
        job.quantised_streams = seed.quantised_streams;
        job.placed_transforms = seed.placed_transforms;
        job.vault_key = seed.vault_key;
        job.source_shadows = seed.shadows;
        job.omm_entries = entries;
        job.omm_force_opaque = force_opaque;
        job.omm_bake_reqs = bake_reqs;
        job.omm_material_sig = mat_sig;
        job.omm_uses_triangles = uses_omm;
        job.omm_deferred_rebuild = true;
        job.omm_static_upgrade = true;
        job.orig_non_opaque_mask = compute_non_opaque_mask(&job.host_geometries);
        apply_force_opaque_flags(&mut job);
        if !job.omm_uses_triangles && !job.omm_bake_reqs.iter().any(|r| !r.classify_only) {
            size_job(setup, &mut job);
        }
        out.push(job);
    }
    for blas_name in deferred_for_next_frame {
        super::omm::requeue_static_upgrade(blas_name);
    }

    out
}

/// Resolves `(required_bytes, diagnostic_label)` for a title-allocated build call.
///
/// Crucially, when `PERFORM_UPDATE` was cleared (e.g. OMM revert or async summary decision
/// transition), `updating` is `false` and the build MUST size for `full_bytes` as `"a build"`
/// instead of passing the stale standing slab size as `"an update"`.
fn resolve_build_need(
    updating: bool,
    standing_bytes: Option<u64>,
    full_bytes: u64,
) -> (u64, &'static str) {
    match (updating, standing_bytes) {
        (true, Some(bytes)) => (bytes, "an update"),
        (true, None) => (full_bytes, "an update with no structure, a full build"),
        (false, _) => (full_bytes, "a build"),
    }
}

/// Build descriptions one call is read for at most.
const MOST_PER_CALL: u32 = 4096;
const BUILD_DESC_BYTES: usize = 80;
const REHYDRATE_DESC_BYTES: u64 = 48;

/// Replaces `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`. Each structure
/// is built at its destination inside its block, when its host size fits the range the title
/// gave it ([`placed`]), with the slice of the title's scratch the call gave it
/// ([`title_scratch`]).
pub(crate) fn built(title_list: usize, entries: u32, batch: *const u8) {
    let Some(setup) = ready() else { return };
    crate::inquisitor_bridge::ensure_thread_registered(
        pegasus_core::inquisitor::ThreadRole::RtWorker,
    );
    let _inq_rt_timer = crate::inquisitor_bridge::RtBuildTimer::start();
    Counted::BuildCalls.note();
    let n = entries.min(MOST_PER_CALL) as usize;
    if n == 0 {
        return;
    }
    // The whole batch in one read where it can be had.
    let mut rows = vec![[0u8; BUILD_DESC_BYTES]; n];
    // SAFETY: the rows are plain bytes, `n * BUILD_DESC_BYTES` of them.
    let whole = title_into(batch as u64, unsafe {
        std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast::<u8>(), n * BUILD_DESC_BYTES)
    });
    let row_at = |i: usize| batch as u64 + (i * BUILD_DESC_BYTES) as u64;
    let superbatch_on = crate::perf_flags::opt_fg_rt_superbatch();
    let has_tlas_in_batch = (0..n).any(|i| {
        let kind = if whole {
            Some(le32(&rows[i], 8))
        } else {
            title::<u32>(row_at(i) + 8)
        };
        kind == Some(0)
    });
    let _inq_rt_span = pegasus_core::inquisitor::span(
        if has_tlas_in_batch {
            pegasus_core::inquisitor::SpanKind::RtTlasBuild
        } else {
            pegasus_core::inquisitor::SpanKind::RtBlasBuild
        },
        if has_tlas_in_batch {
            "rt::built_tlas"
        } else {
            "rt::built_blas"
        },
        n as u64,
    );
    if superbatch_on && crate::list::has_pending_blas(title_list as crate::object::This) {
        let mut incoming_has_top = false;
        let mut incoming_all_top = true;
        let mut incoming_dests = Vec::with_capacity(n);
        for (i, row) in rows.iter().enumerate() {
            let at = row_at(i);
            let dest = if whole {
                Some(le64(row, 0))
            } else {
                title::<u64>(at)
            };
            if let Some(d) = dest.filter(|&d| d != 0) {
                incoming_dests.push(d);
            }
            let kind = if whole {
                Some(le32(row, 8))
            } else {
                title::<u32>(at + 8)
            };
            // `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL == 0`.
            if kind == Some(0) {
                incoming_has_top = true;
            } else {
                incoming_all_top = false;
            }
        }
        super::superbatch::flush_before_built_if_needed(
            title_list,
            incoming_has_top,
            incoming_all_top,
            &incoming_dests,
        );
    }
    let phase78_opt = super::phase78_opt_enabled();
    // Each description's scratch address (+0x28); a build's slice runs to the next one's.
    let scratches: Vec<u64> = (0..n)
        .map(|i| {
            if whole {
                le64(&rows[i], 0x28)
            } else {
                title::<u64>(row_at(i) + 0x28).unwrap_or(0)
            }
        })
        .collect();
    let next_scratches = if phase78_opt {
        Some(compute_next_scratches(&scratches))
    } else {
        None
    };

    // Snapshot standing `RECORDS` metadata for all destinations in ONE shared read lock
    // instead of acquiring `RECORDS.read()` twice per entry inside the loop. For in-place
    // non-slab `PERFORM_UPDATE` BLASes, also capture `(buffer, mapping)` so steady-state
    // refits bypass `try_place` (`bvh::in_arena` + `bvh::handed_out` + `BLOCKS` + `SPARSE`).
    let mut batched_standing: Vec<Option<StandingBatchEntry>> = if phase78_opt {
        let mut dest_and_flags: Vec<(u64, bool)> = Vec::with_capacity(n);
        for (i, row) in rows.iter().enumerate() {
            let at = row_at(i);
            let dest = if whole {
                le64(row, 0)
            } else {
                title::<u64>(at).unwrap_or(0)
            };
            let raw_flags = if dest != 0 {
                if whole {
                    le32(row, 12)
                } else {
                    title::<u32>(at + 12).unwrap_or(0)
                }
            } else {
                0
            };
            dest_and_flags.push((dest, (raw_flags & PERFORM_UPDATE) != 0));
        }
        let guard = map_read();
        let records = guard.as_ref();
        dest_and_flags
            .into_iter()
            .map(|(dest, wants_update)| {
                if dest == 0 {
                    return None;
                }
                let s = records?.get(&dest)?;
                let capture_inplace =
                    wants_update && !s.is_top && s.takes_updates && s.slab_range.is_none();
                Some(StandingBatchEntry {
                    bytes: s.bytes,
                    address: s.address,
                    is_top: s.is_top,
                    takes_updates: s.takes_updates,
                    has_slab: s.slab_range.is_some(),
                    omm: (!s.is_top && s.takes_updates)
                        .then(|| s.omm.clone())
                        .flatten(),
                    buffer: capture_inplace.then(|| s.buffer.clone()),
                    mapping: capture_inplace.then(|| s.mapping.clone()).flatten(),
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    let policy = super::omm::active_policy();
    let allow_bakes = setup.omm_baker.is_some();
    let mut tasks = Vec::with_capacity(n + 8);
    let mut title_scratch_spans: Vec<(u64, u64)> = Vec::new();
    let mut host_scratch_spans: Vec<(u64, u64)> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let at = row_at(i);
        let dest = if whole {
            Some(le64(row, 0))
        } else {
            title::<u64>(at)
        };
        let Some(dest) = dest.filter(|&d| d != 0) else {
            continue;
        };
        let posts = if whole {
            post_asks_from(le32(row, 0x30), le64(row, 0x38))
        } else {
            post_asks(at)
        };
        let inputs = if whole {
            parse_header(&row[8..32])
        } else {
            header(at + 8)
        };
        let Some(mut task) = job_from(dest, inputs, !phase78_opt) else {
            continue;
        };
        task.size_asks = posts;
        task.orig_non_opaque_mask = compute_non_opaque_mask(&task.host_geometries);

        // Priority #1: Dynamic wind-animated foliage (`0x0b` initial build -> reused across all
        // `0x2b` refits with zero per-frame OMM rebaking) + Tier-0 `FORCE_OPAQUE`.
        // Strictly gated to `is_foliage_majority` (>= 50% non-opaque triangles) so hero characters,
        // NPCs (body hair / beard / groom shells), vehicles, and buildings are NEVER OMM-baked.
        let mut slab_backed = false;
        let dynamic_foliage_ok = super::vault::is_foliage_majority(&task.host_geometries);
        let mut batched_entry = if phase78_opt {
            batched_standing[i].take()
        } else {
            None
        };
        let standing_info = if !task.top && task.updating() {
            if phase78_opt {
                batched_entry
                    .as_ref()
                    .filter(|s| s.is_top == task.top && s.takes_updates)
                    .map(|s| (s.bytes, s.has_slab, s.omm.clone()))
            } else {
                map_read()
                    .as_ref()
                    .and_then(|r| r.get(&dest))
                    .filter(|s| s.is_top == task.top && s.takes_updates)
                    .map(|s| (s.bytes, s.slab_range.is_some(), s.omm.clone()))
            }
        } else {
            None
        };
        let standing_has_slab = standing_info
            .as_ref()
            .is_some_and(|&(_, has_slab, _)| has_slab);
        if !task.top && (policy.omm_enabled || policy.force_opaque_enabled) && allow_bakes {
            let standing_omm = standing_info.as_ref().and_then(|(_, _, o)| o.clone());

            if task.updating() {
                if let Some(bundle) = standing_omm {
                    let needs_revert = !dynamic_foliage_ok || super::omm::needs_plain_revert(dest);
                    if needs_revert {
                        // Clean 1-time revert to plain non-OMM on multi-material / shadow conflict.
                        task.flags &= !PERFORM_UPDATE;
                        super::omm::note_plain_revert();
                    } else if bundle.check_decision_transition() {
                        // Async GPU summary landed (e.g. promoted to Tier-0 FORCE_OPAQUE or pruned):
                        // do a 1-time full rebuild with the updated optimal flags!
                        task.flags &= !PERFORM_UPDATE;
                        let (entries, force_opaque, _, mat_sig, uses_omm) =
                            super::omm::plan_blas_omm(
                                0,
                                dest,
                                &task.host_geometries,
                                &task.title_ib_vb,
                                false,
                                policy,
                            );
                        task.omm_entries = entries;
                        task.omm_force_opaque = force_opaque;
                        task.omm_material_sig = mat_sig;
                        task.omm_uses_triangles = uses_omm;
                        apply_force_opaque_flags(&mut task);
                        slab_backed = uses_omm;
                    } else if bundle.entries.len() == task.host_geometries.len() {
                        // Steady-state `0x2b` wind-foliage refit: reuse identical OMM linkage,
                        // cached prebuild sizes, and `Arc<OmmBundle>` with ZERO OMM rebaking,
                        // ZERO driver prebuild queries, and ZERO heap cloning!
                        let reused = bundle
                            .entries
                            .iter()
                            .filter(|e| e.as_ref().is_some_and(|x| x.has_live_omm()))
                            .count() as u64;
                        task.omm_entries = bundle.entries.clone();
                        task.omm_force_opaque = bundle.force_opaque.clone();
                        task.omm_material_sig = bundle.material_sig;
                        task.omm_uses_triangles = bundle.uses_omm_triangles;
                        task.omm_reused_count = reused;
                        apply_force_opaque_flags(&mut task);
                        slab_backed = bundle.uses_omm_triangles;
                        if slab_backed && bundle.cached_result_bytes > 0 {
                            task.sizes.ResultDataMaxSizeInBytes = bundle.cached_result_bytes;
                            task.sizes.ScratchDataSizeInBytes = bundle.cached_scratch_bytes;
                            task.sizes.UpdateScratchDataSizeInBytes = bundle.cached_update_scratch;
                            task.omm_sizes_cached = true;
                        }
                        task.omm_reused_bundle = Some(bundle);
                    }
                } else if dynamic_foliage_ok {
                    // Track refit maturity under the read lock; only stable wind-foliage BLASes
                    // surviving `DYNAMIC_MATURITY_REFITS` qualify for a 1-time OMM upgrade, and
                    // upgrades are globally rate-limited per frame across all `built()` calls.
                    let _ = super::omm::note_dynamic_refit(dest);
                    if super::omm::can_take_dynamic_upgrade_this_frame()
                        && super::omm::has_frame_bake_room()
                        && (!policy.omm_enabled || policy.allow_new_omm_bakes)
                        && task.orig_non_opaque_mask != 0
                        && super::omm::has_pending_dynamic_upgrade(dest)
                    {
                        let (entries, force_opaque, bake_reqs, mat_sig, uses_omm) =
                            super::omm::plan_blas_omm(
                                0,
                                dest,
                                &task.host_geometries,
                                &task.title_ib_vb,
                                true,
                                policy,
                            );
                        let pending_omm_bake = bake_reqs.iter().any(|r| !r.classify_only);
                        let has_work =
                            uses_omm || force_opaque.iter().any(|&f| f) || !bake_reqs.is_empty();
                        if has_work {
                            super::omm::mark_dynamic_upgrade_tried(dest);
                            super::omm::consume_dynamic_upgrade_this_frame();
                            task.flags &= !PERFORM_UPDATE;
                            task.omm_entries = entries;
                            task.omm_force_opaque = force_opaque;
                            task.omm_bake_reqs = bake_reqs;
                            task.omm_material_sig = mat_sig;
                            task.omm_uses_triangles = uses_omm;
                            task.omm_dynamic_upgrade = true;
                            apply_force_opaque_flags(&mut task);
                            slab_backed = uses_omm || pending_omm_bake;
                        } else if super::omm::has_frame_bake_room() {
                            // Only retire the retry when not deferred by per-frame bake budget.
                            super::omm::mark_dynamic_upgrade_tried(dest);
                        }
                    }
                }
            } else if dynamic_foliage_ok {
                // Initial `0x0b` wind-foliage build: reuse cached OMM / `FORCE_OPAQUE` decisions
                // at zero GPU cost, deferring new GPU OMM bakes until the dynamic BLAS proves
                // maturity across `DYNAMIC_MATURITY_REFITS` refits so transient foliage never
                // thrashes the OMM cache.
                let (entries, force_opaque, bake_reqs, mat_sig, uses_omm) =
                    super::omm::plan_blas_omm(
                        0,
                        dest,
                        &task.host_geometries,
                        &task.title_ib_vb,
                        false,
                        policy,
                    );
                let pending_omm_bake = bake_reqs.iter().any(|r| !r.classify_only);
                task.omm_entries = entries;
                task.omm_force_opaque = force_opaque;
                task.omm_bake_reqs = bake_reqs;
                task.omm_material_sig = mat_sig;
                task.omm_uses_triangles = uses_omm;
                apply_force_opaque_flags(&mut task);
                slab_backed = uses_omm || pending_omm_bake;
            }
        }

        // Preserve slab backing for in-place `PERFORM_UPDATE` on a BLAS already hosted in a slab
        // (for example, after an oversized compaction copy or OMM build) so the update stays in
        // place at `standing.address` instead of targeting the smaller title arena slice.
        if !task.top && task.updating() && standing_has_slab {
            slab_backed = true;
        }

        if slab_backed {
            // OMM and oversized-fallback BLASes live in 256 B-aligned `SlabLease` + persistent
            // `ScratchRing` (`RECORDS` + `INSTANCES_HASH` remap `target_name -> address`).
            // Skip redundant prebuild queries here: cached refits carry `task.sizes`, and
            // uncached builds query exact prebuild sizes inside `record_jobs_on`.
            tasks.push(task);
            continue;
        }
        // Phase 4A `bvh_empty_scene`: on `non-empty -> empty` TLAS transition, clear
        // `PERFORM_UPDATE` so D3D12 executes a full 0-instance TLAS build immediately and
        // releases stale BLAS GPU VAs before occlusion-proxy shaders can wild-read them.
        if task.top
            && matches!(
                super::empty_scene::on_tlas_build(dest, task.count),
                super::empty_scene::EmptySceneAction::ForceZeroInstanceBuild { .. }
            )
        {
            task.flags &= !PERFORM_UPDATE;
        }
        size_job(setup, &mut task);
        // An update writes where its source stands and needs the source's bytes (D3D12: the
        // output of an update needs the same memory as its input), not a full build's: the
        // title updates a compacted structure in the range it allocated at the compacted size.
        // An update whose `PERFORM_UPDATE` was cleared (revert/transition) or with nothing to
        // update becomes a full build and needs a full build's bytes.
        let full = task.sizes.ResultDataMaxSizeInBytes;
        let source_bytes = if !task.updating() {
            None
        } else if !task.top {
            standing_info.map(|(bytes, _, _)| bytes)
        } else if phase78_opt {
            batched_entry
                .as_ref()
                .filter(|s| s.is_top == task.top && s.takes_updates)
                .map(|s| s.bytes)
        } else {
            map_read()
                .as_ref()
                .and_then(|r| r.get(&dest))
                .filter(|s| s.is_top == task.top && s.takes_updates)
                .map(|s| s.bytes)
        };
        let (need, what) = resolve_build_need(task.updating(), source_bytes, full);
        if task.top {
            let Some((block, mapping)) = placed(dest, need, what) else {
                continue;
            };
            let scratch = match &next_scratches {
                Some(ns) => title_scratch_with_next(dest, scratches[i], ns[i]),
                None => title_scratch(dest, scratches[i], &scratches),
            };
            let Some(scratch) = scratch else {
                continue;
            };
            if superbatch_on || crate::perf_flags::opt_async_rt() {
                let est = task.scratch_estimate();
                let title_lo = scratches[i];
                title_scratch_spans.push((title_lo, title_lo.saturating_add(est)));
                if superbatch_on {
                    let host_lo = scratch.0;
                    host_scratch_spans.push((host_lo, host_lo.saturating_add(est)));
                }
            }
            task.host_block = Some(block);
            task.mapping = mapping.map(|m| (m, need));
            task.scratch_slice = Some(scratch);
        } else {
            let placement = if phase78_opt
                && let Some(entry) = batched_entry.take()
                && can_reuse_standing_update_placement(
                    task.updating(),
                    task.top,
                    dest,
                    need,
                    entry.address,
                    entry.is_top,
                    entry.takes_updates,
                    entry.has_slab,
                    entry.bytes,
                    entry.buffer.is_some(),
                ) {
                Placement::InBlock(entry.buffer.expect("checked is_some"), entry.mapping)
            } else {
                try_place(dest, need)
            };
            match placement {
                Placement::InBlock(block, mapping) => {
                    let scratch = match &next_scratches {
                        Some(ns) => title_scratch_with_next(dest, scratches[i], ns[i]),
                        None => title_scratch(dest, scratches[i], &scratches),
                    };
                    let Some(scratch) = scratch else {
                        continue;
                    };
                    if superbatch_on || crate::perf_flags::opt_async_rt() {
                        let est = task.scratch_estimate();
                        let title_lo = scratches[i];
                        title_scratch_spans.push((title_lo, title_lo.saturating_add(est)));
                        if superbatch_on {
                            let host_lo = scratch.0;
                            host_scratch_spans.push((host_lo, host_lo.saturating_add(est)));
                        }
                    }
                    task.host_block = Some(block);
                    task.mapping = mapping.map(|m| (m, need));
                    task.scratch_slice = Some(scratch);
                }
                Placement::Oversized {
                    given,
                    allow_slab: true,
                } => {
                    // Valid title range was smaller than the host BLAS (e.g. full rebuild into a
                    // compacted arena slot after revert/transition or post-update growth). Route
                    // safely into a `SlabLease` + `ScratchRing` so RT geometry is never dropped.
                    note_oversized_slab_fallback(dest, need, given, what);
                }
                Placement::Oversized {
                    allow_slab: false, ..
                } => {
                    let _ = placed(dest, need, what);
                    continue;
                }
                Placement::Unavailable { counted } => {
                    refuse_placement(dest, (!counted).then_some(Counted::Unplaced));
                    continue;
                }
            }
        }
        tasks.push(task);
    }
    let refreshes = take_to_refresh();
    let scratch_refreshes = take_to_refresh_scratch();
    if superbatch_on {
        if tasks.is_empty() {
            if !crate::list::has_pending_blas(title_list as crate::object::This) {
                let deferred = take_deferred_omm_jobs(setup);
                if !deferred.is_empty() {
                    record_batch(
                        title_list,
                        deferred,
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        false,
                        0,
                    );
                }
            }
            return;
        }
        let ring_max = setup
            .omm_scratch_ring
            .as_ref()
            .map_or(super::superbatch::FALLBACK_MAX_BATCH_SCRATCH_BYTES, |r| {
                r.max_single_alloc
            });
        let async_path_eligible = crate::perf_flags::opt_async_rt()
            && !crate::pix::capturing()
            && crate::pegasus_async::available()
            && !tasks.iter().any(|t| !t.omm_bake_reqs.is_empty());
        let max_scratch = super::superbatch::batch_scratch_cap_for_vram(
            crate::resident::last_dedicated_vram(),
            async_path_eligible,
            ring_max,
        );
        if tasks.iter().all(|t| !t.top) {
            match super::superbatch::try_queue_bottom_call(
                title_list,
                tasks,
                refreshes,
                scratch_refreshes,
                title_scratch_spans.clone(),
                host_scratch_spans,
                max_scratch,
            ) {
                Ok(()) => return,
                Err((tasks, refreshes, scratch_refreshes)) => {
                    record_with_deferred_omm(
                        setup,
                        title_list,
                        tasks,
                        refreshes,
                        scratch_refreshes,
                        title_scratch_spans,
                        0,
                    );
                    return;
                }
            }
        }
        if tasks.iter().all(|t| t.top) {
            // Never defer first-time TLAS builds or 0-instance empty-scene transitions inside
            // superbatch so `RECORDS`, view-heap slots, and 0-instance TLAS clears publish immediately.
            let has_empty_tlas = tasks.iter().any(|t| t.count == 0);
            let all_known_tops = !has_empty_tlas
                && map_read().as_ref().is_some_and(|records| {
                    tasks
                        .iter()
                        .all(|t| records.get(&t.target_name).is_some_and(|e| e.is_top))
                });
            if !all_known_tops {
                super::superbatch::flush_pending_blas(
                    title_list,
                    super::superbatch::SuperBatchFlushReason::Tlas,
                );
                record_with_deferred_omm(
                    setup,
                    title_list,
                    tasks,
                    refreshes,
                    scratch_refreshes,
                    title_scratch_spans,
                    0,
                );
                return;
            }
            match super::superbatch::try_queue_top_call(
                title_list,
                tasks,
                refreshes,
                scratch_refreshes,
                title_scratch_spans.clone(),
                host_scratch_spans,
                max_scratch,
            ) {
                Ok(()) => return,
                Err((tasks, refreshes, scratch_refreshes)) => {
                    record_with_deferred_omm(
                        setup,
                        title_list,
                        tasks,
                        refreshes,
                        scratch_refreshes,
                        title_scratch_spans,
                        0,
                    );
                    return;
                }
            }
        }
        // Mixed BLAS+TLAS call: flush any pending wave first so ordering is strictly preserved.
        super::superbatch::flush_pending_blas(
            title_list,
            super::superbatch::SuperBatchFlushReason::Tlas,
        );
        record_with_deferred_omm(
            setup,
            title_list,
            tasks,
            refreshes,
            scratch_refreshes,
            title_scratch_spans,
            0,
        );
        return;
    }
    record_with_deferred_omm(
        setup,
        title_list,
        tasks,
        refreshes,
        scratch_refreshes,
        title_scratch_spans,
        0,
    );
}

/// Records a `built()` batch plus up to 4 deferred static `0x14` OMM upgrades/reverts without
/// risking a duplicate `target_name` inside the same parallel wave or poisoning hardware async
/// compute offload of a fused super-batch / TLAS wave with direct-only OMM bake dispatches.
#[allow(clippy::too_many_arguments)]
fn record_with_deferred_omm(
    setup: &Setup,
    title_list: usize,
    mut tasks: Vec<Job>,
    refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    scratch_refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    title_scratch_spans: Vec<(u64, u64)>,
    absorbed_barriers: u32,
) {
    let deferred = take_deferred_omm_jobs(setup);
    let async_on = crate::perf_flags::opt_async_rt()
        && !crate::pix::capturing()
        && crate::pegasus_async::available();
    let mut deferred_inline_omm = Vec::new();
    let mut followup = Vec::new();
    for job in deferred {
        if async_on && !job.omm_bake_reqs.is_empty() {
            // Keep direct-only OMM GPU bakes on their own inline batch BEFORE splitting to
            // async compute so a 1-4 BLAS static upgrade never forces a 320-BLAS super-batch
            // or TLAS wave inline onto `MAIN`.
            deferred_inline_omm.push(job);
        } else if tasks.iter().any(|t| t.target_name == job.target_name) {
            followup.push(job);
        } else {
            tasks.push(job);
        }
    }
    if !deferred_inline_omm.is_empty() {
        record_batch(
            title_list,
            deferred_inline_omm,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            false,
            0,
        );
    }
    record_batch(
        title_list,
        tasks,
        refreshes,
        scratch_refreshes,
        title_scratch_spans,
        false,
        absorbed_barriers,
    );
    if !followup.is_empty() {
        record_batch(
            title_list,
            followup,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            false,
            0,
        );
    }
}

/// Flushes a finalized [`super::superbatch::PendingBlasBatch`] onto `title_list`.
pub(super) fn flush_batch_jobs(title_list: usize, batch: super::superbatch::PendingBlasBatch) {
    let Some(setup) = made() else { return };
    record_with_deferred_omm(
        setup,
        title_list,
        batch.tasks,
        batch.refreshes,
        batch.scratch_refreshes,
        batch.title_scratch_spans,
        batch.absorbed_scratch_barriers,
    );
}

/// Snapshot of a standing `RECORDS` entry captured in one batched `map_read()` pass per `built()` call.
struct StandingBatchEntry {
    bytes: u64,
    address: u64,
    is_top: bool,
    takes_updates: bool,
    has_slab: bool,
    omm: Option<Arc<super::omm::OmmBundle>>,
    buffer: Option<ID3D12Resource>,
    mapping: Option<Arc<ChunkHold>>,
}

/// Pure predicate gating the in-place `PERFORM_UPDATE` placement fast path in [`built`].
///
/// Safe because `xmem_free_bvh -> rt::freed()` immediately removes freed ranges from `RECORDS`,
/// so a standing non-slab record at `dest` with `need <= standing.bytes` is guaranteed to still
/// have its backing arena `ID3D12Resource` and `ChunkHold` mapped for `[dest, dest + need)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn can_reuse_standing_update_placement(
    task_updating: bool,
    task_top: bool,
    dest: u64,
    need: u64,
    standing_address: u64,
    standing_is_top: bool,
    standing_takes_updates: bool,
    standing_has_slab: bool,
    standing_bytes: u64,
    has_buffer: bool,
) -> bool {
    task_updating
        && !task_top
        && !standing_is_top
        && standing_takes_updates
        && !standing_has_slab
        && standing_address == dest
        && need <= standing_bytes
        && has_buffer
}

/// Computes, for each `scratch_at` in `scratches`, the smallest `other > scratch_at` in
/// `scratches` (`None` if none exists).
///
/// Uses an `O(n)` single pass for the 99.9% RAGE case where non-zero scratch addresses step
/// monotonically upward, falling back to an `O(n log n)` sorted search for unsorted batches —
/// matching `scratches.iter().copied().filter(|&o| o > s).reduce(u64::min)` bit-for-bit.
fn compute_next_scratches(scratches: &[u64]) -> Vec<Option<u64>> {
    let n = scratches.len();
    let mut out = vec![None; n];
    if n <= 1 {
        return out;
    }
    let mut strictly_increasing = true;
    let mut prev = 0u64;
    for &s in scratches {
        if s == 0 {
            continue;
        }
        if prev != 0 && s <= prev {
            strictly_increasing = false;
            break;
        }
        prev = s;
    }
    if strictly_increasing {
        let mut next_nz: Option<u64> = None;
        for i in (0..n).rev() {
            let s = scratches[i];
            if s != 0 {
                out[i] = next_nz;
                next_nz = Some(s);
            }
        }
        return out;
    }
    let mut sorted: Vec<u64> = scratches.iter().copied().filter(|&s| s != 0).collect();
    sorted.sort_unstable();
    sorted.dedup();
    for (i, &s) in scratches.iter().enumerate() {
        if s != 0 {
            let pos = sorted.partition_point(|&x| x <= s);
            out[i] = sorted.get(pos).copied();
        }
    }
    out
}

/// The slice of the title's scratch buffer given to the build at `dest`: address `at` there
/// (`rt_BuildBvhBatch_dup` hands each build of a batch the next 256-byte aligned slice, of the
/// size its prebuild returned, the host's) as the host address of the buffer's card copy, and
/// the bytes up to the next build's slice of the same call (`all`) or the buffer's end. The
/// title's buffer is memory the card owns (`gbuf_new_rw_transient`), whose copy is a card
/// buffer with unordered access nothing copies in or out (`crate::shadow`), kept by the list;
/// the title puts a UAV barrier between batches that reuse it, as on the console.
///
/// Refused (counted, the record at `dest` ends) when the description names no scratch, the
/// address is not in memory the card owns, or the host address is not on 256 bytes.
fn title_scratch(name: u64, scratch_at: u64, call_scratches: &[u64]) -> Option<(u64, u64)> {
    let next = call_scratches
        .iter()
        .copied()
        .filter(|&other| other > scratch_at)
        .reduce(u64::min);
    title_scratch_with_next(name, scratch_at, next)
}

fn title_scratch_with_next(name: u64, scratch_at: u64, next: Option<u64>) -> Option<(u64, u64)> {
    let refuse = |reason: Counted| {
        reason.note();
        super::records::forget(name);
        None
    };
    if scratch_at == 0 {
        return refuse(Counted::ScratchNone);
    }
    let Some(owned_copy) = crate::shadow::find(scratch_at, 1).filter(|c| c.owned()) else {
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                address = format_args!("{scratch_at:#x}"),
                "host ray tracing: refused a build whose scratch lies outside memory the card owns"
            );
        });
        return refuse(Counted::ScratchNotOwned);
    };
    let to_end = owned_copy.left(scratch_at);
    let bytes = next.map_or(to_end, |next| (next - scratch_at).min(to_end));
    let host_address = owned_copy.gpu(scratch_at);
    // D3D12 wants a build's scratch on 256 bytes; the title's slices are (its cursor steps by
    // 256 from the buffer's start), so the host's are when the owned_copy starts where the buffer does.
    if host_address % 256 != 0 {
        return refuse(Counted::ScratchUnaligned);
    }
    TO_REFRESH_SCRATCH.with(|pending| pending.borrow_mut().push((owned_copy, scratch_at, bytes)));
    Some((host_address, bytes))
}

/// Replaces `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs, cpu)`: full
/// builds from the descriptions' inputs (the dehydrated bytes are never read; diagnostics builds
/// compare their leaves' opaque bits with the geometries').
pub(crate) fn rehydrated(title_list: usize, entries_n: u32, batch: *const u8, headers: *const u64) {
    let Some(setup) = ready() else { return };
    if crate::list::has_pending_blas(title_list as crate::object::This) {
        super::superbatch::flush_pending_blas(
            title_list,
            super::superbatch::SuperBatchFlushReason::RtOther,
        );
    }
    Counted::RehydrateCalls.note();
    // (entry, description address, destination)
    let entries: Vec<(u64, u64, u64)> = (0..u64::from(entries_n.min(MOST_PER_CALL)))
        .filter_map(|entry| {
            let at = batch as u64 + entry * REHYDRATE_DESC_BYTES;
            title::<u64>(at)
                .filter(|&d| d != 0)
                .map(|dest| (entry, at, dest))
        })
        .collect();
    // The title rehydrates a blob again while its resource stays loaded (or names one whose
    // memory was not seen taken back).
    let over = map_read().as_ref().map_or(0, |r| {
        entries
            .iter()
            .filter(|(_, _, dest)| r.contains_key(dest))
            .count()
    });
    Counted::RehydrateOver.note_n(over as u64);
    let mut tasks = Vec::new();
    let mut reclaim_spans: Vec<(usize, usize)> = Vec::new();
    let mut vault_hits: Vec<(u64, super::vault::VaultKey, super::vault::ParkedBlas)> = Vec::new();
    let vault_on = crate::perf_flags::opt_rt_blas_vault();
    let compact_on = super::blas_compact::is_enabled();
    let omm_policy = super::omm::active_policy();
    let omm_allow_bakes = setup.omm_baker.is_some();
    for (entry, at, dest) in entries {
        super::static_index_cache::retire(dest);
        let Some(mut task) = job_from(dest, header(at + 8), true) else {
            continue;
        };
        task.flags &= !PERFORM_UPDATE;
        let hdr_and_span = dehydrated_header_and_span(at, headers as u64, entry);
        let dehydrated_hdr = hdr_and_span.map(|(h, _)| h);

        // Attempt O(1) persistent compacted GDDR7 BLAS Vault hit for immutable static BLASes.
        let mut hit = false;
        if vault_on && !task.top && (task.flags & ALLOW_UPDATE) == 0 {
            let canonical_flags = task.flags & !(PERFORM_UPDATE | ALLOW_COMPACTION);
            let transforms: Vec<(usize, [u32; 12])> = task
                .placed_transforms
                .iter()
                .map(|t| (t.geometry, t.rows))
                .collect();
            if let Some(key) = super::vault::compute_blas_key(
                canonical_flags,
                &task.host_geometries,
                &task.geom_keys,
                &transforms,
                dehydrated_hdr,
            ) {
                if let Some(parked) = super::vault::take(&key) {
                    vault_hits.push((dest, key, parked));
                    hit = true;
                } else {
                    task.vault_key = Some(key);
                }
            }
        }
        // Enable clean-room static BLAS compaction across ALL GPU tiers (including 8 GB GPUs
        // where BlasVault is inactive) for every static `!ALLOW_UPDATE` rehydrated BLAS.
        if !hit && !task.top && (task.flags & ALLOW_UPDATE) == 0 && compact_on {
            task.flags |= ALLOW_COMPACTION;
        }

        if crate::perf_flags::opt_uma_reclaim()
            && let Some((_, Some(span))) = hdr_and_span
        {
            reclaim_spans.push(span);
        }
        if hit {
            continue;
        }

        task.orig_non_opaque_mask = compute_non_opaque_mask(&task.host_geometries);
        // Priority #2: Static rehydrated `0x14` BLAS OMM / Tier-0 `FORCE_OPAQUE`.
        // If material metadata is already known (primary hooks / prior TLAS), upgrade immediately;
        // otherwise stash a lightweight seed so `observe_tlas` upgrades it once TLAS confirms
        // unique material + resident mip >= 64.
        if !task.top
            && (omm_policy.omm_enabled || omm_policy.force_opaque_enabled)
            && omm_allow_bakes
        {
            let allow_new_now = (!omm_policy.omm_enabled || omm_policy.allow_new_omm_bakes)
                && super::omm::has_frame_bake_room();
            let (entries, force_opaque, bake_reqs, mat_sig, uses_omm) = super::omm::plan_blas_omm(
                0,
                dest,
                &task.host_geometries,
                &task.title_ib_vb,
                allow_new_now,
                omm_policy,
            );
            let has_omm_now = uses_omm || force_opaque.iter().any(|&f| f) || !bake_reqs.is_empty();
            if has_omm_now {
                task.omm_entries = entries;
                task.omm_force_opaque = force_opaque;
                task.omm_bake_reqs = bake_reqs;
                task.omm_material_sig = mat_sig;
                task.omm_uses_triangles = uses_omm;
                apply_force_opaque_flags(&mut task);
            }
            // Keep seed so either deferred upgrade OR multi-material plain revert can rebuild cleanly.
            stash_static_seed(&task);
        }

        if !task.omm_uses_triangles && !task.omm_bake_reqs.iter().any(|r| !r.classify_only) {
            size_job(setup, &mut task);
        }
        #[cfg(feature = "diagnostics")]
        super::hits::leaf_flags(&task, at, headers as u64, entry);
        tasks.push(task);
    }

    if !vault_hits.is_empty() {
        crate::list::with_recording(title_list as crate::object::This, |hl, _| {
            for (_, _, parked) in &vault_hits {
                hl.keep(&parked.buffer);
                hl.hold(Box::new(Arc::clone(&parked.slab_range)));
                if let Some(pos) = &parked.positions {
                    hl.hold(Box::new(Arc::clone(pos)));
                }
                if let Some(omm) = &parked.omm {
                    omm.keep_on(hl);
                }
            }
        });
        let mut guard = map();
        let records = guard.get_or_insert_with(BTreeMap::new);
        for (dest, key, parked) in vault_hits {
            let record = HostStructure {
                buffer: parked.buffer,
                address: parked.address,
                bytes: parked.bytes,
                slab_range: Some(parked.slab_range),
                mapping: None,
                is_top: false,
                takes_updates: false,
                keep: None,
                positions: parked.positions,
                bottom_copies: None,
                compaction: Compaction::default(),
                vault_key: Some(key),
                vault_compacted: parked.compacted,
                omm: parked.omm,
            };
            put(records, dest, record);
            Counted::Rehydrated.note();
        }
    }

    if tasks.is_empty() {
        TO_REFRESH.with(|pending| pending.borrow_mut().clear());
    } else {
        record(title_list, tasks, true);
    }
    if !reclaim_spans.is_empty() {
        crate::uma_reclaim::enqueue_blas_reclaim(reclaim_spans);
    }
}

/// Reads the 56-byte dehydrated Xbox BVH header and computes the post-header interior byte
/// range `[start, end)` sitting in the streaming arena so its redundant DDR5 pages can be
/// reclaimed once host RT finishes recording the rehydration build (preserving the leading
/// 4 KiB header page).
fn dehydrated_header_and_span(
    desc_at: u64,
    cpu_headers: u64,
    entry: u64,
) -> Option<([u32; 14], Option<(usize, usize)>)> {
    const LEAF_LIMIT: u32 = 16_000_000;
    const MAX_ARRAYS_OFFSET: u64 = 256 << 20;
    let dehydrated = title::<u64>(desc_at + 0x20).filter(|&a| a >= 0x10000)?;
    let header_at = if cpu_headers == 0 {
        dehydrated
    } else {
        title::<u64>(cpu_headers + 8 * entry).filter(|&a| a >= 0x10000)?
    };
    // Phase 4A `packed-bvh-facts`: serve RAGE's 3 CPU header words directly from compact
    // offline BVH facts when registered, without requiring full console BVH bytes in RAM.
    let hdr = if let Some(facts) =
        super::packed_bvh_facts::lookup_for_dehydrated(dehydrated, header_at)
    {
        facts.to_dehydrated_header14()
    } else {
        if crate::regions::touches_taken(header_at as usize, 0x38) {
            return None;
        }
        title::<[u32; 14]>(header_at)?
    };
    let leaves = hdr[3];
    let arrays = u64::from(hdr[13]);
    let span = (|| {
        if leaves == 0 || leaves > LEAF_LIMIT || arrays > MAX_ARRAYS_OFFSET {
            return None;
        }
        let last_group = u64::from((leaves - 1) / 2048);
        let last_count = u64::from(((leaves - 1) % 2048) + 1);
        let blob_len = arrays
            .checked_add(last_group.checked_mul(0x20000)?)?
            .checked_add(last_count.checked_mul(4)?)?;
        let base = usize::try_from(dehydrated).ok()?;
        let len = usize::try_from(blob_len).ok()?;
        if len <= crate::uma_reclaim::OS_PAGE
            || !crate::pager::in_arena(base, len)
            || crate::regions::touches_taken(base, len)
        {
            return None;
        }
        let start = base.checked_add(crate::uma_reclaim::OS_PAGE)?;
        let end = base.checked_add(len)?;
        (start < end).then_some((start, end))
    })();
    Some((hdr, span))
}

/// Replaces `CopyRaytracingAccelerationStructure(list, dest, source, mode)`. A copy in the
/// compacting mode of a source built with `ALLOW_COMPACTION` whose compacted size the card has
/// to_read compacts the host structure to that size; any other copy is a clone, counted by why.
/// The copy goes to its destination inside its block when it fits the title's range ([`placed`]).
pub(crate) fn copied(title_list: usize, into: u64, from_name: u64, copy_mode: u32) {
    const COMPACTING: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT.0 as u32;
    const CLONE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE.0 as u32;
    let Some(setup) = ready() else { return };
    super::static_index_cache::retire(into);
    if copy_mode == COMPACTING {
        super::static_index_cache::retire(from_name);
    }
    if crate::list::has_pending_blas(title_list as crate::object::This) {
        super::superbatch::flush_pending_blas(
            title_list,
            super::superbatch::SuperBatchFlushReason::RtOther,
        );
    }
    Counted::CopyCalls.note();
    if !matches!(copy_mode, COMPACTING | CLONE) {
        Counted::CopyOtherMode.note();
        static MODES_SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        if first_sight(&MODES_SAID, copy_mode) {
            tracing::warn!(
                copy_mode,
                "host ray tracing: a structure copy in a copy_mode other than clone or compact; made as a clone"
            );
        }
    }
    // The compacted size, read once (the card writes it), and the bytes the copy needs; the
    // records are not held over the title's arena entries inside `placed`.
    let sized = map_read()
        .as_ref()
        .and_then(|r| r.get(&from_name))
        .map(|from| {
            let shrink = match (copy_mode == COMPACTING, from.compaction.allowed) {
                (false, _) => None,
                (true, false) => {
                    Counted::CompactUnflagged.note();
                    None
                }
                (true, true) => {
                    let size = from.compaction.shrunk_size(from.bytes);
                    if size.is_none() {
                        Counted::CompactUnread.note();
                    }
                    size
                }
            };
            let has_omm = from.omm.as_ref().is_some_and(|o| o.uses_omm_triangles);
            (shrink, shrink.unwrap_or(from.bytes), has_omm, from.is_top)
        });
    let Some((shrink, bytes, from_has_omm, from_is_top)) = sized else {
        Counted::CopyWithoutSource.note();
        forget(into);
        return;
    };
    let what = if shrink.is_some() {
        "a compaction copy"
    } else {
        "a copy"
    };
    let (block, mapping, dest_gpu, dest_slab) = if !from_is_top && from_has_omm {
        // OMM BLASes always exceed plain non-OMM prebuild estimates; allocate a `SlabLease`
        // directly instead of triggering a spurious `host > range` warning in `placed`.
        let Some(lease) = SlabLease::for_structure(bytes) else {
            forget(into);
            return;
        };
        let buf = lease.resource.clone();
        let gpu = lease.gpu;
        (buf, None, gpu, Some(Arc::new(lease)))
    } else if from_is_top {
        let Some((b, m)) = placed(into, bytes, what) else {
            return;
        };
        (b, m, into, None)
    } else {
        match try_place(into, bytes) {
            Placement::InBlock(b, m) => (b, m, into, None),
            Placement::Oversized {
                given,
                allow_slab: true,
            } => {
                // Valid title destination range is smaller than the source/compacted size
                // (for example, post-update compaction growth on PC BVH). Route safely into a
                // `SlabLease` so the copied BLAS is never silently dropped.
                note_oversized_slab_fallback(into, bytes, given, what);
                let Some(lease) = SlabLease::for_structure(bytes) else {
                    forget(into);
                    return;
                };
                let buf = lease.resource.clone();
                let gpu = lease.gpu;
                (buf, None, gpu, Some(Arc::new(lease)))
            }
            Placement::Oversized {
                allow_slab: false, ..
            } => {
                let _ = placed(into, bytes, what);
                return;
            }
            Placement::Unavailable { counted } => {
                refuse_placement(into, (!counted).then_some(Counted::Unplaced));
                return;
            }
        }
    };
    let want_async = crate::perf_flags::opt_async_rt()
        && !crate::pix::capturing()
        && crate::pegasus_async::available();
    if want_async {
        crate::list::split_before_async_rt(title_list as crate::object::This);
    }
    let recorded = crate::list::with_recording(title_list as crate::object::This, |hl, state| {
        let mut guard = map();
        let records = guard.get_or_insert_with(BTreeMap::new);
        let Some(from) = records.get(&from_name) else {
            Counted::CopyWithoutSource.note();
            gone(records, into);
            return;
        };
        let (from_address, top, keep) = (from.address, from.is_top, from.keep.clone());
        let (from_buffer, from_mapping) = (from.buffer.clone(), from.mapping.clone());
        let (from_positions, bottom_copies) = (from.positions.clone(), from.bottom_copies.clone());
        let from_omm = from.omm.clone();
        let takes_updates = from.takes_updates;
        // A compacted structure takes updates as its from_name did (D3D12 keeps what an update
        // needs while ALLOW_UPDATE is set; the title updates it in place at the compacted size)
        // and is not compacted again; a clone keeps the from_name's flags and sizes.
        let compaction = if shrink.is_some() {
            Compaction::default()
        } else {
            from.compaction.clone()
        };
        if let Some(to) = shrink {
            Counted::Compacted.note();
            Counted::CompactedFromBytes.note_n(from.bytes);
            Counted::CompactedToBytes.note_n(to);
        }
        // The copy's positions: the destination's own range again where it is large enough,
        // else a new one.
        let new_positions = from_positions.as_ref().and_then(|f| {
            let reusable = records
                .get(&into)
                .filter(|s| s.is_top == top)
                .and_then(|s| s.positions.clone())
                .filter(|own| own.len >= f.len);
            reusable.or_else(|| allocate(f.len, f.triangles, f.array))
        });
        if top && from_positions.is_some() && new_positions.is_none() {
            // The pool has no room for the array, so there is no host structure.
            gone(records, into);
            return;
        }
        let how = match shrink {
            Some(_) => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
            None => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE,
        };
        let copies_positions = from_positions.as_ref().zip(new_positions.as_ref());
        let pool = &setup.copies.pool.resource;
        let pre_barriers = copy_structure_pre_barriers(
            &from_buffer,
            &block,
            copies_positions.is_some().then_some(pool),
        );

        let offloaded = want_async
            && !hl.is_compute()
            && hl.is_direct_gpu_empty()
            && hl
                .async_rt
                .with_open(|cmd, l4, zones, _| {
                    crate::cardzones::own_on(cmd, zones, "layer: ray-tracing structure copies");
                    // SAFETY: open compute command list; structures and pool live while `hl` holds them.
                    unsafe {
                        l4.ResourceBarrier(&pre_barriers);
                        l4.CopyRaytracingAccelerationStructure(dest_gpu, from_address, how);
                    }
                    if let Some((from_slice, to_slice)) = copies_positions {
                        copy_positions_on(&setup.copies, cmd, from_slice, to_slice);
                        hl.hold(Box::new([Arc::clone(from_slice), Arc::clone(to_slice)]));
                        Positions::CopiesCopied.note();
                    }
                    // SAFETY: open compute command list; the barriers name live buffers.
                    unsafe {
                        match copies_positions {
                            Some(_) => l4
                                .ResourceBarrier(&[uav_barrier_for(&block), uav_barrier_for(pool)]),
                            None => l4.ResourceBarrier(&[uav_barrier_for(&block)]),
                        }
                    }
                })
                .is_some();

        if offloaded {
            hl.async_rt.note_call(1);
        } else {
            if want_async {
                crate::pegasus_async::note_inline_fallback();
            }
            let rdna2_safe = crate::host::Host::rt_safe_enabled();
            hl.mark_reads_rt();
            let l4 = hl.d3d_list_v7();
            hl.barrier_recorded();
            hl.mark_non_pure_barrier();
            if rdna2_safe {
                // RDNA 2 errata: drain all pending title copy/UAV writes before RT structure copy.
                let full = if hl.is_compute_type() {
                    crate::barriers::FULL.for_compute()
                } else {
                    crate::barriers::FULL
                };
                crate::barriers::record_all_raw(l4, &[full], &[], &[]);
            }
            // SAFETY: an open title_list; structures and pool live while the title_list holds them.
            unsafe {
                l4.ResourceBarrier(&pre_barriers);
                l4.CopyRaytracingAccelerationStructure(dest_gpu, from_address, how);
            }
            if let Some((from_slice, to_slice)) = copies_positions {
                if rdna2_safe {
                    // RDNA 2 errata: strictly order AS copy before position copy compute dispatch.
                    // SAFETY: an open title_list.
                    unsafe { l4.ResourceBarrier(&[uav_barrier()]) };
                }
                copy_positions_on(&setup.copies, l4, from_slice, to_slice);
                hl.hold(Box::new([Arc::clone(from_slice), Arc::clone(to_slice)]));
                // The copy pass replaced the list's compute bindings.
                let () = state.compute_state_taken();
                Positions::CopiesCopied.note();
            }
            // SAFETY: an open title_list; the barriers name live buffers.
            unsafe {
                match copies_positions {
                    Some(_) => {
                        l4.ResourceBarrier(&[uav_barrier_for(&block), uav_barrier_for(pool)])
                    }
                    None => l4.ResourceBarrier(&[uav_barrier_for(&block)]),
                }
            }
        }
        hl.keep(&from_buffer);
        hl.keep(&block);
        keep_span(hl, &from_mapping);
        keep_span(hl, &mapping);
        if let Some(ref lease) = dest_slab {
            hl.hold(Box::new(Arc::clone(lease)));
        }
        if let Some(ref omm) = from_omm {
            omm.keep_on(hl);
        }
        let copied_top =
            top.then(|| (into, block.clone(), dest_gpu, mapping.clone(), keep.clone()));
        let copy = HostStructure {
            buffer: block,
            address: dest_gpu,
            bytes: dest_slab.as_ref().map_or(bytes, |l| l.len),
            slab_range: dest_slab,
            mapping,
            is_top: top,
            takes_updates,
            keep,
            positions: new_positions,
            bottom_copies,
            compaction,
            vault_key: None,
            vault_compacted: false,
            omm: from_omm,
        };
        put(records, into, copy);
        drop(guard);
        if let Some((name, ref buf, addr, ref map_hold, ref bottom_keep)) = copied_top {
            shown_built(hl, name, buf, addr, map_hold, bottom_keep);
        }
        Counted::StructureCopied.note();
        #[cfg(feature = "diagnostics")]
        super::hits::copied(from_name, into, top);
    });
    if recorded.is_none() {
        Counted::NoList.note();
    }
}

/// Builds deduplicated pre-copy UAV barriers covering the source AS buffer, the
/// destination AS buffer (which may share a `SlabLease` with an earlier build in this
/// list), and (when copying triangle positions) the positions pool buffer.
fn copy_structure_pre_barriers(
    from_buffer: &ID3D12Resource,
    dest_buffer: &ID3D12Resource,
    positions_pool: Option<&ID3D12Resource>,
) -> Vec<D3D12_RESOURCE_BARRIER> {
    let mut barriers = Vec::with_capacity(3);
    let mut seen: Vec<*mut std::ffi::c_void> = Vec::with_capacity(3);
    for res in [Some(from_buffer), Some(dest_buffer), positions_pool]
        .into_iter()
        .flatten()
    {
        let raw = res.as_raw();
        if !seen.contains(&raw) {
            seen.push(raw);
            barriers.push(uav_barrier_for(res));
        }
    }
    barriers
}

/// Records the copy pass that duplicates `from` into `to` in the pool.
fn copy_positions_on(copies: &Copies, cmd: &ID3D12GraphicsCommandList, from: &Slice, to: &Slice) {
    copies.copy.bind_on(cmd);
    let quads = (from.len / 16) as u32;
    let groups = MOST_GROUPS.min(quads.div_ceil(64).max(1));
    let constants = [from.at as u32, to.at as u32, quads, groups * 64];
    // SAFETY: an open list; the pool lives for the process and both slices while the list
    // holds them.
    unsafe {
        cmd.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        cmd.SetComputeRootUnorderedAccessView(1, copies.pool.gpu);
        cmd.Dispatch(groups, 1, 1);
    }
}

/// The task for the structure at `dest` with the D3D12 inputs `inputs`; `None` (counted, and
/// any record at `dest` ends) when refused.
///
/// `need_vault_key` is `true` for static `rehydrated()` builds (which require per-piece BLAKE3
/// digests for `BlasVault` and retained `source_shadows` for deferred OMM static rebuilds) and
/// `false` for dynamic `built()` calls when `PEGASUS_PHASE78_OPT=1` (skipping unused `PIECES`
/// lock acquisitions and `Arc<Shadow>` clones).
fn job_from(dest: u64, inputs: Result<Header, Rejection>, need_vault_key: bool) -> Option<Job> {
    let refuse = |why: Rejection| {
        why.refused();
        forget(dest);
        None
    };
    let Header {
        top: top_level,
        flags,
        count,
        descs,
    } = match inputs {
        Ok(read) => read,
        Err(why) => return refuse(why),
    };
    let mut task = Job::new(dest, top_level, flags, count);
    if count == 0 {
        return Some(task);
    }
    if top_level {
        // The instance descriptions: 64 bytes each, in title memory.
        let len = 64 * u64::from(count);
        let Some(copy) = crate::shadow::find(descs, len).filter(|c| c.left(descs) >= len) else {
            return refuse(Rejection::NoHostCopy);
        };
        let host_address = copy.gpu(descs);
        if host_address % 4 != 0 {
            return refuse(Rejection::Misaligned);
        }
        task.instance_source = Some((host_address, (host_address & 15) as u32));
        #[cfg(feature = "diagnostics")]
        {
            // Title memory holds the descriptions as the CPU wrote them, which is what the
            // build reads even when the ring member is card-owned (shader writes come after).
            let mut read = vec![[0u32; 16]; count.min(1 << 16) as usize];
            // SAFETY: plain data, 64 bytes an entry.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(read.as_mut_ptr().cast::<u8>(), read.len() * 64)
            };
            if crate::host::read_title(descs as *const u8, bytes) {
                task.read_instances = read;
            }
        }
        task.instance_copy = Some((copy, descs, len));
        super::vault::sample_tlas_distances(descs, count);
        super::omm::observe_tlas(descs, count);
        crate::rr::object_mvs::observe_tlas_if_active(descs, count);
        return Some(task);
    }
    let geom_count = count.min(MOST_GEOMETRIES) as usize;
    let mut refreshes = Vec::with_capacity(geom_count * 2);
    let mut push_prepared = |prepared: Prepared| {
        let index = task.host_geometries.len();
        if let Some((source, bias, triangle_count, swap)) = prepared.packed {
            let stream = PackedStream {
                geometry: index,
                source,
                bias,
                swap_corners: swap,
                triangles: triangle_count,
            };
            task.packed_streams.push(stream);
        }
        if let Some((source, bias, stride)) = prepared.quantised {
            // SAFETY: a triangle geometry.
            let vertex_count = unsafe { prepared.host_desc.Anonymous.Triangles.VertexCount };
            let stream = QuantisedStream {
                geometry: index,
                source,
                bias,
                stride,
                vertices: vertex_count,
            };
            task.quantised_streams.push(stream);
        }
        if let Some((address, rows)) = prepared.transform {
            task.placed_transforms.push(TitleTransform {
                geometry: index,
                address,
                rows,
            });
        }
        task.host_geometries.push(prepared.host_desc);
        if need_vault_key {
            task.geom_keys.push(prepared.geom_key);
        }
        task.title_ib_vb.push(prepared.title_ib_vb);
        #[cfg(feature = "diagnostics")]
        task.title_sides.push(prepared.title_side);
        #[cfg(not(feature = "diagnostics"))]
        let () = prepared.title_side;
    };

    // Bulk-read all 56-byte geometry descriptors in a single `safecopy` call for multi-geometry
    // BLASes (`<= 16` geometries on stack, larger in a thread-local scratch buffer).
    let mut bulk_handled = false;
    if super::phase78_opt_enabled() && geom_count >= 2 {
        const STACK_GEOMS: usize = 16;
        if geom_count <= STACK_GEOMS {
            let mut stack_raw = [[0u8; 56]; STACK_GEOMS];
            // SAFETY: `stack_raw` is contiguous plain bytes of length `geom_count * 56`.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(stack_raw.as_mut_ptr().cast::<u8>(), geom_count * 56)
            };
            if title_into(descs, slice) {
                bulk_handled = true;
                for raw in &stack_raw[..geom_count] {
                    let prepared = match prepare_geometry_raw(raw, &mut refreshes, need_vault_key) {
                        Ok(p) => p,
                        Err(why) => return refuse(why),
                    };
                    push_prepared(prepared);
                }
            }
        } else {
            thread_local! {
                static GEOM_DESCS_SCRATCH: RefCell<Vec<[u8; 56]>> = const { RefCell::new(Vec::new()) };
            }
            let bulk_result: Option<Result<(), Rejection>> = GEOM_DESCS_SCRATCH.with(|cell| {
                let mut buf = cell.borrow_mut();
                if buf.len() < geom_count {
                    buf.resize(geom_count, [0u8; 56]);
                }
                // SAFETY: `buf[..geom_count]` is contiguous plain bytes of length `geom_count * 56`.
                let slice = unsafe {
                    std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), geom_count * 56)
                };
                if !title_into(descs, slice) {
                    return None;
                }
                for raw in &buf[..geom_count] {
                    match prepare_geometry_raw(raw, &mut refreshes, need_vault_key) {
                        Ok(p) => push_prepared(p),
                        Err(why) => return Some(Err(why)),
                    }
                }
                Some(Ok(()))
            });
            match bulk_result {
                Some(Ok(())) => bulk_handled = true,
                Some(Err(why)) => return refuse(why),
                None => {}
            }
        }
    }
    if !bulk_handled {
        for entry in 0..geom_count as u64 {
            let prepared =
                match prepare_geometry(descs + entry * 56, &mut refreshes, need_vault_key) {
                    Ok(p) => p,
                    Err(why) => return refuse(why),
                };
            push_prepared(prepared);
        }
    }
    if need_vault_key {
        task.source_shadows = refreshes.iter().map(|(c, _, _)| Arc::clone(c)).collect();
    }
    TO_REFRESH.with(|pending| pending.borrow_mut().extend(refreshes));
    Some(task)
}

/// Exact structural key for a single triangle geometry inside [`PrebuildShapeKey`].
/// Every non-address field read by D3D12 `GetRaytracingAccelerationStructurePrebuildInfo`
/// plus the 3 null-vs-non-null address presence bits is represented verbatim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GeomShape {
    flags: u32,
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    stride: u32,
    /// bit 0 = has_transform, bit 1 = has_index_buffer, bit 2 = has_vertex_buffer.
    addr_bits: u8,
}

const PREBUILD_CACHE_MAX_GEOMS: usize = 4;
const PREBUILD_CACHE_SLOTS: usize = 256;

/// Collision-free exact lookup key for thread-local prebuild size caching.
///
/// Covers all TLASes (`geom_count == 0`) and all triangle BLASes with `<= 4` geometries
/// (~98% of frame builds) using exact `PartialEq` comparison — zero hash-collision risk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrebuildShapeKey {
    device_raw: usize,
    top: bool,
    flags: u32,
    count: u32,
    geom_count: u8,
    geoms: [GeomShape; PREBUILD_CACHE_MAX_GEOMS],
}

impl PrebuildShapeKey {
    fn from_job(device_raw: usize, task: &Job) -> Option<Self> {
        let flags = task.flags & !PERFORM_UPDATE;
        if task.top {
            return Some(Self {
                device_raw,
                top: true,
                flags,
                count: task.count,
                geom_count: 0,
                geoms: [GeomShape::default(); PREBUILD_CACHE_MAX_GEOMS],
            });
        }
        let n = task.host_geometries.len();
        if n > PREBUILD_CACHE_MAX_GEOMS {
            return None;
        }
        let mut transform_mask = 0u8;
        for t in &task.placed_transforms {
            if t.geometry < PREBUILD_CACHE_MAX_GEOMS {
                transform_mask |= 1u8 << t.geometry;
            }
        }
        let mut packed_mask = 0u8;
        for p in &task.packed_streams {
            if p.geometry < PREBUILD_CACHE_MAX_GEOMS {
                packed_mask |= 1u8 << p.geometry;
            }
        }
        let mut quantised_mask = 0u8;
        for q in &task.quantised_streams {
            if q.geometry < PREBUILD_CACHE_MAX_GEOMS {
                quantised_mask |= 1u8 << q.geometry;
            }
        }
        let mut geoms = [GeomShape::default(); PREBUILD_CACHE_MAX_GEOMS];
        for (idx, g) in task.host_geometries.iter().enumerate() {
            if g.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                return None;
            }
            // SAFETY: Verified `Type == TRIANGLES` immediately above.
            let t = unsafe { g.Anonymous.Triangles };
            let bit = 1u8 << idx;
            let has_tf = t.Transform3x4 != 0 || (transform_mask & bit) != 0;
            let has_ib = t.IndexBuffer != 0 || (packed_mask & bit) != 0;
            let has_vb = t.VertexBuffer.StartAddress != 0 || (quantised_mask & bit) != 0;
            geoms[idx] = GeomShape {
                flags: g.Flags.0 as u32,
                index_format: t.IndexFormat.0 as u32,
                vertex_format: t.VertexFormat.0 as u32,
                index_count: t.IndexCount,
                vertex_count: t.VertexCount,
                stride: t.VertexBuffer.StrideInBytes as u32,
                addr_bits: u8::from(has_tf) | (u8::from(has_ib) << 1) | (u8::from(has_vb) << 2),
            };
        }
        Some(Self {
            device_raw,
            top: false,
            flags,
            count: task.count,
            geom_count: n as u8,
            geoms,
        })
    }

    #[inline]
    fn slot(&self) -> usize {
        let mut h = (self.device_raw as u64)
            ^ (u64::from(self.flags) << 1)
            ^ (u64::from(self.count).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ (u64::from(self.top) << 63)
            ^ (u64::from(self.geom_count) << 56);
        for g in &self.geoms[..usize::from(self.geom_count)] {
            let w0 = u64::from(g.index_count) | (u64::from(g.vertex_count) << 32);
            let w1 = u64::from(g.flags)
                | (u64::from(g.index_format) << 8)
                | (u64::from(g.vertex_format) << 16)
                | (u64::from(g.stride) << 24)
                | (u64::from(g.addr_bits) << 56);
            h = (h ^ w0).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = (h ^ w1).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
        h ^= h >> 31;
        (h as usize) & (PREBUILD_CACHE_SLOTS - 1)
    }
}

#[derive(Clone, Copy)]
struct PrebuildCacheEntry {
    key: PrebuildShapeKey,
    sizes: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
}

thread_local! {
    static PREBUILD_CACHE: RefCell<Box<[Option<PrebuildCacheEntry>; PREBUILD_CACHE_SLOTS]>> =
        RefCell::new(Box::new([None; PREBUILD_CACHE_SLOTS]));
    static SIZED_GEOMS_SCRATCH: RefCell<Vec<D3D12_RAYTRACING_GEOMETRY_DESC>> =
        const { RefCell::new(Vec::new()) };
}

/// The host's sizes of `task` built in full, into [`Job::sizes`]: the prebuild of the inputs the
/// build will take, with a marker address wherever the build fills one in later (transforms,
/// decoded indices and positions, instances).
fn size_job(setup: &Setup, task: &mut Job) {
    let marker = setup.empty.gpu;
    if super::phase78_opt_enabled() {
        let key = PrebuildShapeKey::from_job(setup.device.as_raw() as usize, task);
        if let Some(k) = key {
            let slot = k.slot();
            if let Some(cached) = PREBUILD_CACHE.with(|c| {
                c.borrow()[slot]
                    .filter(|entry| entry.key == k)
                    .map(|entry| entry.sizes)
            }) {
                task.sizes = cached;
                return;
            }
        }
        SIZED_GEOMS_SCRATCH.with(|cell| {
            let mut sized = cell.borrow_mut();
            sized.clear();
            sized.extend_from_slice(&task.host_geometries);
            for transform in &task.placed_transforms {
                sized[transform.geometry].Anonymous.Triangles.Transform3x4 = marker;
            }
            for stream in &task.packed_streams {
                sized[stream.geometry].Anonymous.Triangles.IndexBuffer = marker;
            }
            for stream in &task.quantised_streams {
                sized[stream.geometry]
                    .Anonymous
                    .Triangles
                    .VertexBuffer
                    .StartAddress = marker;
            }
            let instance_descs = if task.top && task.count != 0 {
                marker
            } else {
                0
            };
            let sizing_inputs = host_inputs(
                task.top,
                task.flags & !PERFORM_UPDATE,
                task.count,
                &sized,
                instance_descs,
            );
            // SAFETY: the inputs' descriptions live through the call; the prebuild reads no address.
            unsafe {
                setup
                    .device
                    .GetRaytracingAccelerationStructurePrebuildInfo(&sizing_inputs, &mut task.sizes)
            };
        });
        if let Some(k) = key {
            let slot = k.slot();
            let sizes = task.sizes;
            PREBUILD_CACHE.with(|c| {
                c.borrow_mut()[slot] = Some(PrebuildCacheEntry { key: k, sizes });
            });
        }
        return;
    }

    let mut sized = task.host_geometries.clone();
    for transform in &task.placed_transforms {
        sized[transform.geometry].Anonymous.Triangles.Transform3x4 = marker;
    }
    for stream in &task.packed_streams {
        sized[stream.geometry].Anonymous.Triangles.IndexBuffer = marker;
    }
    for stream in &task.quantised_streams {
        sized[stream.geometry]
            .Anonymous
            .Triangles
            .VertexBuffer
            .StartAddress = marker;
    }
    let instance_descs = if task.top && task.count != 0 {
        marker
    } else {
        0
    };
    let sizing_inputs = host_inputs(
        task.top,
        task.flags & !PERFORM_UPDATE,
        task.count,
        &sized,
        instance_descs,
    );
    // SAFETY: the inputs' descriptions live through the call; the prebuild reads no address.
    unsafe {
        setup
            .device
            .GetRaytracingAccelerationStructurePrebuildInfo(&sizing_inputs, &mut task.sizes)
    };
}

/// Replaces `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream, info)`: the sizes
/// (result, scratch, update scratch) of the host device's prebuild of the 24-byte inputs at
/// `inputs`, described exactly as a build would take them; zeros (counted by why), which the
/// title reads as "no structure", for inputs the layer would not build. `None` without host ray
/// tracing: the console library answers. The title always passes a null stream description;
/// one that is not null is logged once, counted and not read.
pub(crate) fn prebuild(inputs_at: u64, stream_desc: u64) -> Option<[u64; 3]> {
    let Some(setup) = ready() else {
        Counted::PrebuildConsole.note();
        return None;
    };
    if stream_desc != 0 {
        Counted::PrebuildStream.note();
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                stream = format_args!("{stream_desc:#x}"),
                "host ray tracing: a prebuild with a stream_desc description; answered with the host's sizes of its inputs_at, the \
                 description is not read"
            );
        });
    }
    let marker = setup.empty.gpu;
    let answer = header(inputs_at).and_then(|h| {
        let geometries = if h.top {
            Vec::new()
        } else {
            (0..u64::from(h.count.min(MOST_GEOMETRIES)))
                .map(|g| describe(h.descs + 56 * g, marker).map(|d| d.desc))
                .collect::<Result<Vec<_>, _>>()?
        };
        let instance_descs = if h.top && h.count != 0 { marker } else { 0 };
        let host = host_inputs(h.top, h.flags, h.count, &geometries, instance_descs);
        let mut sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: the inputs_at' descriptions live through the call; the prebuild reads no address.
        unsafe {
            setup
                .device
                .GetRaytracingAccelerationStructurePrebuildInfo(&host, &mut sizes)
        };
        Ok((h, sizes))
    });
    let (h, sizes) = match answer {
        Ok(found) => found,
        Err(why) => {
            why.answered_zero();
            return Some([0; 3]);
        }
    };
    if h.top {
        Counted::PrebuildTop
    } else {
        Counted::PrebuildBottom
    }
    .note();
    let result = sizes.ResultDataMaxSizeInBytes;
    if h.top && result != 0 {
        let mut asks = top_asks();
        let largest = asks.entry(result).or_insert(0);
        *largest = (*largest).max(h.count);
    }
    // A scratch of 0 means "no structure" to the title as much as a result of 0 does, yet D3D12
    // may need none for a structure it builds: the title is told 256 bytes (the scratch's
    // alignment) then.
    let scratch = if result == 0 {
        sizes.ScratchDataSizeInBytes
    } else {
        sizes.ScratchDataSizeInBytes.max(256)
    };
    Some([result, scratch, sizes.UpdateScratchDataSizeInBytes])
}

/// A geometry made ready for the build.
struct Prepared {
    host_desc: D3D12_RAYTRACING_GEOMETRY_DESC,
    /// Packed indices to decode: aligned host source, bias, triangles, corner swap.
    packed: Option<(u64, u32, u32, bool)>,
    /// Quantised positions to decode: aligned host address of the header, bias, stride.
    quantised: Option<(u64, u32, u32)>,
    /// The title transform's address and its bytes now.
    transform: Option<(u64, [u32; 12])>,
    geom_key: super::vault::GeometryKeyInfo,
    title_ib_vb: (u64, u64),
    title_side: TitleSide,
}

/// The 56-byte geometry description at `at` with the build's host addresses ([`describe`]),
/// what must be decoded for it and its transform. The host copies it reads are added to
/// `refreshes`.
fn prepare_geometry(
    at: u64,
    refreshes: &mut Vec<(Arc<Shadow>, u64, u64)>,
    need_vault_key: bool,
) -> Result<Prepared, Rejection> {
    let found = describe(at, 0)?;
    prepare_geometry_described(found, refreshes, need_vault_key)
}

fn prepare_geometry_raw(
    raw: &[u8; 56],
    refreshes: &mut Vec<(Arc<Shadow>, u64, u64)>,
    need_vault_key: bool,
) -> Result<Prepared, Rejection> {
    let found = describe_from_raw(raw, 0)?;
    prepare_geometry_described(found, refreshes, need_vault_key)
}

fn prepare_geometry_described(
    found: Described,
    refreshes: &mut Vec<(Arc<Shadow>, u64, u64)>,
    need_vault_key: bool,
) -> Result<Prepared, Rejection> {
    let unit = component(found.vertex_format).ok_or(Rejection::BadVertexFormat)?;
    let mut host_copy = |address: u64, len: u64| -> Result<u64, Rejection> {
        let copy = crate::shadow::find(address, len)
            .filter(|c| c.left(address) >= len)
            .ok_or(Rejection::NoHostCopy)?;
        let host_address = copy.gpu(address);
        refreshes.push((copy, address, len));
        Ok(host_address)
    };
    // The title's bytes now: it wrote them before the call and does not while the record lives.
    let transform = match found.transform {
        0 => None,
        address => Some((
            address,
            title::<[u32; 12]>(address).ok_or(Rejection::NotReadable)?,
        )),
    };
    let is_quantised = found.vertex_format == VERTEX_QUANTISED;
    let mut quantised = None;
    let mut vertex_address = 0;
    if found.vertices != 0 {
        let span = u64::from(found.vertices - 1) * found.stride + vertex_bytes(found.vertex_format);
        let host_vertices = if is_quantised {
            // The header sits in front of the vertices and is read from the same host copy.
            // A piece's address is not memory: its system copy is checked instead, and a header
            // outside the vertex buffer's piece is counted (`crate::pieces`).
            let header_at = found
                .vb
                .checked_sub(QUANTISED_HEADER)
                .ok_or(Rejection::NoQuantisedHeader)?;
            crate::pieces::header(header_at, found.vb);
            let readable = crate::pieces::readable(
                header_at,
                QUANTISED_HEADER,
                crate::pieces::PieceReader::VertexHeader,
            );
            title::<[u32; 8]>(readable).ok_or(Rejection::NoQuantisedHeader)?;
            host_copy(header_at, QUANTISED_HEADER + span)? + QUANTISED_HEADER
        } else {
            host_copy(found.vb, span)?
        };
        if host_vertices % unit != 0 {
            return Err(Rejection::Misaligned);
        }
        if is_quantised {
            // The decoded buffer's address is set when it is made.
            let header_host = host_vertices - QUANTISED_HEADER;
            quantised = Some((
                header_host & !15,
                (header_host & 15) as u32,
                found.stride as u32,
            ));
        } else {
            vertex_address = host_vertices;
        }
    }
    let (index_address, packed) = match found.index_format {
        INDEX_NONE => (0, None),
        INDEX_R16 | INDEX_R32 => {
            let width = if found.index_format == INDEX_R16 {
                2
            } else {
                4
            };
            let host_indices = host_copy(found.ib, u64::from(found.indices) * width)?;
            if host_indices % width != 0 {
                return Err(Rejection::Misaligned);
            }
            (host_indices, None)
        }
        // Packed ([`describe`] lets no other format through).
        _ => {
            let stream_len = crate::bvh::packed_indices(found.ib);
            if stream_len == 0 {
                return Err(Rejection::NotReadable);
            }
            let host_stream = host_copy(found.ib, stream_len)?;
            if host_stream % 4 != 0 {
                return Err(Rejection::Misaligned);
            }
            // The decoded buffer's address is set when it is made.
            (
                0,
                Some((
                    host_stream & !15,
                    (host_stream & 15) as u32,
                    found.indices / 3,
                    found.swap,
                )),
            )
        }
    };
    let mut desc = found.desc;
    // SAFETY: a triangle geometry.
    let triangles = unsafe { &mut desc.Anonymous.Triangles };
    triangles.Transform3x4 = 0;
    triangles.IndexBuffer = index_address;
    triangles.VertexBuffer.StartAddress = vertex_address;
    #[cfg(feature = "diagnostics")]
    let title_side = super::hits::Source {
        vertices_at: found.vb,
        indices_at: found.ib,
        transform_at: found.transform,
        stride: found.stride,
        vertex_format: found.vertex_format,
        index_format: found.index_format,
        swap: found.swap,
        vertices: found.vertices,
        indices: found.indices,
    };
    let geom_key = if need_vault_key {
        super::vault::GeometryKeyInfo {
            vb_piece: (found.vertices != 0)
                .then(|| crate::pieces::content_digest(found.vb))
                .flatten(),
            ib_piece: (found.index_format != INDEX_NONE)
                .then(|| crate::pieces::content_digest(found.ib))
                .flatten(),
            vertex_format: found.vertex_format,
            index_format: found.index_format,
            swap: found.swap,
        }
    } else {
        super::vault::GeometryKeyInfo {
            vb_piece: None,
            ib_piece: None,
            vertex_format: found.vertex_format,
            index_format: found.index_format,
            swap: found.swap,
        }
    };
    #[cfg(not(feature = "diagnostics"))]
    let title_side = ();
    Ok(Prepared {
        host_desc: desc,
        packed,
        quantised,
        transform,
        geom_key,
        title_ib_vb: (found.ib, found.vb),
        title_side,
    })
}

/// Copies the tasks' transforms into `hl`'s upload memory, 48 bytes each on 16-byte boundaries
/// as D3D12 requires, and points their geometries there. Without upload memory the tasks with
/// transforms are dropped (counted) and their records end. Diagnostics builds read the title's
/// bytes again at the list's submission and compare.
fn place_transforms(hl: &HostList, tasks: &mut Vec<Job>) {
    let total: usize = tasks.iter().map(|task| task.placed_transforms.len()).sum();
    if total == 0 {
        return;
    }
    let Some((base, cpu)) = hl.scratch(48 * total as u64) else {
        Counted::OutOfMemory.note();
        let mut guard = map();
        tasks.retain(|task| {
            let keep = task.placed_transforms.is_empty();
            if !keep && let Some(records) = guard.as_mut() {
                gone(records, task.target_name);
            }
            keep
        });
        return;
    };
    let mut offset = 0usize;
    for task in tasks.iter_mut() {
        for transform in &task.placed_transforms {
            // SAFETY: `cpu` maps `48 * total` bytes the list holds until its reset; `offset`
            // stays below that.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    transform.rows.as_ptr().cast::<u8>(),
                    cpu.add(offset),
                    48,
                )
            };
            task.host_geometries[transform.geometry]
                .Anonymous
                .Triangles
                .Transform3x4 = base + offset as u64;
            offset += 48;
        }
    }
    Counted::Transforms.note_n(total as u64);
    #[cfg(feature = "diagnostics")]
    {
        let read_at_call: Vec<(u64, [u32; 12])> = tasks
            .iter()
            .flat_map(|task| task.placed_transforms.iter().map(|t| (t.address, t.rows)))
            .collect();
        hl.defer_host(move || super::hits::transforms_checked(&read_at_call));
    }
}

/// Whether a build/rehydrate batch can offload cleanly onto `pegasus_async`'s
/// hardware `COMPUTE` queue (all GPU commands compute-legal and no non-owned
/// post-build `CopyBufferRegion` into a mirrored `Shadow` buffer).
fn can_offload_batch(tasks: &[Job]) -> bool {
    if !crate::perf_flags::opt_async_rt()
        || crate::pix::capturing()
        || !crate::pegasus_async::available()
    {
        return false;
    }
    if tasks.iter().any(|task| !task.omm_bake_reqs.is_empty()) {
        return false;
    }
    !tasks.iter().any(|task| {
        task.size_asks
            .iter()
            .any(|&dest| !crate::pieces::holds(dest, 8) && !crate::regions::owned(dest as usize, 8))
    })
}

/// Records `tasks` on the host list of the title's list `list` (or offloads
/// onto `hl.async_rt`'s hardware compute list when eligible).
fn record(list: usize, tasks: Vec<Job>, rehydrate: bool) {
    let refreshes = take_to_refresh();
    let scratch_refreshes = take_to_refresh_scratch();
    record_batch(
        list,
        tasks,
        refreshes,
        scratch_refreshes,
        Vec::new(),
        rehydrate,
        0,
    );
}

/// Partitions a bottom-level BLAS batch when it mixes direct-only inline jobs (such as GPU OMM
/// bakes) with async-eligible BLAS jobs, returning `Ok((inline_jobs, async_jobs))` or `Err(items)`
/// when the batch is homogeneous or contains a top-level structure.
fn partition_async_eligible<T>(
    items: Vec<T>,
    is_top: impl Fn(&T) -> bool,
    needs_inline: impl Fn(&T) -> bool,
) -> Result<(Vec<T>, Vec<T>), Vec<T>> {
    if items.iter().any(&is_top)
        || !items.iter().any(&needs_inline)
        || !items.iter().any(|t| !needs_inline(t))
    {
        return Err(items);
    }
    Ok(items.into_iter().partition(needs_inline))
}

fn split_inline_omm_bakes_for_async(tasks: Vec<Job>) -> Result<(Vec<Job>, Vec<Job>), Vec<Job>> {
    partition_async_eligible(tasks, |t| t.top, |t| !t.omm_bake_reqs.is_empty())
}

/// Plans compact 16-byte-aligned exact active instance descriptor slices `(res_raw, src_off, len)`
/// for one async-RT TLAS snapshot, deduplicating identical `(res_raw, src_off, len)` slices so we
/// copy only the exact active instance descriptors (~250 KB) instead of amplifying into multi-MB
/// whole-buffer copies across distinct per-TLAS `Shadow` buffers.
///
/// Returns `(unique_copies: Vec<(res_raw, src_off, len, dst_off)>, rep_indices, task_dst_offsets, total_bytes)`,
/// where `rep_indices[u]` is the first index in `slices` matching `unique_copies[u]` (O(1) rep lookup).
fn plan_exact_inst_slices_with_reps(
    slices: &[(usize, u64, u64)],
) -> (Vec<(usize, u64, u64, u64)>, Vec<usize>, Vec<u64>, u64) {
    let mut unique: Vec<(usize, u64, u64, u64)> = Vec::with_capacity(slices.len());
    let mut rep_indices: Vec<usize> = Vec::with_capacity(slices.len());
    let mut task_offsets: Vec<u64> = Vec::with_capacity(slices.len());
    let mut cursor = 0u64;
    for (slice_idx, &(res_raw, src_off, len)) in slices.iter().enumerate() {
        if let Some(&(_, _, _, existing_dst)) = unique
            .iter()
            .find(|&&(r, o, l, _)| r == res_raw && o == src_off && l == len)
        {
            task_offsets.push(existing_dst);
        } else {
            let dst_off = cursor;
            unique.push((res_raw, src_off, len, dst_off));
            rep_indices.push(slice_idx);
            task_offsets.push(dst_off);
            cursor = cursor.saturating_add(len.next_multiple_of(16));
        }
    }
    (unique, rep_indices, task_offsets, cursor)
}

#[cfg(test)]
fn plan_exact_inst_slices(
    slices: &[(usize, u64, u64)],
) -> (Vec<(usize, u64, u64, u64)>, Vec<u64>, u64) {
    let (unique, _reps, task_offsets, total) = plan_exact_inst_slices_with_reps(slices);
    (unique, task_offsets, total)
}

fn record_batch(
    list: usize,
    mut tasks: Vec<Job>,
    refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    scratch_refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    title_scratch_spans: Vec<(u64, u64)>,
    rehydrate: bool,
    absorbed_barriers: u32,
) {
    if tasks.is_empty() {
        return;
    }
    let Some(setup) = made() else { return };
    if crate::perf_flags::opt_async_rt()
        && !crate::pix::capturing()
        && crate::pegasus_async::available()
    {
        match split_inline_omm_bakes_for_async(tasks) {
            Ok((inline_omm, async_rest)) => {
                if can_offload_batch(&async_rest) {
                    record_batch(
                        list,
                        inline_omm,
                        refreshes.clone(),
                        Vec::new(),
                        Vec::new(),
                        rehydrate,
                        absorbed_barriers,
                    );
                    record_batch(
                        list,
                        async_rest,
                        refreshes,
                        scratch_refreshes,
                        title_scratch_spans,
                        rehydrate,
                        absorbed_barriers,
                    );
                    return;
                }
                let mut restored = inline_omm;
                restored.extend(async_rest);
                tasks = restored;
            }
            Err(orig) => tasks = orig,
        }
    }
    let want_async = can_offload_batch(&tasks);

    // Snapshot top-level instance descriptor inputs into a compact private fence-gated
    // pooled buffer on `MAIN` before splitting to async compute. Each TLAS owns its own
    // `Shadow` buffer (512 KiB - 2 MiB capacity) while active descriptors are only 64 B - ~200 KiB;
    // packing only the exact active `(res, src_off, len)` slices cuts copy volume from 10.9-22.2 MiB
    // down to ~250 KiB (~44-88x reduction) and pairs with TLAS super-batching to emit ONE snapshot
    // and ONE split across all consecutive TLAS waves (`16 + 16 + 6`).
    let mut inst_snapshot: Option<crate::pegasus_async::ScratchBuf> = None;
    let mut new_slice_snaps: Vec<(usize, u64, u64, u64)> = Vec::new();
    if want_async && tasks.iter().any(|t| t.instance_copy.is_some()) {
        // Fast path: reuse snapshots already cached on the open async-RT list
        // when no intervening direct GPU work has run on this `HostList`.
        crate::list::with_recording(list as crate::object::This, |hl, _| {
            if hl.is_compute() || !hl.is_direct_gpu_empty() {
                return;
            }
            for task in &mut tasks {
                if let Some((copy, descs, len)) = &task.instance_copy {
                    let res_raw = copy.buffer.as_raw() as usize;
                    if let Some(addr) = hl.async_rt.lookup_inst_snapshot(res_raw, *descs, *len) {
                        task.instance_source = Some((addr, (addr & 15) as u32));
                        task.instance_copy = None;
                        crate::pegasus_async::note_inst_snap_hit();
                    }
                }
            }
        });

        // Snapshot any remaining uncached active instance slices once on `MAIN`.
        if tasks.iter().any(|t| t.instance_copy.is_some()) {
            let mut slice_reqs: Vec<(usize, u64, u64)> = Vec::new();
            let mut slice_tasks: Vec<usize> = Vec::new();
            for (idx, task) in tasks.iter().enumerate() {
                if let Some((copy, descs, len)) = &task.instance_copy
                    && *len > 0
                {
                    let res_raw = copy.buffer.as_raw() as usize;
                    let src_off = copy.offset(*descs);
                    slice_reqs.push((res_raw, src_off, *len));
                    slice_tasks.push(idx);
                }
            }
            let (unique_copies, rep_indices, task_dst_offsets, total_snap) =
                plan_exact_inst_slices_with_reps(&slice_reqs);
            if total_snap > 0 {
                crate::list::with_recording(list as crate::object::This, |hl, _| {
                    if hl.is_compute() {
                        return;
                    }
                    let Some(snap) = crate::pegasus_async::alloc_scratch(total_snap) else {
                        return;
                    };
                    let mut snap_sources: Vec<ID3D12Resource> = Vec::new();
                    let mut snap_aliased = false;
                    // Resolve one representative `(Shadow, descs)` per unique `(res_raw, src_off, len)` in O(1).
                    let mut copy_ops: Vec<(Arc<Shadow>, u64, u64, u64, u64)> =
                        Vec::with_capacity(unique_copies.len());
                    for (&(_, src_off, len, dst_off), &rep_slice_idx) in
                        unique_copies.iter().zip(&rep_indices)
                    {
                        let task_idx = slice_tasks[rep_slice_idx];
                        if let Some((copy, descs, _)) = tasks[task_idx].instance_copy.as_ref() {
                            let copy = Arc::clone(copy);
                            let descs = *descs;
                            copy.refresh(hl, descs, len, Ask::sized(Asker::RtRange, len));
                            hl.keep(&copy.buffer);
                            snap_aliased |= copy.may_alias();
                            let raw = copy.buffer.as_raw();
                            if snap_sources.iter().all(|r| r.as_raw() != raw) {
                                snap_sources.push(copy.buffer.clone());
                            }
                            copy_ops.push((copy, descs, src_off, len, dst_off));
                        }
                    }
                    let snap_refs: Vec<&ID3D12Resource> = snap_sources.iter().collect();
                    if snap_aliased {
                        crate::barriers::wait(hl, crate::barriers::OwnWait::AheadOfCopy);
                    } else {
                        let mut before_refs: Vec<&ID3D12Resource> =
                            Vec::with_capacity(snap_refs.len() + 1);
                        before_refs.extend_from_slice(&snap_refs);
                        before_refs.push(&snap.resource);
                        crate::barriers::copy_plain_buffers_before(hl, &before_refs);
                    }
                    hl.keep(&snap.resource);
                    let raw_cmd = hl.d3d_list();
                    let batched_cl12 = if copy_ops.len() > 1 {
                        crate::agility12::CommandList12::from_list(raw_cmd)
                    } else {
                        None
                    };
                    if let Some(fast) = batched_cl12.as_ref() {
                        crate::agility12::with_buffer_batch(|batch| {
                            for (copy, descs, src_off, len, dst_off) in &copy_ops {
                                batch.push(&snap.resource, *dst_off, &copy.buffer, *src_off, *len);
                                new_slice_snaps.push((
                                    copy.buffer.as_raw() as usize,
                                    *descs,
                                    snap.gpu + *dst_off,
                                    *len,
                                ));
                            }
                            // SAFETY: open direct list; `snap` and every `copy.buffer` are held by `hl`,
                            // and destination offsets `dst_off..dst_off+len` are strictly disjoint.
                            unsafe { batch.flush(fast) };
                        });
                    } else {
                        for (copy, descs, src_off, len, dst_off) in &copy_ops {
                            // SAFETY: open direct list; `snap` and `copy.buffer` are held by `hl`,
                            // and `copy.left(descs) >= len` was verified in `job_from`.
                            unsafe {
                                raw_cmd.CopyBufferRegion(
                                    &snap.resource,
                                    *dst_off,
                                    &copy.buffer,
                                    *src_off,
                                    *len,
                                );
                            }
                            new_slice_snaps.push((
                                copy.buffer.as_raw() as usize,
                                *descs,
                                snap.gpu + *dst_off,
                                *len,
                            ));
                        }
                    }
                    for (&task_idx, &dst_off) in slice_tasks.iter().zip(&task_dst_offsets) {
                        tasks[task_idx].instance_copy = None;
                        tasks[task_idx].instance_source = Some((snap.gpu + dst_off, 0));
                    }
                    // Pure Enhanced Barrier post-copy sync: transitions `snap.resource`
                    // `COPY_DEST -> COMMON` (and `snap_refs` `COPY_SOURCE -> COMMON`) without
                    // mixing Legacy `ResourceBarrier` + Enhanced `Barrier` on the same resource,
                    // keeping `D3D12_DEBUG=1` clean while leaving `snap.resource` in `COMMON` for
                    // cross-queue `COMPUTE` promotion on NVIDIA, AMD RDNA, and Intel Arc.
                    if snap_aliased {
                        crate::barriers::wait(hl, crate::barriers::OwnWait::BehindCopy);
                    } else {
                        crate::barriers::copy_plain_buffers_after(
                            hl,
                            &[&snap.resource],
                            &snap_refs,
                        );
                    }
                    crate::pegasus_async::note_inst_snap_copy(total_snap);
                    inst_snapshot = Some(snap);
                });
            }
        }
    }

    if want_async {
        crate::list::split_before_async_rt(list as crate::object::This);
    }
    let rdna2_safe = crate::host::Host::rt_safe_enabled();
    let recorded = crate::list::with_recording(list as crate::object::This, |hl, state| {
        if rdna2_safe {
            // RDNA 2 errata: materialize any captured stream and flush pending title barriers
            // BEFORE any RT host prep shadow refreshes run.
            let _ = hl.d3d_list_v7();
        }
        for (copy, at, len) in &refreshes {
            copy.refresh(hl, *at, *len, Ask::sized(Asker::RtRange, *len));
        }
        let mut extra_read_ranges = Vec::new();
        for task in &tasks {
            if let Some((copy, descs, len)) = &task.instance_copy {
                copy.refresh(hl, *descs, *len, Ask::sized(Asker::RtRange, *len));
                extra_read_ranges.push((
                    copy.buffer.as_raw() as usize,
                    *descs as usize,
                    (*descs).saturating_add(*len) as usize,
                ));
            }
        }
        if want_async && !hl.is_compute() && hl.is_direct_gpu_empty() {
            let offloaded_targets: Vec<u64> = tasks.iter().map(|t| t.target_name).collect();
            let outcome = hl.async_rt.with_open(|cmd, l4, zones, scratches| {
                // Only commit to private compute scratch once the list is open.
                // Allocation/reset failure must leave jobs, title scratch and
                // any new snapshot intact for the inline path below.
                let mut async_tasks = std::mem::take(&mut tasks);
                for task in &mut async_tasks {
                    task.scratch_slice = None;
                }
                if let Some(snap) = inst_snapshot.take() {
                    scratches.push(snap);
                }
                record_jobs_on(
                    setup,
                    hl,
                    cmd,
                    l4,
                    Some(zones),
                    async_tasks,
                    rehydrate,
                    false,
                    Some(scratches),
                    absorbed_barriers,
                )
            });
            if let Some((_, _, dxr_builds)) = outcome {
                for &(res_raw, start, base_gpu, slice_len) in &new_slice_snaps {
                    hl.async_rt
                        .add_inst_snapshot(res_raw, start, base_gpu, slice_len);
                }
                hl.async_rt.add_read_ranges(
                    refreshes
                        .iter()
                        .map(|(c, at, len)| {
                            (
                                c.buffer.as_raw() as usize,
                                *at as usize,
                                (*at).saturating_add(*len) as usize,
                            )
                        })
                        .chain(extra_read_ranges),
                );
                hl.async_rt
                    .record_offloaded_meta(&title_scratch_spans, &offloaded_targets);
                hl.async_rt.note_call(dxr_builds);
                return;
            }
        }
        if let Some(snap) = inst_snapshot.take() {
            // Inline fallback after snapshot copy: keep the COM buffer alive on `hl`
            // without returning it early to the async scratch pool.
            hl.keep(&snap.resource);
            drop(snap);
        }
        if want_async {
            crate::pegasus_async::note_inline_fallback();
        }
        hl.mark_reads_rt();
        for (copy, at, len) in &scratch_refreshes {
            copy.refresh(hl, *at, *len, Ask::sized(Asker::RtRange, *len));
        }
        let list_v7 = hl.d3d_list_v7();
        let fold_instance_wait = !rdna2_safe
            && crate::perf_flags::opt_rt_barriers()
            && can_fold_instance_wait(&tasks, &scratch_refreshes);
        let (ran_pass, ran_omm_heaps, _) = record_jobs_on(
            setup,
            hl,
            list_v7,
            list_v7,
            None,
            tasks,
            rehydrate,
            fold_instance_wait,
            None,
            absorbed_barriers,
        );
        if ran_omm_heaps {
            // The OMM bake pass bound a host descriptor heap, unsetting both root signatures.
            state.compute_heaps_taken();
        } else if ran_pass {
            // The layer's passes replaced the list's compute bindings.
            state.compute_state_taken();
        }
    });
    if recorded.is_none() {
        Counted::NoList.note();
    }
}

/// The value for job `wanted` from `items` (sorted by job index), moving `at` past it; the
/// jobs are asked for in increasing order, so the walk is linear over the whole call.
fn next_indexed<'a, T>(items: &'a [(usize, T)], at: &mut usize, wanted: usize) -> Option<&'a T> {
    *at += items[*at..]
        .iter()
        .take_while(|(job, _)| *job < wanted)
        .count();
    let (job, value) = items.get(*at)?;
    if *job != wanted {
        return None;
    }
    *at += 1;
    Some(value)
}

/// Runs the decode passes for the call's packed indices and quantised positions into one
/// buffer and points the geometries at the results.
///
/// With Phase 4A `static-index-decode` active (`PEGASUS_STATIC_INDEX_DECODE=1`), full
/// `ALLOW_UPDATE` BLAS builds cache their decoded `R16_UINT` meshlet index buffers keyed
/// by BLAS GPU VA (`target_name`), and subsequent `PERFORM_UPDATE` refits reuse those
/// cached GPU buffers directly with zero index-decode compute dispatches.
///
/// Returns `Ok((transient_buf, ran_any_compute))` or `Err(())` on allocation failure.
fn decode_inputs(
    setup: &Setup,
    hl: &HostList,
    cmd: &ID3D12GraphicsCommandList,
    tasks: &mut Vec<Job>,
    rdna2_safe: bool,
) -> Result<(Option<ID3D12Resource>, bool), ()> {
    let cache_enabled = super::static_index_cache::is_enabled();
    let mut ran_cached_decodes = false;

    // Step 1: Resolve `PERFORM_UPDATE` refit cache hits & retire stale entries on full rebuilds.
    let mut cache_targets: Vec<(usize, ID3D12Resource, u64)> = Vec::new();
    for (task_idx, task) in tasks.iter_mut().enumerate() {
        if task.top {
            continue;
        }
        if !task.updating() {
            // Full BLAS build: always retire any prior cached index buffer at this BLAS VA.
            super::static_index_cache::retire(task.target_name);
            if cache_enabled && (task.flags & ALLOW_UPDATE) != 0 && !task.packed_streams.is_empty()
            {
                let bytes: u64 = task
                    .packed_streams
                    .iter()
                    .map(|p| decoded_indices(p.triangles))
                    .sum();
                if bytes > 0
                    && let Some(buf) = buffer(
                        bytes,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        "ray tracing cached decoded indices",
                    )
                {
                    cache_targets.push((task_idx, buf, bytes));
                }
            }
            continue;
        }
        // `PERFORM_UPDATE` refit: reuse cached decoded `R16_UINT` index buffer if all streams match.
        if cache_enabled && !task.packed_streams.is_empty() {
            let expected: Vec<(usize, u64, u32, u32, bool)> = task
                .packed_streams
                .iter()
                .map(|p| (p.geometry, p.source, p.bias, p.triangles, p.swap_corners))
                .collect();
            if let Some((cached_buf, decoded_addrs)) =
                super::static_index_cache::lookup_refit(task.target_name, &expected)
            {
                hl.keep(&cached_buf);
                for (geom_idx, decoded_gpu) in decoded_addrs {
                    task.host_geometries[geom_idx]
                        .Anonymous
                        .Triangles
                        .IndexBuffer = decoded_gpu;
                }
                task.packed_streams.clear();
            }
        }
    }

    let dispatch = |constants: [u32; 4], source: u64, into: u64, groups: u32| {
        // SAFETY: an open list; the source copy is held by the list, the output by the caller.
        unsafe {
            cmd.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            cmd.SetComputeRootShaderResourceView(1, source);
            cmd.SetComputeRootUnorderedAccessView(2, into);
            cmd.Dispatch(groups, 1, 1);
        }
    };

    // Step 2: Decode packed indices for newly cached `ALLOW_UPDATE` full BLAS builds into
    // their dedicated cache buffers, transition UAV -> NON_PIXEL_SHADER_RESOURCE, and insert.
    if !cache_targets.is_empty() {
        setup.decode.bind_on(cmd);
        ran_cached_decodes = true;
        let mut transitions: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(cache_targets.len());
        for (task_idx, cached_buf, total_bytes) in cache_targets {
            let task = &mut tasks[task_idx];
            // SAFETY: live D3D12 buffer.
            let base_gpu = unsafe { cached_buf.GetGPUVirtualAddress() };
            let mut offset = 0u64;
            let mut specs = Vec::with_capacity(task.packed_streams.len());
            for p in &task.packed_streams {
                let target = base_gpu + offset;
                dispatch(
                    [p.triangles, u32::from(p.swap_corners), p.bias, 0],
                    p.source,
                    target,
                    p.triangles.div_ceil(2).div_ceil(64).max(1),
                );
                task.host_geometries[p.geometry]
                    .Anonymous
                    .Triangles
                    .IndexBuffer = target;
                specs.push(super::static_index_cache::CachedStreamSpec {
                    geometry: p.geometry,
                    source: p.source,
                    bias: p.bias,
                    triangles: p.triangles,
                    swap_corners: p.swap_corners,
                    decoded_gpu: target,
                });
                offset += decoded_indices(p.triangles);
                Counted::IndicesDecoded.note();
            }
            task.packed_streams.clear();
            transitions.push(transition(
                &cached_buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
            hl.keep(&cached_buf);
            super::static_index_cache::insert_full_build(
                task.target_name,
                cached_buf,
                total_bytes,
                specs,
            );
        }
        // SAFETY: `cmd` is open and every transitioned buffer is kept alive on `hl`.
        unsafe { cmd.ResourceBarrier(&transitions) };
    }

    // Step 3: Decode any remaining uncached packed streams & all quantised vertex streams.
    let vertex_bytes = |v: u32| (u64::from(v) * 12).next_multiple_of(256);
    let total: u64 = tasks
        .iter()
        .map(|task| {
            task.packed_streams
                .iter()
                .map(|p| decoded_indices(p.triangles))
                .sum::<u64>()
                + task
                    .quantised_streams
                    .iter()
                    .map(|q| vertex_bytes(q.vertices))
                    .sum::<u64>()
        })
        .sum();
    if total == 0 {
        return Ok((None, ran_cached_decodes));
    }
    let Some(out) = buffer(
        total,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "ray tracing decoded inputs",
    ) else {
        // No buffer: structures with packed indices or quantised positions get none.
        tasks.retain(|task| {
            let keep = task.packed_streams.is_empty() && task.quantised_streams.is_empty();
            if !keep {
                forget(task.target_name);
            }
            keep
        });
        return Err(());
    };
    // SAFETY: a live buffer.
    let out_base = unsafe { out.GetGPUVirtualAddress() };
    let mut out_offset = 0u64;
    let mut ran_packed = false;
    if tasks.iter().any(|task| !task.packed_streams.is_empty()) {
        if !ran_cached_decodes {
            setup.decode.bind_on(cmd);
        }
        ran_packed = true;
    }
    for task in tasks.iter_mut() {
        for p in &task.packed_streams {
            let target = out_base + out_offset;
            dispatch(
                [p.triangles, u32::from(p.swap_corners), p.bias, 0],
                p.source,
                target,
                p.triangles.div_ceil(2).div_ceil(64).max(1),
            );
            task.host_geometries[p.geometry]
                .Anonymous
                .Triangles
                .IndexBuffer = target;
            out_offset += decoded_indices(p.triangles);
            Counted::IndicesDecoded.note();
        }
    }
    if tasks.iter().any(|task| !task.quantised_streams.is_empty()) {
        if rdna2_safe && ran_packed {
            // RDNA 2 errata: separate packed-index and quantised-position compute writes to `out`.
            // SAFETY: `cmd` is open and `out` is in `UNORDERED_ACCESS`.
            unsafe { cmd.ResourceBarrier(&[uav_barrier_for(&out)]) };
        }
        setup.positions.bind_on(cmd);
    }
    for task in tasks.iter_mut() {
        for q in &task.quantised_streams {
            let target = out_base + out_offset;
            dispatch(
                [q.vertices, q.stride, q.bias, 0],
                q.source,
                target,
                q.vertices.div_ceil(64).max(1),
            );
            task.host_geometries[q.geometry]
                .Anonymous
                .Triangles
                .VertexBuffer
                .StartAddress = target;
            out_offset += vertex_bytes(q.vertices);
            Counted::PositionsDecoded.note();
            Counted::PositionVertices.note_n(u64::from(q.vertices));
        }
    }
    Ok((Some(out), true))
}

/// What a top level's build reads of the instance pass: the rewritten instances' address, and
/// what it keeps of the bottom levels.
type InstanceTable = (u64, Arc<BottomKeep>, Arc<Vec<Arc<Slice>>>);

/// The instance pass reads a title buffer. Never move the build wait across that
/// read if scratch can overwrite it, even via a different placed resource.
fn independent_buffers(a: &Resource, a_alias: bool, b: &Resource, b_alias: bool) -> bool {
    a.as_raw() != b.as_raw() && !(a_alias && b_alias)
}

/// Cover the title's 16 + 16 + 6 TLAS calls (see `record`). Bound both
/// dimensions to 16, so the proof visits at most 256 job/range pairs.
/// Larger batches retain the ordinary wait without scanning any pairs.
const INSTANCE_WAIT_LIMIT: usize = 16;

/// Only inline, pure TLAS calls with title scratch. Each title_scratch slice has
/// its owning Shadow in scratch_refreshes. Check *every* source against the
/// entire batch, including scratch assigned to another TLAS. Reject snapshots,
/// missing provenance and private scratch (which can fail allocation later).
fn can_fold_instance_wait(tasks: &[Job], scratch_refreshes: &[(Arc<Shadow>, u64, u64)]) -> bool {
    if tasks.is_empty()
        || tasks.len() > INSTANCE_WAIT_LIMIT
        || scratch_refreshes.len() > INSTANCE_WAIT_LIMIT
        || scratch_refreshes.len() < tasks.len()
    {
        return false;
    }
    tasks.iter().all(|task| {
        let (true, Some(slice)) = (task.top, task.scratch_slice) else {
            return false;
        };
        let source = match (&task.instance_copy, task.instance_source) {
            (Some((copy, at, _)), Some((gpu, _))) if copy.gpu(*at) == gpu => Some(copy),
            (None, None) if task.count == 0 => None,
            _ => return false,
        };
        let mut found = false;
        for (scratch, at, len) in scratch_refreshes {
            found |= slice == (scratch.gpu(*at), *len);
            if let Some(input) = source
                && !independent_buffers(
                    &input.buffer,
                    input.may_alias(),
                    &scratch.buffer,
                    scratch.may_alias(),
                )
            {
                return false;
            }
        }
        found
    })
}

/// Local to one command list and one Batched2X call. The first actual dispatch
/// can use the build's global UAV barrier in place of its pool-only barrier.
/// A repeated slice still needs a new pool barrier after the prior dispatch.
struct InstanceWaits {
    merged: bool,
    fold: bool,
    written: Vec<(u64, u64)>,
}

impl InstanceWaits {
    fn before_write(
        &mut self,
        pool: &Resource,
        slice: (u64, u64),
    ) -> Option<D3D12_RESOURCE_BARRIER> {
        let first = self.written.is_empty();
        let wait = if first && self.merged && self.fold {
            Some(uav_barrier())
        } else if first
            || !self.merged
            || self
                .written
                .iter()
                .any(|&(lo, hi)| lo < slice.1 && slice.0 < hi)
        {
            self.written.clear();
            Some(uav_barrier_for(pool))
        } else {
            None
        };
        self.written.push(slice);
        wait
    }

    fn needs_build_wait(&self) -> bool {
        // No upload, allocation or actual dispatch means no earlier global wait.
        !self.merged || !self.fold || self.written.is_empty()
    }
}

/// Gives every top level its instance array and records the instance pass for those with
/// instances, all writing into one buffer for the call (each top level's rewritten instances
/// on 256 bytes). Returns, by task index, what each top level's build reads, and the buffer when
/// any pass wrote into it.
fn write_instances(
    setup: &Setup,
    hl: &HostList,
    cmd: &ID3D12GraphicsCommandList,
    tasks: &mut [Job],
    waits: &mut InstanceWaits,
) -> (Vec<(usize, InstanceTable)>, Option<ID3D12Resource>) {
    let mut tables = Vec::new();
    let rewritten_bytes = |count: u32| (u64::from(count) * 64).max(256).next_multiple_of(256);
    let mut total = 0u64;
    for task in tasks.iter_mut() {
        // An empty top level gets its array too: a list recorded while it was empty binds it
        // and may run after a build with instances.
        if task.top {
            task.instance_slice = instance_array(task);
        }
        if task.instance_source.is_some() && task.instance_slice.is_some() {
            total += rewritten_bytes(task.count);
        }
    }
    let batch = if total == 0 {
        None
    } else {
        buffer(
            total,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ray tracing instances",
        )
    };
    let Some(batch) = batch else {
        return (tables, None);
    };
    // SAFETY: a live buffer.
    let batch_base = unsafe { batch.GetGPUVirtualAddress() };
    let pool = &setup.copies.pool;
    let misses = setup.counts.gpu + u64::from(sites::RT_COUNTS) * 4;
    let use_hash =
        setup.copies.instances_hash.is_some() && crate::perf_flags::opt_rt_hash_instances();
    // The bottom-level table, fetched (and uploaded) once per call:
    // `(pairs_or_hash_gpu, offsets_gpu, count_or_mask, entry_count, keep, copies)`.
    #[allow(clippy::type_complexity)]
    let mut bottoms: Option<(u64, u64, u32, u32, Arc<BottomKeep>, Arc<Vec<Arc<Slice>>>)> = None;
    let mut cursor = 0u64;
    let mut wrote_any = false;
    for (index, task) in tasks.iter_mut().enumerate() {
        let (Some((source, bias)), Some(array)) =
            (task.instance_source, task.instance_slice.clone())
        else {
            continue;
        };
        let into = batch_base + cursor;
        cursor += rewritten_bytes(task.count);
        if bottoms.is_none() {
            let table = live();
            let entries = (table.pairs.len() / 2) as u32;
            let (primary_at, secondary_at, param1) = if use_hash {
                let hash_at = match &table.uploaded {
                    Some((uploaded, _, _, hash_at)) => {
                        hl.keep(uploaded);
                        *hash_at
                    }
                    None => {
                        let bytes = (table.hash_slots.len() as u64 * 4).max(32);
                        let Some((at, cpu)) = hl.scratch(bytes) else {
                            continue;
                        };
                        // SAFETY: upload memory the list holds, large enough for `hash_slots`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                table.hash_slots.as_ptr().cast::<u8>(),
                                cpu,
                                table.hash_slots.len() * 4,
                            )
                        };
                        at
                    }
                };
                if let Some(hash_pass) = &setup.copies.instances_hash {
                    hash_pass.bind_on(cmd);
                }
                (hash_at, 0u64, table.hash_mask)
            } else {
                let (pairs_at, offsets_at) = match &table.uploaded {
                    Some((uploaded, pairs_at, offsets_at, _)) => {
                        hl.keep(uploaded);
                        (*pairs_at, *offsets_at)
                    }
                    None => {
                        let Some((pairs_at, cpu)) =
                            hl.scratch((table.pairs.len() as u64 * 8).max(16))
                        else {
                            continue;
                        };
                        // SAFETY: upload memory the list holds, large enough for the pairs.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                table.pairs.as_ptr().cast::<u8>(),
                                cpu,
                                table.pairs.len() * 8,
                            )
                        };
                        let Some((offsets_at, cpu)) =
                            hl.scratch((table.copy_offsets.len() as u64 * 4).max(16))
                        else {
                            continue;
                        };
                        // SAFETY: as above, for the offsets.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                table.copy_offsets.as_ptr().cast::<u8>(),
                                cpu,
                                table.copy_offsets.len() * 4,
                            )
                        };
                        (pairs_at, offsets_at)
                    }
                };
                setup.copies.instances.bind_on(cmd);
                (pairs_at, offsets_at, entries)
            };
            #[cfg(feature = "diagnostics")]
            super::hits::count_instances(&task.read_instances, &table.pairs, &table.copy_offsets);
            bottoms = Some((
                primary_at,
                secondary_at,
                param1,
                entries,
                Arc::clone(&table.keep),
                Arc::clone(&table.copies),
            ));
        }
        let Some((primary_at, secondary_at, param1, entries, keep, copies)) = bottoms.clone()
        else {
            continue;
        };
        hl.hold(Box::new(Arc::clone(&array)));
        let constants = if use_hash {
            [task.count, param1, bias, entries]
        } else {
            [task.count, param1, bias, 0]
        };
        let slice = (array.at, array.at + array.len);
        // SAFETY: an open list; every address is of a live buffer the list holds.
        unsafe {
            cmd.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            cmd.SetComputeRootShaderResourceView(1, source - u64::from(bias));
            if use_hash {
                cmd.SetComputeRootShaderResourceView(2, primary_at);
                cmd.SetComputeRootUnorderedAccessView(3, into);
                cmd.SetComputeRootUnorderedAccessView(4, misses);
                cmd.SetComputeRootUnorderedAccessView(5, pool.gpu + array.at);
            } else {
                cmd.SetComputeRootShaderResourceView(2, primary_at);
                cmd.SetComputeRootShaderResourceView(3, secondary_at);
                cmd.SetComputeRootUnorderedAccessView(4, into);
                cmd.SetComputeRootUnorderedAccessView(5, misses);
                cmd.SetComputeRootUnorderedAccessView(6, pool.gpu + array.at);
            }
            if let Some(wait) = waits.before_write(&pool.resource, slice) {
                cmd.ResourceBarrier(&[wait]);
            }
            cmd.Dispatch(task.count.div_ceil(64), 1, 1);
        }
        hl.keep(&setup.counts.resource);
        Positions::ArraysWritten.note();
        wrote_any = true;
        tables.push((index, (into, keep, copies)));
    }
    (tables, wrote_any.then_some(batch))
}

/// One build to record: its description, its task and its compacted-size qword.
type PlannedBuild = (
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    usize,
    Option<u32>,
);

/// Whether an intervening UAV barrier must be emitted before build `build_index` inside one
/// `BuildRaytracingAccelerationStructure` wave. Strictly scoped to AMD RDNA 2 (`<= 4` concurrent
/// RT builds per barrier) so NVIDIA, Intel, RDNA 3, and RDNA 4 emit zero mid-wave drains.
#[inline]
pub(super) const fn needs_mid_wave_rt_barrier(build_index: usize, rdna2_rt_safe: bool) -> bool {
    rdna2_rt_safe
        && build_index > 0
        && build_index.is_multiple_of(super::superbatch::RDNA2_MAX_CONCURRENT_RT_BUILDS)
}

/// Maximum deferred BLAS compactions drained in one call (`4` under RDNA 2 safe mode, `16` otherwise).
#[cfg(test)]
#[inline]
pub(super) const fn deferred_compaction_batch_limit(rdna2_rt_safe: bool) -> usize {
    super::blas_compact::wave_count_limit(rdna2_rt_safe)
}

/// Pure staging plan for `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PostBuildStagingPlan {
    pub(super) active_bytes: u64,
    pub(super) needs_uav_staging: bool,
    pub(super) zero_init_prefix_bytes: u64,
}

/// Computes whether a post-build compacted-size wave requires a zero-initialized `DEFAULT` UAV
/// staging buffer (strictly on AMD RDNA 2) vs direct `shared_scratch` L0 output (all other GPUs).
#[inline]
pub(super) const fn plan_post_build_staging(
    qwords: u64,
    rdna2_rt_safe: bool,
) -> PostBuildStagingPlan {
    let active_bytes = qwords.saturating_mul(8);
    let needs_uav_staging = rdna2_rt_safe && qwords > 0;
    PostBuildStagingPlan {
        active_bytes,
        needs_uav_staging,
        zero_init_prefix_bytes: if needs_uav_staging { active_bytes } else { 0 },
    }
}

/// Post-build compacted-size buffer bundle for one RT build wave.
///
/// - Non-RDNA 2 (`uav_staging: None`): writes directly to `readback` (`shared_scratch` L0).
/// - AMD RDNA 2 (`uav_staging: Some(uav)`): writes strictly into a GPU-zeroed `D3D12_HEAP_TYPE_DEFAULT`
///   UAV buffer first, then drains `UAV -> COPY_SOURCE` and copies `[0 .. active_bytes)` into `readback`.
struct PostBuildBuffer {
    readback: Arc<SizeBuffer>,
    uav_staging: Option<ID3D12Resource>,
    active_bytes: u64,
    zero_init_prefix_bytes: u64,
}

impl PostBuildBuffer {
    #[inline]
    fn build_dest_base(&self) -> u64 {
        let target = self.uav_staging.as_ref().unwrap_or(&self.readback.resource);
        // SAFETY: live D3D12 buffer held by `self` and kept on `hl`.
        unsafe { target.GetGPUVirtualAddress() }
    }

    #[inline]
    fn gpu_copy_source(&self) -> &ID3D12Resource {
        self.uav_staging.as_ref().unwrap_or(&self.readback.resource)
    }
}

/// Drains ready static `ALLOW_COMPACTION` BLASes through [`super::blas_compact`],
/// verifying build-fence completion before reading `POSTBUILD_INFO_COMPACTED_SIZE`,
/// executing `CopyRaytracingAccelerationStructure(..., MODE_COMPACT)`, and retiring
/// uncompacted source buffers strictly after copy-fence completion via the COM reaper.
fn drain_deferred_compactions(
    hl: &HostList,
    l4: &ID3D12GraphicsCommandList4,
    rdna2_safe: bool,
) -> bool {
    super::blas_compact::drain_and_compact(hl, l4, rdna2_safe, uav_barrier_for)
}

/// [`record`] onto `cmd` (`hl.list` inline, or `hl.async_rt`'s hardware compute
/// command list when `async_scratches` is `Some`); returns `(ran_pass, ran_omm_heaps, dxr_builds)`.
#[allow(clippy::too_many_arguments)]
fn record_jobs_on(
    setup: &Setup,
    hl: &HostList,
    cmd: &ID3D12GraphicsCommandList,
    l4: &ID3D12GraphicsCommandList4,
    async_zones: Option<&crate::cardzones::ListZones>,
    mut tasks: Vec<Job>,
    rehydrate: bool,
    fold_instance_wait: bool,
    async_scratches: Option<&mut Vec<crate::pegasus_async::ScratchBuf>>,
    absorbed_barriers: u32,
) -> (bool, bool, u32) {
    let _zone = pegasus_tracy::zone!("ray tracing: record host builds");
    let rdna2_safe = crate::host::Host::rt_safe_enabled();
    if rdna2_safe && async_zones.is_none() {
        // RDNA 2 errata: flush any deferred title barriers and globally drain prior copy/UAV
        // writes on this list before RT host prep (`drain_deferred_compactions`, `decode_inputs`,
        // `write_instances`, and post-build UAV zero-init).
        let full = if hl.is_compute_type() {
            crate::barriers::FULL.for_compute()
        } else {
            crate::barriers::FULL
        };
        crate::barriers::record_all_raw(hl.d3d_list_v7(), &[full], &[], &[]);
        hl.barrier_recorded();
        hl.mark_non_pure_barrier();
    }
    let mut ran_pass = drain_deferred_compactions(hl, l4, rdna2_safe);
    let mut ran_omm_heaps = false;
    place_transforms(hl, &mut tasks);
    if tasks.is_empty() {
        return (ran_pass, false, 0);
    }
    // Keep retained source `Shadow` buffers alive on `hl` for any deferred static rebuild jobs.
    // Never force `Shadow::refresh` on `uv_vb_srv` here: `mirror_by(..., MirrorCause::Draw)`
    // already populates static UV copies on first use, while dynamic GPU-written vertex/groom
    // buffers must never be overwritten from CPU title memory.
    for task in &tasks {
        if task.omm_deferred_rebuild {
            for shadow in &task.source_shadows {
                hl.keep(&shadow.buffer);
            }
        }
    }
    build_stats(tasks.iter().map(|j| Recorded {
        top: j.top,
        flags: j.flags,
        instances: j.count,
        geometries: &j.host_geometries,
    }));
    // Buffers our passes wrote, moved to shader reads before the builds.
    let mut to_read: Vec<ID3D12Resource> = Vec::new();
    let has_decode_work = tasks
        .iter()
        .any(|t| !t.packed_streams.is_empty() || !t.quantised_streams.is_empty());
    let has_pre_build_compute = has_decode_work
        || (async_zones.is_none()
            && setup.omm_baker.is_some()
            && tasks.iter().any(|t| !t.omm_bake_reqs.is_empty()));
    if absorbed_barriers > 0 && has_pre_build_compute {
        // Ensure any absorbed scratch UAV barrier still orders prior GPU UAV writes ahead of
        // `decode_inputs` and DXR 1.2 OMM GPU baking when a fused super-batch runs compute passes.
        // SAFETY: an open command list.
        unsafe { l4.ResourceBarrier(&[uav_barrier()]) };
    }
    let decoded_buf = match decode_inputs(setup, hl, cmd, &mut tasks, rdna2_safe) {
        Ok((decoded, ran_decode)) => {
            ran_pass |= ran_decode;
            decoded
        }
        Err(()) => None,
    };

    // Execute DXR 1.2 OMM GPU compute baking & `OPACITY_MICROMAP_ARRAY` builds on DIRECT lists.
    if async_zones.is_none()
        && let Some(baker) = &setup.omm_baker
    {
        let mut all_reqs: Vec<super::omm::BakeRequest> = Vec::new();
        for (t_idx, task) in tasks.iter_mut().enumerate() {
            for mut req in std::mem::take(&mut task.omm_bake_reqs) {
                req.task_index = t_idx;
                // SAFETY: `task.host_geometries` are triangle descriptors (`decode_inputs` just
                // populated `IndexBuffer` for packed format-53 geometries!).
                let tri = unsafe { task.host_geometries[req.geom_index].Anonymous.Triangles };
                req.index_gpu = tri.IndexBuffer;
                all_reqs.push(req);
            }
        }
        if !all_reqs.is_empty() {
            // Transition `decoded` now if present so `omm_bake` reads decoded R16 IBs cleanly
            // without a second transition later.
            if let Some(decoded) = decoded_buf {
                hl.keep(&decoded);
                // SAFETY: `decoded` was created in `UNORDERED_ACCESS` and written by `decode_inputs`.
                unsafe {
                    cmd.ResourceBarrier(&[transition(
                        &decoded,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )]);
                }
            }
            let budget = super::omm::active_policy().budget_bytes;
            let (baked, did_heaps) =
                super::omm::execute_bake_batch(setup, baker, hl, cmd, l4, all_reqs, budget);
            ran_omm_heaps |= did_heaps;
            ran_pass |= did_heaps;
            for (t_idx, g_idx, entry) in baked {
                let task = &mut tasks[t_idx];
                if g_idx < task.omm_entries.len() {
                    if entry.has_live_omm() {
                        task.omm_uses_triangles = true;
                    }
                    task.omm_entries[g_idx] = Some(entry);
                }
            }
        } else if let Some(decoded) = decoded_buf {
            to_read.push(decoded);
        }
    } else {
        for task in &mut tasks {
            task.omm_bake_reqs.clear();
        }
        if let Some(decoded) = decoded_buf {
            to_read.push(decoded);
        }
    }

    // Build pinned DXR 1.2 `OmmBuildBacking`s and compute exact OMM BLAS prebuild sizes
    // (skipped cleanly for steady-state `0x2b` refits that carry cached `OmmBundle` sizes).
    let mut omm_backings: Vec<Option<super::omm::OmmBuildBacking>> =
        (0..tasks.len()).map(|_| None).collect();
    for (index, task) in tasks.iter_mut().enumerate() {
        if !task.top && task.omm_uses_triangles {
            let backing = super::omm::OmmBuildBacking::from_geometries(
                &task.host_geometries,
                &task.omm_entries,
                &task.omm_force_opaque,
            );
            if !task.omm_sizes_cached {
                let sizing_inputs = backing.build_inputs(task.flags & !PERFORM_UPDATE);
                // SAFETY: `backing` is alive throughout the prebuild query; ABI verified on RTX 5090.
                unsafe {
                    setup.device.GetRaytracingAccelerationStructurePrebuildInfo(
                        &sizing_inputs,
                        &mut task.sizes,
                    );
                }
            }
            omm_backings[index] = Some(backing);
        } else if task.sizes.ResultDataMaxSizeInBytes == 0 {
            size_job(setup, task);
        }
    }

    let barriers_merged = !rdna2_safe && crate::perf_flags::opt_rt_barriers();
    let mut waits = InstanceWaits {
        merged: barriers_merged,
        fold: !rdna2_safe && fold_instance_wait,
        written: Vec::new(),
    };
    let (tables, instances_buffer) = write_instances(setup, hl, cmd, &mut tasks, &mut waits);
    ran_pass |= instances_buffer.is_some();
    to_read.extend(instances_buffer);
    for w in &to_read {
        hl.keep(w);
    }

    // A qword of the call's post-build buffer for every structure built with ALLOW_COMPACTION
    // (a qword taken by a structure dropped below stays unused). With merged barriers, in-place
    // refits that already have a full build's size and that the title asks nothing of get none.
    let wants_size = |task: &Job, records: Option<&Records>| {
        let flagged = task.flags & ALLOW_COMPACTION != 0;
        let refit_with_size = task.updating()
            && records
                .and_then(|r| r.get(&task.target_name))
                .is_some_and(|s| {
                    s.is_top == task.top && s.takes_updates && s.compaction.full.is_some()
                });
        flagged && (!barriers_merged || !task.size_asks.is_empty() || !refit_with_size)
    };
    #[allow(clippy::type_complexity)]
    let (qwords, standing_snaps): (
        u32,
        Vec<
            Option<(
                bool,
                bool,
                u64,
                ID3D12Resource,
                u64,
                Option<Arc<SlabLease>>,
                Option<Arc<ChunkHold>>,
                Option<Arc<Slice>>,
            )>,
        >,
    ) = {
        let records = map_read();
        let qwords = tasks
            .iter()
            .filter(|task| wants_size(task, records.as_ref()))
            .count() as u32;
        let snaps = tasks
            .iter()
            .map(|task| {
                records
                    .as_ref()
                    .and_then(|r| r.get(&task.target_name))
                    .map(|record| {
                        (
                            record.is_top,
                            record.takes_updates,
                            record.bytes,
                            record.buffer.clone(),
                            record.address,
                            record.slab_range.clone(),
                            record.mapping.clone(),
                            record.positions.clone(),
                        )
                    })
            })
            .collect();
        (qwords, snaps)
    };
    let post = if qwords == 0 {
        None
    } else {
        post_build(u64::from(qwords), rdna2_safe)
    };
    let mut qwords_given = 0u32;

    let mut planned: Vec<PlannedBuild> = Vec::new();
    // Each build's scratch: the title's host address, or an offset into the layer's buffer.
    let mut scratch_of: Vec<Result<u64, u64>> = Vec::new();
    let mut own_scratch = 0u64;
    // Bottom levels whose copy of positions the triangles pass writes, by task index.
    let mut copies_to_write: Vec<(usize, Arc<Slice>)> = Vec::new();
    // Top levels built: what their view-heap slots switch to.
    #[allow(clippy::type_complexity)]
    type Keeps = (Option<Arc<ChunkHold>>, Option<Arc<BottomKeep>>);
    type BuiltTop = (u64, Resource, u64, Keeps);
    let mut tops: Vec<BuiltTop> = Vec::new();

    // Stage 1 (unlocked): evaluate updates/decimation and allocate any new slab leases off the
    // `RECORDS` write lock so VRAM allocation never blocks other threads reading RT records.
    struct StagedTask {
        index: usize,
        flags: u32,
        updating: bool,
        compaction_allowed: bool,
        host_build_inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
        target: Option<(ID3D12Resource, u64, Option<Arc<SlabLease>>)>,
        instances: Option<(u64, Arc<BottomKeep>, Arc<Vec<Arc<Slice>>>)>,
    }
    let mut to_forget: Vec<u64> = Vec::new();
    let mut staged: Vec<StagedTask> = Vec::with_capacity(tasks.len());
    let mut table_at = 0usize;
    for ((index, task), standing) in tasks.iter().enumerate().zip(standing_snaps) {
        let instances = next_indexed(&tables, &mut table_at, index);
        if task.top && task.count != 0 && (task.instance_slice.is_none() || instances.is_none()) {
            // No room for its instance array (counted there), or no instance pass ran.
            if task.instance_slice.is_some() {
                Rejection::NoHostCopy.refused();
            }
            to_forget.push(task.target_name);
            continue;
        }
        let mut flags = task.flags;
        let standing_slab_update_ok =
            !task.omm_uses_triangles || standing.as_ref().is_some_and(|s| s.5.is_some());
        if task.updating()
            && (!standing.as_ref().is_some_and(|s| s.0 == task.top && s.1)
                || !standing_slab_update_ok)
        {
            Counted::UpdateWithoutSource.note();
            flags &= !PERFORM_UPDATE;
        }
        let updating = flags & PERFORM_UPDATE != 0;

        // Priority-staggered distant non-opaque foliage BLAS refit decimation (opt-in via
        // `PEGASUS_RT_REFIT_STRIDE=2..=4` or `PEGASUS_OPT_RT_REFIT_STRIDE=2..=4`; default `1`
        // keeps every foliage BLAS at full 1/1 rate for console visual parity).
        if !rehydrate && !task.top && updating {
            let refit_stride = crate::perf_flags::rt_refit_stride();
            if refit_stride > 1 {
                let foliage_majority = super::vault::is_foliage_majority(&task.host_geometries);
                let has_valid_standing = standing
                    .as_ref()
                    .is_some_and(|s| !s.0 && s.1 && s.7.is_some());
                let dist_sq = if foliage_majority && has_valid_standing {
                    super::vault::cached_blas_dist_sq(task.target_name)
                } else {
                    None
                };
                if super::vault::should_skip_foliage_refit(
                    task.target_name,
                    super::vault::refit_epoch(),
                    refit_stride,
                    foliage_majority,
                    dist_sq,
                    has_valid_standing,
                    !task.size_asks.is_empty(),
                ) {
                    if let Some((_, _, _, ref buf, _, ref lease, ref map_hold, ref pos)) = standing
                    {
                        hl.keep(buf);
                        keep_span(hl, map_hold);
                        if let Some(l) = lease {
                            hl.hold(Box::new(Arc::clone(l)));
                        }
                        if let Some(p) = pos {
                            hl.hold(Box::new(Arc::clone(p)));
                        }
                    }
                    super::vault::note_refit_decimated();
                    continue;
                }
            }
            super::vault::note_refit_full();
        }

        let compaction_allowed = flags & ALLOW_COMPACTION != 0;
        let sizes = task.sizes;
        let host_build_inputs = if let Some(backing) = &omm_backings[index] {
            backing.build_inputs(flags)
        } else {
            host_inputs(
                task.top,
                flags,
                task.count,
                &task.host_geometries,
                instances.map_or(0, |t| t.0),
            )
        };
        // Where it is built: a title-allocated structure at its name in its block (an update
        // stays in place); a prebuilt or OMM slab-backed one into the slab range it already has
        // when that is large enough (or always in-place for `PERFORM_UPDATE` on a standing slab),
        // else into a new range, the old one going when the new record replaces it.
        // Deferred static upgrades/reverts ALWAYS take a fresh slab so in-flight TLASes never race.
        let target: Option<(ID3D12Resource, u64, Option<Arc<SlabLease>>)> = match &task.host_block {
            Some(_)
                if !task.top
                    && !updating
                    && task
                        .mapping
                        .as_ref()
                        .is_some_and(|(_, mapped)| sizes.ResultDataMaxSizeInBytes > *mapped)
                    && sizes.ResultDataMaxSizeInBytes <= MAX_SLAB_FALLBACK_BYTES =>
            {
                // Update lost its standing source between `built()` and Stage 1, promoting it to a
                // full build larger than the mapped arena range; route safely to a `SlabLease`.
                SlabLease::for_structure(sizes.ResultDataMaxSizeInBytes)
                    .map(|lease| (lease.resource.clone(), lease.gpu, Some(Arc::new(lease))))
            }
            Some(block) => Some((block.clone(), task.target_name, None)),
            None if task.omm_deferred_rebuild => {
                SlabLease::for_structure(sizes.ResultDataMaxSizeInBytes)
                    .map(|lease| (lease.resource.clone(), lease.gpu, Some(Arc::new(lease))))
            }
            None => match standing.filter(|s| {
                s.0 == task.top
                    && s.5.is_some()
                    && (updating || s.2 >= sizes.ResultDataMaxSizeInBytes)
            }) {
                Some((_, _, _, buffer, address, slab_range, _, _)) => {
                    if rehydrate {
                        Counted::RehydrateInPlace.note();
                    }
                    Some((buffer, address, slab_range))
                }
                None => SlabLease::for_structure(sizes.ResultDataMaxSizeInBytes)
                    .map(|lease| (lease.resource.clone(), lease.gpu, Some(Arc::new(lease)))),
            },
        };
        staged.push(StagedTask {
            index,
            flags,
            updating,
            compaction_allowed,
            host_build_inputs,
            target,
            instances: instances.map(|t| (t.0, Arc::clone(&t.1), Arc::clone(&t.2))),
        });
    }

    // Stage 2 (single batched `RECORDS` write lock for the entire build batch).
    let mut blas_shapes_batch: Vec<(u64, super::omm::BlasShape)> = Vec::new();
    let mut compact_queue: Vec<(u64, u64, bool)> = Vec::new();
    let mut diag_built: Vec<(usize, bool)> = Vec::new();
    if !to_forget.is_empty() || !staged.is_empty() {
        let mut guard = map();
        let records = guard.get_or_insert_with(BTreeMap::new);
        for name in to_forget {
            gone(records, name);
        }
        for item in staged {
            let index = item.index;
            let task = &tasks[index];
            let flags = item.flags;
            let updating = item.updating;
            let compaction_allowed = item.compaction_allowed;
            let sizes = task.sizes;
            let Some((target_buffer, address, slab_range)) = item.target else {
                gone(records, task.target_name);
                continue;
            };
            let standing_bytes = records.get(&task.target_name).map(|s| s.bytes);
            // In a reserved block the build may write only the bytes its mapping was taken for at
            // the call: an update the structure no longer takes is a full build here, larger than
            // the mapping, and is refused as too large (bottom-level BLASes already fell back to
            // a `SlabLease` in Stage 1 above).
            if slab_range.is_none()
                && let Some((_, mapped)) = &task.mapping
            {
                let writes = if updating {
                    standing_bytes.unwrap_or(sizes.ResultDataMaxSizeInBytes)
                } else {
                    sizes.ResultDataMaxSizeInBytes
                };
                if writes > *mapped {
                    Counted::TooLarge.note();
                    gone(records, task.target_name);
                    continue;
                }
            }
            let scratch_need = if updating {
                sizes.UpdateScratchDataSizeInBytes
            } else {
                sizes.ScratchDataSizeInBytes
            };
            match task.scratch_slice {
                // An update promoted to a full build needs full-build scratch, which can exceed
                // the title's update-sized scratch slice; bottom-level BLASes fall back cleanly
                // to our own scratch ring instead of dropping the BLAS.
                Some((_, given)) if scratch_need > given && !task.top => {
                    scratch_of.push(Err(own_scratch));
                    own_scratch += scratch_need.max(1).next_multiple_of(256);
                }
                Some((_, given)) if scratch_need > given => {
                    Counted::ScratchShort.note();
                    gone(records, task.target_name);
                    continue;
                }
                Some((title_scratch_at, _)) => scratch_of.push(Ok(title_scratch_at)),
                None => {
                    scratch_of.push(Err(own_scratch));
                    own_scratch += scratch_need.max(1).next_multiple_of(256);
                }
            }
            // A slab range keeps its size; an update keeps the structure's.
            let bytes = match (&slab_range, updating) {
                (Some(lease), _) => lease.len,
                (None, true) => standing_bytes.unwrap_or(sizes.ResultDataMaxSizeInBytes),
                (None, false) => sizes.ResultDataMaxSizeInBytes,
            };
            hl.keep(&target_buffer);
            let mapping = if slab_range.is_some() {
                None
            } else {
                task.mapping.as_ref().map(|m| Arc::clone(&m.0))
            };
            keep_span(hl, &mapping);
            // A prebuilt structure's range is not handed out again before this list has run, should
            // its memory be taken back first.
            if let Some(lease) = &slab_range {
                hl.hold(Box::new(Arc::clone(lease)));
            }
            let keep = item.instances.as_ref().map(|t| Arc::clone(&t.1));
            if let Some(keep) = &keep {
                keep_holds(hl, keep);
            }
            let bottom_copies = item.instances.as_ref().map(|t| Arc::clone(&t.2));
            if let Some(copies) = &bottom_copies {
                hl.hold(Box::new(Arc::clone(copies)));
            }
            // A bottom level's copy of positions goes into its own range again where it is built in
            // place (an update always is) and the range is large enough, else into a new one. A top
            // level built earlier keeps the range it was built with, so a structure whose copy moved
            // is read through the old copy until the next top-level build.
            let chosen_positions = if task.top {
                task.instance_slice.clone()
            } else {
                let (len, triangles) = copy_len(&task.host_geometries);
                let reusable = records
                    .get(&task.target_name)
                    .filter(|s| s.address == address)
                    .and_then(|s| s.positions.clone())
                    .filter(|p| p.len >= len);
                let chosen = match (triangles, reusable) {
                    (0, _) => None,
                    (_, Some(reused)) => {
                        Positions::CopiesInPlace.note();
                        Some(reused)
                    }
                    (_, None) => allocate(len, triangles, false),
                };
                if let Some(copy) = &chosen {
                    copies_to_write.push((index, Arc::clone(copy)));
                }
                chosen
            };
            let size_slot = post
                .as_ref()
                .filter(|_| wants_size(task, Some(records)) && qwords_given < qwords)
                .map(|sizes_buffer| {
                    qwords_given += 1;
                    (Arc::clone(&sizes_buffer.readback), qwords_given - 1)
                });
            let qword = size_slot.as_ref().map(|s| s.1);
            if task.top {
                let keeps = (mapping.clone(), keep.clone());
                tops.push((task.target_name, target_buffer.clone(), address, keeps));
            }
            // An update keeps the full build's size slot of what it updates; its own is its newest.
            let before = records.get(&task.target_name);
            if updating && before.is_some_and(|s| s.compaction.resized()) {
                Counted::UpdateResized.note();
            }
            let compaction = if updating {
                Compaction {
                    allowed: compaction_allowed,
                    full: before.and_then(|s| s.compaction.full.clone()),
                    latest: size_slot,
                }
            } else {
                Compaction {
                    allowed: compaction_allowed,
                    full: size_slot,
                    latest: None,
                }
            };
            let should_compact = !task.top
                && (flags & ALLOW_UPDATE) == 0
                && compaction_allowed
                && slab_range.is_some()
                && qword.is_some()
                && super::blas_compact::is_enabled();
            let has_omm_meta = task.omm_entries.iter().any(Option::is_some)
                || task.omm_force_opaque.iter().any(|&f| f);
            let omm_bundle = if !task.top && has_omm_meta {
                let bundle = if let Some(reused) = task.omm_reused_bundle.as_ref()
                    && reused.cached_result_bytes > 0
                {
                    Arc::clone(reused)
                } else {
                    Arc::new(super::omm::OmmBundle {
                        entries: task.omm_entries.clone(),
                        force_opaque: task.omm_force_opaque.clone(),
                        uses_omm_triangles: task.omm_uses_triangles,
                        material_sig: task.omm_material_sig,
                        cached_result_bytes: sizes.ResultDataMaxSizeInBytes,
                        cached_scratch_bytes: sizes.ScratchDataSizeInBytes,
                        cached_update_scratch: sizes.UpdateScratchDataSizeInBytes,
                    })
                };
                bundle.keep_on(hl);
                Some(bundle)
            } else {
                None
            };
            let has_non_opaque = !task.top
                && task
                    .host_geometries
                    .iter()
                    .any(|g| (g.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0) == 0);
            if !task.top {
                blas_shapes_batch.push((
                    task.target_name,
                    super::omm::BlasShape {
                        geom_count: task.host_geometries.len().min(u16::MAX as usize) as u16,
                        has_non_opaque: has_non_opaque
                            || omm_bundle.is_some()
                            || task.orig_non_opaque_mask != 0,
                        non_opaque_mask: task.orig_non_opaque_mask,
                        is_static: (rehydrate || task.omm_deferred_rebuild)
                            && (flags & ALLOW_UPDATE) == 0,
                        omm_or_forced: omm_bundle.is_some(),
                        material_sig: task.omm_material_sig,
                    },
                ));
            }
            let record = HostStructure {
                buffer: target_buffer,
                address,
                bytes,
                slab_range,
                mapping,
                is_top: task.top,
                takes_updates: flags & ALLOW_UPDATE != 0,
                keep,
                positions: chosen_positions,
                bottom_copies,
                compaction,
                vault_key: task.vault_key,
                vault_compacted: false,
                omm: omm_bundle,
            };
            put(records, task.target_name, record);
            if task.top && task.count >= 256 && pegasus_framegraph::has_hooks() {
                crate::omnissiah_rt_plugins::note_tlas(address);
            }
            if should_compact {
                compact_queue.push((task.target_name, bytes, task.vault_key.is_some()));
            }
            // The scratch address is filled in once the call's own scratch buffer exists.
            let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: address,
                SourceAccelerationStructureData: if updating { address } else { 0 },
                Inputs: item.host_build_inputs,
                ..Default::default()
            };
            planned.push((build, index, qword));
            match (rehydrate, task.top, updating) {
                (true, ..) => Counted::Rehydrated,
                (false, true, _) => Counted::TopBuilt,
                (false, false, true) => Counted::Updated,
                (false, false, false) => Counted::Built,
            }
            .note();
            diag_built.push((index, updating));
        }
    }
    // Stage 3 (unlocked): batch OMM shape publish and vault compaction queue updates.
    super::omm::register_blas_shapes_batch(&blas_shapes_batch);
    for &(index, updating) in &diag_built {
        let task = &mut tasks[index];
        if task.omm_reused_count > 0 {
            super::omm::note_reused_refit(task.omm_reused_count);
        }
        if task.omm_static_upgrade {
            super::omm::note_static_upgrade();
        }
        if task.omm_dynamic_upgrade {
            super::omm::note_dynamic_upgrade();
        }
        #[cfg(feature = "diagnostics")]
        remember_build(task, rehydrate, updating);
        #[cfg(not(feature = "diagnostics"))]
        let _ = updating;
    }
    if !compact_queue.is_empty() {
        let build_fence = crate::host::submission_marks().0.saturating_add(1);
        for (name, bytes, has_vault_key) in compact_queue {
            super::blas_compact::enqueue_built(name, build_fence, bytes, has_vault_key);
        }
    }

    if planned.is_empty() {
        if !to_read.is_empty() {
            let mut barriers = vec![
                uav_barrier_for(&setup.counts.resource),
                uav_barrier_for(&setup.copies.pool.resource),
            ];
            barriers.extend(to_read.iter().map(|w| {
                transition(
                    w,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )
            }));
            // SAFETY: an open list; the buffers are live and in unordered access.
            unsafe { cmd.ResourceBarrier(&barriers) };
        }
        return (ran_pass, ran_omm_heaps, 0);
    }
    // The layer's own scratch (pooled UAV scratch on async compute, or placed/committed for inline rehydrates).
    SCRATCH_PEAK.fetch_max(own_scratch, std::sync::atomic::Ordering::Relaxed);
    let (own_base, own_scratch_buffer): (u64, Option<ID3D12Resource>) = match own_scratch {
        0 => (0, None),
        bytes => {
            if let Some(pool_scratches) = async_scratches {
                match crate::pegasus_async::alloc_scratch(bytes) {
                    Some(buf) => {
                        let base = buf.gpu;
                        pool_scratches.push(buf);
                        (base, None)
                    }
                    None => {
                        let mut guard = map();
                        if let Some(records) = guard.as_mut() {
                            for (_, index, _) in &planned {
                                gone(records, tasks[*index].target_name);
                            }
                        }
                        return (ran_pass, ran_omm_heaps, 0);
                    }
                }
            } else if !hl.is_compute()
                && let Some((base, res)) = setup
                    .omm_scratch_ring
                    .as_ref()
                    .and_then(|ring| ring.alloc(bytes).map(|base| (base, ring.resource.clone())))
            {
                (base, Some(res))
            } else {
                match buffer(
                    bytes,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    "ray tracing scratch",
                ) {
                    Some(made) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { made.GetGPUVirtualAddress() };
                        (base, Some(made))
                    }
                    None => {
                        // The structures are recorded but will not be built this time: they end.
                        let mut guard = map();
                        if let Some(records) = guard.as_mut() {
                            for (_, index, _) in &planned {
                                gone(records, tasks[*index].target_name);
                            }
                        }
                        return (ran_pass, ran_omm_heaps, 0);
                    }
                }
            }
        }
    };
    // Pure TLAS can already have ordered prior AS, scratch and pool accesses
    // at the first instance dispatch. Its only output consumed by the builds
    // is the private descriptor buffer, still transitioned UAV -> SRV here.
    // Counts and position arrays are not DXR inputs and remain covered by the
    // unconditional post-build global barrier. All other paths wait here.
    if let Some(sizes) = &post
        && let Some(uav) = &sizes.uav_staging
    {
        // RDNA 2 errata: zero-initialize the active prefix `[0 .. active_bytes)` of the
        // `DEFAULT` UAV staging buffer from the CPU-zeroed L0 `readback` buffer before
        // `BuildRaytracingAccelerationStructure` writes `POSTBUILD_INFO_COMPACTED_SIZE`.
        hl.keep(uav);
        hl.keep(&sizes.readback.resource);
        // SAFETY: `readback.resource` starts in `COMMON` (CPU-zeroed) and `uav` starts in
        // `COPY_DEST`; both are kept alive on `hl`.
        unsafe {
            l4.ResourceBarrier(&[transition(
                &sizes.readback.resource,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            cmd.CopyBufferRegion(
                uav,
                0,
                &sizes.readback.resource,
                0,
                sizes.zero_init_prefix_bytes,
            );
        }
    }
    let mut before = Vec::with_capacity(to_read.len() + 3);
    if waits.needs_build_wait() {
        before.push(uav_barrier());
    }
    before.extend(to_read.iter().map(|w| {
        transition(
            w,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )
    }));
    if let Some(sizes) = &post {
        if let Some(uav) = &sizes.uav_staging {
            before.push(transition(
                uav,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
            before.push(transition(
                &sizes.readback.resource,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ));
        } else {
            before.push(transition(
                &sizes.readback.resource,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ));
        }
    }
    // SAFETY: an open list; those buffers are in unordered access and the post-build
    // buffer(s) are in the exact pre-build source states established above.
    unsafe { l4.ResourceBarrier(before.as_slice()) };
    if async_zones.is_none() {
        hl.mark_non_pure_barrier();
        hl.used_pipeline("[layer: host ray-tracing builds]");
    }
    if !copies_to_write.is_empty() {
        write_copies(
            &setup.copies,
            hl,
            cmd,
            async_zones,
            &tasks,
            &copies_to_write,
        );
        ran_pass = true;
        if rdna2_safe {
            // RDNA 2 errata: strictly order triangle-position copy compute dispatches before
            // `BuildRaytracingAccelerationStructure` so vertex reads and position-pool UAV writes
            // never overlap hardware RT builds.
            // SAFETY: an open command list.
            unsafe { l4.ResourceBarrier(&[uav_barrier()]) };
        }
    }
    match async_zones {
        Some(zones) => crate::cardzones::own_on(cmd, zones, "layer: ray-tracing structure builds"),
        None => crate::cardzones::own(hl, "layer: ray-tracing structure builds"),
    }
    // With merged barriers the post-build buffer moves to copy source right after the builds
    // only when some answer is copied on the card.
    let copied_on_card = barriers_merged
        && post.as_ref().is_some_and(|p| p.uav_staging.is_none())
        && planned.iter().any(|(_, index, qword)| {
            qword.is_some()
                && tasks[*index].size_asks.iter().any(|&dest| {
                    !crate::pieces::holds(dest, 8) && !crate::regions::owned(dest as usize, 8)
                })
        });
    let dxr_builds = planned.len() as u32;
    // SAFETY: an open list; structures, scratch and inputs live while the list holds them and
    // the geometry descriptions live through the calls.
    unsafe {
        let post_base = post.as_ref().map_or(0, PostBuildBuffer::build_dest_base);
        for (build_idx, ((build, _, qword), scratch)) in
            planned.iter_mut().zip(&scratch_of).enumerate()
        {
            if needs_mid_wave_rt_barrier(build_idx, rdna2_safe) {
                // RDNA 2 errata: never execute > 4 RT builds concurrently without an intervening
                // UAV barrier flush.
                l4.ResourceBarrier(&[uav_barrier()]);
            }
            build.ScratchAccelerationStructureData = match *scratch {
                Ok(title_at) => title_at,
                Err(offset) => own_base + offset,
            };
            let size_out =
                qword.map(
                    |q| D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                        InfoType:
                            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
                        DestBuffer: post_base + 8 * u64::from(q),
                    },
                );
            l4.BuildRaytracingAccelerationStructure(
                build,
                size_out.as_ref().map(std::slice::from_ref),
            );
            if async_zones.is_none() && hl.is_compute() {
                crate::queues::record_hw_dxr_build();
            }
        }
        // Global UAV barrier orders all built AS destinations, scratch buffers (title transient
        // scratch, OMM scratch ring, and own/async scratch), positions pool, and post-build info
        // writes before any subsequent build, trace, or transient-buffer reuse.
        if let Some(p) = &post
            && let Some(uav) = &p.uav_staging
        {
            // RDNA 2 staged post-build path: drain UAV writes -> COPY_SOURCE, copy active
            // compacted-size prefix into CPU-readable `readback`, and return `readback` to COMMON
            // while keeping `uav` in COPY_SOURCE for any GPU shadow answers below.
            l4.ResourceBarrier(&[
                uav_barrier(),
                transition(
                    uav,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
            ]);
            cmd.CopyBufferRegion(&p.readback.resource, 0, uav, 0, p.active_bytes);
            l4.ResourceBarrier(&[transition(
                &p.readback.resource,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        } else {
            match (&post, copied_on_card) {
                (Some(p), true) => l4.ResourceBarrier(&[
                    uav_barrier(),
                    transition(
                        &p.readback.resource,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    ),
                ]),
                _ => l4.ResourceBarrier(&[uav_barrier()]),
            }
        }
    }
    for (name, buffer, address, (mapping, keep)) in &tops {
        shown_built(hl, *name, buffer, *address, mapping, keep);
    }
    answer_size_asks(hl, cmd, post.as_ref(), &tasks, &planned, barriers_merged);
    if let Some(scratch) = &own_scratch_buffer {
        hl.keep(scratch);
    }
    drop(omm_backings);
    (ran_pass, ran_omm_heaps, dxr_builds)
}

/// Remembers a recorded build for the diagnostics report.
#[cfg(feature = "diagnostics")]
fn remember_build(task: &mut Job, rehydrate: bool, updating: bool) {
    if task.top {
        super::hits::top_built(task.target_name, std::mem::take(&mut task.read_instances));
        return;
    }
    let how = match (rehydrate, updating, task.updating()) {
        (true, _, _) => "rehydrated",
        (false, true, _) => "updated",
        (false, false, true) => "built (an update without a structure)",
        (false, false, false) => "built",
    };
    let geometries = task
        .host_geometries
        .iter()
        .zip(&task.title_sides)
        .enumerate()
        .map(|(g, (desc, source))| {
            // SAFETY: a triangle geometry.
            let D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                VertexFormat: vertex_dxgi,
                VertexBuffer: vertex_buffer,
                VertexCount: vertex_count,
                IndexFormat: index_dxgi,
                IndexCount: index_count,
                Transform3x4: transform_at,
                ..
            } = unsafe { desc.Anonymous.Triangles };
            super::hits::Geometry {
                vertex_format: vertex_dxgi.0 as u32,
                stride: vertex_buffer.StrideInBytes,
                vertices: vertex_count,
                index_format: index_dxgi.0 as u32,
                indices: index_count,
                transform: transform_at != 0,
                packed: task.packed_streams.iter().any(|p| p.geometry == g),
                quantised: task.quantised_streams.iter().any(|q| q.geometry == g),
                opaque: desc.Flags.0 & 1 != 0,
                source: *source,
            }
        })
        .collect();
    super::hits::bottom_built(task.target_name, how, geometries);
}

/// A post-build buffer bundle of `qwords` zeroed qwords; `None` (counted) when none can be made,
/// and then the call's structures have no compacted size.
///
/// Under `rdna2_safe`, allocates a dedicated `D3D12_HEAP_TYPE_DEFAULT` UAV staging buffer alongside
/// the CPU-readable `shared_scratch` readback buffer so RDNA 2 never writes post-build info directly
/// into L0/readback memory. On OOM for the staging buffer, returns `None` rather than falling back
/// to direct L0 UAV writes.
fn post_build(qwords: u64, rdna2_safe: bool) -> Option<PostBuildBuffer> {
    let plan = plan_post_build_staging(qwords, rdna2_safe);
    let shared_buffer = crate::host::host()?
        .shared_scratch(crate::hostmem::HostPool::RayTracing, plan.active_bytes);
    let Some((resource, data)) = shared_buffer else {
        Counted::OutOfMemory.note();
        return None;
    };
    let label = || String::from("host ray tracing: compacted sizes of one call");
    crate::host::name(&resource, label);
    // SAFETY: the mapping covers the whole buffer.
    unsafe { data.write_bytes(0, plan.active_bytes as usize) };
    let readback = Arc::new(SizeBuffer { resource, data });
    let uav_staging = if plan.needs_uav_staging {
        let uav = buffer(
            plan.active_bytes,
            D3D12_RESOURCE_STATE_COPY_DEST,
            "host ray tracing: RDNA2 post-build UAV staging",
        )?;
        Some(uav)
    } else {
        None
    };
    Some(PostBuildBuffer {
        readback,
        uav_staging,
        active_bytes: plan.active_bytes,
        zero_init_prefix_bytes: plan.zero_init_prefix_bytes,
    })
}

/// After the builds on `hl` (post-build sizes landed in `post`), answers each compacted-size
/// ask the title made of a structure built here: the qword is copied from `post` into the card
/// copy of the title's destination, marked as card-written so the layer puts it back into title
/// memory after the submission, where the title reads it two fills later
/// (`gbuf_readback_size_qword_then_alloc_q`). As with a title copy into such memory (`list.rs`
/// `copy_owned`), a buffer object there leaves its class first; a destination whose copy is the
/// card's own memory, or that has none, is not answered (counted).
fn answer_size_asks(
    hl: &HostList,
    cmd: &ID3D12GraphicsCommandList,
    post: Option<&PostBuildBuffer>,
    tasks: &[Job],
    planned: &[PlannedBuild],
    barriers_merged: bool,
) {
    let staged_uav = post.and_then(|sizes| sizes.uav_staging.as_ref());
    if let Some(sizes) = post {
        if staged_uav.is_none() && !barriers_merged {
            // SAFETY: an open list; this list's builds filled the buffer.
            unsafe {
                cmd.ResourceBarrier(&[
                    transition(
                        &sizes.readback.resource,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    ),
                    uav_barrier(),
                ]);
            }
        }
        hl.keep(&sizes.readback.resource);
        if let Some(uav) = staged_uav {
            hl.keep(uav);
        }
    }
    let mut copied_dsts: Vec<ID3D12Resource> = Vec::new();
    let mut any_dst_alias = false;
    for (_, index, qword) in planned {
        let task = &tasks[*index];
        if task.size_asks.is_empty() {
            continue;
        }
        let (Some(post), Some(qword)) = (post, qword) else {
            // Built without ALLOW_COMPACTION, or the call's post-build buffer could not be made.
            let why = if task.flags & ALLOW_COMPACTION == 0 {
                Counted::SizeUnflagged
            } else {
                Counted::SizeNoBuffer
            };
            why.note_n(task.size_asks.len() as u64);
            continue;
        };
        let at = 8 * u64::from(*qword);
        for &ask in &task.size_asks {
            let dest = ask;
            // A piece's address is not memory: refused.
            if crate::pieces::holds(ask, 8) {
                crate::pieces::refused(crate::pieces::RefusedWrite::PostBuild, ask, 8);
                continue;
            }
            crate::bufobj::destination(ask as usize, 8);
            // A slot of the title's staging buffer, memory the card owns: the size is stored
            // there when the list has run, and the slot remembers its answer for the title's own
            // copy of it into the readback buffer its CPU reads ([`size_copied`]).
            if crate::regions::owned(ask as usize, 8) {
                let qword_cpu = post.readback.data as usize + at as usize;
                hl.defer_write(
                    dest as *mut u8,
                    crate::queue::Written::MappedQword(qword_cpu),
                    8,
                );
                answered(dest, &post.readback, qword_cpu);
                continue;
            }
            let readable = crate::shadow::find(dest, 8)
                .filter(|c| c.left(dest) >= 8 && !c.owned() && !c.uploaded());
            let Some(copy) = readable else {
                Counted::SizeNoCopy.note();
                continue;
            };
            copy.refresh(hl, dest, 8, Ask::sized(Asker::RtRange, 8));
            copy.gpu_writes(hl, dest, 8);
            // SAFETY: an open list; both buffers live while the list holds them (the copy is kept
            // by its refresh).
            unsafe {
                cmd.CopyBufferRegion(
                    &copy.buffer,
                    copy.offset(dest),
                    post.gpu_copy_source(),
                    at,
                    8,
                )
            };
            any_dst_alias |= copy.may_alias();
            let raw = copy.buffer.as_raw();
            if copied_dsts.iter().all(|b| b.as_raw() != raw) {
                copied_dsts.push(copy.buffer.clone());
            }
            Counted::SizeGiven.note();
        }
    }
    if let Some(uav) = staged_uav {
        // Order any GPU shadow copy destinations via Enhanced barriers (never mixing Enhanced
        // barriers onto legacy-tracked `uav`), then return `uav` cleanly to `COMMON`.
        if !copied_dsts.is_empty() {
            if any_dst_alias {
                crate::barriers::wait(hl, crate::barriers::OwnWait::BehindCopy);
            } else {
                let dst_refs: Vec<&ID3D12Resource> = copied_dsts.iter().collect();
                crate::barriers::copy_plain_buffers_after(hl, &dst_refs, &[]);
            }
        }
        // SAFETY: an open list; `uav` is in `COPY_SOURCE` and kept alive on `hl`.
        unsafe {
            cmd.ResourceBarrier(&[
                uav_barrier(),
                transition(
                    uav,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
            ]);
        }
    } else if !barriers_merged {
        // SAFETY: an open list.
        unsafe { cmd.ResourceBarrier(&[uav_barrier()]) };
    } else if !copied_dsts.is_empty() {
        if any_dst_alias {
            crate::barriers::wait(hl, crate::barriers::OwnWait::BehindCopy);
        } else {
            let dst_refs: Vec<&ID3D12Resource> = copied_dsts.iter().collect();
            let src_refs: Vec<&ID3D12Resource> =
                post.iter().map(|p| &p.readback.resource).collect();
            crate::barriers::copy_plain_buffers_after(hl, &dst_refs, &src_refs);
        }
    }
}

/// Top-level sizes the title asked prebuilds for, and the largest instance count answered with
/// each ([`prebuild`]). The title sizes a top level's memory once, by a prebuild of its capacity
/// (`xmem_bvh_tlas_prebuild`), and builds any count up to that there.
static TOP_ASKS: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::<u64, u32>::new());

fn top_asks() -> MutexGuard<'static, BTreeMap<u64, u32>> {
    TOP_ASKS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Top levels' instance arrays by name, from the first build until the title gives that memory
/// back ([`arrays_end`]). Taken with no other lock of this module held except the pool's inside.
static ARRAYS: Mutex<BTreeMap<u64, Arc<Slice>>> = Mutex::new(BTreeMap::new());

fn arrays() -> MutexGuard<'static, BTreeMap<u64, Arc<Slice>>> {
    ARRAYS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The title gives `len` bytes of structure memory at `at` back: the instance arrays of top
/// levels named there go (a list or record holding one keeps it until its reset or replacement).
pub(super) fn arrays_end(at: u64, len: u64) {
    let dropped: Vec<Arc<Slice>> = {
        let mut kept = arrays();
        let names: Vec<u64> = kept
            .range(at..at + len.max(1))
            .map(|(&name, _)| name)
            .collect();
        names.iter().filter_map(|name| kept.remove(name)).collect()
    };
    // Dropped here, with the arrays' lock let go (a slice takes the pool's lock).
    std::mem::drop(dropped);
}

/// The instance array of top level `task`: one per name, at one place from its first build on.
/// The structure is rebuilt in place at its name, so a list recorded before a build and run
/// after it traces the new structure and must read the array that build writes. So the array
/// is sized for every count the title can build there: the largest count it asked a top-level
/// size for that fits the range it gave the structure (its capacity), and no less than this
/// build's. A build with more instances than that gets a new array elsewhere (counted, expected
/// never). `None` when the pool is full (counted): the top level gets no host structure.
fn instance_array(task: &Job) -> Option<Arc<Slice>> {
    let needed = u64::from(task.count) * 4;
    if let Some(existing) = arrays().get(&task.target_name).filter(|a| a.len >= needed) {
        return Some(Arc::clone(existing));
    }
    // (the title's arena entries take a lock of the title's: none of ours is held here)
    let given = range_at(task.target_name).map_or(0, |(_, given, _)| given);
    let capacity = top_asks()
        .range(..=given)
        .map(|(_, &count)| count)
        .max()
        .unwrap_or(0);
    let array = allocate(u64::from(capacity.max(task.count)) * 4, 0, true);
    match &array {
        Some(array) => {
            if arrays()
                .insert(task.target_name, Arc::clone(array))
                .is_some()
            {
                Positions::ArraysMoved.note();
            }
        }
        None => forget(task.target_name),
    }
    array
}

/// Records the triangles pass for each bottom level of `writes` (its task index, its copy): one
/// dispatch per geometry, from the geometry descriptions as the build takes them (decoded
/// indices and positions in place of the console's formats).
fn write_copies(
    copies: &Copies,
    hl: &HostList,
    cmd: &ID3D12GraphicsCommandList,
    async_zones: Option<&crate::cardzones::ListZones>,
    tasks: &[Job],
    writes: &[(usize, Arc<Slice>)],
) {
    if async_zones.is_none() {
        hl.used_pipeline("[layer: position copies]");
    }
    match async_zones {
        Some(zones) => {
            crate::cardzones::own_on(cmd, zones, "layer: position copies for the builds")
        }
        None => crate::cardzones::own(hl, "layer: position copies for the builds"),
    }
    copies.triangles.bind_on(cmd);
    let split = |address: u64| (address & !15, (address & 15) as u32);
    for (index, copy) in writes {
        let task = &tasks[*index];
        let geometry_count = task.host_geometries.len() as u32;
        let mut first_triangle = 0u32;
        for (number, geometry) in task.host_geometries.iter().enumerate() {
            let triangles_here = triangles_of(geometry);
            // SAFETY: a triangle geometry.
            let t = unsafe { geometry.Anonymous.Triangles };
            let index_width = [(DXGI_FORMAT_R16_UINT, 2u32), (DXGI_FORMAT_R32_UINT, 4)]
                .into_iter()
                .find_map(|(format, width)| (format == t.IndexFormat).then_some(width))
                .unwrap_or(0);
            // A view nothing reads where a geometry has no such buffer: the vertices', or the
            // pool's.
            let fallback = match t.VertexBuffer.StartAddress {
                0 => copies.pool.gpu,
                vertices => vertices,
            };
            let (vertex_view, vertex_bias) = split(fallback);
            let (index_view, index_bias) = split(if index_width != 0 && t.IndexBuffer != 0 {
                t.IndexBuffer
            } else {
                fallback
            });
            let (transform_view, transform_bias) = split(if t.Transform3x4 != 0 {
                t.Transform3x4
            } else {
                fallback
            });
            let groups = MOST_GROUPS.min(triangles_here.div_ceil(64).max(1));
            let (format, stride) = (t.VertexFormat.0 as u32, t.VertexBuffer.StrideInBytes as u32);
            let (vertex_count, has_transform) = (t.VertexCount, u32::from(t.Transform3x4 != 0));
            let thread_count = 64 * groups;
            let mut constants = [0u32; 16];
            constants[..13].copy_from_slice(&[
                triangles_here,
                first_triangle,
                number as u32,
                geometry_count,
                format,
                stride,
                vertex_count,
                vertex_bias,
                index_width,
                index_bias,
                has_transform,
                transform_bias,
                thread_count,
            ]);
            // SAFETY: an open list; the inputs live while the list holds them (their copies and
            // the call's decode buffer), the pool for the process.
            unsafe {
                cmd.SetComputeRoot32BitConstants(0, 16, constants.as_ptr().cast(), 0);
                cmd.SetComputeRootShaderResourceView(1, vertex_view);
                cmd.SetComputeRootShaderResourceView(2, index_view);
                cmd.SetComputeRootShaderResourceView(3, transform_view);
                cmd.SetComputeRootUnorderedAccessView(4, copies.pool.gpu + copy.at);
                cmd.Dispatch(groups, 1, 1);
            }
            first_triangle += triangles_here;
        }
        hl.hold(Box::new(Arc::clone(copy)));
        Positions::CopiesWritten.note();
        Positions::CopiedTriangles.note_n(u64::from(first_triangle));
    }
}

#[cfg(test)]
mod cursor_tests {
    use super::{copy_structure_pre_barriers, next_indexed as walk, resolve_build_need};
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER_TYPE_UAV;
    use windows::core::Interface;

    #[test]
    fn resolve_build_need_uses_full_size_when_update_flag_cleared() {
        // Active update with standing structure uses standing bytes.
        assert_eq!(
            resolve_build_need(true, Some(284_672), 382_336),
            (284_672, "an update")
        );
        // Active update with missing standing structure upgrades to full build.
        assert_eq!(
            resolve_build_need(true, None, 382_336),
            (382_336, "an update with no structure, a full build")
        );
        // OMM revert / summary transition cleared PERFORM_UPDATE while standing_bytes was still
        // captured: MUST request full_bytes as "a build", never stale standing_bytes as "an update".
        assert_eq!(
            resolve_build_need(false, Some(284_672), 382_336),
            (382_336, "a build")
        );
        assert_eq!(
            resolve_build_need(false, None, 382_336),
            (382_336, "a build")
        );
    }

    #[test]
    fn instance_wait_requires_independent_title_scratch_for_every_tlas() {
        use super::{Job, Shadow, can_fold_instance_wait, independent_buffers};
        use crate::host::fake_resource::stand_in;
        use std::sync::Arc;

        let input = Arc::new(Shadow::pieces(stand_in(0x10000), 0x10000, 256));
        let scratch = Arc::new(Shadow::pieces(stand_in(0x20000), 0x20000, 512));
        let ranges = [
            (Arc::clone(&scratch), 0x20000, 256),
            (Arc::clone(&scratch), 0x20100, 256),
        ];
        let mut jobs = [Job::new(1, true, 0, 1), Job::new(2, true, 0, 1)];
        for (job, (_, at, len)) in jobs.iter_mut().zip(&ranges) {
            job.scratch_slice = Some((*at, *len));
            job.instance_source = Some((0x10000, 0));
            job.instance_copy = Some((Arc::clone(&input), 0x10000, 64));
        }
        assert!(can_fold_instance_wait(&jobs, &ranges));
        assert!(!can_fold_instance_wait(&jobs, &[]));
        assert!(!independent_buffers(
            &input.buffer,
            true,
            &scratch.buffer,
            true
        ));

        // Even the first TLAS's input must be independent of the second's scratch.
        jobs[1].scratch_slice = Some((0x10000, 256));
        jobs[1].instance_copy = None;
        jobs[1].instance_source = None;
        jobs[1].count = 0;
        assert!(!can_fold_instance_wait(&jobs, &ranges)); // no matching owner
        let shared = [ranges[0].clone(), (Arc::clone(&input), 0x10000, 256)];
        assert!(!can_fold_instance_wait(&jobs, &shared));
        jobs[1].scratch_slice = Some((0x20100, 256));
        assert!(can_fold_instance_wait(&jobs, &ranges));
        jobs[1].top = false;
        assert!(!can_fold_instance_wait(&jobs, &ranges));
        jobs[1].top = true;
        jobs[1].scratch_slice = None;
        assert!(!can_fold_instance_wait(&jobs, &ranges));
        jobs[0].instance_copy = None; // snapshot or missing source
        assert!(!can_fold_instance_wait(&jobs[..1], &ranges));
    }

    #[test]
    fn instance_wait_bounds_both_dimensions_before_scanning() {
        use super::{INSTANCE_WAIT_LIMIT, Job, Shadow, can_fold_instance_wait};
        use crate::host::fake_resource::stand_in;
        use std::sync::Arc;

        let n = INSTANCE_WAIT_LIMIT;
        let bytes = (n as u64 + 1) * 256;
        let scratch = Arc::new(Shadow::pieces(stand_in(0x20000), 0x20000, bytes));
        let mut jobs = Vec::new();
        let mut ranges = Vec::new();
        for i in 0..=n {
            let at = 0x20000 + i as u64 * 256;
            let mut job = Job::new(i as u64 + 1, true, 0, 0);
            job.scratch_slice = Some((at, 256));
            jobs.push(job);
            ranges.push((Arc::clone(&scratch), at, 256));
        }
        assert!(can_fold_instance_wait(&jobs[..n], &ranges[..n]));
        assert!(!can_fold_instance_wait(&jobs[..1], &ranges));
        assert!(!can_fold_instance_wait(&jobs, &ranges));
    }

    #[test]
    fn instance_wait_folds_only_the_first_dispatch_and_keeps_overlap_order() {
        let pool = crate::host::fake_resource::stand_in(0x1000);
        for merged in [false, true] {
            for fold in [false, true] {
                let mut waits = super::InstanceWaits {
                    merged,
                    fold,
                    written: Vec::new(),
                };
                assert!(waits.needs_build_wait()); // skipped uploads or no dispatch
                let slices = [(0, 64), (64, 128), (32, 48), (64, 128), (64, 128)];
                // The third dispatch overlaps the first and resets the protected
                // ranges. The fourth can reuse the second. The fifth must wait.
                for (i, slice) in slices.into_iter().enumerate() {
                    let wait = waits.before_write(&pool, slice);
                    assert_eq!(wait.is_some(), !merged || matches!(i, 0 | 2 | 4));
                    if let Some(barrier) = wait {
                        assert_eq!(barrier.Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
                        // SAFETY: the UAV type selects the borrowed resource field.
                        let resource = unsafe { barrier.Anonymous.UAV.pResource.as_ref() };
                        if merged && fold && i == 0 {
                            assert!(resource.is_none());
                        } else {
                            assert_eq!(resource.unwrap().as_raw(), pool.as_raw());
                        }
                    }
                    assert_eq!(waits.needs_build_wait(), !(merged && fold));
                }
            }
        }
    }

    #[test]
    fn copy_structure_pre_barriers_cover_source_dest_and_positions_pool() {
        let src = crate::host::fake_resource::stand_in(0x1000);
        let dst = crate::host::fake_resource::stand_in(0x2000);
        let pool = crate::host::fake_resource::stand_in(0x3000);

        let distinct = copy_structure_pre_barriers(&src, &dst, Some(&pool));
        assert_eq!(distinct.len(), 3);
        let ptrs: Vec<*mut std::ffi::c_void> = distinct
            .iter()
            .map(|b| {
                assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
                // SAFETY: `Type == UAV` selects `Anonymous.UAV`; `pResource` is a borrowed pointer.
                unsafe { b.Anonymous.UAV.pResource.as_ref().unwrap().as_raw() }
            })
            .collect();
        assert_eq!(ptrs, vec![src.as_raw(), dst.as_raw(), pool.as_raw()]);

        // Same slab for source & destination deduplicates while still covering positions pool.
        let same_slab = copy_structure_pre_barriers(&src, &src, Some(&pool));
        assert_eq!(same_slab.len(), 2);

        // Without position copy, source + destination are still both synchronized.
        let no_pool = copy_structure_pre_barriers(&src, &dst, None);
        assert_eq!(no_pool.len(), 2);
    }

    #[test]
    fn partition_async_eligible_splits_mixed_blas_batches_only() {
        use super::partition_async_eligible;
        // (id, is_top, has_omm_bake)
        let mixed = vec![(1u32, false, false), (2, false, true), (3, false, false)];
        let (inline, async_ok) =
            partition_async_eligible(mixed, |x| x.1, |x| x.2).expect("mixed BLAS splits");
        assert_eq!(inline, vec![(2, false, true)]);
        assert_eq!(async_ok, vec![(1, false, false), (3, false, false)]);

        // Homogeneous plain BLAS batch stays unsplit (zero extra overhead).
        let plain = vec![(1u32, false, false), (2, false, false)];
        assert!(partition_async_eligible(plain, |x| x.1, |x| x.2).is_err());

        // Homogeneous baking BLAS batch stays unsplit.
        let all_bake = vec![(1u32, false, true), (2, false, true)];
        assert!(partition_async_eligible(all_bake, |x| x.1, |x| x.2).is_err());

        // Batch containing any TLAS is never split across BLAS/TLAS order.
        let with_tlas = vec![(1u32, true, false), (2, false, true)];
        assert!(partition_async_eligible(with_tlas, |x| x.1, |x| x.2).is_err());
    }

    #[test]
    fn plan_exact_inst_slices_packs_unique_ranges_with_16b_alignment() {
        use super::plan_exact_inst_slices;
        let slices = [
            (0x100usize, 0x0u64, 198_912u64),
            (0x200usize, 0x40u64, 64u64),
            (0x100usize, 0x0u64, 198_912u64), // duplicate of slice 0 -> reused
            (0x300usize, 0x0u64, 72u64),      // 72 -> 80 aligned
        ];
        let (unique, reps, task_offs, total) = super::plan_exact_inst_slices_with_reps(&slices);
        assert_eq!(unique.len(), 3);
        assert_eq!(reps, vec![0, 1, 3]);
        assert_eq!(task_offs, vec![0, 198_912, 0, 198_976]);
        assert_eq!(total, 198_976 + 80);
        let (u2, o2, t2) = plan_exact_inst_slices(&slices);
        assert_eq!((u2, o2, t2), (unique, task_offs, total));
    }

    /// Walking the jobs in order finds each listed job's value and nothing for the others, and
    /// the position ends past the list.
    #[test]
    fn walking_cursor_agrees_with_a_search_for_sparse_jobs() {
        let listed = [(1usize, 10usize), (4, 40), (7, 70)];
        let mut position = 0;
        for job in 0..9 {
            let by_search = listed
                .iter()
                .find(|entry| entry.0 == job)
                .map(|entry| &entry.1);
            assert_eq!(walk(&listed, &mut position, job), by_search);
        }
        assert_eq!(position, listed.len());
    }

    #[test]
    fn rdna2_rt_safe_chunks_mid_wave_barriers_every_four_builds_and_caps_compactions() {
        // On RDNA 2 safe mode: mid-wave UAV barriers fire strictly at indices 4, 8, 12, ...
        let rdna2_barriers: Vec<usize> = (0..16)
            .filter(|&i| super::needs_mid_wave_rt_barrier(i, true))
            .collect();
        assert_eq!(rdna2_barriers, vec![4, 8, 12]);
        assert_eq!(super::deferred_compaction_batch_limit(true), 4);

        // On non-RDNA 2 GPUs (NVIDIA, Intel, RDNA 3, RDNA 4): zero mid-wave drains & 16-wide drain.
        assert!(
            (0..64).all(|i| !super::needs_mid_wave_rt_barrier(i, false)),
            "non-RDNA 2 GPUs must never emit mid-wave RT build barriers"
        );
        assert_eq!(super::deferred_compaction_batch_limit(false), 16);
    }

    #[test]
    fn post_build_staging_plan_stages_zeroed_uav_prefix_strictly_on_rdna2() {
        assert_eq!(
            super::plan_post_build_staging(4, true),
            super::PostBuildStagingPlan {
                active_bytes: 32,
                needs_uav_staging: true,
                zero_init_prefix_bytes: 32,
            }
        );
        assert_eq!(
            super::plan_post_build_staging(0, true),
            super::PostBuildStagingPlan {
                active_bytes: 0,
                needs_uav_staging: false,
                zero_init_prefix_bytes: 0,
            }
        );
        assert_eq!(
            super::plan_post_build_staging(16, false),
            super::PostBuildStagingPlan {
                active_bytes: 128,
                needs_uav_staging: false,
                zero_init_prefix_bytes: 0,
            }
        );
    }

    #[test]
    fn compute_next_scratches_matches_reference_across_monotonic_unsorted_and_zero_cases() {
        let cases: &[&[u64]] = &[
            &[],
            &[0x1000],
            &[0x1000, 0x2000, 0x3400, 0x8000],
            &[0x1000, 0, 0x2000, 0, 0x5000],
            &[0x8000, 0x2000, 0x5000, 0x2000, 0, 0x1000],
            &[0x4000, 0x4000, 0x4000],
            &[0, 0, 0],
        ];
        for &scratches in cases {
            let fast = super::compute_next_scratches(scratches);
            let expected: Vec<Option<u64>> = scratches
                .iter()
                .map(|&s| {
                    if s == 0 {
                        None
                    } else {
                        scratches
                            .iter()
                            .copied()
                            .filter(|&other| other > s)
                            .reduce(u64::min)
                    }
                })
                .collect();
            assert_eq!(fast, expected, "mismatch for scratches={scratches:?}");
        }
    }

    #[test]
    fn standing_update_placement_fast_path_rejects_slab_oversized_or_promoted_builds() {
        assert!(super::can_reuse_standing_update_placement(
            true, false, 0x10_0000, 4096, 0x10_0000, false, true, false, 4096, true
        ));
        assert!(super::can_reuse_standing_update_placement(
            true, false, 0x10_0000, 2048, 0x10_0000, false, true, false, 4096, true
        ));
        // Cleared PERFORM_UPDATE (OMM revert/transition) must NOT reuse standing placement.
        assert!(!super::can_reuse_standing_update_placement(
            false, false, 0x10_0000, 4096, 0x10_0000, false, true, false, 4096, true
        ));
        // Oversized need must fall back to try_place / slab fallback.
        assert!(!super::can_reuse_standing_update_placement(
            true, false, 0x10_0000, 8192, 0x10_0000, false, true, false, 4096, true
        ));
        // Slab-backed, TLAS, non-updatable, address mismatch, or missing buffer must decline.
        assert!(!super::can_reuse_standing_update_placement(
            true, false, 0x10_0000, 4096, 0x10_0000, false, true, true, 4096, true
        ));
        assert!(!super::can_reuse_standing_update_placement(
            true, true, 0x10_0000, 4096, 0x10_0000, true, true, false, 4096, true
        ));
        assert!(!super::can_reuse_standing_update_placement(
            true, false, 0x10_0000, 4096, 0x10_0000, false, false, false, 4096, true
        ));
        assert!(!super::can_reuse_standing_update_placement(
            true, false, 0x10_0000, 4096, 0x20_0000, false, true, false, 4096, true
        ));
        assert!(!super::can_reuse_standing_update_placement(
            true, false, 0x10_0000, 4096, 0x10_0000, false, true, false, 4096, false
        ));
    }

    #[test]
    fn prebuild_shape_key_is_exact_and_invariant_to_perform_update_and_buffer_addresses() {
        use super::{Job, PERFORM_UPDATE, PackedStream, PrebuildShapeKey, QuantisedStream};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G32B32_FLOAT,
        };

        let make_tri = |vb: u64, ib: u64, tf: u64, vtx: u32, idx: u32, flags: i32| {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: tf,
                        IndexFormat: DXGI_FORMAT_R16_UINT,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: idx,
                        VertexCount: vtx,
                        IndexBuffer: ib,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vb,
                            StrideInBytes: 12,
                        },
                    },
                },
            }
        };

        let mut j1 = Job::new(0x1000, false, 0x05, 1);
        j1.host_geometries
            .push(make_tri(0xA000, 0xB000, 0, 300, 900, 1));
        let mut j2 = Job::new(0x2000, false, 0x05 | PERFORM_UPDATE, 1);
        j2.host_geometries
            .push(make_tri(0xC000, 0xD000, 0, 300, 900, 1));
        let k1 = PrebuildShapeKey::from_job(0x7777, &j1).expect("1-geom key");
        let k2 = PrebuildShapeKey::from_job(0x7777, &j2).expect("update key");
        assert_eq!(k1, k2);
        assert_eq!(k1.slot(), k2.slot());

        // Different vertex count or geometry flag must NOT compare equal.
        let mut j3 = Job::new(0x3000, false, 0x05, 1);
        j3.host_geometries
            .push(make_tri(0xA000, 0xB000, 0, 301, 900, 1));
        assert_ne!(k1, PrebuildShapeKey::from_job(0x7777, &j3).unwrap());

        // Pre-decode (packed/quantised markers) matches post-decode GPU addresses bit-for-bit.
        let mut pre_decode = Job::new(0x4000, false, 0x05, 1);
        pre_decode
            .host_geometries
            .push(make_tri(0, 0, 0, 300, 900, 1));
        pre_decode.packed_streams.push(PackedStream {
            geometry: 0,
            source: 0x1000,
            bias: 0,
            triangles: 300,
            swap_corners: false,
        });
        pre_decode.quantised_streams.push(QuantisedStream {
            geometry: 0,
            source: 0x2000,
            bias: 0,
            vertices: 300,
            stride: 8,
        });
        assert_eq!(k1, PrebuildShapeKey::from_job(0x7777, &pre_decode).unwrap());

        // > 4 geometries bypasses fixed-slot cache cleanly (`None`).
        let mut wide = Job::new(0x5000, false, 0x05, 5);
        for _ in 0..5 {
            wide.host_geometries
                .push(make_tri(0xA000, 0xB000, 0, 30, 90, 1));
        }
        assert!(PrebuildShapeKey::from_job(0x7777, &wide).is_none());

        // TLAS key depends strictly on `(device, top, flags & !PERFORM_UPDATE, count)`.
        let t1 = Job::new(0x6000, true, 0x04, 1234);
        let t2 = Job::new(0x7000, true, 0x04 | PERFORM_UPDATE, 1234);
        let t3 = Job::new(0x7000, true, 0x04, 1235);
        assert_eq!(
            PrebuildShapeKey::from_job(0x7777, &t1),
            PrebuildShapeKey::from_job(0x7777, &t2)
        );
        assert_ne!(
            PrebuildShapeKey::from_job(0x7777, &t1),
            PrebuildShapeKey::from_job(0x7777, &t3)
        );
    }

    #[test]
    fn describe_from_raw_parses_standard_and_packed_quantised_geometries() {
        use super::super::inputs::{INDEX_PACKED, VERTEX_QUANTISED, describe_from_raw};
        let mut raw = [0u8; 56];
        raw[0..4].copy_from_slice(&0u32.to_le_bytes()); // TRIANGLES
        raw[4..8].copy_from_slice(&1u32.to_le_bytes()); // OPAQUE
        raw[8..16].copy_from_slice(&0x1000u64.to_le_bytes()); // transform
        raw[16..20].copy_from_slice(&INDEX_PACKED.to_le_bytes());
        raw[20..24].copy_from_slice(&VERTEX_QUANTISED.to_le_bytes());
        raw[24..28].copy_from_slice(&10u32.to_le_bytes()); // 10 -> 9 whole-triangle indices
        raw[28..32].copy_from_slice(&64u32.to_le_bytes());
        raw[32..40].copy_from_slice(&0x2000u64.to_le_bytes()); // ib
        raw[40..48].copy_from_slice(&0x3000u64.to_le_bytes()); // vb
        raw[48..56].copy_from_slice(&(8u64 | 0x8000).to_le_bytes()); // stride=8, swap=true
        let d = describe_from_raw(&raw, 0x9999).expect("valid packed+quantised desc");
        assert!(d.swap);
        assert_eq!(d.stride, 8);
        assert_eq!(d.ib, 0x2000);
        assert_eq!(d.vb, 0x3000);
        // SAFETY: `describe_from_raw` produces triangle descriptors.
        let tri = unsafe { d.desc.Anonymous.Triangles };
        assert_eq!(tri.IndexCount, 9);
        assert_eq!(tri.VertexBuffer.StrideInBytes, 12);
        assert_eq!(tri.Transform3x4, 0x9999);
    }

    /// Compares the position with a search per job; run with `--ignored --nocapture` in release.
    #[test]
    #[ignore = "timing only: run in release with --ignored --nocapture"]
    fn benchmark_walking_cursor_against_search() {
        use std::hint::black_box as keep_alive;
        use std::time::Instant;
        for (job_count, rounds) in [(64usize, 1_000usize), (256, 250), (1_024, 50), (4_096, 5)] {
            // Every other job has a table, like a sparse set of top-level builds.
            let listed: Vec<(usize, usize)> = (0..job_count)
                .filter(|j| j % 2 == 0)
                .map(|j| (j, j))
                .collect();
            let started = Instant::now();
            for _round in 0..rounds {
                for job in 0..job_count {
                    let found = listed
                        .iter()
                        .find(|entry| entry.0 == job)
                        .map(|entry| &entry.1);
                    keep_alive(found);
                }
            }
            let searching = started.elapsed().as_secs_f64();
            let started = Instant::now();
            for _round in 0..rounds {
                let mut position = 0;
                for job in 0..job_count {
                    keep_alive(walk(&listed, &mut position, job));
                }
            }
            let walking = started.elapsed().as_secs_f64();
            println!(
                "rt_table_lookup jobs={job_count} tables={} rounds={rounds} linear_find={:.2} ms sorted_cursor={:.2} ms speedup={:.2}x",
                listed.len(),
                searching * 1e3,
                walking * 1e3,
                searching / walking.max(1e-9),
            );
        }
    }
}
