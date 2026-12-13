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
use super::memory::{SlabLease, placed, range_at};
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
struct PackedStream {
    geometry: usize,
    /// The host copy's address rounded down to 16 bytes, and the rest.
    source: u64,
    bias: u32,
    triangles: u32,
    swap_corners: bool,
}

/// Quantised positions to decode for one geometry.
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
            #[cfg(feature = "diagnostics")]
            read_instances: Vec::new(),
            #[cfg(feature = "diagnostics")]
            title_sides: Vec::new(),
        }
    }

    fn updating(&self) -> bool {
        self.flags & PERFORM_UPDATE != 0
    }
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
    let mut tasks = Vec::with_capacity(n);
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
        let Some(mut task) = job_from(dest, inputs) else {
            continue;
        };
        task.size_asks = posts;
        size_job(setup, &mut task);
        // An update writes where its source stands and needs the source's bytes (D3D12: the
        // output of an update needs the same memory as its input), not a full build's: the
        // title updates a compacted structure in the range it allocated at the compacted size.
        // An update with nothing to update becomes a full build and needs a full build's bytes.
        let full = task.sizes.ResultDataMaxSizeInBytes;
        let source_bytes = task
            .updating()
            .then(|| {
                map_read()
                    .as_ref()?
                    .get(&dest)
                    .filter(|s| s.is_top == task.top && s.takes_updates)
                    .map(|s| s.bytes)
            })
            .flatten();
        let (need, what) = match (source_bytes, task.updating()) {
            (Some(bytes), _) => (bytes, "an update"),
            (None, true) => (full, "an update with no structure, a full build"),
            (None, false) => (full, "a build"),
        };
        let Some((block, mapping)) = placed(dest, need, what) else {
            continue;
        };
        let Some(scratch) = title_scratch(dest, scratches[i], &scratches) else {
            continue;
        };
        task.host_block = Some(block);
        task.mapping = mapping.map(|m| (m, need));
        task.scratch_slice = Some(scratch);
        tasks.push(task);
    }
    record(title_list, tasks, false);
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
    let next = call_scratches
        .iter()
        .copied()
        .filter(|&other| other > scratch_at)
        .reduce(u64::min);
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
    Counted::RehydrateCalls.note();
    #[cfg(not(feature = "diagnostics"))]
    let _ = headers;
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
    for (entry, at, dest) in entries {
        #[cfg(not(feature = "diagnostics"))]
        let _ = entry;
        let Some(mut task) = job_from(dest, header(at + 8)) else {
            continue;
        };
        task.flags &= !PERFORM_UPDATE;
        size_job(setup, &mut task);
        #[cfg(feature = "diagnostics")]
        super::hits::leaf_flags(&task, at, headers as u64, entry);
        tasks.push(task);
    }
    record(title_list, tasks, true);
}

/// Replaces `CopyRaytracingAccelerationStructure(list, dest, source, mode)`. A copy in the
/// compacting mode of a source built with `ALLOW_COMPACTION` whose compacted size the card has
/// to_read compacts the host structure to that size; any other copy is a clone, counted by why.
/// The copy goes to its destination inside its block when it fits the title's range ([`placed`]).
pub(crate) fn copied(title_list: usize, into: u64, from_name: u64, copy_mode: u32) {
    const COMPACTING: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT.0 as u32;
    const CLONE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE.0 as u32;
    let Some(setup) = ready() else { return };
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
            (shrink, shrink.unwrap_or(from.bytes))
        });
    let Some((shrink, bytes)) = sized else {
        Counted::CopyWithoutSource.note();
        forget(into);
        return;
    };
    let what = if shrink.is_some() {
        "a compaction copy"
    } else {
        "a copy"
    };
    let Some((block, mapping)) = placed(into, bytes, what) else {
        return;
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

        let offloaded = want_async
            && !hl.is_compute()
            && hl.is_direct_gpu_empty()
            && hl
                .async_rt
                .with_open(|cmd, l4, zones, _| {
                    crate::cardzones::own_on(cmd, zones, "layer: ray-tracing structure copies");
                    // SAFETY: open compute command list; both structures live while `hl` holds them.
                    unsafe {
                        l4.ResourceBarrier(&[uav_barrier_for(&from_buffer)]);
                        l4.CopyRaytracingAccelerationStructure(into, from_address, how);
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
            hl.mark_reads_rt();
            let Ok(l4) = hl.list.cast::<ID3D12GraphicsCommandList4>() else {
                gone(records, into);
                return;
            };
            hl.barrier_recorded();
            hl.mark_non_pure_barrier();
            // SAFETY: an open title_list; both structures live while the title_list holds them.
            unsafe {
                l4.ResourceBarrier(&[uav_barrier_for(&from_buffer)]);
                l4.CopyRaytracingAccelerationStructure(into, from_address, how);
            }
            if let Some((from_slice, to_slice)) = copies_positions {
                copy_positions_on(&setup.copies, &hl.list, from_slice, to_slice);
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
        let copy = HostStructure {
            buffer: block,
            address: into,
            bytes,
            slab_range: None,
            mapping,
            is_top: top,
            takes_updates,
            keep,
            positions: new_positions,
            bottom_copies,
            compaction,
        };
        put(records, into, copy);
        Counted::StructureCopied.note();
        #[cfg(feature = "diagnostics")]
        super::hits::copied(from_name, into, top);
    });
    if recorded.is_none() {
        Counted::NoList.note();
    }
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
fn job_from(dest: u64, inputs: Result<Header, Rejection>) -> Option<Job> {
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
        return Some(task);
    }
    let mut refreshes = Vec::new();
    for entry in 0..u64::from(count.min(MOST_GEOMETRIES)) {
        let prepared = match prepare_geometry(descs + entry * 56, &mut refreshes) {
            Ok(p) => p,
            Err(why) => return refuse(why),
        };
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
        #[cfg(feature = "diagnostics")]
        task.title_sides.push(prepared.title_side);
        #[cfg(not(feature = "diagnostics"))]
        let () = prepared.title_side;
    }
    TO_REFRESH.with(|pending| pending.borrow_mut().extend(refreshes));
    Some(task)
}

/// The host's sizes of `task` built in full, into [`Job::sizes`]: the prebuild of the inputs the
/// build will take, with a marker address wherever the build fills one in later (transforms,
/// decoded indices and positions, instances).
fn size_job(setup: &Setup, task: &mut Job) {
    let marker = setup.empty.gpu;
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
    title_side: TitleSide,
}

/// The 56-byte geometry description at `at` with the build's host addresses ([`describe`]),
/// what must be decoded for it and its transform. The host copies it reads are added to
/// `refreshes`.
fn prepare_geometry(
    at: u64,
    refreshes: &mut Vec<(Arc<Shadow>, u64, u64)>,
) -> Result<Prepared, Rejection> {
    let found = describe(at, 0)?;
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
    #[cfg(not(feature = "diagnostics"))]
    let title_side = ();
    Ok(Prepared {
        host_desc: desc,
        packed,
        quantised,
        transform,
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
    !tasks.iter().any(|task| {
        task.size_asks
            .iter()
            .any(|&dest| !crate::pieces::holds(dest, 8) && !crate::regions::owned(dest as usize, 8))
    })
}

/// Records `tasks` on the host list of the title's list `list` (or offloads
/// onto `hl.async_rt`'s hardware compute list when eligible).
fn record(list: usize, mut tasks: Vec<Job>, rehydrate: bool) {
    let refreshes = TO_REFRESH.with(|pending| std::mem::take(&mut *pending.borrow_mut()));
    let scratch_refreshes =
        TO_REFRESH_SCRATCH.with(|pending| std::mem::take(&mut *pending.borrow_mut()));
    if tasks.is_empty() {
        return;
    }
    let Some(setup) = made() else { return };
    let want_async = can_offload_batch(&tasks);

    // Snapshot top-level instance descriptor inputs into a private fence-gated
    // pooled buffer on `MAIN` before splitting to async compute. The title
    // immediately writes its 2 MiB instance buffer via a UAV after the TLAS
    // build; snapshotting breaks that WAR hazard so the ~30 following graphics
    // lists overlap with the BLAS + TLAS builds. For card-owned (`only_held`)
    // instance buffers <= 4 MiB, we snapshot the whole buffer once and cache it
    // on the open async-RT list so consecutive batched TLAS calls (`16+16+6`)
    // share a single ~1 us GPU copy and a single split/launch.
    const WHOLE_SNAPSHOT_MAX_BYTES: u64 = 4 * 1024 * 1024;
    let mut inst_snapshot: Option<crate::pegasus_async::ScratchBuf> = None;
    let mut new_whole_snaps: Vec<(usize, u64, u64, u64)> = Vec::new();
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
                    }
                }
            }
        });

        // Snapshot any remaining uncached instance sources once on `MAIN`.
        if tasks.iter().any(|t| t.instance_copy.is_some()) {
            let mut whole_copies: Vec<(usize, Arc<Shadow>, u64, u64)> = Vec::new();
            let mut total_snap = 0u64;
            for task in &tasks {
                if let Some((copy, _, len)) = &task.instance_copy {
                    let (start, full_len) = copy.bounds();
                    if copy.only_held() && full_len > 0 && full_len <= WHOLE_SNAPSHOT_MAX_BYTES {
                        let res_raw = copy.buffer.as_raw() as usize;
                        if !whole_copies.iter().any(|(r, ..)| *r == res_raw) {
                            whole_copies.push((res_raw, Arc::clone(copy), start, full_len));
                            total_snap += full_len.next_multiple_of(16);
                        }
                    } else {
                        total_snap += len.next_multiple_of(16);
                    }
                }
            }
            if total_snap > 0 {
                crate::list::with_recording(list as crate::object::This, |hl, _| {
                    if hl.is_compute() {
                        return;
                    }
                    let Some(snap) = crate::pegasus_async::alloc_scratch(total_snap) else {
                        return;
                    };
                    for task in &tasks {
                        if let Some((copy, descs, len)) = &task.instance_copy {
                            copy.refresh(hl, *descs, *len, Ask::sized(Asker::RtRange, *len));
                            hl.keep(&copy.buffer);
                        }
                    }
                    crate::barriers::wait(hl, crate::barriers::OwnWait::AheadOfCopy);
                    hl.keep(&snap.resource);
                    let mut cursor = 0u64;
                    for (res_raw, copy, start, full_len) in &whole_copies {
                        // SAFETY: open direct list; `snap` and `copy.buffer` are held by `hl`,
                        // and `full_len` is the copy's exact byte length.
                        unsafe {
                            hl.list.CopyBufferRegion(
                                &snap.resource,
                                cursor,
                                &copy.buffer,
                                0,
                                *full_len,
                            );
                        }
                        new_whole_snaps.push((*res_raw, *start, snap.gpu + cursor, *full_len));
                        cursor += full_len.next_multiple_of(16);
                    }
                    for task in &mut tasks {
                        if let Some((copy, descs, len)) = task.instance_copy.take() {
                            let res_raw = copy.buffer.as_raw() as usize;
                            if let Some(&(_, start, base_gpu, _)) =
                                new_whole_snaps.iter().find(|(r, ..)| *r == res_raw)
                            {
                                let addr = base_gpu + (descs - start);
                                task.instance_source = Some((addr, (addr & 15) as u32));
                            } else {
                                let src_off = copy.offset(descs);
                                // SAFETY: open direct list; `snap` and `copy.buffer` are held by `hl`,
                                // and `copy.left(descs) >= len` was verified in `job_from`.
                                unsafe {
                                    hl.list.CopyBufferRegion(
                                        &snap.resource,
                                        cursor,
                                        &copy.buffer,
                                        src_off,
                                        len,
                                    );
                                }
                                task.instance_source = Some((snap.gpu + cursor, 0));
                                cursor += len.next_multiple_of(16);
                            }
                        }
                    }
                    // Return `snap` explicitly to `COMMON` before `hl` closes so `COMPUTE`
                    // promotes it cleanly from `COMMON` on every GPU/driver.
                    // SAFETY: `snap.resource` was implicitly promoted `COMMON -> COPY_DEST` above.
                    unsafe {
                        hl.list.ResourceBarrier(&[transition(
                            &snap.resource,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COMMON,
                        )]);
                    }
                    crate::barriers::wait(hl, crate::barriers::OwnWait::BehindCopy);
                    inst_snapshot = Some(snap);
                });
            }
        }
    }

    if want_async {
        crate::list::split_before_async_rt(list as crate::object::This);
    }
    let recorded = crate::list::with_recording(list as crate::object::This, |hl, state| {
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
            // Force private fence-gated pooled UAV scratch on async compute so we never race
            // with `MAIN` over the title's transient `gbuf_new_rw_transient` buffer.
            let mut async_tasks = std::mem::take(&mut tasks);
            for task in &mut async_tasks {
                task.scratch_slice = None;
            }
            let outcome = hl.async_rt.with_open(|cmd, l4, zones, scratches| {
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
                    Some(scratches),
                )
            });
            if let Some((_, dxr_builds)) = outcome {
                for &(res_raw, start, base_gpu, full_len) in &new_whole_snaps {
                    hl.async_rt
                        .add_inst_snapshot(res_raw, start, base_gpu, full_len);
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
        let Ok(l4) = hl.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        let (ran_pass, _) = record_jobs_on(setup, hl, &hl.list, &l4, None, tasks, rehydrate, None);
        if ran_pass {
            // The layer's passes replaced the list's compute bindings.
            state.compute_state_taken()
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
/// buffer and points the geometries at the results. `Ok(None)`: nothing to decode;
/// `Err(())`: no buffer, and the tasks that needed one were dropped (their records end).
fn decode_inputs(
    setup: &Setup,
    cmd: &ID3D12GraphicsCommandList,
    tasks: &mut Vec<Job>,
) -> Result<Option<ID3D12Resource>, ()> {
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
        return Ok(None);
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
    let dispatch = |constants: [u32; 4], source: u64, into: u64, groups: u32| {
        // SAFETY: an open list; the source copy is held by the list, the output by the caller.
        unsafe {
            cmd.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            cmd.SetComputeRootShaderResourceView(1, source);
            cmd.SetComputeRootUnorderedAccessView(2, into);
            cmd.Dispatch(groups, 1, 1);
        }
    };
    if tasks.iter().any(|task| !task.packed_streams.is_empty()) {
        setup.decode.bind_on(cmd);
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
    Ok(Some(out))
}

/// What a top level's build reads of the instance pass: the rewritten instances' address, and
/// what it keeps of the bottom levels.
type InstanceTable = (u64, Arc<BottomKeep>, Arc<Vec<Arc<Slice>>>);

/// Gives every top level its instance array and records the instance pass for those with
/// instances, all writing into one buffer for the call (each top level's rewritten instances
/// on 256 bytes). Returns, by task index, what each top level's build reads, and the buffer when
/// any pass wrote into it.
fn write_instances(
    setup: &Setup,
    hl: &HostList,
    cmd: &ID3D12GraphicsCommandList,
    tasks: &mut [Job],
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
    let barriers_merged = crate::perf_flags::opt_rt_barriers();
    let pool = &setup.copies.pool;
    let misses = setup.counts.gpu + u64::from(sites::RT_COUNTS) * 4;
    // The bottom-level table, fetched (and uploaded) once per call.
    let mut bottoms: Option<(u64, u64, u32, Arc<BottomKeep>, Arc<Vec<Arc<Slice>>>)> = None;
    let mut pool_barrier_done = false;
    let mut written_since_barrier: Vec<(u64, u64)> = Vec::new();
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
            let (pairs_at, offsets_at) = match &table.uploaded {
                Some((uploaded, pairs_at, offsets_at)) => {
                    hl.keep(uploaded);
                    (*pairs_at, *offsets_at)
                }
                None => {
                    let Some((pairs_at, cpu)) = hl.scratch((table.pairs.len() as u64 * 8).max(16))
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
            #[cfg(feature = "diagnostics")]
            super::hits::count_instances(&task.read_instances, &table.pairs, &table.copy_offsets);
            setup.copies.instances.bind_on(cmd);
            let entries = (table.pairs.len() / 2) as u32;
            bottoms = Some((
                pairs_at,
                offsets_at,
                entries,
                Arc::clone(&table.keep),
                Arc::clone(&table.copies),
            ));
        }
        let Some((pairs_at, offsets_at, entries, keep, copies)) = bottoms.clone() else {
            continue;
        };
        hl.hold(Box::new(Arc::clone(&array)));
        let constants = [task.count, entries, bias, 0];
        let slice = (array.at, array.at + array.len);
        // The array may be rewritten in place after a dispatch on this list read it. With merged
        // barriers the pool barrier is issued once before the first pass and again only when a
        // later array overlaps one already to_read in this call.
        let overlaps = written_since_barrier
            .iter()
            .any(|&(start, end)| start < slice.1 && slice.0 < end);
        let pool_barrier = !barriers_merged || !pool_barrier_done || overlaps;
        // SAFETY: an open list; every address is of a live buffer the list holds.
        unsafe {
            cmd.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            cmd.SetComputeRootShaderResourceView(1, source - u64::from(bias));
            cmd.SetComputeRootShaderResourceView(2, pairs_at);
            cmd.SetComputeRootShaderResourceView(3, offsets_at);
            cmd.SetComputeRootUnorderedAccessView(4, into);
            cmd.SetComputeRootUnorderedAccessView(5, misses);
            cmd.SetComputeRootUnorderedAccessView(6, pool.gpu + array.at);
            if pool_barrier {
                cmd.ResourceBarrier(&[uav_barrier_for(&pool.resource)]);
                pool_barrier_done = true;
                written_since_barrier.clear();
            }
            written_since_barrier.push(slice);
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

/// [`record`] onto `cmd` (`hl.list` inline, or `hl.async_rt`'s hardware compute
/// command list when `async_scratches` is `Some`); returns `(ran_pass, dxr_builds)`.
#[allow(clippy::too_many_arguments)]
fn record_jobs_on(
    setup: &Setup,
    hl: &HostList,
    cmd: &ID3D12GraphicsCommandList,
    l4: &ID3D12GraphicsCommandList4,
    async_zones: Option<&crate::cardzones::ListZones>,
    mut tasks: Vec<Job>,
    rehydrate: bool,
    async_scratches: Option<&mut Vec<crate::pegasus_async::ScratchBuf>>,
) -> (bool, u32) {
    let _zone = pegasus_tracy::zone!("ray tracing: record host builds");
    place_transforms(hl, &mut tasks);
    if tasks.is_empty() {
        return (false, 0);
    }
    build_stats(tasks.iter().map(|j| Recorded {
        top: j.top,
        flags: j.flags,
        instances: j.count,
        geometries: &j.host_geometries,
    }));
    let mut ran_pass = false;
    // Buffers our passes wrote, moved to shader reads before the builds.
    let mut to_read: Vec<ID3D12Resource> = Vec::new();
    if let Ok(Some(decoded)) = decode_inputs(setup, cmd, &mut tasks) {
        ran_pass = true;
        to_read.push(decoded);
    }
    let (tables, instances_buffer) = write_instances(setup, hl, cmd, &mut tasks);
    ran_pass |= instances_buffer.is_some();
    to_read.extend(instances_buffer);
    for w in &to_read {
        hl.keep(w);
    }
    let barriers_merged = crate::perf_flags::opt_rt_barriers();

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
    let qwords = {
        let records = map_read();
        tasks
            .iter()
            .filter(|task| wants_size(task, records.as_ref()))
            .count() as u32
    };
    let post = if qwords == 0 {
        None
    } else {
        post_build(u64::from(qwords))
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
    let mut table_at = 0usize;
    for (index, task) in tasks.iter_mut().enumerate() {
        let instances = next_indexed(&tables, &mut table_at, index);
        if task.top && task.count != 0 && (task.instance_slice.is_none() || instances.is_none()) {
            // No room for its instance array (counted there), or no instance pass ran.
            if task.instance_slice.is_some() {
                Rejection::NoHostCopy.refused();
            }
            forget(task.target_name);
            continue;
        }
        // What stands there now; the records are not locked over the device calls below.
        let standing = map_read()
            .as_ref()
            .and_then(|r| r.get(&task.target_name))
            .map(|record| {
                let (kind, buffer) = (record.is_top, record.buffer.clone());
                (
                    kind,
                    record.takes_updates,
                    record.bytes,
                    buffer,
                    record.address,
                    record.slab_range.clone(),
                )
            });
        let mut flags = task.flags;
        if task.updating() && !standing.as_ref().is_some_and(|s| s.0 == task.top && s.1) {
            Counted::UpdateWithoutSource.note();
            flags &= !PERFORM_UPDATE;
        }
        let updating = flags & PERFORM_UPDATE != 0;
        let compaction_allowed = flags & ALLOW_COMPACTION != 0;
        let sizes = task.sizes;
        let host_build_inputs = host_inputs(
            task.top,
            flags,
            task.count,
            &task.host_geometries,
            instances.map_or(0, |t| t.0),
        );
        // Where it is built: a title-allocated structure at its name in its block (an update
        // stays in place); a prebuilt one into the slab range it already has when that is large
        // enough (the console's rehydrate is in place too), else into a new range, the old one
        // going when the new record replaces it.
        let target: Option<(ID3D12Resource, u64, Option<Arc<SlabLease>>)> = match &task.host_block {
            Some(block) => Some((block.clone(), task.target_name, None)),
            None => match standing.filter(|s| {
                s.0 == task.top && s.2 >= sizes.ResultDataMaxSizeInBytes && s.5.is_some()
            }) {
                Some((_, _, _, buffer, address, slab_range)) => {
                    Counted::RehydrateInPlace.note();
                    Some((buffer, address, slab_range))
                }
                None => SlabLease::for_structure(sizes.ResultDataMaxSizeInBytes)
                    .map(|lease| (lease.resource.clone(), lease.gpu, Some(Arc::new(lease)))),
            },
        };
        let mut guard = map();
        let records = guard.get_or_insert_with(BTreeMap::new);
        let Some((target_buffer, address, slab_range)) = target else {
            gone(records, task.target_name);
            continue;
        };
        let standing_bytes = records.get(&task.target_name).map(|s| s.bytes);
        // In a reserved block the build may write only the bytes its mapping was taken for at
        // the call: an update the structure no longer takes is a full build here, larger than
        // the mapping, and is refused as too large.
        if let Some((_, mapped)) = &task.mapping {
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
            // An update made a full build needs a full build's scratch, more than the title gave.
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
        let mapping = task.mapping.as_ref().map(|m| Arc::clone(&m.0));
        keep_span(hl, &mapping);
        // A prebuilt structure's range is not handed out again before this list has run, should
        // its memory be taken back first.
        if let Some(lease) = &slab_range {
            hl.hold(Box::new(Arc::clone(lease)));
        }
        let keep = instances.map(|t| Arc::clone(&t.1));
        if let Some(keep) = &keep {
            keep_holds(hl, keep);
        }
        let bottom_copies = instances.map(|t| Arc::clone(&t.2));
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
                (Arc::clone(sizes_buffer), qwords_given - 1)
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
        };
        put(records, task.target_name, record);
        drop(guard);
        // The scratch address is filled in once the call's own scratch buffer exists.
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: address,
            SourceAccelerationStructureData: if updating { address } else { 0 },
            Inputs: host_build_inputs,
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
        #[cfg(feature = "diagnostics")]
        remember_build(task, rehydrate, updating);
    }

    if planned.is_empty() {
        if let Some(_) = to_read.first() {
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
        return (ran_pass, 0);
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
                        return (ran_pass, 0);
                    }
                }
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
                        return (ran_pass, 0);
                    }
                }
            }
        }
    };
    // One barrier before the builds: every earlier UAV write (skinning, decoded inputs, instance
    // tables, pool, counters), the buffers this call's passes wrote to shader reads, and the post-build
    // buffer from common to unordered access.
    let mut before = Vec::with_capacity(to_read.len() + 2);
    before.push(uav_barrier());
    before.extend(to_read.iter().map(|w| {
        transition(
            w,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )
    }));
    if let Some(sizes) = &post {
        before.push(transition(
            &sizes.resource,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }
    // SAFETY: an open list; those buffers are in unordered access and the post-build
    // buffer is new (common).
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
    }
    match async_zones {
        Some(zones) => crate::cardzones::own_on(cmd, zones, "layer: ray-tracing structure builds"),
        None => crate::cardzones::own(hl, "layer: ray-tracing structure builds"),
    }
    // With merged barriers the post-build buffer moves to copy source right after the builds
    // only when some answer is copied on the card.
    let copied_on_card = barriers_merged
        && post.is_some()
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
        let post_base = post
            .as_ref()
            .map_or(0, |p| p.resource.GetGPUVirtualAddress());
        for ((build, _, qword), scratch) in planned.iter_mut().zip(&scratch_of) {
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
        match (&post, copied_on_card) {
            (Some(p), true) => l4.ResourceBarrier(&[
                uav_barrier(),
                transition(
                    &p.resource,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
            ]),
            _ => l4.ResourceBarrier(&[uav_barrier()]),
        }
    }
    for (name, buffer, address, (mapping, keep)) in &tops {
        shown_built(hl, *name, buffer, *address, mapping, keep);
    }
    answer_size_asks(hl, cmd, post.as_ref(), &tasks, &planned, barriers_merged);
    if let Some(scratch) = &own_scratch_buffer {
        hl.keep(scratch);
    }
    (ran_pass, dxr_builds)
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

/// A post-build buffer of `qwords` zeroed qwords; `None` (counted) when none can be made, and
/// then the call's structures have no compacted size.
fn post_build(qwords: u64) -> Option<Arc<SizeBuffer>> {
    let shared_buffer =
        crate::host::host()?.shared_scratch(crate::hostmem::HostPool::RayTracing, qwords * 8);
    let Some((resource, data)) = shared_buffer else {
        Counted::OutOfMemory.note();
        return None;
    };
    let label = || String::from("host ray tracing: compacted sizes of one call");
    crate::host::name(&resource, label);
    // SAFETY: the mapping covers the whole buffer.
    unsafe { data.write_bytes(0, qwords as usize * 8) };
    Some(Arc::new(SizeBuffer { resource, data }))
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
    post: Option<&Arc<SizeBuffer>>,
    tasks: &[Job],
    planned: &[PlannedBuild],
    barriers_merged: bool,
) {
    if let Some(sizes) = post {
        if !barriers_merged {
            // SAFETY: an open list; this list's builds filled the buffer.
            unsafe {
                cmd.ResourceBarrier(&[
                    transition(
                        &sizes.resource,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    ),
                    uav_barrier(),
                ]);
            }
        }
        hl.keep(&sizes.resource);
    }
    let mut copied_any = false;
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
                let qword_cpu = post.data as usize + at as usize;
                hl.defer_write(
                    dest as *mut u8,
                    crate::queue::Written::MappedQword(qword_cpu),
                    8,
                );
                answered(dest, post, qword_cpu);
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
            unsafe { cmd.CopyBufferRegion(&copy.buffer, copy.offset(dest), &post.resource, at, 8) };
            copied_any = true;
            Counted::SizeGiven.note();
        }
    }
    if !barriers_merged {
        // SAFETY: an open list.
        unsafe { cmd.ResourceBarrier(&[uav_barrier()]) };
    } else if copied_any {
        crate::barriers::wait(hl, crate::barriers::OwnWait::BehindCopy);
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
    use super::next_indexed as walk;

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
