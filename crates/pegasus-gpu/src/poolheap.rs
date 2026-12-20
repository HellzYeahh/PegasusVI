//! Physical-page-driven alias-pool heap packing for constrained-VRAM GPUs.
//!
//! Title transient render targets, depth buffers, and pass buffers share a
//! smaller set of physical 64 KiB pages inside an aliased virtual reservation.
//! When `crate::cardmem::pool_is_shared()` is active, this module builds the
//! physical-page sharing graph from `crate::regions::pool_pages` and packs all
//! pool members into shared `ID3D12Heap` allocations (1 unified heap on
//! `ResourceHeapTier 2`, or 3 kind-segregated heaps on `Tier 1`). Two host
//! resources overlap in heap space exclusively when the title already maps them
//! onto at least one common physical page (so title aliasing barriers cover them).

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_MIP_REGION, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_HEAP_TIER_2, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device12, ID3D12Heap,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::core::{GUID, Interface};

const PAGE_SIZE: usize = 64 * 1024;
const PAGE_SIZE_U64: u64 = PAGE_SIZE as u64;

struct RegisteredMember {
    obj_id: usize,
    va_end: usize,
    desc: D3D12_RESOURCE_DESC,
    cast_formats: Box<[u32]>,
}

struct PlacedOffset {
    heap_slot: usize,
    byte_offset: u64,
    desc: D3D12_RESOURCE_DESC,
}

struct PackedReservation {
    range: (usize, usize),
    gen_id: u64,
    heaps: Vec<ID3D12Heap>,
    placements: HashMap<usize, PlacedOffset>,
}

#[derive(Default)]
struct PoolBook {
    members: BTreeMap<usize, RegisteredMember>,
    packed: Vec<PackedReservation>,
    failed: Vec<(usize, usize, u64)>,
}

// SAFETY: `ID3D12Heap` COM interfaces are free-threaded; all mutations occur under `BOOK`.
unsafe impl Send for PoolBook {}

static BOOK: Mutex<Option<PoolBook>> = Mutex::new(None);

fn lock_book() -> std::sync::MutexGuard<'static, Option<PoolBook>> {
    BOOK.lock().unwrap_or_else(|err| err.into_inner())
}

struct PoolStats {
    layouts: AtomicU64,
    tex_placed: AtomicU64,
    buf_placed: AtomicU64,
    miss_late: AtomicU64,
    miss_shape: AtomicU64,
    busy_defers: AtomicU64,
    heap_errors: AtomicU64,
    place_errors: AtomicU64,
    last_members: AtomicU64,
    last_raw_bytes: AtomicU64,
    last_packed_bytes: AtomicU64,
}

impl PoolStats {
    const fn new() -> Self {
        Self {
            layouts: AtomicU64::new(0),
            tex_placed: AtomicU64::new(0),
            buf_placed: AtomicU64::new(0),
            miss_late: AtomicU64::new(0),
            miss_shape: AtomicU64::new(0),
            busy_defers: AtomicU64::new(0),
            heap_errors: AtomicU64::new(0),
            place_errors: AtomicU64::new(0),
            last_members: AtomicU64::new(0),
            last_raw_bytes: AtomicU64::new(0),
            last_packed_bytes: AtomicU64::new(0),
        }
    }
}

static STATS: PoolStats = PoolStats::new();

/// Registers a title resource residing in an alias pool for shared-heap packing.
pub(crate) fn member(
    object_id: usize,
    base: usize,
    end_addr: usize,
    resource_desc: D3D12_RESOURCE_DESC,
    castable_formats: Box<[u32]>,
) {
    if crate::regions::pool_range_of(base).is_none() {
        return;
    }
    let mut guard = lock_book();
    guard.get_or_insert_with(PoolBook::default).members.insert(
        base,
        RegisteredMember {
            obj_id: object_id,
            va_end: end_addr,
            desc: resource_desc,
            cast_formats: castable_formats,
        },
    );
}

/// Unregisters a destroyed title resource if it still owns `base`.
pub(crate) fn gone(object_id: usize, base: usize) {
    let mut guard = lock_book();
    if let Some(book) = guard.as_mut()
        && book
            .members
            .get(&base)
            .is_some_and(|m| m.obj_id == object_id)
    {
        book.members.remove(&base);
    }
}

/// Resolves the shared `(ID3D12Heap, byte_offset)` for a pooled texture.
pub(crate) fn texture(base: usize, wanted: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let resolved = resolve_slot(base, wanted)?;
    STATS.tex_placed.fetch_add(1, Ordering::Relaxed);
    Some(resolved)
}

/// Resolves the shared `(ID3D12Heap, byte_offset)` for a pooled UAV buffer.
pub(crate) fn buffer(address: usize, byte_size: u64) -> Option<(ID3D12Heap, u64)> {
    let desc = buffer_desc(byte_size);
    let resolved = resolve_slot(address, &desc)?;
    STATS.buf_placed.fetch_add(1, Ordering::Relaxed);
    Some(resolved)
}

/// Increments the telemetry counter for failed `CreatePlacedResource` attempts.
pub(crate) fn count_placement_failure() {
    STATS.place_errors.fetch_add(1, Ordering::Relaxed);
}

/// Pins `backing` onto `placed`'s COM private data so D3D12 keeps the heap alive
/// until `placed` is destroyed.
pub(crate) fn hold(placed: &ID3D12Resource, backing: &ID3D12Heap) -> bool {
    const HEAP_PIN_GUID: GUID = GUID::from_u128(0x8e0b_2f64_6c1d_4e57_9a33_51d0_c7a4_e2b9);
    // SAFETY: Transfers a COM reference of `backing` to `placed`'s private-data table.
    let res = unsafe { placed.SetPrivateDataInterface(&HEAP_PIN_GUID, backing) };
    if let Err(err) = res {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::warn!(
                error = %err,
                "poolheap: SetPrivateDataInterface(heap) failed; falling back to standalone buffer (logged once)"
            );
        });
        return false;
    }
    true
}

/// Builds the canonical row-major UAV buffer descriptor for `byte_size` bytes.
pub(crate) fn buffer_desc(byte_size: u64) -> D3D12_RESOURCE_DESC {
    let mut desc = D3D12_RESOURCE_DESC::default();
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = byte_size.max(1);
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc = DXGI_SAMPLE_DESC {
        Count: 1,
        Quality: 0,
    };
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    desc
}

fn shapes_equal(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    a.Dimension == b.Dimension
        && a.Width == b.Width
        && a.Height == b.Height
        && a.DepthOrArraySize == b.DepthOrArraySize
        && a.MipLevels == b.MipLevels
        && a.Format == b.Format
        && a.SampleDesc.Count == b.SampleDesc.Count
        && a.SampleDesc.Quality == b.SampleDesc.Quality
        && a.Flags == b.Flags
}

enum PackFailure {
    RegionsBusy,
    NoHostHeap,
}

fn resolve_slot(base: usize, wanted: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let range = crate::regions::pool_range_of(base)?;
    if !crate::cardmem::pool_is_shared() {
        return None;
    }
    let gen_id = crate::regions::alias_pool_placements();
    let mut guard = lock_book();
    let book = guard.as_mut()?;

    let has_current = book
        .packed
        .iter()
        .any(|p| p.range == range && p.gen_id == gen_id);
    if !has_current {
        let live_ranges = crate::regions::alias_pool_ranges();
        book.packed
            .retain(|p| p.gen_id == gen_id && live_ranges.contains(&p.range));
        book.failed
            .retain(|&(lo, hi, g)| g == gen_id && live_ranges.contains(&(lo, hi)));
        if book.failed.contains(&(range.0, range.1, gen_id)) {
            return None;
        }
        match build_packed_reservation(&book.members, range, gen_id) {
            Ok(built) => book.packed.push(built),
            Err(PackFailure::RegionsBusy) => {
                STATS.busy_defers.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            Err(PackFailure::NoHostHeap) => {
                STATS.heap_errors.fetch_add(1, Ordering::Relaxed);
                book.failed.push((range.0, range.1, gen_id));
                return None;
            }
        }
    }

    let layout = book
        .packed
        .iter()
        .find(|p| p.range == range && p.gen_id == gen_id)?;
    let Some(slot) = layout.placements.get(&base) else {
        STATS.miss_late.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    if !shapes_equal(&slot.desc, wanted) {
        STATS.miss_shape.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    Some((layout.heaps[slot.heap_slot].clone(), slot.byte_offset))
}

fn tier1_partition(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return 2;
    }
    let rt_ds_mask =
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    if (desc.Flags & rt_ds_mask).0 != 0 {
        0
    } else {
        1
    }
}

#[derive(Clone, Copy)]
struct AllocFootprint {
    bytes: u64,
    align: u64,
}

#[derive(Clone, Copy)]
struct IntervalSpec {
    bytes: u64,
    align: u64,
    partition: usize,
    order_tie: usize,
}

/// Greedy largest-first interval packer allowing overlap solely between compatible pairs.
fn pack_intervals(
    specs: &[IntervalSpec],
    partition_count: usize,
    compatible: impl Fn(usize, usize) -> bool,
) -> (Vec<u64>, Vec<Vec<(u64, u64, usize)>>) {
    let mut indices: Vec<usize> = (0..specs.len()).collect();
    indices.sort_by_key(|&i| (std::cmp::Reverse(specs[i].bytes), specs[i].order_tie));

    let mut placed_sets: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); partition_count];
    let mut frontier: Vec<Vec<u64>> = vec![vec![0]; partition_count];
    let mut offsets = vec![0u64; specs.len()];

    for &idx in &indices {
        let spec = specs[idx];
        let bucket = &mut placed_sets[spec.partition];
        let stops = &mut frontier[spec.partition];

        let mut chosen = 0u64;
        for &raw in stops.iter() {
            let start = raw.next_multiple_of(spec.align);
            let finish = start + spec.bytes;
            let clear = bucket
                .iter()
                .all(|&(lo, hi, other)| hi <= start || lo >= finish || compatible(idx, other));
            if clear {
                chosen = start;
                break;
            }
        }

        let finish = chosen + spec.bytes;
        offsets[idx] = chosen;
        bucket.push((chosen, finish, idx));
        if let Err(pos) = stops.binary_search(&finish) {
            stops.insert(pos, finish);
        }
    }

    (offsets, placed_sets)
}

fn supports_unified_tier2(host: &crate::host::Host) -> bool {
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: Standard `D3D12_FEATURE_D3D12_OPTIONS` capability query.
    let ok = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut opts).cast(),
            size_of_val(&opts) as u32,
        )
    }
    .is_ok();
    ok && opts.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0
}

fn build_packed_reservation(
    members: &BTreeMap<usize, RegisteredMember>,
    range: (usize, usize),
    gen_id: u64,
) -> Result<PackedReservation, PackFailure> {
    let host = crate::host::host().ok_or(PackFailure::NoHostHeap)?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or(PackFailure::RegionsBusy)?;
    let tier2 = supports_unified_tier2(host);

    struct MemberNode {
        va: usize,
        desc: D3D12_RESOURCE_DESC,
        spec: IntervalSpec,
    }

    let mut nodes: Vec<MemberNode> = Vec::new();
    let mut phys_sharers: HashMap<[usize; 2], Vec<usize>> = HashMap::new();

    for (&va, mem) in members.range(range.0..range.1) {
        let aligned_lo = va & !(PAGE_SIZE - 1);
        let first = pages.partition_point(|&(page_va, _)| page_va < aligned_lo);
        let node_id = nodes.len();
        let mut mapped_any = false;
        for &(page_va, phys) in &pages[first..] {
            if page_va >= mem.va_end {
                break;
            }
            phys_sharers.entry(phys).or_default().push(node_id);
            mapped_any = true;
        }
        if !mapped_any {
            continue;
        }

        let footprint = if mem.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            AllocFootprint {
                bytes: mem.desc.Width.next_multiple_of(PAGE_SIZE_U64),
                align: PAGE_SIZE_U64,
            }
        } else {
            // SAFETY: Valid resource descriptor queried against live host device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[mem.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                for list in phys_sharers.values_mut() {
                    list.retain(|&id| id != node_id);
                }
                continue;
            }
            let cast_req = query_castable_footprint(host, &mem.desc, &mem.cast_formats);
            AllocFootprint {
                bytes: info.SizeInBytes.max(cast_req.map_or(0, |r| r.bytes)),
                align: info
                    .Alignment
                    .max(cast_req.map_or(0, |r| r.align))
                    .max(PAGE_SIZE_U64),
            }
        };

        let partition = if tier2 { 0 } else { tier1_partition(&mem.desc) };
        nodes.push(MemberNode {
            va,
            desc: mem.desc,
            spec: IntervalSpec {
                bytes: footprint.bytes,
                align: footprint.align,
                partition,
                order_tie: va,
            },
        });
    }

    let n = nodes.len();
    let row_words = n.div_ceil(64);
    let mut overlap_matrix = vec![0u64; n * row_words];
    for sharers in phys_sharers.values() {
        for &a in sharers {
            for &b in sharers {
                if a != b {
                    overlap_matrix[a * row_words + (b / 64)] |= 1u64 << (b % 64);
                }
            }
        }
    }

    let specs: Vec<IntervalSpec> = nodes.iter().map(|node| node.spec).collect();
    let part_count = if tier2 { 1 } else { 3 };
    let (offsets, buckets) = pack_intervals(&specs, part_count, |a, b| {
        (overlap_matrix[a * row_words + (b / 64)] & (1u64 << (b % 64))) != 0
    });

    let heap_flags: [D3D12_HEAP_FLAGS; 3] = if tier2 {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [
            D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
            D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        ]
    };

    let mut heaps = Vec::with_capacity(part_count);
    let mut packed_total = 0u64;
    for (part_idx, entries) in buckets.iter().enumerate() {
        let peak_end = entries
            .iter()
            .map(|&(_, end, _)| end)
            .max()
            .unwrap_or(0)
            .max(PAGE_SIZE_U64)
            .next_multiple_of(PAGE_SIZE_U64);
        let align = entries
            .iter()
            .map(|&(_, _, idx)| nodes[idx].spec.align)
            .max()
            .unwrap_or(PAGE_SIZE_U64);
        let size = peak_end.next_multiple_of(align);

        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: align,
            Flags: heap_flags[part_idx],
        };
        let mut heap_out: Option<ID3D12Heap> = None;
        // SAFETY: Live D3D12 device and validated default heap descriptor.
        let status = unsafe { host.device.CreateHeap(&desc, &mut heap_out) };
        let Some(heap) = status.as_ref().ok().and(heap_out) else {
            tracing::warn!(
                error = ?status.err(),
                heap_mb = size >> 20,
                "poolheap: CreateHeap failed for alias pool; using standalone resources"
            );
            return Err(PackFailure::NoHostHeap);
        };
        crate::hostmem::heap(crate::hostmem::HostPool::AliasPool, &heap);
        crate::host::name(&heap, || {
            format!(
                "pegasus alias-pool {:#x}+{:#x} [heap {part_idx}]",
                range.0,
                range.1 - range.0
            )
        });
        packed_total += size;
        heaps.push(heap);
    }

    let raw_total: u64 = nodes.iter().map(|node| node.spec.bytes).sum();
    STATS.layouts.fetch_add(1, Ordering::Relaxed);
    STATS.last_members.store(n as u64, Ordering::Relaxed);
    STATS.last_raw_bytes.store(raw_total, Ordering::Relaxed);
    STATS
        .last_packed_bytes
        .store(packed_total, Ordering::Relaxed);

    tracing::debug!(
        span_start = format_args!("{:#x}", range.0),
        span_len = format_args!("{:#x}", range.1 - range.0),
        packed_members = n,
        unshared_mb = raw_total >> 20,
        packed_mb = packed_total >> 20,
        heap_count = heaps.len(),
        "poolheap: built page-aliased shared heap layout"
    );

    let placements = nodes
        .into_iter()
        .enumerate()
        .map(|(i, node)| {
            (
                node.va,
                PlacedOffset {
                    heap_slot: node.spec.partition,
                    byte_offset: offsets[i],
                    desc: node.desc,
                },
            )
        })
        .collect();

    Ok(PackedReservation {
        range,
        gen_id,
        heaps,
        placements,
    })
}

fn query_castable_footprint(
    host: &crate::host::Host,
    desc: &D3D12_RESOURCE_DESC,
    cast_formats: &[u32],
) -> Option<AllocFootprint> {
    if cast_formats.is_empty() {
        return None;
    }
    let dev12: ID3D12Device12 = host.device.cast().ok()?;
    let mut desc1 = D3D12_RESOURCE_DESC1::default();
    desc1.Dimension = desc.Dimension;
    desc1.Alignment = desc.Alignment;
    desc1.Width = desc.Width;
    desc1.Height = desc.Height;
    desc1.DepthOrArraySize = desc.DepthOrArraySize;
    desc1.MipLevels = desc.MipLevels;
    desc1.Format = desc.Format;
    desc1.SampleDesc = desc.SampleDesc;
    desc1.Layout = desc.Layout;
    desc1.Flags = desc.Flags;
    desc1.SamplerFeedbackMipRegion = D3D12_MIP_REGION::default();
    let fmts: Vec<DXGI_FORMAT> = cast_formats
        .iter()
        .map(|&f| DXGI_FORMAT(f as i32))
        .collect();
    let count = fmts.len() as u32;
    let ptr = fmts.as_ptr();
    // SAFETY: Valid single `D3D12_RESOURCE_DESC1` paired with matching format slice.
    let info =
        unsafe { dev12.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&ptr), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some(AllocFootprint {
        bytes: info.SizeInBytes,
        align: info.Alignment,
    })
}

/// Logs alias-pool packing savings and fallback counts in diagnostics builds.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_report() {
    let member_cnt = lock_book().as_ref().map_or(0, |b| b.members.len());
    let shared_flag = u8::from(crate::cardmem::pool_is_shared());
    let layouts = STATS.layouts.load(Ordering::Relaxed);
    let last_n = STATS.last_members.load(Ordering::Relaxed);
    let raw_mb = STATS.last_raw_bytes.load(Ordering::Relaxed) >> 20;
    let packed_mb = STATS.last_packed_bytes.load(Ordering::Relaxed) >> 20;
    let tex = STATS.tex_placed.load(Ordering::Relaxed);
    let buf = STATS.buf_placed.load(Ordering::Relaxed);
    let late = STATS.miss_late.load(Ordering::Relaxed);
    let shape = STATS.miss_shape.load(Ordering::Relaxed);
    let refused = STATS.place_errors.load(Ordering::Relaxed);
    let busy = STATS.busy_defers.load(Ordering::Relaxed);
    let no_heap = STATS.heap_errors.load(Ordering::Relaxed);
    tracing::debug!(
        "poolheap (enabled={shared_flag}): members={member_cnt}, layouts={layouts}, last=({last_n} members, {raw_mb}MB unshared -> {packed_mb}MB packed) | placed(tex={tex}, buf={buf}) | miss(late={late}, mismatch={shape}, refused={refused}) | busy={busy}, no_heap={no_heap}"
    );
}

// Interval packer overlap and alignment tests.
#[cfg(test)]
mod unit_tests {
    use super::{IntervalSpec, PAGE_SIZE_U64, pack_intervals};

    #[test]
    fn interval_packer_overlaps_compatible_and_preserves_alignment() {
        let specs = [
            IntervalSpec {
                bytes: 4 * PAGE_SIZE_U64,
                align: PAGE_SIZE_U64,
                partition: 0,
                order_tie: 0,
            },
            IntervalSpec {
                bytes: 4 * PAGE_SIZE_U64,
                align: PAGE_SIZE_U64,
                partition: 0,
                order_tie: 1,
            },
            IntervalSpec {
                bytes: 2 * PAGE_SIZE_U64,
                align: 2 * PAGE_SIZE_U64,
                partition: 0,
                order_tie: 2,
            },
        ];
        let (offsets, _) =
            pack_intervals(&specs, 1, |a, b| (a == 0 && b == 1) || (a == 1 && b == 0));
        assert_eq!(offsets[0], 0);
        assert_eq!(offsets[1], 0);
        assert_eq!(offsets[2], 4 * PAGE_SIZE_U64);
        assert_eq!(offsets[2] % (2 * PAGE_SIZE_U64), 0);
    }
}
