//! Packs the title's alias-pool resources into shared heaps by physical page.
//!
//! The title allocates its transient render targets, depth buffers, and
//! pass-lifetime buffers inside a single aliased virtual reservation backed by
//! a much smaller set of physical 64 KiB pages. When VRAM is constrained
//! (`crate::cardmem::pool_is_shared()`), this module queries the title's physical
//! page mapping (`crate::regions::pool_pages`), builds the exact page-sharing
//! compatibility relation, and packs all members into shared D3D12 heaps
//! (1 heap on ResourceHeapTier 2; 3 kind-partitioned heaps on Tier 1) such that
//! two host resources overlap in heap space **only** if the title already aliases
//! them onto at least one common physical page (guaranteeing the title emits the
//! required D3D12 discard/undefined aliasing barriers between them).

use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_MIP_REGION, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_HEAP_TIER_2, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device12, ID3D12Heap,
};
use windows::{
    Win32::Graphics::Direct3D12::ID3D12Resource,
    Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC},
    core::{GUID, Interface},
};

const PAGE_BYTES: usize = 64 << 10;
const PAGE_BYTES_U64: u64 = PAGE_BYTES as u64;

struct PoolMember {
    object_id: usize,
    end_addr: usize,
    shape: D3D12_RESOURCE_DESC,
    castable_formats: Box<[u32]>,
}

struct PackedSlot {
    heap_idx: usize,
    offset: u64,
    shape: D3D12_RESOURCE_DESC,
}

struct PoolLayout {
    span: (usize, usize),
    generation: u64,
    shared_heaps: Vec<ID3D12Heap>,
    slots: HashMap<usize, PackedSlot>,
}

#[derive(Default)]
struct AliasRegistry {
    members: BTreeMap<usize, PoolMember>,
    layouts: Vec<PoolLayout>,
    failed_spans: Vec<(usize, usize, u64)>,
}

// SAFETY: `ID3D12Heap` COM pointers are thread-safe; registry access is mutex-guarded.
unsafe impl Send for AliasRegistry {}

static REGISTRY: Mutex<Option<AliasRegistry>> = Mutex::new(None);

fn lock_registry() -> std::sync::MutexGuard<'static, Option<AliasRegistry>> {
    REGISTRY.lock().unwrap_or_else(|p| p.into_inner())
}

struct AliasTelemetry {
    layouts_built: AtomicU64,
    textures_placed: AtomicU64,
    buffers_placed: AtomicU64,
    missed_late: AtomicU64,
    missed_desc_mismatch: AtomicU64,
    deferred_busy: AtomicU64,
    heap_alloc_failed: AtomicU64,
    placement_refused: AtomicU64,
    last_member_count: AtomicU64,
    last_unshared_bytes: AtomicU64,
    last_packed_bytes: AtomicU64,
}

impl AliasTelemetry {
    const fn zero() -> Self {
        Self {
            layouts_built: AtomicU64::new(0),
            textures_placed: AtomicU64::new(0),
            buffers_placed: AtomicU64::new(0),
            missed_late: AtomicU64::new(0),
            missed_desc_mismatch: AtomicU64::new(0),
            deferred_busy: AtomicU64::new(0),
            heap_alloc_failed: AtomicU64::new(0),
            placement_refused: AtomicU64::new(0),
            last_member_count: AtomicU64::new(0),
            last_unshared_bytes: AtomicU64::new(0),
            last_packed_bytes: AtomicU64::new(0),
        }
    }
}

static TELEMETRY: AliasTelemetry = AliasTelemetry::zero();

/// Registers a title resource residing inside the alias pool so it participates
/// in the next shared-heap layout calculation.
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
    lock_registry()
        .get_or_insert_with(AliasRegistry::default)
        .members
        .insert(
            base,
            PoolMember {
                object_id,
                end_addr,
                shape: resource_desc,
                castable_formats,
            },
        );
}

/// Removes `object_id` from the member table when the title destroys it.
pub(crate) fn gone(object_id: usize, base: usize) {
    let mut guard = lock_registry();
    let Some(reg) = guard.as_mut() else {
        return;
    };
    if reg
        .members
        .get(&base)
        .is_some_and(|m| m.object_id == object_id)
    {
        reg.members.remove(&base);
    }
}

/// Looks up the shared-heap `(heap, offset)` for an alias-pool texture, building
/// the reservation's packed layout on first demand.
pub(crate) fn texture(base: usize, wanted: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let slot = lookup_or_build(base, wanted)?;
    TELEMETRY.textures_placed.fetch_add(1, Ordering::Relaxed);
    Some(slot)
}

/// Looks up the shared-heap `(heap, offset)` for an alias-pool UAV buffer.
pub(crate) fn buffer(address: usize, byte_size: u64) -> Option<(ID3D12Heap, u64)> {
    let desc = buffer_desc(byte_size);
    let slot = lookup_or_build(address, &desc)?;
    TELEMETRY.buffers_placed.fetch_add(1, Ordering::Relaxed);
    Some(slot)
}

/// Counts a `CreatePlacedResource` failure so telemetry tracks fallback rate.
pub(crate) fn count_placement_failure() {
    TELEMETRY.placement_refused.fetch_add(1, Ordering::Relaxed);
}

/// Attaches a COM reference to `heap` onto `resource`'s private data so the
/// backing heap stays alive until D3D12 destroys the placed resource.
pub(crate) fn hold(placed: &ID3D12Resource, backing: &ID3D12Heap) -> bool {
    const HOLD_HEAP_GUID: GUID = GUID::from_u128(0x8e0b_2f64_6c1d_4e57_9a33_51d0_c7a4_e2b9);
    // SAFETY: attaches an `ID3D12Heap` `IUnknown` reference managed by D3D12's resource lifetime.
    match unsafe { placed.SetPrivateDataInterface(&HOLD_HEAP_GUID, backing) } {
        Ok(()) => true,
        Err(err) => {
            static WARN_ONCE: std::sync::Once = std::sync::Once::new();
            WARN_ONCE.call_once(|| {
                tracing::warn!(
                    error = %err,
                    "poolheap: SetPrivateDataInterface(heap) failed; falling back to standalone buffer (logged once)"
                );
            });
            false
        }
    }
}

/// Constructs the canonical placed-UAV buffer descriptor for `byte_size` bytes.
pub(crate) fn buffer_desc(byte_size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: byte_size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn descriptors_match(lhs: &D3D12_RESOURCE_DESC, rhs: &D3D12_RESOURCE_DESC) -> bool {
    lhs.Dimension == rhs.Dimension
        && lhs.Width == rhs.Width
        && lhs.Height == rhs.Height
        && lhs.DepthOrArraySize == rhs.DepthOrArraySize
        && lhs.MipLevels == rhs.MipLevels
        && lhs.Format == rhs.Format
        && lhs.SampleDesc.Count == rhs.SampleDesc.Count
        && lhs.SampleDesc.Quality == rhs.SampleDesc.Quality
        && lhs.Flags == rhs.Flags
}

enum BuildError {
    TableBusy,
    HeapUnavailable,
}

fn lookup_or_build(base: usize, wanted: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let span = crate::regions::pool_range_of(base)?;
    if !crate::cardmem::pool_is_shared() {
        return None;
    }
    let generation = crate::regions::alias_pool_placements();
    let mut guard = lock_registry();
    let reg = guard.as_mut()?;

    let already_laid_out = reg
        .layouts
        .iter()
        .any(|layout| layout.span == span && layout.generation == generation);
    if !already_laid_out {
        let active_spans = crate::regions::alias_pool_ranges();
        reg.layouts
            .retain(|l| l.generation == generation && active_spans.contains(&l.span));
        reg.failed_spans
            .retain(|&(lo, hi, g)| g == generation && active_spans.contains(&(lo, hi)));
        if reg.failed_spans.contains(&(span.0, span.1, generation)) {
            return None;
        }
        match build_layout(&reg.members, span, generation) {
            Ok(layout) => reg.layouts.push(layout),
            Err(BuildError::TableBusy) => {
                TELEMETRY.deferred_busy.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            Err(BuildError::HeapUnavailable) => {
                TELEMETRY.heap_alloc_failed.fetch_add(1, Ordering::Relaxed);
                reg.failed_spans.push((span.0, span.1, generation));
                return None;
            }
        }
    }

    let layout = reg
        .layouts
        .iter()
        .find(|l| l.span == span && l.generation == generation)?;
    let Some(slot) = layout.slots.get(&base) else {
        TELEMETRY.missed_late.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    if !descriptors_match(&slot.shape, wanted) {
        TELEMETRY
            .missed_desc_mismatch
            .fetch_add(1, Ordering::Relaxed);
        return None;
    }
    Some((layout.shared_heaps[slot.heap_idx].clone(), slot.offset))
}

fn tier1_bucket(resource: &D3D12_RESOURCE_DESC) -> usize {
    if resource.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (resource.Flags
        & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        .0
        != 0
    {
        0
    } else {
        1
    }
}

/// Pure greedy largest-first alias packer (unit-testable without D3D12).
///
/// Each item `(size, alignment, heap_bucket, tie_key)` is placed at the lowest
/// candidate offset aligned to `alignment` where every overlapping already-placed
/// item in the same bucket is marked compatible (`may_overlap(i, j) == true`).
struct PackItem {
    size: u64,
    alignment: u64,
    bucket: usize,
    tie_key: usize,
}

fn pack_compatible_intervals(
    items: &[PackItem],
    bucket_count: usize,
    may_overlap: impl Fn(usize, usize) -> bool,
) -> (Vec<u64>, Vec<Vec<(u64, u64, usize)>>) {
    let mut order: Vec<usize> = (0..items.len()).collect();
    // Largest first; equal sizes in address order.
    order.sort_by_key(|&i| (std::cmp::Reverse(items[i].size), items[i].tie_key));

    let mut placed_by_bucket: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); bucket_count];
    let mut candidate_offsets: Vec<Vec<u64>> = vec![vec![0]; bucket_count];
    let mut offsets = vec![0u64; items.len()];

    for &idx in &order {
        let item = &items[idx];
        let placed = &mut placed_by_bucket[item.bucket];
        let candidates = &mut candidate_offsets[item.bucket];

        let chosen = candidates
            .iter()
            .map(|&raw_end| raw_end.next_multiple_of(item.alignment))
            .find(|&start| {
                let end = start + item.size;
                placed.iter().all(|&(p_lo, p_hi, other)| {
                    p_hi <= start || p_lo >= end || may_overlap(idx, other)
                })
            })
            .unwrap_or(0);

        let end = chosen + item.size;
        offsets[idx] = chosen;
        placed.push((chosen, end, idx));
        if let Err(pos) = candidates.binary_search(&end) {
            candidates.insert(pos, end);
        }
    }

    (offsets, placed_by_bucket)
}

fn build_layout(
    members: &BTreeMap<usize, PoolMember>,
    span: (usize, usize),
    built_for: u64,
) -> Result<PoolLayout, BuildError> {
    let host = crate::host::host().ok_or(BuildError::HeapUnavailable)?;
    let page_map = crate::regions::pool_pages(span.0, span.1).ok_or(BuildError::TableBusy)?;

    let mut d3d_opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: valid D3D12_OPTIONS feature probe.
    let unified_tier2 = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut d3d_opts).cast(),
            size_of_val(&d3d_opts) as u32,
        )
    }
    .is_ok()
        && d3d_opts.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;

    struct ResolvedMember {
        address: usize,
        shape: D3D12_RESOURCE_DESC,
        item: PackItem,
    }

    let mut resolved: Vec<ResolvedMember> = Vec::new();
    let mut page_owners: HashMap<[usize; 2], Vec<usize>> = HashMap::new();

    for (&addr, mem) in members.range(span.0..span.1) {
        let page_lo = addr & !(PAGE_BYTES - 1);
        let first_idx = page_map.partition_point(|&(va, _)| va < page_lo);
        let member_idx = resolved.len();
        let mut has_backing = false;
        for &(va, phys_id) in &page_map[first_idx..] {
            if va >= mem.end_addr {
                break;
            }
            page_owners.entry(phys_id).or_default().push(member_idx);
            has_backing = true;
        }
        if !has_backing {
            continue;
        }

        let (size, alignment) = if mem.shape.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (
                mem.shape.Width.next_multiple_of(PAGE_BYTES_U64),
                PAGE_BYTES_U64,
            )
        } else {
            // SAFETY: valid resource descriptor allocation query.
            let base_info = unsafe { host.device.GetResourceAllocationInfo(0, &[mem.shape]) };
            if base_info.SizeInBytes == u64::MAX || base_info.Alignment == 0 {
                for owners in page_owners.values_mut() {
                    owners.retain(|&id| id != member_idx);
                }
                continue;
            }
            let cast_info = query_castable_allocation(host, &mem.shape, &mem.castable_formats);
            let req_size = base_info.SizeInBytes.max(cast_info.map_or(0, |c| c.0));
            let req_align = base_info
                .Alignment
                .max(cast_info.map_or(0, |c| c.1))
                .max(PAGE_BYTES_U64);
            (req_size, req_align)
        };

        let bucket = if unified_tier2 {
            0
        } else {
            tier1_bucket(&mem.shape)
        };
        resolved.push(ResolvedMember {
            address: addr,
            shape: mem.shape,
            item: PackItem {
                size,
                alignment,
                bucket,
                tie_key: addr,
            },
        });
    }

    let count = resolved.len();
    let words_per_row = count.div_ceil(64);
    let mut compat_bits = vec![0u64; count * words_per_row];
    for owners in page_owners.values() {
        for &i in owners {
            for &j in owners {
                if i != j {
                    compat_bits[i * words_per_row + (j / 64)] |= 1u64 << (j % 64);
                }
            }
        }
    }

    let pack_items: Vec<PackItem> = resolved
        .iter()
        .map(|r| PackItem {
            size: r.item.size,
            alignment: r.item.alignment,
            bucket: r.item.bucket,
            tie_key: r.item.tie_key,
        })
        .collect();
    let bucket_count = if unified_tier2 { 1 } else { 3 };
    let (offsets, placed_buckets) = pack_compatible_intervals(&pack_items, bucket_count, |i, j| {
        (compat_bits[i * words_per_row + (j / 64)] & (1u64 << (j % 64))) != 0
    });

    let bucket_flags: [D3D12_HEAP_FLAGS; 3] = if unified_tier2 {
        [
            D3D12_HEAP_FLAG_NONE,
            D3D12_HEAP_FLAG_NONE,
            D3D12_HEAP_FLAG_NONE,
        ]
    } else {
        [
            D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
            D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        ]
    };

    let mut heaps = Vec::with_capacity(bucket_count);
    let mut packed_bytes = 0u64;
    for (bucket_idx, entries) in placed_buckets.iter().enumerate() {
        let high_water = entries
            .iter()
            .map(|&(_, end, _)| end)
            .max()
            .unwrap_or(0)
            .max(PAGE_BYTES_U64)
            .next_multiple_of(PAGE_BYTES_U64);
        let heap_align = entries
            .iter()
            .map(|&(_, _, idx)| resolved[idx].item.alignment)
            .max()
            .unwrap_or(PAGE_BYTES_U64);
        let heap_size = high_water.next_multiple_of(heap_align);

        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: heap_size,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: heap_align,
            Flags: bucket_flags[bucket_idx],
        };
        let mut created: Option<ID3D12Heap> = None;
        // SAFETY: valid device and computed alias-pool heap descriptor.
        let hr = unsafe { host.device.CreateHeap(&heap_desc, &mut created) };
        let Some(com_heap) = hr.as_ref().ok().and(created) else {
            tracing::warn!(
                error = ?hr.err(),
                heap_mb = heap_size >> 20,
                "poolheap: CreateHeap failed for alias pool; using standalone resources"
            );
            return Err(BuildError::HeapUnavailable);
        };
        crate::hostmem::heap(crate::hostmem::HostPool::AliasPool, &com_heap);
        crate::host::name(&com_heap, || {
            format!(
                "pegasus alias-pool {:#x}+{:#x} [heap {bucket_idx}]",
                span.0,
                span.1 - span.0
            )
        });
        packed_bytes += heap_size;
        heaps.push(com_heap);
    }

    let unshared_bytes: u64 = resolved.iter().map(|r| r.item.size).sum();
    TELEMETRY.layouts_built.fetch_add(1, Ordering::Relaxed);
    TELEMETRY
        .last_member_count
        .store(count as u64, Ordering::Relaxed);
    TELEMETRY
        .last_unshared_bytes
        .store(unshared_bytes, Ordering::Relaxed);
    TELEMETRY
        .last_packed_bytes
        .store(packed_bytes, Ordering::Relaxed);

    tracing::debug!(
        span_start = format_args!("{:#x}", span.0),
        span_len = format_args!("{:#x}", span.1 - span.0),
        packed_members = count,
        unshared_mb = unshared_bytes >> 20,
        packed_mb = packed_bytes >> 20,
        heap_count = heaps.len(),
        "poolheap: built page-aliased shared heap layout"
    );

    let slots: HashMap<usize, PackedSlot> = resolved
        .into_iter()
        .enumerate()
        .map(|(idx, member)| {
            (
                member.address,
                PackedSlot {
                    heap_idx: member.item.bucket,
                    offset: offsets[idx],
                    shape: member.shape,
                },
            )
        })
        .collect();

    Ok(PoolLayout {
        span,
        generation: built_for,
        shared_heaps: heaps,
        slots,
    })
}

fn query_castable_allocation(
    host: &crate::host::Host,
    base_desc: &D3D12_RESOURCE_DESC,
    cast_formats: &[u32],
) -> Option<(u64, u64)> {
    if cast_formats.is_empty() {
        return None;
    }
    let dev12: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: base_desc.Dimension,
        Alignment: base_desc.Alignment,
        Width: base_desc.Width,
        Height: base_desc.Height,
        DepthOrArraySize: base_desc.DepthOrArraySize,
        MipLevels: base_desc.MipLevels,
        Format: base_desc.Format,
        SampleDesc: base_desc.SampleDesc,
        Layout: base_desc.Layout,
        Flags: base_desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let dxgi_formats: Vec<DXGI_FORMAT> = cast_formats
        .iter()
        .map(|&raw| DXGI_FORMAT(raw as i32))
        .collect();
    let fmt_count = dxgi_formats.len() as u32;
    let fmt_ptr = dxgi_formats.as_ptr();
    // SAFETY: single `desc1` with matching castable format list pointer and count.
    let info = unsafe {
        dev12.GetResourceAllocationInfo3(0, 1, &desc1, Some(&fmt_count), Some(&fmt_ptr), None)
    };
    if info.SizeInBytes != u64::MAX && info.Alignment != 0 {
        Some((info.SizeInBytes, info.Alignment))
    } else {
        None
    }
}

/// Emits a diagnostics summary line detailing alias-pool sharing savings and fallbacks.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_report() {
    let live_members = lock_registry().as_ref().map_or(0, |r| r.members.len());
    tracing::debug!(
        "poolheap (enabled={}): members={live_members}, layouts={}, last=({} members, {}MB unshared -> {}MB packed) | placed(tex={}, buf={}) | miss(late={}, mismatch={}, refused={}) | busy={}, no_heap={}",
        u8::from(crate::cardmem::pool_is_shared()),
        TELEMETRY.layouts_built.load(Ordering::Relaxed),
        TELEMETRY.last_member_count.load(Ordering::Relaxed),
        TELEMETRY.last_unshared_bytes.load(Ordering::Relaxed) >> 20,
        TELEMETRY.last_packed_bytes.load(Ordering::Relaxed) >> 20,
        TELEMETRY.textures_placed.load(Ordering::Relaxed),
        TELEMETRY.buffers_placed.load(Ordering::Relaxed),
        TELEMETRY.missed_late.load(Ordering::Relaxed),
        TELEMETRY.missed_desc_mismatch.load(Ordering::Relaxed),
        TELEMETRY.placement_refused.load(Ordering::Relaxed),
        TELEMETRY.deferred_busy.load(Ordering::Relaxed),
        TELEMETRY.heap_alloc_failed.load(Ordering::Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_packer_overlaps_only_compatible_members_and_honors_alignment() {
        let rows = [
            PackItem {
                size: 4 * PAGE_BYTES_U64,
                alignment: PAGE_BYTES_U64,
                bucket: 0,
                tie_key: 0,
            },
            PackItem {
                size: 4 * PAGE_BYTES_U64,
                alignment: PAGE_BYTES_U64,
                bucket: 0,
                tie_key: 1,
            },
            PackItem {
                size: 2 * PAGE_BYTES_U64,
                alignment: 2 * PAGE_BYTES_U64,
                bucket: 0,
                tie_key: 2,
            },
        ];
        // Items 0 and 1 share a physical page (may overlap); item 2 shares with neither.
        let (offsets, _) =
            pack_compatible_intervals(&rows, 1, |a, b| (a == 0 && b == 1) || (a == 1 && b == 0));
        assert_eq!(offsets[0], 0);
        assert_eq!(offsets[1], 0);
        assert_eq!(offsets[2], 4 * PAGE_BYTES_U64);
        assert_eq!(offsets[2] % (2 * PAGE_BYTES_U64), 0);
    }
}
