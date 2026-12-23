//! Auxiliary host-side texture operations supporting streaming and views:
//!
//! 1. **Cross-format alias bridging (`alias`)**: mirrors subresources from a
//!    host-written source texture to an incompatible placed view via a transient
//!    linear UAV buffer when relaxed format casting is unavailable.
//! 2. **Host-written range index (`host_written` / `placed_in_host_written`)**:
//!    tracks console address intervals backed by host GPU outputs so placed-view
//!    overlaps are diagnosed and evicted cleanly on resource destruction.
//! 3. **Xbox subresource detiling (`detile_into`)**: decodes console swizzled
//!    texels into host linear upload footprints.
//! 4. **Batched working-set residency probing (`committed` / `mapped_bytes`)**:
//!    checks page readability in 256-entry `K32QueryWorkingSetEx` batches.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    ID3D12Resource,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::host::{Host, HostList, host};
use crate::object::This;

const ALIAS_SUBRESOURCE_CAP: u32 = 54;
const WS_QUERY_CHUNK: usize = 256;
const WIN_PAGE_SIZE: usize = 4096;

struct AliasBridge {
    staging: ID3D12Resource,
    pairs: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

// SAFETY: Device-local staging buffer handles are free-threaded D3D12 COM objects.
unsafe impl Send for AliasBridge {}
// SAFETY: Immutable after construction; submitted through command lists.
unsafe impl Sync for AliasBridge {}

static BRIDGE_CACHE: Mutex<Option<HashMap<usize, Arc<AliasBridge>>>> = Mutex::new(None);

fn count_subresources(desc: &D3D12_RESOURCE_DESC) -> u32 {
    let slices = match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 1,
        _ => u32::from(desc.DepthOrArraySize),
    };
    u32::from(desc.MipLevels).saturating_mul(slices)
}

fn footprint_compatible(
    lhs: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rhs: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> bool {
    lhs.Offset == rhs.Offset
        && lhs.Footprint.Width == rhs.Footprint.Width
        && lhs.Footprint.Height == rhs.Footprint.Height
        && lhs.Footprint.Depth == rhs.Footprint.Depth
        && lhs.Footprint.RowPitch == rhs.Footprint.RowPitch
}

fn resolve_alias_bridge(
    placed_key: usize,
    placed: This,
    source: This,
    src_res: &ID3D12Resource,
    dst_res: &ID3D12Resource,
    host_ctx: &Host,
) -> Option<Arc<AliasBridge>> {
    {
        let guard = BRIDGE_CACHE.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(hit) = guard.as_ref().and_then(|map| map.get(&placed_key)) {
            return Some(Arc::clone(hit));
        }
    }

    // Perform D3D12 queries, UAV allocation, naming, and logging outside `BRIDGE_CACHE`.
    // SAFETY: Both COM texture pointers are live.
    let (src_d, dst_d) = unsafe { (src_res.GetDesc(), dst_res.GetDesc()) };
    let sub_count = count_subresources(&src_d);
    if sub_count == 0
        || sub_count > ALIAS_SUBRESOURCE_CAP
        || sub_count != count_subresources(&dst_d)
    {
        return None;
    }

    let mut src_fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); sub_count as usize];
    let mut dst_fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); sub_count as usize];
    let mut src_total = 0u64;
    let mut dst_total = 0u64;

    // SAFETY: Valid resource descriptions and caller-allocated footprint arrays of `sub_count`.
    unsafe {
        host_ctx.device.GetCopyableFootprints(
            &src_d,
            0,
            sub_count,
            0,
            Some(src_fps.as_mut_ptr()),
            None,
            None,
            Some(&mut src_total),
        );
        host_ctx.device.GetCopyableFootprints(
            &dst_d,
            0,
            sub_count,
            0,
            Some(dst_fps.as_mut_ptr()),
            None,
            None,
            Some(&mut dst_total),
        );
    }

    let matching = src_total != 0
        && src_total == dst_total
        && src_fps
            .iter()
            .zip(&dst_fps)
            .all(|(a, b)| footprint_compatible(a, b));
    if !matching {
        return None;
    }

    let staging = host_ctx.uav_buffer(crate::hostmem::HostPool::Textures, src_total)?;
    crate::host::name(&staging, || {
        format!(
            "alias_scratch {}x{} fmt{}->fmt{}",
            src_d.Width, src_d.Height, src_d.Format.0, dst_d.Format.0
        )
    });
    tracing::debug!(
        placed = ?placed,
        source = ?source,
        w = src_d.Width,
        h = src_d.Height,
        subresources = sub_count,
        src_fmt = src_d.Format.0,
        dst_fmt = dst_d.Format.0,
        "texture: created linear staging bridge for cross-format alias copy"
    );

    let bridge = Arc::new(AliasBridge {
        staging,
        pairs: src_fps.into_iter().zip(dst_fps).collect(),
    });
    let winner = {
        let mut guard = BRIDGE_CACHE.lock().unwrap_or_else(|err| err.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        Arc::clone(map.entry(placed_key).or_insert_with(|| Arc::clone(&bridge)))
    };
    drop(bridge);
    Some(winner)
}

#[inline]
fn make_subresource_copy_loc(res: &ID3D12Resource, index: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: Non-owning raw interface pointer copy; caller keeps `res` alive across command.
        pResource: unsafe { std::mem::transmute_copy(res) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    }
}

#[inline]
fn make_footprint_copy_loc(
    buf: &ID3D12Resource,
    fp: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: Non-owning raw interface pointer copy; staging buffer retained via `list.keep`.
        pResource: unsafe { std::mem::transmute_copy(buf) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *fp,
        },
    }
}

#[cfg(feature = "diagnostics")]
fn format_tex_summary(res: &ID3D12Resource) -> String {
    // SAFETY: Live host texture handle.
    let desc = unsafe { res.GetDesc() };
    let mem_kind = crate::host::memory_kind_of(res);
    let (w, h, d, m, fmt) = (
        desc.Width,
        desc.Height,
        desc.DepthOrArraySize,
        desc.MipLevels,
        desc.Format.0,
    );
    format!("{w}x{h}x{d} m{m} fmt{fmt} ({mem_kind})")
}

/// Copies subresources from host-written `source` into incompatible placed view
/// `placed` through a linear staging buffer when first read or updated in `list`.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const COPY_DST_BITS: u32 = 0x400;
    const COPY_SRC_BITS: u32 = 0x800;

    let (Some(dst_res), Some(src_res), Some(host_ctx)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
        host(),
    ) else {
        return false;
    };

    let Some(bridge) =
        resolve_alias_bridge(placed as usize, placed, source, src_res, dst_res, host_ctx)
    else {
        return false;
    };

    let first_touch = list.first_use(placed as usize);
    let src_updated = crate::resource::host_side(source)
        .is_some_and(|(copy, _)| list.uses(source, &copy, COPY_SRC_BITS));
    if !first_touch && !src_updated {
        return true;
    }

    crate::list::uses(list, placed, COPY_DST_BITS);
    crate::formatviews::add(crate::formatviews::Metric::Copies, 1u64);

    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias-bridge {source:?} -> {placed:?}"));

    #[cfg(feature = "diagnostics")]
    if crate::host::timing_run()
        && let Some(stat_key) = crate::copystat::where_wanted("alias copy")
    {
        // SAFETY: Live staging buffer.
        let bridge_bytes = unsafe { bridge.staging.GetDesc() }.Width;
        let trigger = if first_touch {
            "first_read"
        } else {
            "source_transitioned"
        };
        let detail = format!(
            "src={source:?}[{}] -> bridge={bridge_bytes:#x}B({}) -> dst={placed:?}[{}], {} subresources, reason={trigger}",
            format_tex_summary(src_res),
            crate::host::memory_kind_of(&bridge.staging),
            format_tex_summary(dst_res),
            bridge.pairs.len(),
        );
        crate::copystat::where_note(stat_key, detail);
    }

    let cmd = list.d3d_list();
    // SAFETY: Open command list, valid texture resources, and adequately sized linear buffer.
    unsafe {
        cmd.ResourceBarrier(&[crate::host::transition(
            &bridge.staging,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        for (idx, (src_fp, _)) in bridge.pairs.iter().enumerate() {
            let dst_loc = make_footprint_copy_loc(&bridge.staging, src_fp);
            let src_loc = make_subresource_copy_loc(src_res, idx as u32);
            cmd.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
        }
        cmd.ResourceBarrier(&[crate::host::transition(
            &bridge.staging,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        for (idx, (_, dst_fp)) in bridge.pairs.iter().enumerate() {
            let dst_loc = make_subresource_copy_loc(dst_res, idx as u32);
            let src_loc = make_footprint_copy_loc(&bridge.staging, dst_fp);
            cmd.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
        }
        cmd.ResourceBarrier(&[crate::host::transition(
            &bridge.staging,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        )]);
    }

    list.keep(&bridge.staging);
    true
}

#[derive(Clone, Copy, Debug)]
struct WrittenRange {
    bytes: u64,
    width: u32,
    height: u32,
    layers_mips: u32,
    format: u32,
    owner: usize,
}

struct WrittenSpanTable {
    by_base: BTreeMap<u64, WrittenRange>,
}

impl WrittenSpanTable {
    const fn empty() -> Self {
        Self {
            by_base: BTreeMap::new(),
        }
    }

    fn record(&mut self, base: u64, range: WrittenRange) {
        self.by_base.insert(base, range);
    }

    fn lookup_containing(&self, addr: u64) -> Option<(u64, WrittenRange)> {
        let (&base, &entry) = self.by_base.range(..=addr).next_back()?;
        (addr.saturating_sub(base) < entry.bytes).then_some((base, entry))
    }

    fn purge_owner(&mut self, owner: usize) {
        self.by_base.retain(|_, entry| entry.owner != owner);
    }
}

static WRITTEN_SPANS: Mutex<WrittenSpanTable> = Mutex::new(WrittenSpanTable::empty());

/// Records a texture as containing host GPU-written output and indexes its
/// console backing range for placed-view overlap diagnostics.
pub(crate) fn host_written(resource: This) {
    if !crate::resource::note_host_written(resource) {
        return;
    }
    let Some((ptr, desc)) = crate::resource::texture_memory(resource) else {
        return;
    };
    // SAFETY: `ResourceDesc` has exact 56-byte (`[u32; 14]`) console descriptor layout.
    let words = unsafe {
        std::ptr::from_ref(&desc)
            .cast::<[u32; 14]>()
            .read_unaligned()
    };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    if ptr.is_null() || bytes == 0 {
        return;
    }
    let range = WrittenRange {
        bytes,
        width: words[4],
        height: words[6],
        layers_mips: words[7],
        format: words[8],
        owner: resource as usize,
    };
    WRITTEN_SPANS
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .record(ptr as u64, range);
}

/// Logs (capped to 200 entries) when a newly placed texture falls inside memory
/// owned by a host-written texture.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = WRITTEN_SPANS
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .lookup_containing(address);
    let Some((base, span)) = hit else {
        return;
    };
    static EMIT_COUNT: AtomicU64 = AtomicU64::new(0);
    if EMIT_COUNT.fetch_add(1, Ordering::Relaxed) < 200 {
        tracing::debug!(
            placed_addr = format_args!("{address:#x}"),
            offset = address - base,
            placed_w = desc[4],
            placed_h = desc[6],
            placed_lm = format_args!("{:#x}", desc[7]),
            placed_fmt = desc[8],
            host_base = format_args!("{base:#x}"),
            host_bytes = span.bytes,
            host_w = span.width,
            host_h = span.height,
            host_lm = format_args!("{:#x}", span.layers_mips),
            host_fmt = span.format,
            "texture: placed view overlaps host-written texture memory (requires alias/cast sync)"
        );
    }
}

/// Returns whether `res_addr` currently holds host GPU-written texture data.
pub(crate) fn host_wrote(res_addr: usize) -> bool {
    crate::resource::host_wrote(res_addr as This)
}

/// Evicts alias staging plans and host-written ranges associated with `resource`.
pub(crate) fn forget(resource: usize) {
    WRITTEN_SPANS
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .purge_owner(resource);
    let mut cache = BRIDGE_CACHE.lock().unwrap_or_else(|err| err.into_inner());
    if let Some(map) = cache.as_mut() {
        map.remove(&resource);
    }
}

#[cfg(feature = "diagnostics")]
static UNFED_TALLY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
pub(crate) fn used(target_res: This) {
    if crate::texevents::serves(target_res) || crate::resource::host_wrote(target_res) {
        return;
    }
    UNFED_TALLY[0].fetch_add(1, Ordering::Relaxed);
    UNFED_TALLY[1].fetch_add(1, Ordering::Relaxed);

    let Some((ptr, desc)) = crate::resource::texture_memory(target_res) else {
        return;
    };
    let (w, h, slices, mips, fmt) = desc.brief();
    let label = format!("{w}x{h}x{slices} mips={mips} fmt={fmt}");

    static LOGGED_SHAPES: Mutex<Vec<String>> = Mutex::new(Vec::new());
    {
        let mut seen = LOGGED_SHAPES.lock().unwrap_or_else(|err| err.into_inner());
        if seen.len() >= 64 || seen.contains(&label) {
            return;
        }
        seen.push(label.clone());
    }

    tracing::debug!(
        frame = crate::frame::frame_index(),
        addr = format_args!("{:#x}", ptr as usize),
        info = %crate::resource::describe_at(ptr as u64, Some(target_res)),
        "texture: read before any texevent or GPU copy populated host copy ({label})"
    );
}

#[cfg(feature = "diagnostics")]
pub(crate) fn unfed_line(frame_count: f64) {
    let rate = UNFED_TALLY[0].swap(0, Ordering::Relaxed) as f64 / frame_count.max(1.0);
    let total = UNFED_TALLY[1].load(Ordering::Relaxed);
    tracing::debug!("  textures[unfed]: per_frame={rate:.2} total={total}");
}

#[cfg(feature = "diagnostics")]
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const GPU_OUTPUT_FLAGS: i32 = 0x1 | 0x2 | 0x4;
    // SAFETY: Live D3D12 resource COM interface.
    (unsafe { texture.GetDesc() }.Flags.0 & GPU_OUTPUT_FLAGS) == 0
}

/// Linear destination slice description for subresource detiling.
pub(crate) struct TexturePart {
    pub mip: u32,
    pub slice: u32,
    pub footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub rows: u32,
}

/// Decodes Xbox-tiled texture subresources in `parts` from `tiled` into linear
/// upload buffer memory beginning at `data`.
pub(crate) fn detile_into(
    tex_layout: &pegasus_formats::texture::Layout,
    tiled: &[u8],
    data: *mut u8,
    parts: &[TexturePart],
) -> bool {
    let _zone = pegasus_tracy::zone!("texture: subresource detile");
    let elem_bytes = tex_layout.desc.element_bytes as usize;
    for part in parts {
        let Some(mip_info) = tex_layout.mips.get(part.mip as usize) else {
            return false;
        };
        let fp = part.footprint.Footprint;
        let row_pitch = fp.RowPitch as usize;
        let row_bytes = mip_info.width as usize * elem_bytes;
        if mip_info.height > part.rows || mip_info.depth > fp.Depth || row_bytes > row_pitch {
            return false;
        }
        let slice_pitch = row_pitch * part.rows as usize;
        let byte_extent = (mip_info.depth as usize - 1) * slice_pitch
            + (mip_info.height as usize - 1) * row_pitch
            + row_bytes;
        // SAFETY: Caller guarantees linear upload memory covers offset + logical footprint extent.
        let dst_slice = unsafe {
            std::slice::from_raw_parts_mut(data.add(part.footprint.Offset as usize), byte_extent)
        };
        if let Err(err) = tex_layout.detile(
            tiled,
            part.mip,
            part.slice,
            dst_slice,
            row_pitch,
            slice_pitch,
        ) {
            static DETILE_WARNED: Once = Once::new();
            DETILE_WARNED.call_once(|| {
                tracing::warn!(
                    error = ?err,
                    mip = part.mip,
                    slice = part.slice,
                    desc = ?tex_layout.desc,
                    "texture: subresource detile failed (logged once)"
                );
            });
            return false;
        }
    }
    true
}

struct WorkingSetProber {
    entries: [PSAPI_WORKING_SET_EX_INFORMATION; WS_QUERY_CHUNK],
}

impl WorkingSetProber {
    fn new() -> Self {
        // SAFETY: POD Win32 struct array safe to zero-initialize.
        Self {
            entries: unsafe { std::mem::zeroed() },
        }
    }

    fn probe_batch(
        &mut self,
        page_addrs: &[usize],
        mut visit: impl FnMut(usize, bool) -> bool,
    ) -> bool {
        let n = page_addrs.len();
        debug_assert!(n <= WS_QUERY_CHUNK);
        for (slot, &va) in self.entries[..n].iter_mut().zip(page_addrs) {
            slot.VirtualAddress = va as *mut _;
        }

        let byte_len = (n * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
        // SAFETY: Current process handle and valid array of `n` working-set query entries.
        let queried = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                self.entries.as_mut_ptr().cast(),
                byte_len,
            )
        } != 0;

        for (i, (&va, info)) in page_addrs.iter().zip(&self.entries[..n]).enumerate() {
            // SAFETY: Plain bitfield integer written by `K32QueryWorkingSetEx`.
            let resident = queried && (unsafe { info.VirtualAttributes.Flags } & 1) != 0;
            let readable = resident || {
                let mut byte = [0u8; 1];
                crate::host::read_into(va as *const u8, &mut byte)
            };
            if !visit(i, readable) {
                return false;
            }
        }
        true
    }
}

/// Returns `true` when every 4 KiB page intersecting `[at, at + len)` is readable.
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    let Some(last_byte_off) = len.checked_sub(1) else {
        return true;
    };
    let start_va = at as usize;
    let first_pg = start_va / WIN_PAGE_SIZE;
    let last_pg = start_va.saturating_add(last_byte_off) / WIN_PAGE_SIZE;

    let mut prober = WorkingSetProber::new();
    let mut page_vas = [0usize; WS_QUERY_CHUNK];
    let mut cur_pg = first_pg;
    while cur_pg <= last_pg {
        let n = (last_pg - cur_pg + 1).min(WS_QUERY_CHUNK);
        for (i, slot) in page_vas[..n].iter_mut().enumerate() {
            *slot = (cur_pg + i) * WIN_PAGE_SIZE;
        }
        if !prober.probe_batch(&page_vas[..n], |_, readable| readable) {
            return false;
        }
        cur_pg += n;
    }
    true
}

/// Diagnostics: counts committed bytes within `[at, at + len)` at 64 KiB console
/// page granularity, fast-rejecting ranges whose endpoints are both unmapped.
#[cfg(feature = "diagnostics")]
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    const GRANULE: usize = 64 * 1024;
    if len == 0 {
        return 0;
    }
    let lo = at as usize;
    let hi = lo.saturating_add(len);
    let tail_ptr = (hi - 1) as *const u8;
    if !committed(at, 1) && !committed(tail_ptr, 1) {
        return 0;
    }

    let first_granule = lo / GRANULE;
    let last_granule = lo.saturating_add(len - 1) / GRANULE;

    let mut prober = WorkingSetProber::new();
    let mut addrs = [0usize; WS_QUERY_CHUNK];
    let mut widths = [0u64; WS_QUERY_CHUNK];
    let mut present_bytes = 0u64;

    let mut cur = first_granule;
    while cur <= last_granule {
        let count = (last_granule - cur + 1).min(WS_QUERY_CHUNK);
        for i in 0..count {
            let g_start = (cur + i) * GRANULE;
            let seg_lo = g_start.max(lo);
            let seg_hi = g_start.saturating_add(GRANULE).min(hi);
            addrs[i] = seg_lo & !(WIN_PAGE_SIZE - 1);
            widths[i] = (seg_hi - seg_lo) as u64;
        }
        prober.probe_batch(&addrs[..count], |i, ok| {
            if ok {
                present_bytes += widths[i];
            }
            true
        });
        cur += count;
    }
    present_bytes
}

// Detiling, written-span tracking, and working-set probe tests.
#[cfg(test)]
mod unit_tests {
    use super::{
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT, TexturePart, WrittenRange, WrittenSpanTable, committed,
        detile_into,
    };

    #[test]
    fn detile_preserves_hdr_format_offsets_and_3d_pitch() {
        use pegasus_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

        for (fmt, w, h, d, bpp) in [
            (96, 128, 128, 1, 16),
            (10, 32, 64, 32, 8),
            (10, 32, 32, 32, 8),
            (54, 256, 32, 8, 2),
        ] {
            assert_eq!(crate::resource::pc_format(fmt), fmt);
            let is_cube = fmt == 96;
            let tex = Texture::new(&TextureDesc {
                dimension: if is_cube {
                    Dimension::Tex2d
                } else {
                    Dimension::Tex3d
                },
                width: w,
                height: h,
                depth_or_array: if is_cube { 6 } else { d },
                mips: 1,
                format: fmt,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            })
            .unwrap();
            let layout = &tex.planes[0].layout;
            let mut tiled = vec![0u8; layout.size as usize];
            let mip = &layout.mips[0];
            let slice = if is_cube { 5 } else { 0 };
            let row = mip.width * bpp;
            let pitch = row + 256;
            let stride = pitch * mip.height;

            let fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 512,
                Footprint: windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT {
                    RowPitch: pitch,
                    Depth: d,
                    ..Default::default()
                },
            };
            let part = TexturePart {
                mip: 0,
                slice,
                footprint: fp,
                rows: mip.height,
            };

            let mut linear = vec![0xCCu8; (512 + stride * d - 256) as usize];
            let mut expect = linear.clone();
            for z in 0..d {
                let src_off = layout
                    .offset(0, mip.width - 1, mip.height - 1, slice + z)
                    .unwrap() as usize;
                let dst_off = (512 + stride * (z + 1) - 256 - bpp) as usize;
                tiled[src_off..src_off + bpp as usize].fill(0x80 + z as u8);
                for y in 0..mip.height {
                    let row_base = (512 + z * stride + y * pitch) as usize;
                    expect[row_base..row_base + row as usize].fill(0);
                }
                expect[dst_off..dst_off + bpp as usize].fill(0x80 + z as u8);
            }
            assert!(detile_into(layout, &tiled, linear.as_mut_ptr(), &[part]));
            assert_eq!(linear, expect, "format {fmt}, depth {d}");
        }
    }

    #[test]
    fn written_span_table_finds_and_removes_owner_ranges() {
        let mut table = WrittenSpanTable::empty();
        table.record(
            0x10_0000,
            WrittenRange {
                bytes: 0x4000,
                width: 256,
                height: 256,
                layers_mips: 1,
                format: 28,
                owner: 0xAAA,
            },
        );
        table.record(
            0x20_0000,
            WrittenRange {
                bytes: 0x2000,
                width: 64,
                height: 64,
                layers_mips: 1,
                format: 42,
                owner: 0xBBB,
            },
        );

        assert!(table.lookup_containing(0x0F_FFFF).is_none());
        assert_eq!(
            table
                .lookup_containing(0x10_0000)
                .map(|(b, r)| (b, r.owner)),
            Some((0x10_0000, 0xAAA))
        );
        assert_eq!(
            table
                .lookup_containing(0x10_3FFF)
                .map(|(b, r)| (b, r.owner)),
            Some((0x10_0000, 0xAAA))
        );
        assert!(table.lookup_containing(0x10_4000).is_none());

        table.purge_owner(0xAAA);
        assert!(table.lookup_containing(0x10_0000).is_none());
        assert_eq!(
            table.lookup_containing(0x20_1000).map(|(_, r)| r.owner),
            Some(0xBBB)
        );
    }

    #[test]
    fn committed_accepts_zero_length_and_live_heap_allocation() {
        assert!(committed(std::ptr::null(), 0));
        let backing = vec![0x5Au8; 16 * 1024];
        assert!(committed(backing.as_ptr(), backing.len()));
    }
}
