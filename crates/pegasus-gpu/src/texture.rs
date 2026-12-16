//! Host-side texture operations auxiliary to the streaming event pipeline:
//!
//! 1. **Cross-format alias copies (`alias`)**: when relaxed format casting is
//!    unavailable or a placed view's shape cannot alias directly, copies
//!    subresources from a host-written source texture into the placed view's
//!    texture via a transient linear UAV staging buffer.
//! 2. **Host-written span tracking (`host_written` / `placed_in_host_written`)**:
//!    records which console memory ranges back textures written on the host GPU
//!    so stale host-copy conflicts can be diagnosed and released cleanly.
//! 3. **Subresource detiling (`detile_into`)**: decodes Xbox tiled texture data
//!    into linear upload footprints.
//! 4. **Fast working-set memory probing (`committed` / `mapped_bytes`)**:
//!    checks page residency in 256-entry `K32QueryWorkingSetEx` batches instead
//!    of `VirtualQuery` (avoiding multi-millisecond page-table run scans across
//!    gigabyte reservations).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::host::{HostList, host};
use crate::object::This;

/// Upper bound on subresources mirrored in a single cross-format alias pass
/// (e.g., 6 cubemap faces x 9 mip levels).
const MAX_ALIAS_SUBRESOURCES: u32 = 54;

/// Batch width for `K32QueryWorkingSetEx` page-presence queries.
const WS_BATCH_LEN: usize = 256;

/// Windows OS virtual page size (4 KiB).
const OS_PAGE_BYTES: usize = 4096;

/// Paired copyable footprints for moving one subresource between differently
/// typed host textures through a linear scratch buffer.
struct AliasTransferPlan {
    scratch_buf: ID3D12Resource,
    subresource_pairs: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

// SAFETY: Device-local scratch buffers are immutable handles submitted via D3D12 lists.
unsafe impl Send for AliasTransferPlan {}
// SAFETY: Device-local scratch buffers are immutable handles submitted via D3D12 lists.
unsafe impl Sync for AliasTransferPlan {}

static ALIAS_PLANS: Mutex<Option<HashMap<usize, Arc<AliasTransferPlan>>>> = Mutex::new(None);

fn subresource_total(desc: &D3D12_RESOURCE_DESC) -> u32 {
    let array_slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.DepthOrArraySize)
    };
    u32::from(desc.MipLevels).saturating_mul(array_slices)
}

fn footprints_match(
    a: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    b: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> bool {
    a.Offset == b.Offset
        && a.Footprint.Width == b.Footprint.Width
        && a.Footprint.Height == b.Footprint.Height
        && a.Footprint.Depth == b.Footprint.Depth
        && a.Footprint.RowPitch == b.Footprint.RowPitch
}

fn get_or_create_alias_plan(
    placed_key: usize,
    placed_ptr: This,
    source_ptr: This,
    src_tex: &ID3D12Resource,
    dst_tex: &ID3D12Resource,
    host_ref: &crate::host::Host,
) -> Option<Arc<AliasTransferPlan>> {
    let mut cache_guard = ALIAS_PLANS.lock().unwrap_or_else(|e| e.into_inner());
    let cache = cache_guard.get_or_insert_with(HashMap::new);
    if let Some(existing) = cache.get(&placed_key) {
        return Some(existing.clone());
    }

    // SAFETY: Both textures are live COM objects.
    let (src_desc, dst_desc) = unsafe { (src_tex.GetDesc(), dst_tex.GetDesc()) };
    let count = subresource_total(&src_desc);
    if count == 0 || count > MAX_ALIAS_SUBRESOURCES || count != subresource_total(&dst_desc) {
        return None;
    }

    let mut src_fp = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut dst_fp = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let (mut src_bytes, mut dst_bytes) = (0u64, 0u64);

    // SAFETY: Valid resource descriptions and output slices of length `count`.
    unsafe {
        host_ref.device.GetCopyableFootprints(
            &src_desc,
            0,
            count,
            0,
            Some(src_fp.as_mut_ptr()),
            None,
            None,
            Some(&mut src_bytes),
        );
        host_ref.device.GetCopyableFootprints(
            &dst_desc,
            0,
            count,
            0,
            Some(dst_fp.as_mut_ptr()),
            None,
            None,
            Some(&mut dst_bytes),
        );
    }

    if src_bytes == 0
        || src_bytes != dst_bytes
        || !src_fp
            .iter()
            .zip(&dst_fp)
            .all(|(l, r)| footprints_match(l, r))
    {
        return None;
    }

    let scratch_buf = host_ref.uav_buffer(crate::hostmem::HostPool::Textures, src_bytes)?;
    crate::host::name(&scratch_buf, || {
        format!(
            "alias_scratch {}x{} fmt{}->fmt{}",
            src_desc.Width, src_desc.Height, src_desc.Format.0, dst_desc.Format.0
        )
    });
    tracing::debug!(
        placed = ?placed_ptr,
        source = ?source_ptr,
        w = src_desc.Width,
        h = src_desc.Height,
        subresources = count,
        src_fmt = src_desc.Format.0,
        dst_fmt = dst_desc.Format.0,
        "texture: created linear staging bridge for cross-format alias copy"
    );

    let built = Arc::new(AliasTransferPlan {
        scratch_buf,
        subresource_pairs: src_fp.into_iter().zip(dst_fp).collect(),
    });
    cache.insert(placed_key, built.clone());
    Some(built)
}

#[inline]
fn subresource_loc(res: &ID3D12Resource, subresource_idx: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: Non-owning raw COM handle copy; resource stays alive for the copy call.
        pResource: unsafe { std::mem::transmute_copy(res) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: subresource_idx,
        },
    }
}

#[inline]
fn footprint_loc(
    buf: &ID3D12Resource,
    fp: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: Non-owning raw COM handle copy; scratch buffer is retained on `list`.
        pResource: unsafe { std::mem::transmute_copy(buf) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *fp,
        },
    }
}

/// Synchronizes `placed` (a cross-format placed view's backing texture) from
/// host-written `source` via a two-stage copy through a linear buffer.
///
/// Copies only on the command list's first read of `placed` or after `source`
/// experienced another usage in the same list.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const STATE_COPY_DEST: u32 = 0x400;
    const STATE_COPY_SRC: u32 = 0x800;

    let (Some(dst_res), Some(src_res)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host_ref) = host() else {
        return false;
    };

    let Some(plan) =
        get_or_create_alias_plan(placed as usize, placed, source, src_res, dst_res, host_ref)
    else {
        return false;
    };

    let is_first = list.first_use(placed as usize);
    let src_changed = crate::resource::host_side(source)
        .is_some_and(|(copy, _)| list.uses(source, &copy, STATE_COPY_SRC));
    if !is_first && !src_changed {
        return true;
    }

    crate::list::uses(list, placed, STATE_COPY_DEST);
    crate::formatviews::add(crate::formatviews::Metric::Copies, 1u64);

    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias-bridge {source:?} -> {placed:?}"));

    #[cfg(feature = "diagnostics")]
    if crate::host::timing_run() {
        if let Some(stat_key) = crate::copystat::where_wanted("alias copy") {
            let describe_tex = |res: &ID3D12Resource| {
                // SAFETY: Live texture resource.
                let d = unsafe { res.GetDesc() };
                format!(
                    "{}x{}x{} m{} fmt{} ({})",
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::memory_kind_of(res),
                )
            };
            // SAFETY: Live staging buffer.
            let bridge_bytes = unsafe { plan.scratch_buf.GetDesc() }.Width;
            let detail = format!(
                "src={source:?}[{}] -> bridge={bridge_bytes:#x}B({}) -> dst={placed:?}[{}], {} subresources, reason={}",
                describe_tex(src_res),
                crate::host::memory_kind_of(&plan.scratch_buf),
                describe_tex(dst_res),
                plan.subresource_pairs.len(),
                if is_first {
                    "first_read"
                } else {
                    "source_transitioned"
                }
            );
            crate::copystat::where_note(stat_key, detail);
        }
    }

    let common = D3D12_RESOURCE_STATE_COMMON;
    let copy_dst = D3D12_RESOURCE_STATE_COPY_DEST;
    let copy_src = D3D12_RESOURCE_STATE_COPY_SOURCE;

    let cmd = list.d3d_list();
    // SAFETY: Open command list, valid resources, and scratch buffer sized to footprints.
    unsafe {
        cmd.ResourceBarrier(&[crate::host::transition(&plan.scratch_buf, common, copy_dst)]);
        for (idx, (src_fp, _)) in plan.subresource_pairs.iter().enumerate() {
            cmd.CopyTextureRegion(
                &footprint_loc(&plan.scratch_buf, src_fp),
                0,
                0,
                0,
                &subresource_loc(src_res, idx as u32),
                None,
            );
        }
        cmd.ResourceBarrier(&[crate::host::transition(
            &plan.scratch_buf,
            copy_dst,
            copy_src,
        )]);
        for (idx, (_, dst_fp)) in plan.subresource_pairs.iter().enumerate() {
            cmd.CopyTextureRegion(
                &subresource_loc(dst_res, idx as u32),
                0,
                0,
                0,
                &footprint_loc(&plan.scratch_buf, dst_fp),
                None,
            );
        }
        cmd.ResourceBarrier(&[crate::host::transition(&plan.scratch_buf, copy_src, common)]);
    }

    list.keep(&plan.scratch_buf);
    true
}

/// Metadata for a console memory region backing a host-written texture.
#[derive(Clone, Copy, Debug)]
struct HostWrittenSpan {
    byte_len: u64,
    width: u32,
    height: u32,
    layers_mips: u32,
    dxgi_format: u32,
    owner_key: usize,
}

/// Ordered span index of console addresses currently owned by host-written textures.
struct HostWrittenIndex {
    spans: BTreeMap<u64, HostWrittenSpan>,
}

impl HostWrittenIndex {
    const fn new() -> Self {
        Self {
            spans: BTreeMap::new(),
        }
    }

    fn insert(&mut self, base: u64, span: HostWrittenSpan) {
        self.spans.insert(base, span);
    }

    fn find_containing(&self, address: u64) -> Option<(u64, HostWrittenSpan)> {
        self.spans
            .range(..=address)
            .next_back()
            .filter(|&(base, span)| address.saturating_sub(*base) < span.byte_len)
            .map(|(&base, &span)| (base, span))
    }

    fn remove_owner(&mut self, owner_key: usize) {
        self.spans.retain(|_, span| span.owner_key != owner_key);
    }
}

static HOST_WRITTEN_INDEX: Mutex<HostWrittenIndex> = Mutex::new(HostWrittenIndex::new());

/// Marks `resource` as carrying GPU-generated contents on the host and indexes
/// its console memory range for placed-view overlap diagnostics.
pub(crate) fn host_written(resource: This) {
    let newly_marked = crate::resource::note_host_written(resource);
    if !newly_marked {
        return;
    }
    let Some((mem_ptr, desc)) = crate::resource::texture_memory(resource) else {
        return;
    };
    // SAFETY: `desc` has 56-byte (`[u32; 14]`) layout matching console resource descriptor.
    let raw_words = unsafe {
        std::ptr::from_ref(&desc)
            .cast::<[u32; 14]>()
            .read_unaligned()
    };
    let byte_len = crate::resource::placed_bytes(&raw_words).unwrap_or(0);
    if mem_ptr.is_null() || byte_len == 0 {
        return;
    }
    let span = HostWrittenSpan {
        byte_len,
        width: raw_words[4],
        height: raw_words[6],
        layers_mips: raw_words[7],
        dxgi_format: raw_words[8],
        owner_key: resource as usize,
    };
    HOST_WRITTEN_INDEX
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(mem_ptr as u64, span);
}

/// Logs (bounded to the first 200 occurrences) when a newly placed texture view
/// lands inside console memory belonging to a host-written texture.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let overlap = HOST_WRITTEN_INDEX
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .find_containing(address);

    if let Some((base, span)) = overlap {
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 200 {
            tracing::debug!(
                placed_addr = format_args!("{address:#x}"),
                offset = address - base,
                placed_w = desc[4],
                placed_h = desc[6],
                placed_lm = format_args!("{:#x}", desc[7]),
                placed_fmt = desc[8],
                host_base = format_args!("{base:#x}"),
                host_bytes = span.byte_len,
                host_w = span.width,
                host_h = span.height,
                host_lm = format_args!("{:#x}", span.layers_mips),
                host_fmt = span.dxgi_format,
                "texture: placed view overlaps host-written texture memory (requires alias/cast sync)"
            );
        }
    }
}

/// Reports whether `resource` holds host GPU-written contents that cannot be
/// reconstructed by re-reading console memory.
pub(crate) fn host_wrote(res_addr: usize) -> bool {
    crate::resource::host_wrote(res_addr as This)
}

/// Releases all auxiliary alias staging plans and host-written memory spans
/// associated with a destroyed title resource.
pub(crate) fn forget(resource: usize) {
    HOST_WRITTEN_INDEX
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove_owner(resource);
    let mut cache = ALIAS_PLANS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = cache.as_mut() {
        map.remove(&resource);
    }
}

#[cfg(feature = "diagnostics")]
static UNFED_COUNTERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Diagnostics: records a GPU read of a title-filled texture that neither
/// streaming events nor host GPU writes have populated yet.
#[cfg(feature = "diagnostics")]
pub(crate) fn used(target_res: This) {
    let populated = crate::texevents::serves(target_res) || crate::resource::host_wrote(target_res);
    if populated {
        return;
    }
    UNFED_COUNTERS[0].fetch_add(1, Ordering::Relaxed);
    UNFED_COUNTERS[1].fetch_add(1, Ordering::Relaxed);

    let Some((mem_ptr, desc)) = crate::resource::texture_memory(target_res) else {
        return;
    };
    let (w, h, slices, mips, fmt) = desc.brief();
    let signature = format!("{w}x{h}x{slices} mips={mips} fmt={fmt}");

    static SEEN_SHAPES: Mutex<Vec<String>> = Mutex::new(Vec::new());
    {
        let mut guard = SEEN_SHAPES.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 64 || guard.contains(&signature) {
            return;
        }
        guard.push(signature.clone());
    }

    tracing::debug!(
        frame = crate::frame::frame_index(),
        addr = format_args!("{:#x}", mem_ptr as usize),
        info = %crate::resource::describe_at(mem_ptr as u64, Some(target_res)),
        "texture: read before any texevent or GPU copy populated host copy ({signature})"
    );
}

#[cfg(feature = "diagnostics")]
pub(crate) fn unfed_line(frame_count: f64) {
    let per_frame = UNFED_COUNTERS[0].swap(0, Ordering::Relaxed) as f64 / frame_count.max(1.0);
    let cumulative = UNFED_COUNTERS[1].load(Ordering::Relaxed);
    tracing::debug!("  textures[unfed]: per_frame={per_frame:.2} total={cumulative}");
}

/// Returns `true` when `texture` has none of RT/DS/UAV resource flags set,
/// indicating CPU/title-populated texture contents.
#[cfg(feature = "diagnostics")]
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const GPU_WRITE_MASK: i32 = 0x1 | 0x2 | 0x4;
    // SAFETY: Live resource interface.
    (unsafe { texture.GetDesc() }.Flags.0 & GPU_WRITE_MASK) == 0
}

/// Linear destination slice descriptor for detiling a single texture subresource.
pub(crate) struct TexturePart {
    // detile subresource descriptor
    pub mip: u32,
    pub slice: u32,
    pub footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub rows: u32,
}

/// Detiles each subresource listed in `parts` from Xbox-tiled `tiled` memory
/// into linear upload memory starting at `data`. Returns `false` on decode error.
pub(crate) fn detile_into(
    tex_layout: &pegasus_formats::texture::Layout,
    tiled: &[u8],
    data: *mut u8,
    parts: &[TexturePart],
) -> bool {
    let _zone = pegasus_tracy::zone!("texture: subresource detile");
    for part in parts {
        let fp = part.footprint.Footprint;
        let row_pitch = fp.RowPitch as usize;
        let Some(mip) = tex_layout.mips.get(part.mip as usize) else {
            return false;
        };
        let row_bytes = mip.width as usize * tex_layout.desc.element_bytes as usize;
        if mip.height > part.rows || mip.depth > fp.Depth || row_bytes > row_pitch {
            return false;
        }
        let slice_pitch = row_pitch * part.rows as usize;
        // GetCopyableFootprints can omit padding after the final row.
        let total_len = (mip.depth as usize - 1) * slice_pitch
            + (mip.height as usize - 1) * row_pitch
            + row_bytes;
        // SAFETY: Caller provides this footprint through its last logical byte.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(data.add(part.footprint.Offset as usize), total_len)
        };
        if let Err(err) =
            tex_layout.detile(tiled, part.mip, part.slice, dst, row_pitch, slice_pitch)
        {
            static LOG_DETILE_ERR: Once = Once::new();
            LOG_DETILE_ERR.call_once(|| {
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

/// Queries OS working-set validity for a batch of page-aligned addresses,
/// falling back to a safe 1-byte read for committed-but-trimmed pages.
fn probe_address_batch(
    addrs: &[usize],
    buf: &mut [PSAPI_WORKING_SET_EX_INFORMATION; WS_BATCH_LEN],
    mut on_result: impl FnMut(usize, bool) -> bool,
) -> bool {
    let count = addrs.len();
    debug_assert!(count <= WS_BATCH_LEN);

    for (slot, &addr) in buf[..count].iter_mut().zip(addrs) {
        slot.VirtualAddress = addr as *mut _;
    }

    // SAFETY: Current process handle with valid initialized query buffer of `count` entries.
    let ws_ok = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            buf.as_mut_ptr().cast(),
            (count * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
        )
    } != 0;

    for (idx, (&addr, entry)) in addrs.iter().zip(&buf[..count]).enumerate() {
        // SAFETY: `VirtualAttributes.Flags` is plain bitfield data populated by `K32QueryWorkingSetEx`.
        let in_ws = ws_ok && (unsafe { entry.VirtualAttributes.Flags } & 1) != 0;
        let readable = if in_ws {
            true
        } else {
            let mut probe_byte = [0u8; 1];
            crate::host::read_into(addr as *const u8, &mut probe_byte)
        };
        if !on_result(idx, readable) {
            return false;
        }
    }
    true
}

/// Returns `true` when every 4 KiB page covering `[at, at + len)` is readable.
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let start = at as usize;
    let first_page = start / OS_PAGE_BYTES;
    let last_page = start.saturating_add(len - 1) / OS_PAGE_BYTES;

    // SAFETY: Zero-initialized POD array for Win32 API output.
    let mut ws_buf: [PSAPI_WORKING_SET_EX_INFORMATION; WS_BATCH_LEN] =
        unsafe { std::mem::zeroed() };
    let mut addrs = [0usize; WS_BATCH_LEN];

    let mut cursor = first_page;
    while cursor <= last_page {
        let batch_n = (last_page - cursor + 1).min(WS_BATCH_LEN);
        for (i, slot) in addrs[..batch_n].iter_mut().enumerate() {
            *slot = (cursor + i) * OS_PAGE_BYTES;
        }
        let all_present = probe_address_batch(&addrs[..batch_n], &mut ws_buf, |_, ok| ok);
        if !all_present {
            return false;
        }
        cursor += batch_n;
    }
    true
}

/// Diagnostics: estimates committed bytes inside `[at, at + len)` at 64 KiB
/// console-page granularity, short-circuiting when both endpoints are unmapped.
#[cfg(feature = "diagnostics")]
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    const CONSOLE_PAGE: usize = 64 << 10;
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }

    let first_blk = start / CONSOLE_PAGE;
    let last_blk = start.saturating_add(len - 1) / CONSOLE_PAGE;

    // SAFETY: Zero-initialized POD array for Win32 API output.
    let mut ws_buf: [PSAPI_WORKING_SET_EX_INFORMATION; WS_BATCH_LEN] =
        unsafe { std::mem::zeroed() };
    let mut probe_addrs = [0usize; WS_BATCH_LEN];
    let mut spans = [0u64; WS_BATCH_LEN];

    let mut total_present = 0u64;
    let mut blk = first_blk;
    while blk <= last_blk {
        let batch_n = (last_blk - blk + 1).min(WS_BATCH_LEN);
        for i in 0..batch_n {
            let blk_base = (blk + i) * CONSOLE_PAGE;
            let lo = blk_base.max(start);
            let hi = blk_base.saturating_add(CONSOLE_PAGE).min(end);
            probe_addrs[i] = lo & !(OS_PAGE_BYTES - 1);
            spans[i] = (hi - lo) as u64;
        }
        probe_address_batch(&probe_addrs[..batch_n], &mut ws_buf, |idx, ok| {
            if ok {
                total_present += spans[idx];
            }
            true
        });
        blk += batch_n;
    }
    total_present
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_upload_preserves_format_offsets_and_depth_pitch() {
        use pegasus_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
        for (format, width, height, depth, bytes) in [
            (96, 128, 128, 1, 16),
            (10, 32, 64, 32, 8),
            (10, 32, 32, 32, 8),
            (54, 256, 32, 8, 2),
        ] {
            assert_eq!(crate::resource::pc_format(format), format);
            let cube = format == 96;
            let texture = Texture::new(&TextureDesc {
                dimension: if cube {
                    Dimension::Tex2d
                } else {
                    Dimension::Tex3d
                },
                width,
                height,
                depth_or_array: if cube { 6 } else { depth },
                mips: 1,
                format,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            })
            .unwrap();
            let layout = &texture.planes[0].layout;
            let mut tiled = vec![0; layout.size as usize];
            let mip = &layout.mips[0];
            let slice = if cube { 5 } else { 0 };
            let row = mip.width * bytes;
            let pitch = row + 256;
            let stride = pitch * mip.height;
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            footprint.Offset = 512;
            footprint.Footprint.RowPitch = pitch;
            footprint.Footprint.Depth = depth;
            let part = TexturePart {
                mip: 0,
                slice,
                footprint,
                rows: mip.height,
            };
            let mut upload = vec![0xcc; (512 + stride * depth - 256) as usize];
            let mut expected = upload.clone();
            for z in 0..depth {
                let src = layout
                    .offset(0, mip.width - 1, mip.height - 1, slice + z)
                    .unwrap() as usize;
                let dst = (512 + stride * (z + 1) - 256 - bytes) as usize;
                tiled[src..src + bytes as usize].fill(0x80 + z as u8);
                for y in 0..mip.height {
                    let base = (512 + z * stride + y * pitch) as usize;
                    expected[base..base + row as usize].fill(0);
                }
                expected[dst..dst + bytes as usize].fill(0x80 + z as u8);
            }
            assert!(detile_into(layout, &tiled, upload.as_mut_ptr(), &[part]));
            assert!(upload == expected, "format {format}, depth {depth}");
        }
    }

    #[test]
    fn host_written_index_tracks_and_purges_spans_by_owner() {
        let mut idx = HostWrittenIndex::new();
        idx.insert(
            0x10_0000,
            HostWrittenSpan {
                byte_len: 0x4000,
                width: 256,
                height: 256,
                layers_mips: 1,
                dxgi_format: 28,
                owner_key: 0xAAA,
            },
        );
        idx.insert(
            0x20_0000,
            HostWrittenSpan {
                byte_len: 0x2000,
                width: 64,
                height: 64,
                layers_mips: 1,
                dxgi_format: 42,
                owner_key: 0xBBB,
            },
        );

        assert!(idx.find_containing(0x0F_FFFF).is_none());
        assert_eq!(
            idx.find_containing(0x10_0000)
                .map(|(b, s)| (b, s.owner_key)),
            Some((0x10_0000, 0xAAA))
        );
        assert_eq!(
            idx.find_containing(0x10_3FFF)
                .map(|(b, s)| (b, s.owner_key)),
            Some((0x10_0000, 0xAAA))
        );
        assert!(idx.find_containing(0x10_4000).is_none());

        idx.remove_owner(0xAAA);
        assert!(idx.find_containing(0x10_0000).is_none());
        assert_eq!(
            idx.find_containing(0x20_1000).map(|(_, s)| s.owner_key),
            Some(0xBBB)
        );
    }

    #[test]
    fn committed_reports_true_for_empty_and_live_heap_buffer() {
        assert!(committed(std::ptr::null(), 0));
        let buf = vec![0x5Au8; 16 * 1024];
        assert!(committed(buf.as_ptr(), buf.len()));
    }
}
