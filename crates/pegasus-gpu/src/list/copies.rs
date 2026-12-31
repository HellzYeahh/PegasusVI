//! Barriers, copies, resolves and clears.
//!
//! Textures have host copies and are copied on the card. Buffers live in
//! title memory, so a copy between them is made in title memory when the
//! submission runs, unless one side is memory the GPU owns
//! (`crate::regions`) or the source is a buffer object of `crate::bufobj`'s
//! class; then it is recorded on the card between the host copies
//! ([`copy_on_card`]).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Once, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_GROUP,
    D3D12_BARRIER_GROUP_0, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
    D3D12_BARRIER_TYPE_BUFFER, D3D12_BOX, D3D12_BUFFER_BARRIER, D3D12_CLEAR_FLAGS,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, ID3D12DescriptorHeap, ID3D12Resource,
};
use windows::core::Interface;

use super::{host_list, host_list_for, host_list_raw};
use crate::askwhy::Ask;
use crate::askwhy::Who::{CopyDest, CopySource};
use crate::barriers::OwnWait;
use crate::host::{HostList, StepSource};
use crate::hostmem::HostPool::{Bind, ReadBack};
use crate::object::This;
use crate::regions::FellBack;
use crate::{heapfeed, pieces};

/// Legacy resource states the copies and clears need.
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;
const RENDER_TARGET: u32 = 0x4;
const UNORDERED_ACCESS: u32 = 0x8;
const DEPTH_WRITE: u32 = 0x10;
const RESOLVE_DEST: u32 = 0x1000;
const RESOLVE_SOURCE: u32 = 0x2000;

/// A copy location's type: a placed footprint in a buffer, rather than a
/// texture subresource.
const IN_BUFFER: u32 = 1;

/// A resource barrier as the title passes it, in the host's layout: type,
/// flags, then a resource and either a subresource and two states (a
/// transition) or a second resource (aliasing).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Barrier {
    kind: u32,
    flags: u32,
    resource: This,
    /// A transition's subresource (low half) and state before (high
    /// half); an aliasing barrier's second resource.
    middle: u64,
    /// A transition's state after.
    end: u64,
}

const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());

const TRANSITION: u32 = 0;
const ALIASING: u32 = 1;
const UNORDERED: u32 = 2;

/// Shader writes before it finish before any later work reads or writes:
/// an unordered access barrier on every resource.
const ALL_SHADER_WRITES: Barrier = Barrier {
    kind: UNORDERED,
    flags: 0,
    resource: std::ptr::null(),
    middle: 0,
    end: 0,
};

/// What a title texture is called in a legacy barrier on the host: its
/// host texture is named by enhanced barriers only (`crate::barriers`), so
/// it is named as no resource, which is every resource. A texture of the
/// layer's own (an object at a loaded handle) is named as it is. None for a
/// resource with no host side.
fn legacy_name(resource: This) -> Option<This> {
    let (copy, _) = crate::resource::host_side(resource)?;
    let own = copy.resting_state().is_some();
    Some(match own {
        true => copy.texture.as_raw().cast_const().cast(),
        false => std::ptr::null(),
    })
}

/// The title's barrier `b` as recorded on the host: `None` if it names a
/// resource the host has no side of, or if it is a texture transition,
/// recorded here as the texture barrier it stands for (see
/// `title_transition` in `crate::barriers`).
fn for_host(host: &HostList, b: &Barrier) -> Option<Barrier> {
    match b.kind {
        TRANSITION => {
            // A split barrier's first half; its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY == 0 && crate::resource::host_side(b.resource).is_some() {
                let subresource = b.middle as u32;
                let before = (b.middle >> 32) as u32;
                crate::barriers::title_transition(
                    host,
                    b.resource as usize,
                    subresource,
                    before,
                    b.end as u32,
                );
            }
            None
        }
        ALIASING => {
            let resource = match b.resource.is_null() {
                true => b.resource,
                false => legacy_name(b.resource)?,
            };
            let middle = match b.middle {
                0 => 0,
                other => legacy_name(other as This)? as u64,
            };
            Some(Barrier {
                resource,
                middle,
                ..*b
            })
        }
        UNORDERED => {
            // A depth texture's unordered access goes to its colour twin
            // (the host gives the depth texture none): the barrier names the
            // texture shaders write, one of the layer's own.
            let resource = if b.resource.is_null() {
                b.resource
            } else if let Some(twin) = crate::resource::twin_resource(b.resource) {
                twin.as_raw().cast_const().cast()
            } else {
                legacy_name(b.resource)?
            };
            Some(Barrier { resource, ..*b })
        }
        _ => None,
    }
}

/// `ResourceBarrier(count, barriers)`; returns the console's barrier
/// "actions" (none).
pub(super) extern "system" fn barrier(this: This, count: u32, given: *const Barrier) -> u32 {
    let _span = pegasus_tracy::zone_fine!("list: barrier");
    if count > 0
        && !given.is_null()
        && host_list_raw(this).is_some_and(HostList::has_pending_blas)
        && crate::rt::try_absorb_scratch_barrier_legacy(this as usize, count, given.cast())
    {
        return 0;
    }
    if count > 0
        && !given.is_null()
        && crate::pegasus_async::is_active()
        && let Some(hl) = host_list_raw(this)
        && crate::rt::try_absorb_async_rt_scratch_barrier_legacy(hl, count, given.cast())
    {
        return 0;
    }
    let Some(host) = host_list_for(this, crate::rt::SuperBatchFlushReason::Barrier) else {
        return 0;
    };
    if given.is_null() {
        return 0;
    }
    // SAFETY: the title passes `count` barriers.
    let given = unsafe { std::slice::from_raw_parts(given, count as usize) };
    let mut recorded: Vec<Barrier> = given.iter().filter_map(|b| for_host(host, b)).collect();
    // Buffers have host copies, not resources a barrier can name: a barrier
    // on one waits for every shader write before it.
    let on_buffer = |b: &Barrier| {
        b.kind != ALIASING
            && !b.resource.is_null()
            && crate::resource::buffer_bytes(b.resource).is_some()
    };
    if given.iter().any(on_buffer) {
        recorded.push(ALL_SHADER_WRITES);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
    }
    if recorded.is_empty() {
        return 0;
    }
    host.coalesce.note_mixed_work();
    host.barrier_recorded();
    host.mark_non_pure_barrier();
    #[cfg(feature = "diagnostics")]
    crate::barriers::other_barrier(host);
    // SAFETY: the same layout (asserted above); the resource pointers are
    // borrowed and never released through this slice.
    let recorded = unsafe {
        std::slice::from_raw_parts(
            recorded.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
            recorded.len(),
        )
    };
    // SAFETY: an open list and live resources.
    unsafe { host.d3d_list().ResourceBarrier(recorded) };
    0
}

/// The enhanced barriers `(group count, groups)`: PC `D3D12_BARRIER_GROUP`s
/// of buffer and texture barriers, passed on: buffer barriers as global
/// barriers with their syncs and accesses, texture barriers on the host
/// copies, which are in the layouts the title states (`crate::barriers`).
pub(super) extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let _span = pegasus_tracy::zone_fine!("list: barrier groups");
    if count == 0 {
        return;
    }
    if host_list_raw(this).is_some_and(HostList::has_pending_blas)
        && crate::rt::try_absorb_scratch_barrier_groups(this as usize, count, groups)
    {
        return;
    }
    if crate::pegasus_async::is_active()
        && let Some(hl) = host_list_raw(this)
        && crate::rt::try_absorb_async_rt_scratch_barrier_groups(hl, count, groups)
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    if let Some(host) = host_list_for(this, crate::rt::SuperBatchFlushReason::Barrier) {
        let _ordered = crate::barriers::title_groups(host, count, groups);
        #[cfg(feature = "diagnostics")]
        if _ordered {
            crate::barriers::title_ordered_indirect(host);
        }
    }
}

/// A command about to be recorded into `host` uses title texture
/// `resource` in a way that needs legacy state `state`
/// (`HostList::uses`). Nothing for a resource with no host texture.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn uses(host: &HostList, resource: This, state: u32) {
    if let Some((made, _)) = crate::resource::host_side(resource) {
        host.uses(resource, &made, state);
    }
}

/// Where `len` bytes at `offset` of title buffer `buffer` are, if inside
/// it.
fn in_buffer(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (base, size) = crate::resource::buffer_bytes(buffer)?;
    if offset.checked_add(len)? > size {
        tracing::warn!(
            offset,
            len,
            size,
            "copies: a range runs past the end of its buffer"
        );
        return None;
    }
    // SAFETY: inside the buffer, as checked.
    Some(unsafe { base.add(offset as usize) })
}

/// Both ranges belong to the same buffer. The caller retains the scratch
/// resource and has checked the offsets and length.
unsafe fn record_in_place_copy(
    host: &HostList,
    buffer: &ID3D12Resource,
    between: &ID3D12Resource,
    read_at: u64,
    write_at: u64,
    len: u64,
    aliased: bool,
) {
    host.coalesce.note_mixed_work();
    // SAFETY: an open list; both ranges are inside live buffers, as
    // checked, and the list keeps `between`.
    unsafe {
        let cmd = host.d3d_list();
        cmd.CopyBufferRegion(between, 0, buffer, read_at, len);
        cmd.ResourceBarrier(&[crate::host::transition(
            between,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        if aliased {
            crate::barriers::wait(host, OwnWait::BetweenCopies);
        } else {
            crate::barriers::copy_buffer_between(host, buffer);
        }
        // A wait can queue an enhanced barrier. Reacquire to drain both
        // the stream and the native batch before the dependent write.
        host.d3d_list()
            .CopyBufferRegion(buffer, write_at, between, 0, len);
    }
}

/// Records a GPU copy of the title's (`len` bytes from title address `src`
/// to `dst`) on the card where the list stands, from the source's
/// host copy into the destination's, if a side is memory the GPU owns
/// (`crate::regions::owned`) or the source is in a buffer object of
/// `crate::bufobj`'s class. A side the GPU does not own is treated as a
/// shader reading or writing its copy: the source brought up to date from
/// title memory before the lists, the destination declared written and put
/// back into title memory after the submission. A buffer object's copy
/// holds the object's bytes as they were at the recording (its first use
/// uploads them; `tex_cmd_copy`'s staging buffer is released right after
/// the copy is recorded).
///
/// False if the copy is not made here: then it is made in title memory at
/// the submission, as for any buffer.
fn copy_on_card(host: &HostList, dst: u64, src: u64, len: u64) -> bool {
    let n_bytes = len as usize;
    let (to, from) = (dst as usize, src as usize);
    // A destination buffer object of the class leaves it first, so the copy
    // finds its mirrored copy.
    crate::bufobj::destination(to, n_bytes);
    // Sides whose bytes are on the card: memory the GPU owns, the fed heap
    // (`crate::heapfeed`, whose card buffer holds what the card wrote and
    // which a copy in title memory would not reach), and pieces
    // (`crate::pieces`, on the card only).
    let card_side = crate::regions::owned(to, n_bytes)
        || crate::regions::owned(from, n_bytes)
        || heapfeed::holds(dst, len)
        || heapfeed::holds(src, len)
        || pieces::holds(dst, len)
        || pieces::holds(src, len);
    if len == 0 || !(card_side || crate::bufobj::in_one(from, n_bytes)) {
        // A copy partly over a taken buffer (`crate::wcheap`) is made in
        // title memory, whose bytes there are not the card's (counted).
        if len != 0
            && (crate::regions::touches_taken(to, n_bytes)
                || crate::regions::touches_taken(from, n_bytes))
        {
            crate::regions::refused(FellBack::CopyStraddles, to, n_bytes);
        }
        return false;
    }
    // Not made on the card: a buffer object's source alone is copied in
    // title memory, which holds its bytes; with memory the GPU owns, the
    // copy is refused (counted).
    let refuse = || {
        if card_side {
            crate::regions::refused(FellBack::Copy, to, n_bytes);
        }
        card_side
    };
    let (source, target, gpu) = (
        crate::shadow::find(src, len),
        crate::shadow::find(dst, len),
        crate::host::host(),
    );
    let (Some(source), Some(target), Some(gpu)) = (source, target, gpu) else {
        return refuse();
    };
    if source.left(src) < len || target.left(dst) < len {
        return refuse();
    }
    source.refresh(host, src, len, Ask::sized(CopySource, len));
    target.refresh(host, dst, len, Ask::sized(CopyDest, len));
    target.gpu_writes(host, dst, len);
    let (read_at, write_at) = (source.offset(src), target.offset(dst));
    #[cfg(feature = "diagnostics")]
    if card_side {
        crate::regions::on_card(to, from, n_bytes);
        host.note_op(|| {
            format!(
                "title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, memory the GPU owns"
            )
        });
    } else {
        host.note_op(|| {
            format!(
                "title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, from a buffer \
                 object's copy"
            )
        });
    }
    let aliased = source.may_alias() || target.may_alias();
    if aliased {
        crate::barriers::wait(host, OwnWait::AheadOfCopy);
    } else {
        crate::barriers::copy_plain_buffers_before(host, &[&source.buffer, &target.buffer]);
    }
    if std::sync::Arc::ptr_eq(&source, &target) {
        // Within one buffer: through a buffer of the list's own.
        let Some(between) = gpu.uav_buffer(Bind, len) else {
            crate::regions::refused(FellBack::Copy, to, n_bytes);
            return true;
        };
        // SAFETY: ranges checked above. The list retains both buffers.
        unsafe {
            record_in_place_copy(
                host,
                &source.buffer,
                &between,
                read_at,
                write_at,
                len,
                aliased,
            );
        }
        host.keep(&between);
    } else {
        if !host.coalesce.push_copy_buffer_region(
            host,
            &target.buffer,
            write_at,
            &source.buffer,
            read_at,
            len,
        ) {
            // SAFETY: an open list; the ranges lie in the live buffers.
            unsafe {
                host.d3d_list_direct().CopyBufferRegion(
                    &target.buffer,
                    write_at,
                    &source.buffer,
                    read_at,
                    len,
                )
            };
        }
    }
    if aliased {
        crate::barriers::wait(host, OwnWait::BehindCopy);
    } else {
        crate::barriers::copy_plain_buffers_after(host, &[&target.buffer], &[&source.buffer]);
    }
    true
}

/// `CopyBufferRegion`: both sides are title memory, copied at submission
/// (or on the card, [`copy_on_card`]).
pub(super) extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    let _span = pegasus_tracy::zone_fine!("list: copy buffer region");
    let Some(host) = host_list(this) else { return };
    let Some(to) = in_buffer(dst, dst_offset, len) else {
        return;
    };
    let Some(from) = in_buffer(src, src_offset, len) else {
        return;
    };
    if crate::rt::size_copied(host, to as usize, from as usize, len)
        || copy_on_card(host, to as u64, from as u64, len)
    {
        return;
    }
    host.defer_copy(to, from, len as usize, StepSource::RegionCopy);
}

/// Whether one of two textures is a target in a stand-in format and the
/// other is not (`crate::resource::target_format`): their texels differ in
/// size and the host cannot copy between them (said once).
fn mismatched(dst: This, src: This) -> bool {
    if crate::resource::stands_in(dst) == crate::resource::stands_in(src) {
        return false;
    }
    static TOLD: Once = Once::new();
    TOLD.call_once(|| {
        tracing::warn!(
            ?dst,
            ?src,
            "copies: skipped one between a stand-in target and texels in the title's format (said \
             once)"
        )
    });
    true
}

/// In diagnostics: a texture the title fills is used here; counted if
/// nothing was stated into it before.
#[cfg(feature = "diagnostics")]
fn used_texture(host_texture: &ID3D12Resource, title_texture: This) {
    if crate::texture::title_written(host_texture) {
        crate::texture::used(title_texture);
    }
}

/// `CopyResource`: texture to texture on the card, buffer to buffer as
/// [`copy_buffer_region`] does.
pub(super) extern "system" fn copy_resource(this: This, dst: This, src: This) {
    let _span = pegasus_tracy::zone_fine!("list: copy resource");
    let Some(host) = host_list(this) else {
        return;
    };
    let textures = (
        crate::resource::host_resource(dst),
        crate::resource::host_resource(src),
    );
    if let (Some(to), Some(from)) = textures {
        if mismatched(dst, src) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        used_texture(from, src);
        uses(host, dst, COPY_DEST);
        uses(host, src, COPY_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        host.note_op(|| format!("copy resource {src:?} to {dst:?}"));
        if !host.coalesce.push_copy_resource(host, to, from) {
            // SAFETY: an open list and live textures.
            unsafe { host.d3d_list_direct().CopyResource(to, from) };
        }
        return;
    }
    let buffers = (
        crate::resource::buffer_bytes(dst),
        crate::resource::buffer_bytes(src),
    );
    if let (Some((to, to_len)), Some((from, from_len))) = buffers {
        let len = to_len.min(from_len);
        if !copy_on_card(host, to as u64, from as u64, len) {
            host.defer_copy(to, from, len as usize, StepSource::WholeCopy);
        }
    }
}

pub(super) extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as the title passes it, in the host's layout: a
/// resource, then a subresource index (type 0) or a placed footprint
/// (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

const _: () = assert!(
    size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>(),
    "a title copy location is passed on as the host's"
);

impl CopyLocation {
    /// The same location on host resource `on`.
    fn on_host(self, on: &ID3D12Resource) -> Self {
        Self {
            resource: on.as_raw().cast_const().cast(),
            ..self
        }
    }

    fn for_host(&self) -> *const D3D12_TEXTURE_COPY_LOCATION {
        std::ptr::from_ref(self).cast()
    }
}

/// The title's source box, in the host's layout, if it passed one.
fn source_region(given: *const [u32; 6]) -> Option<*const D3D12_BOX> {
    (!given.is_null()).then(|| given.cast::<D3D12_BOX>())
}

/// Emit a validated texture copy, including uploads and readbacks.
///
/// # Safety
/// The list is open. Both locations name live resources and the optional
/// source box is valid for the duration of the call.
unsafe fn record_texture_copy(
    host: &HostList,
    dst: *const D3D12_TEXTURE_COPY_LOCATION,
    [x, y, z]: [u32; 3],
    src: *const D3D12_TEXTURE_COPY_LOCATION,
    region: Option<*const D3D12_BOX>,
) {
    host.coalesce.note_mixed_work();
    // SAFETY: the caller validated both locations and the box.
    unsafe { host.d3d_list().CopyTextureRegion(dst, x, y, z, src, region) };
}

/// `CopyTextureRegion`: texture to texture on the card; buffer to texture
/// through an upload buffer filled at submission (or the buffer's host
/// copy, for memory the GPU owns); texture to buffer as a read back
/// ([`read_back`]).
pub(super) extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    region: *const [u32; 6],
) {
    let _span = pegasus_tracy::zone_fine!("list: copy texture region");
    // SAFETY: the title passes both locations, or null.
    let (into, out_of) = unsafe { (dst.as_ref(), src.as_ref()) };
    let (Some(host), Some(&dst), Some(&src)) = (host_list(this), into, out_of) else {
        return;
    };
    let Some(to) = crate::resource::host_resource(dst.resource) else {
        texture_to_buffer(host, dst, [x, y, z], src, region);
        return;
    };
    if mismatched(dst.resource, src.resource) {
        return;
    }
    let mut from = src;
    // A buffer the source was put in, alive until the copy is recorded.
    let mut source_buffer: Option<ID3D12Resource> = None;
    #[cfg(feature = "diagnostics")]
    let mut read = None;
    if src.kind == IN_BUFFER {
        let (gpu, len) = (crate::host::host(), src.footprint.bytes());
        let (Some(gpu), Some(len)) = (gpu, len) else {
            return;
        };
        let Some(bytes) = in_buffer(src.resource, src.footprint.offset, len) else {
            return;
        };
        let placed = if crate::regions::owned(bytes as usize, len as usize) {
            // In memory the GPU owns the copy reads the host copy, on the
            // card.
            owned_source(host, gpu, bytes as u64, len)
        } else {
            // Sub-allocate `<= 4 MiB` texture copy footprints out of the list's pooled
            // 512B-aligned scratch chunks (`D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`) to
            // eliminate per-call `CreatePlacedResource` + `Release` BAR churn; large
            // uploads fall back to a dedicated upload buffer.
            host.scratch_texture_upload(len)
                .map(|(upload, offset, staging)| {
                    host.defer_fill(staging, bytes, len as usize, StepSource::FootprintFill);
                    (upload, offset)
                })
                .or_else(|| {
                    host.upload(gpu, len).map(|(upload, staging)| {
                        host.defer_fill(staging, bytes, len as usize, StepSource::FootprintFill);
                        (upload, 0)
                    })
                })
        };
        let Some((buffer, start)) = placed else {
            return;
        };
        from = from.on_host(&buffer);
        from.footprint.offset = start;
        #[cfg(feature = "diagnostics")]
        {
            // SAFETY: a live buffer.
            read = Some((unsafe { buffer.GetGPUVirtualAddress() } + start, len));
        }
        source_buffer = Some(buffer);
    } else {
        let Some(texture) = crate::resource::host_resource(src.resource) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        used_texture(texture, src.resource);
        uses(host, src.resource, COPY_SOURCE);
        from = from.on_host(texture);
    }
    uses(host, dst.resource, COPY_DEST);
    crate::texture::host_written(dst.resource);
    let into = dst.on_host(to);
    let region = source_region(region);
    #[cfg(feature = "diagnostics")]
    {
        let describe = || {
            // SAFETY: a live texture; the box is the title's or null.
            let (desc, area) = unsafe { (to.GetDesc(), region.map(|b| *b)) };
            format!(
                "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} \
                 box {area:?}",
                dst.resource,
                desc.Width,
                desc.Height,
                desc.Format.0,
                dst.kind,
                src.resource,
                src.kind,
                (src.kind == IN_BUFFER).then_some(src.footprint)
            )
        };
        match read {
            Some(range) => host.note_read(describe, range),
            None => host.note_op(describe),
        }
    }
    // SAFETY: an open list; both locations in the host's layout naming live
    // resources; the box is the title's, in the same layout.
    unsafe { record_texture_copy(host, into.for_host(), [x, y, z], from.for_host(), region) };
    drop(source_buffer);
}

/// A texture to buffer copy of [`copy_texture_region`], a read back: the
/// title reads two tiny float targets back every frame (5x1 and 1x1
/// RGBA32F, 80 and 16 bytes, in one run), and once read a buffer nobody
/// wrote. Made by [`read_back`]; the first ones, then one in 4096, and
/// those not made are told of (at most 16 of the last).
fn texture_to_buffer(
    host: &HostList,
    dst: CopyLocation,
    corner: [u32; 3],
    src: CopyLocation,
    region: *const [u32; 6],
) {
    static COPIES: AtomicU64 = AtomicU64::new(0);
    static REFUSED_TOLD: AtomicU64 = AtomicU64::new(0);
    let nth = COPIES.fetch_add(1, Relaxed) + 1;
    let outcome = read_back(host, dst, corner, src, region);
    if !(nth <= 16 || nth.is_multiple_of(4096) || outcome.is_err()) {
        return;
    }
    if outcome.is_err() && REFUSED_TOLD.fetch_add(1, Relaxed) >= 16 {
        return;
    }
    let source = crate::resource::host_resource(src.resource).map(|texture| {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        format!(
            "{}x{} f{} mips {}",
            desc.Width, desc.Height, desc.Format.0, desc.MipLevels
        )
    });
    tracing::debug!(
        copies = nth,
        outcome = ?outcome,
        source = ?source,
        source_kind = src.kind,
        destination_kind = dst.kind,
        destination_offset = dst.footprint.offset,
        destination_bytes = ?dst.footprint.bytes(),
        "copies: a read back (texture to buffer)"
    );
}

/// The buffer and offset a buffer-to-texture copy reads `len` bytes of
/// title memory at `at` from, in memory the GPU owns: the host copy itself
/// where the offset suits a placed footprint (512 bytes), else a buffer of
/// the list's own the bytes are first copied into on the card. None
/// (counted) if there is no host copy.
fn owned_source(
    host: &HostList,
    gpu: &crate::host::Host,
    at: u64,
    len: u64,
) -> Option<(ID3D12Resource, u64)> {
    let copy = crate::shadow::find(at, len).filter(|copy| copy.left(at) >= len);
    let Some(copy) = copy else {
        crate::regions::refused(FellBack::Copy, at as usize, len as usize);
        return None;
    };
    copy.refresh(host, at, len, Ask::sized(CopySource, len));
    #[cfg(feature = "diagnostics")]
    crate::regions::on_card(0, at as usize, len as usize);
    let offset = copy.offset(at);
    // Synchronize both GPU-owned buffer writes (including `poolheap` aliases) and
    // texture copy prerequisites before the buffer-to-texture copy.
    crate::barriers::wait(host, OwnWait::AheadOfCopy);
    if offset.is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)) {
        return Some((copy.buffer.clone(), offset));
    }
    let Some(aligned) = gpu.uav_buffer(Bind, len) else {
        crate::regions::refused(FellBack::Copy, at as usize, len as usize);
        return None;
    };
    host.coalesce.note_mixed_work();
    // SAFETY: an open list; the range is inside the live copy, as checked;
    // `aligned` is new and so in the common state until this copy.
    unsafe {
        let cmd = host.d3d_list();
        cmd.CopyBufferRegion(&aligned, 0, &copy.buffer, offset, len);
        cmd.ResourceBarrier(&[crate::host::transition(
            &aligned,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
    host.keep(&aligned);
    Some((aligned, 0))
}

/// Records a read back of [`copy_texture_region`] into `host`, or says why
/// not. In memory the GPU owns the texels go straight into its host copy,
/// on the card; elsewhere into a read-back buffer of ours, from which they
/// go to the title's buffer once the list has run
/// (`HostList::defer_read_back`).
fn read_back(
    host: &HostList,
    dst: CopyLocation,
    corner: [u32; 3],
    src: CopyLocation,
    region: *const [u32; 6],
) -> Result<(), &'static str> {
    if dst.kind != IN_BUFFER || src.kind == IN_BUFFER {
        return Err("not from a texture subresource into a placed footprint");
    }
    if corner != [0; 3] {
        return Err("to a corner other than the footprint's own");
    }
    let gpu = crate::host::host().ok_or("no host GPU")?;
    let (footprint, [size, row, rows, pitch]) =
        dst.footprint.host_rows().ok_or("a format not known")?;
    // The title's buffer holds every row at its own pitch.
    let len = pitch * (rows - 1) + row;
    let bytes = in_buffer(dst.resource, dst.footprint.offset, len)
        .ok_or("a destination past the end of its buffer")?;
    // A buffer object of `crate::bufobj`'s class there leaves the class:
    // the texels go to title memory.
    crate::bufobj::destination(bytes as usize, len as usize);
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    let at = bytes as u64;
    let on_card = if crate::regions::owned(bytes as usize, len as usize) {
        // Only where the title's rows are pitched as the host's and the
        // offset suits a placed footprint.
        let mut wanted = dst.footprint;
        wanted.offset = 0;
        let found = crate::shadow::find(at, len).filter(|copy| {
            copy.left(at) >= len
                && wanted == footprint
                && copy
                    .offset(at)
                    .is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT))
        });
        let Some(copy) = found else {
            crate::regions::refused(FellBack::Readbacks, bytes as usize, len as usize);
            return Err("into memory the GPU owns at rows or an offset the host cannot copy to");
        };
        copy.refresh(host, at, len, Ask::sized(CopyDest, len));
        copy.gpu_writes(host, at, len);
        #[cfg(feature = "diagnostics")]
        crate::regions::on_card(bytes as usize, 0, len as usize);
        wanted.offset = copy.offset(at);
        Some((copy.buffer.clone(), wanted))
    } else {
        None
    };
    let region = source_region(region);
    if let Some((buffer, placed)) = on_card {
        #[cfg(feature = "diagnostics")]
        used_texture(texture, src.resource);
        uses(host, src.resource, COPY_SOURCE);
        let from = src.on_host(texture);
        let mut into = dst.on_host(&buffer);
        into.footprint = placed;
        // Global copy wait synchronizes BOTH `src.resource` (texture) AND destination `buffer`
        // (including any `poolheap` alias) before and after `CopyTextureRegion`.
        crate::barriers::wait(host, OwnWait::AheadOfCopy);
        // SAFETY: an open list; both locations are in the host's layout
        // and name a live texture and the live host copy, which the list
        // keeps; the footprint is inside the copy, as checked; the box is
        // the title's own.
        unsafe { record_texture_copy(host, into.for_host(), [0; 3], from.for_host(), region) };
        crate::barriers::wait(host, OwnWait::BehindCopy);
        return Ok(());
    }
    let staging = gpu
        .read_back_buffer(ReadBack, size)
        .ok_or("no read-back buffer")?;
    #[cfg(feature = "diagnostics")]
    used_texture(texture, src.resource);
    uses(host, src.resource, COPY_SOURCE);
    let from = src.on_host(texture);
    let mut into = dst.on_host(&staging);
    into.footprint = footprint;
    #[cfg(feature = "diagnostics")]
    host.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout naming a
    // live texture and our buffer, which the list keeps until its reset;
    // the box is the title's.
    unsafe { record_texture_copy(host, into.for_host(), [0; 3], from.for_host(), region) };
    host.defer_read_back(
        staging,
        bytes,
        [row as usize, rows as usize, pitch as usize],
    );
    Ok(())
}

/// Records into title list `this`, where it stands, the title's copy of a
/// readback item's level where it states it (`item_copy` of
/// `crate::copyback::buffers`, for `gctx_copy_from_texture_memory_q`):
/// subresource `subresource` of title texture `resource` into the item's
/// block `buffer` at `footprint`, like a read back of
/// [`copy_texture_region`]'s. False with no host list or host texture.
pub(crate) fn copy_to_block(
    this: This,
    resource: This,
    subresource: u32,
    buffer: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> bool {
    let (Some(host), Some(texture)) = (host_list(this), crate::resource::host_resource(resource))
    else {
        return false;
    };
    #[cfg(feature = "diagnostics")]
    used_texture(texture, resource);
    uses(host, resource, COPY_SOURCE);
    #[cfg(feature = "diagnostics")]
    host.note_op(|| format!("copy of {resource:?} sub {subresource} into a readback item's block"));
    let mut into = D3D12_TEXTURE_COPY_LOCATION::default();
    let mut from = D3D12_TEXTURE_COPY_LOCATION::default();
    // SAFETY: borrowed copies of live interfaces, never released through
    // the locations; then an open list naming our buffer, which the list
    // keeps until its reset, and a live texture; the footprint lies in the
    // buffer.
    unsafe {
        into.pResource = std::mem::transmute_copy(buffer);
        into.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        into.Anonymous.PlacedFootprint = footprint;
        from.pResource = std::mem::transmute_copy(texture);
        from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        from.Anonymous.SubresourceIndex = subresource;
        record_texture_copy(host, &into, [0; 3], &from, None);
    }
    host.keep(buffer);
    true
}

pub(super) extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    region: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, region);
}

/// `ResolveSubresource(dst, dst subresource, src, src subresource,
/// format)`; graphics lists only.
pub(super) extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOLVE_MODE_AVERAGE;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let _span = pegasus_tracy::zone_fine!("list: resolve");
    let Some(host) = host_list(this) else { return };
    if host.is_compute_type() {
        return;
    }
    let textures = (
        crate::resource::host_resource(dst),
        crate::resource::host_resource(src),
    );
    let (Some(to), Some(from)) = textures else {
        return;
    };
    if mismatched(dst, src) {
        return;
    }
    uses(host, dst, RESOLVE_DEST);
    uses(host, src, RESOLVE_SOURCE);
    crate::texture::host_written(dst);
    #[cfg(feature = "diagnostics")]
    host.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
    host.coalesce.note_mixed_work();
    // SAFETY: an open list and live textures; the region lies in both.
    unsafe {
        let into = to.GetDesc();
        let out_of = from.GetDesc();
        let texel_format = match crate::resource::stands_in(dst) {
            true => into.Format,
            false => DXGI_FORMAT(format as i32),
        };
        let cmd = host.d3d_list_v7();
        if (into.Width, into.Height) == (out_of.Width, out_of.Height) {
            cmd.ResolveSubresource(to, dst_sub, from, src_sub, texel_format);
            return;
        }
        // The console clips a larger source to the destination.
        let cropped = RECT {
            left: 0,
            top: 0,
            right: into.Width.min(out_of.Width) as i32,
            bottom: into.Height.min(out_of.Height) as i32,
        };
        cmd.ResolveSubresourceRegion(
            to,
            dst_sub,
            0,
            0,
            from,
            src_sub,
            Some(&cropped),
            texel_format,
            D3D12_RESOLVE_MODE_AVERAGE,
        );
    }
}

/// The rectangles a clear is limited to, if the title passes any.
fn clear_rects<'a>(count: u32, first: *const RECT) -> Option<&'a [RECT]> {
    if count == 0 || first.is_null() {
        return None;
    }
    // SAFETY: the title passes `count` rectangles, laid out as the host's.
    Some(unsafe { std::slice::from_raw_parts(first, count as usize) })
}

/// `ClearRenderTargetView(handle, colour, count, rectangles)`.
pub(super) extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    colour: *const [f32; 4],
    count: u32,
    rects: *const RECT,
) {
    let _span = pegasus_tracy::zone_fine!("list: clear");
    let (Some(host), Some(view)) = (host_list(this), crate::descriptor::rtv_record(handle)) else {
        return;
    };
    if host.is_compute_type() {
        return;
    }
    let (Some(texture), Some(gpu)) = (
        crate::resource::host_resource(view.resource),
        crate::host::host(),
    ) else {
        return;
    };
    // SAFETY: the title passes four floats, or null.
    let Some(colour) = (unsafe { colour.as_ref() }) else {
        return;
    };
    let rects = clear_rects(count, rects);
    let is_zero = colour.iter().all(|&c| c == 0.0);
    if super::wide_clear::should_skip_clear(view.resource as usize, is_zero, rects.is_some()) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            // SAFETY: a live resource.
            let desc = unsafe { texture.GetDesc() };
            format!(
                "clear colour of {:#x} {}x{} f{} to {colour:?}, {count} rectangles",
                view.resource as usize, desc.Width, desc.Height, desc.Format.0
            )
        });
        crate::passrec::clear(host, view.resource as usize, || {
            format!("colour to {colour:?}, {count} rectangles")
        });
    }
    uses(host, view.resource, RENDER_TARGET);
    let desc = view.desc();
    if host
        .coalesce
        .push_clear_rtv(host, texture, desc, *colour, rects)
    {
        return;
    }
    let target = gpu.rtv(0, Some(texture), desc.as_ref());
    // SAFETY: an open list and a new view of a live texture.
    unsafe {
        host.d3d_list_direct()
            .ClearRenderTargetView(target, colour, rects)
    };
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count,
/// rectangles)`; flags: 1 depth, 2 stencil.
pub(super) extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const RECT,
) {
    let _span = pegasus_tracy::zone_fine!("list: clear");
    let (Some(host), Some(view)) = (host_list(this), crate::descriptor::dsv_record(handle)) else {
        return;
    };
    if host.is_compute_type() {
        return;
    }
    let (Some(texture), Some(gpu)) = (
        crate::resource::host_resource(view.resource),
        crate::host::host(),
    ) else {
        return;
    };
    let rects = clear_rects(count, rects);
    #[cfg(feature = "diagnostics")]
    {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            // SAFETY: a live resource.
            let desc = unsafe { texture.GetDesc() };
            format!(
                "clear depth of {:#x} {}x{} f{} flags {flags:#x} to {depth} stencil {stencil}, \
                 {count} rectangles",
                view.resource as usize, desc.Width, desc.Height, desc.Format.0
            )
        });
        crate::passrec::clear(host, view.resource as usize, || {
            format!("depth (flags {flags:#x}) to {depth}, stencil {stencil}, {count} rectangles")
        });
    }
    uses(host, view.resource, DEPTH_WRITE);
    if crate::resource::depth_and_unordered(view.resource) {
        crate::resource::DEPTH_UNORDERED[2].fetch_add(1, Relaxed);
    }
    let which = D3D12_CLEAR_FLAGS(flags as i32 & 3);
    let partial_csm = if (flags & 1) != 0 && rects.is_none() && crate::csm_stagger::enabled() {
        crate::csm_stagger::plan_clear(view.resource as usize, texture)
    } else {
        crate::csm_stagger::ClearPlan::Full
    };
    let effective_rects = match &partial_csm {
        crate::csm_stagger::ClearPlan::Full => rects,
        crate::csm_stagger::ClearPlan::Partial { rects: r, count } => Some(&r[..*count]),
    };
    let depth_desc = view.depth_desc();
    if host.coalesce.push_clear_dsv(
        host,
        texture,
        depth_desc,
        which.0,
        depth,
        stencil,
        effective_rects,
    ) {
        return;
    }
    let target = gpu.dsv(texture, depth_desc.as_ref());
    // SAFETY: an open list and a new view of a live texture.
    unsafe {
        host.d3d_list_direct()
            .ClearDepthStencilView(target, which, depth, stencil, effective_rects)
    };
}

/// Ring size for dedicated `ClearUnorderedAccessView*` descriptor pairs.
/// Large enough to cover many frames of clears concurrently in flight on the GPU.
const CLEAR_UAV_SLOTS: u32 = 4096;

/// Paired non-shader-visible (`cpu_heap`) and shader-visible (`gpu_heap`)
/// CBV/SRV/UAV descriptor rings used exclusively by `ClearUnorderedAccessViewUint`
/// and `ClearUnorderedAccessViewFloat`.
struct ClearUavHeaps {
    cpu_heap: ID3D12DescriptorHeap,
    gpu_heap: ID3D12DescriptorHeap,
    stride: usize,
    next: AtomicU32,
}

impl ClearUavHeaps {
    fn get() -> Option<&'static Self> {
        static HEAPS: OnceLock<Option<ClearUavHeaps>> = OnceLock::new();
        HEAPS
            .get_or_init(|| {
                let device = &crate::host::host()?.device;
                let cpu_desc = D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: CLEAR_UAV_SLOTS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                };
                let gpu_desc = D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: CLEAR_UAV_SLOTS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                };
                // SAFETY: live device and valid heap descriptions.
                let cpu_heap = unsafe { device.CreateDescriptorHeap(&cpu_desc) }.ok()?;
                // SAFETY: live device and valid heap descriptions.
                let gpu_heap = unsafe { device.CreateDescriptorHeap(&gpu_desc) }.ok()?;
                // SAFETY: live device.
                let stride = unsafe {
                    device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                } as usize;
                Some(ClearUavHeaps {
                    cpu_heap,
                    gpu_heap,
                    stride,
                    next: AtomicU32::new(0),
                })
            })
            .as_ref()
    }

    fn alloc_slot(
        &self,
    ) -> (
        D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_CPU_DESCRIPTOR_HANDLE,
        D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        let slot = (self.next.fetch_add(1, Relaxed) % CLEAR_UAV_SLOTS) as usize;
        let offset = slot * self.stride;
        // SAFETY: live descriptor heaps.
        let mut cpu = unsafe { self.cpu_heap.GetCPUDescriptorHandleForHeapStart() };
        // SAFETY: live descriptor heaps.
        let mut gpu_cpu = unsafe { self.gpu_heap.GetCPUDescriptorHandleForHeapStart() };
        // SAFETY: live descriptor heaps.
        let mut gpu = unsafe { self.gpu_heap.GetGPUDescriptorHandleForHeapStart() };
        cpu.ptr += offset;
        gpu_cpu.ptr += offset;
        gpu.ptr += offset as u64;
        (cpu, gpu_cpu, gpu)
    }
}

enum ClearUavValues<'a> {
    Uint(&'a [u32; 4]),
    Float(&'a [f32; 4]),
}

fn clear_uav_common(
    this: This,
    gpu_handle: u64,
    cpu_handle: u64,
    resource: This,
    values: ClearUavValues<'_>,
    count: u32,
    rects: *const RECT,
) {
    let _span = pegasus_tracy::zone_fine!("list: clear uav");
    let Some(heaps) = ClearUavHeaps::get() else {
        return;
    };
    let view = crate::descriptor::view(cpu_handle).or_else(|| crate::descriptor::view(gpu_handle));
    let rects = clear_rects(count, rects).unwrap_or(&[]);
    let is_zero = match values {
        ClearUavValues::Uint(v) => v.iter().all(|&x| x == 0),
        ClearUavValues::Float(v) => v.iter().all(|&x| x == 0.0),
    };
    if super::wide_clear::should_skip_clear(resource as usize, is_zero, !rects.is_empty()) {
        return;
    }
    let as_float = matches!(values, ClearUavValues::Float(_));
    super::with_state_for_draw(this, |host, draw| {
        draw.flush_pending_indirect(host);
        host.bump_indirect_fence_epoch();
        let (cpu_slot, gpu_cpu_slot, gpu_slot) = heaps.alloc_slot();
        let Some(target) = crate::descriptor::host::make_clear_uav(
            view.as_ref(),
            resource,
            as_float,
            cpu_slot,
            gpu_cpu_slot,
        ) else {
            return;
        };
        let (host_res, is_buffer) = match target {
            crate::descriptor::host::ClearUavTarget::Texture {
                title_resource,
                host_resource,
            } => {
                uses(host, title_resource, UNORDERED_ACCESS);
                (host_resource, false)
            }
            crate::descriptor::host::ClearUavTarget::Buffer { copy, address, len } => {
                let ask = Ask::sized(crate::askwhy::Who::TableUav, len);
                if copy.only_held() {
                    copy.owned_use(host, address, len, ask);
                } else {
                    copy.refresh(host, address, len, ask);
                }
                copy.gpu_writes(host, address, len);
                (copy.buffer.clone(), true)
            }
        };
        host.coalesce.note_mixed_work();
        host.mark_non_pure_barrier();
        if is_buffer {
            // Ensure a shadow buffer implicitly promoted to `NON_PIXEL_SHADER_RESOURCE`
            // earlier in the same command list enters `UNORDERED_ACCESS` cleanly before
            // `ClearUnorderedAccessView*` (avoids D3D12 debug error #538).
            let mut pre = D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                pResource: std::mem::ManuallyDrop::new(Some(host_res.clone())),
                Offset: 0,
                Size: u64::MAX,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: &pre,
                },
            };
            // SAFETY: open `ID3D12GraphicsCommandList7` and live buffer resource.
            unsafe { host.d3d_list_v7().Barrier(&[group]) };
            // SAFETY: `pre.pResource` was only borrowed for the synchronous `Barrier` call.
            unsafe { std::mem::ManuallyDrop::drop(&mut pre.pResource) };
        }
        let d3d = host.d3d_list();
        // SAFETY: open host command list, live resource, shader-visible clear
        // heap bound for `gpu_slot`, non-shader-visible `cpu_slot`.
        unsafe {
            d3d.SetDescriptorHeaps(&[Some(heaps.gpu_heap.clone())]);
            match values {
                ClearUavValues::Uint(v) => {
                    d3d.ClearUnorderedAccessViewUint(gpu_slot, cpu_slot, &host_res, v, rects);
                }
                ClearUavValues::Float(v) => {
                    d3d.ClearUnorderedAccessViewFloat(gpu_slot, cpu_slot, &host_res, v, rects);
                }
            }
        }
        if is_buffer {
            let mut post = D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                pResource: std::mem::ManuallyDrop::new(Some(host_res.clone())),
                Offset: 0,
                Size: u64::MAX,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: &post,
                },
            };
            // SAFETY: open `ID3D12GraphicsCommandList7` and live buffer resource.
            unsafe { host.d3d_list_v7().Barrier(&[group]) };
            // SAFETY: `post.pResource` was only borrowed for the synchronous `Barrier` call.
            unsafe { std::mem::ManuallyDrop::drop(&mut post.pResource) };
        }
        draw.after_foreign(host);
    });
}

/// `ClearUnorderedAccessViewUint(gpu_handle, cpu_handle, resource, values, count, rects)`.
pub(super) extern "system" fn clear_uav_uint(
    this: This,
    gpu_handle: u64,
    cpu_handle: u64,
    resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const RECT,
) {
    // SAFETY: title passes four u32 clear values, or null.
    let Some(values) = (unsafe { values.as_ref() }) else {
        return;
    };
    clear_uav_common(
        this,
        gpu_handle,
        cpu_handle,
        resource,
        ClearUavValues::Uint(values),
        count,
        rects,
    );
}

/// `ClearUnorderedAccessViewFloat(gpu_handle, cpu_handle, resource, values, count, rects)`.
pub(super) extern "system" fn clear_uav_float(
    this: This,
    gpu_handle: u64,
    cpu_handle: u64,
    resource: This,
    values: *const [f32; 4],
    count: u32,
    rects: *const RECT,
) {
    // SAFETY: title passes four f32 clear values, or null.
    let Some(values) = (unsafe { values.as_ref() }) else {
        return;
    };
    clear_uav_common(
        this,
        gpu_handle,
        cpu_handle,
        resource,
        ClearUavValues::Float(values),
        count,
        rects,
    );
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission as buffer copies are (if both
/// are committed then), or on the card ([`copy_on_card`]).
pub(super) extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    let _span = pegasus_tracy::zone_fine!("list: copy memory");
    let Some(host) = host_list(this) else { return };
    if dst == 0 || src == 0 || copy_on_card(host, dst, src, len) {
        return;
    }
    let width = len as usize;
    host.defer(move || {
        let (from, to) = (src as *const u8, dst as *mut u8);
        if crate::texture::committed(from, width) && crate::texture::committed(to, width) {
            // SAFETY: both ranges are committed title memory.
            unsafe { std::ptr::copy(from, to, width) };
        }
    });
}

#[cfg(test)]
mod recording_tests {
    use super::*;
    use crate::host::fake_resource::stand_in;
    use crate::host::pix_test_support::{FakePixCall, mock_host_list};
    use crate::pegasus_coalesce::early_replay_min_cmds;

    fn heavy_draws(host: &HostList, prior: u8) {
        host.coalesce.mark_opened(true);
        host.coalesce.arm_after_reset(prior);
        for _ in 0..early_replay_min_cmds() {
            if !host.coalesce.push_draw_instanced(host, 3, 1, 0, 0) {
                // SAFETY: the fake host is open.
                unsafe { host.d3d_list_direct().DrawInstanced(3, 1, 0, 0) };
            }
        }
    }

    #[test]
    fn d47_review105_in_place_copy_orders_global_and_scoped_waits() {
        for aliased in [true, false] {
            let (mut host, journal) = mock_host_list();
            host.mark_for_title();
            let c = &host.coalesce;
            c.mark_opened(true);
            c.arm_after_reset(2);
            assert!(!c.push_stencil_ref(&host, 11));
            host.direct_set_stencil_ref(11);
            // SAFETY: the fake resources are live for the synchronous calls.
            unsafe {
                record_in_place_copy(
                    &host,
                    &stand_in(0x1000),
                    &stand_in(0x2000),
                    8,
                    20,
                    16,
                    aliased,
                );
            }
            host.close_immediate();
            let ops = journal.ops.lock().unwrap();
            assert!(
                matches!(
                    ops.as_slice(),
                    [
                        FakePixCall::OMSetStencilRef(11),
                        FakePixCall::CopyBufferRegion {
                            dst_offset: 0,
                            src_offset: 8,
                            bytes: 16
                        },
                        FakePixCall::ResourceBarrier { count: 1, .. },
                        FakePixCall::Barrier(1),
                        FakePixCall::CopyBufferRegion {
                            dst_offset: 20,
                            src_offset: 0,
                            bytes: 16
                        },
                        FakePixCall::Close,
                    ]
                ),
                "aliased={aliased} {ops:?}"
            );
            journal.assert_clean();
        }
    }

    #[test]
    fn d47_review105_depth_twin_copy_breaks_graphics_training() {
        use crate::resource::{HostTexture, Twin};
        use std::sync::Arc;

        let depth = Arc::new(HostTexture::mock_for_test(stand_in(0x1000), None));
        let colour = Arc::new(HostTexture::mock_for_test(stand_in(0x2000), None));
        let twin = Arc::new(Twin::mock_for_test(colour));
        for prior in [1, 2] {
            let (mut host, journal) = mock_host_list();
            host.mark_for_title();
            heavy_draws(&host, prior);
            host.twin_in(&depth, &twin, [0, 1, 0, 1, 0, 1]);
            assert_eq!(
                journal.ops.lock().unwrap().last(),
                Some(&FakePixCall::CopyTextureRegion([0; 3]))
            );
            assert_eq!(host.coalesce.finish_title_recording(None), 0);
            journal.assert_clean();
        }
    }

    #[test]
    fn d47_mixed_empty_or_rejected_calls_preserve_training() {
        let (mut host, journal) = mock_host_list();
        host.mark_for_title();
        let title = crate::list::test_list(0, Some(host));
        let this = std::ptr::from_ref(&*title).cast();
        let host = title.host.as_ref().unwrap();
        heavy_draws(host, 1);
        let null = std::ptr::null();
        barrier(this, 0, &ALL_SHADER_WRITES);
        copy_texture_region(this, null, 0, 0, 0, null, std::ptr::null());
        assert!(journal.ops.lock().unwrap().is_empty());
        let _ = host.d3d_list();
        assert_eq!(host.coalesce.finish_title_recording(None), 2);
        journal.assert_clean();
    }

    #[test]
    fn d47_mixed_legacy_barrier_rejects_hot_prefix() {
        let (mut host, journal) = mock_host_list();
        host.mark_for_title();
        let title = crate::list::test_list(0, Some(host));
        let this = std::ptr::from_ref(&*title).cast();
        let host = title.host.as_ref().unwrap();
        heavy_draws(host, 1);
        assert!(host.coalesce.is_stream_capturing());
        barrier(this, 1, &ALL_SHADER_WRITES);
        let ops = journal.ops.lock().unwrap();
        assert_eq!(ops.len(), early_replay_min_cmds() + 1);
        assert!(matches!(
            ops.last(),
            Some(FakePixCall::ResourceBarrier {
                uav_is_global: true,
                ..
            })
        ));
        drop(ops);
        assert_eq!(
            host.coalesce.early_materialized_cmds(),
            early_replay_min_cmds()
        );
        assert_eq!(host.coalesce.finish_title_recording(None), 0);
        journal.assert_clean();
    }

    #[test]
    fn d47_mixed_texture_copy_rejects_captured_and_native_draw_lists() {
        for prior in [1, 2] {
            let (mut host, journal) = mock_host_list();
            host.mark_for_title();
            heavy_draws(&host, prior);
            assert_eq!(host.coalesce.is_stream_capturing(), prior == 1);
            let location = |at| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(stand_in(at))),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                ..Default::default()
            };
            let (dst, src) = (location(0x1000), location(0x2000));
            // SAFETY: open fake list, live stand-ins and no source box.
            unsafe { record_texture_copy(&host, &dst, [3, 5, 7], &src, None) };
            drop(std::mem::ManuallyDrop::into_inner(dst.pResource));
            drop(std::mem::ManuallyDrop::into_inner(src.pResource));
            let ops = journal.ops.lock().unwrap();
            assert_eq!(ops.len(), early_replay_min_cmds() + 1);
            assert_eq!(ops.last(), Some(&FakePixCall::CopyTextureRegion([3, 5, 7])));
            drop(ops);
            assert_eq!(host.coalesce.finish_title_recording(None), 0);
            journal.assert_clean();
        }
    }
}
