//! The host descriptor a title's view becomes.

use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::*;

use super::View;
use super::bufview::{
    buffer_copy, buffer_extent, buffer_srv, buffer_uav, constant_bytes, elements_inside,
    is_typeless, srv_desc, uav_desc, warn_once,
};
use super::classify::{BUFFER, plain};
use super::texview::{fits, in_texture, placed_texture_with, twin_uav, view_words};
use crate::host::host;
#[cfg(feature = "diagnostics")]
use crate::nullviews as nv;
use crate::texevents::{FirstNeed, NoTexture, RegistryTexture};

/// The host resource a slot made by [`make`] shows, if any.
pub(in super::super) type Kept = Option<ID3D12Resource>;

/// What making a slot gives: the resource it keeps alive, and how many
/// bytes a raw buffer view starts ahead of the title's view (0 otherwise).
pub(super) type MadeView = (Kept, u32);

/// A slot made for a registry texture: what it keeps, and the registry's
/// entry the view was made from.
type EventView = (Kept, Arc<RegistryTexture>);

/// [`MadeView`] for a slot that keeps `resource` alive and has no lead.
fn showing(resource: &ID3D12Resource) -> Option<MadeView> {
    Some((Some(resource.clone()), 0))
}

/// Makes the host descriptor for `view` at `slot`. Gives the host resource
/// it shows and, for a raw buffer view, the bytes by which it begins before
/// the title's view (`super::bufview::raw_window`; 0 for any other view),
/// which the slot's entry in its heap's table of shifts must hold
/// ([`super::HostHeap::set_shift`]); `None` if the host cannot make it.
pub(in super::super) fn make(view: &View, slot: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<MadeView> {
    let device = &host()?.device;
    // A sampler keeps nothing alive and never leads.
    let sampler_made: MadeView = (None, 0);
    match view {
        &View::Constant(address, bytes) => constants(device, address, bytes, slot),
        View::Shader(handle, words) => object_read(device, *handle, words.as_ref(), slot),
        View::Unordered(handle, _, words) => object_write(device, *handle, words.as_ref(), slot),
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's sampler layout.
            let desc: D3D12_SAMPLER_DESC =
                unsafe { words.as_ptr().cast::<D3D12_SAMPLER_DESC>().read_unaligned() };
            // SAFETY: a slot of one of our sampler heaps.
            unsafe { device.CreateSampler(&desc, slot) };
            Some(sampler_made)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: as above.
            unsafe { device.CreateSampler(&desc, slot) };
            Some(sampler_made)
        }
        View::Placed(unordered, resource, words) => placed(view, *unordered, resource, words, slot),
    }
}

/// A constant view of title memory: on its host copy, which must place it
/// on 256 bytes.
fn constants(
    device: &ID3D12Device,
    address: u64,
    bytes: u32,
    slot: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<MadeView> {
    let copy = crate::shadow::find(address, u64::from(bytes))?;
    let location = copy.gpu(address);
    if location % 256 != 0 {
        warn_once!(
            address = format_args!("{address:#x}"),
            "constant view: off 256 bytes in its host copy, not made"
        );
        return None;
    }
    let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        BufferLocation: location,
        SizeInBytes: constant_bytes(bytes),
    };
    // SAFETY: a slot of one of our heaps; the range lies in the host copy.
    unsafe { device.CreateConstantBufferView(Some(&desc), slot) };
    crate::shows::wrote(slot, Some(&copy.buffer), "as a constant view");
    showing(&copy.buffer)
}

/// A shader view of a resource object: its host texture, or its buffer's
/// memory on the host copy.
fn object_read(
    device: &ID3D12Device,
    id: usize,
    words: Option<&[u32; 10]>,
    slot: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<MadeView> {
    let this = id as crate::object::This;
    let Some(copy) = crate::resource::host_copy(this) else {
        let (data, len) = crate::resource::buffer_bytes(this)?;
        return buffer_srv(data as u64, len, srv_desc(words?), slot);
    };
    let texture = &copy.texture;
    #[cfg(feature = "diagnostics")]
    depth_stencil_seen(id, texture, words);
    let mut desc = words.map(srv_desc);
    if !fits(
        texture,
        desc.as_mut().map(|d| &mut d.Format),
        false,
        copy.cast_formats(),
    ) {
        return None;
    }
    if desc
        .as_ref()
        .is_some_and(|d| !in_texture(texture, &view_words(d), 4, false))
    {
        return None;
    }
    // SAFETY: a live texture and a slot of one of our heaps.
    unsafe { device.CreateShaderResourceView(texture, desc.as_ref().map(|d| d as *const _), slot) };
    crate::shows::wrote(slot, Some(texture), "as a shader view of an object");
    showing(texture)
}

/// Diagnostics: the title's views of textures with a stencil plane, as it
/// describes them (format, dimension, component mapping, a pad, then first
/// level, levels, plane), each distinct one once. They say how its shaders
/// read the stencil plane (the lighting takes each pixel's material class
/// and its "inside a room" bit from it).
#[cfg(feature = "diagnostics")]
fn depth_stencil_seen(handle: usize, texture: &ID3D12Resource, words: Option<&[u32; 10]>) {
    // SAFETY: a live resource.
    let format = unsafe { texture.GetDesc() }.Format.0;
    if !matches!(format, 19..=22 | 44..=47) {
        return;
    }
    type Seen = Vec<(i32, Option<[u32; 10]>)>;
    static SEEN: std::sync::Mutex<Seen> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let entry = (format, words.copied());
    if seen.len() >= 64 || seen.contains(&entry) {
        return;
    }
    seen.push(entry);
    tracing::debug!(
        resource = ?(handle as crate::object::This),
        texture_format = format,
        desc = ?words,
        "depth-stencil texture read through a shader view"
    );
}

/// An unordered view of a resource object: of its host texture, or of the
/// colour twin that stands for a depth texture's unordered access; or its
/// buffer's memory on the host copy.
fn object_write(
    device: &ID3D12Device,
    id: usize,
    words: Option<&[u32; 10]>,
    slot: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<MadeView> {
    let this = id as crate::object::This;
    let Some(own) = crate::resource::host_resource(this) else {
        let (data, len) = crate::resource::buffer_bytes(this)?;
        return buffer_uav(data as u64, len, uav_desc(words?), slot);
    };
    // The first such views of depth textures are logged as the title
    // describes them (format, dimension, then level, slices and plane):
    // they say which planes shaders write, and as what.
    if crate::resource::depth_and_unordered(this) {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
            tracing::debug!(resource = ?this, view = ?words, "unordered texture view: of a depth texture");
        }
    }
    let mut desc = words.map(uav_desc);
    // The host gives a depth texture no unordered access: its colour twin
    // takes it, or for a view of the depth plane of a texture with stencil,
    // that plane's own twin.
    fn twinned<'a>(
        twin: Option<&'a ID3D12Resource>,
        desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    ) -> Option<(&'a ID3D12Resource, D3D12_UNORDERED_ACCESS_VIEW_DESC)> {
        let twin = twin?;
        Some((twin, twin_uav(twin, desc)?))
    }
    let target = match twinned(crate::resource::twin_resource(this), desc.as_ref())
        .or_else(|| twinned(crate::resource::twin_plane_resource(this), desc.as_ref()))
    {
        Some((twin, as_twin)) => {
            desc = Some(as_twin);
            twin
        }
        None => {
            if crate::resource::native_depth_uav(this)
                && let Some(as_colour) = twin_uav(own, desc.as_ref())
            {
                desc = Some(as_colour);
            }
            own
        }
    };
    if !fits(target, desc.as_mut().map(|d| &mut d.Format), true, &[]) {
        return None;
    }
    if desc
        .as_ref()
        .is_some_and(|d| !in_texture(target, &view_words(d), 2, true))
    {
        return None;
    }
    // SAFETY: a live texture and a slot of one of our heaps.
    unsafe {
        device.CreateUnorderedAccessView(
            target,
            None::<&ID3D12Resource>,
            desc.as_ref().map(|d| d as *const _),
            slot,
        )
    };
    crate::shows::wrote(slot, Some(target), "as an unordered view of an object");
    showing(target)
}

/// A view the title placed over memory: of the registry's texture there
/// (`crate::texevents`), of the texture object made for or cast over that
/// memory, or of buffer memory on its host copy.
fn placed(
    asked: &View,
    unordered: bool,
    resource: &[u32; 14],
    words: &[u32; 16],
    slot: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<MadeView> {
    if crate::texevents::takes(asked) {
        return event_view(asked, slot).map(|(shown, _)| (shown, 0));
    }
    if let Some(stands_for) = placed_texture_with(asked, true) {
        let remade = make(&stands_for, slot);
        #[cfg(feature = "diagnostics")]
        if remade.is_none()
            && let View::Shader(handle, _) = stands_for
        {
            let host_side = crate::resource::host_resource(handle as crate::object::This);
            nv::made(if host_side.is_some() {
                nv::OLD_REFUSED
            } else {
                nv::OLD_NO_HOST
            });
        }
        return remade;
    }
    let of_buffer = resource[0] == BUFFER;
    #[cfg(feature = "diagnostics")]
    if !unordered && !of_buffer {
        nv::made(nv::OLD_NO_RESOURCE);
    }
    if !of_buffer {
        // Known gap: the layer does not mirror unordered access to textures
        // the title placed in its own memory. The fix would be to back them
        // with a resource, the way shader views of such textures get one
        // once a dispatch writes them.
        warn_once!(
            dimension = resource[0],
            "unordered texture view: of a texture the title placed, not mirrored, not made"
        );
        return None;
    }
    // The resource description's width, trimmed to the buffer it pads.
    let (address, len) = buffer_extent(asked)?;
    let described = plain(words);
    match unordered {
        true => buffer_uav(address, len, uav_desc(&described), slot),
        false => buffer_srv(address, len, srv_desc(&described), slot),
    }
}

/// A view of a placed texture the registry (`crate::texevents`) tracks: of
/// the texture its entry holds, with the view's levels renumbered to the
/// ones that texture has, together with the entry. `None`, which leaves a
/// null view, when no entry matches the view's description at its address
/// or the host refuses the view.
fn event_view(asked: &View, slot: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<EventView> {
    make_event_found(slot, crate::texevents::lookup(asked))
}

/// [`event_view`] from an answer the registry already gave: a fresh
/// `crate::texevents` `lookup`, or, when a title slot is being made, the
/// one `crate::texevents::hold` based its judgement on.
pub(super) fn make_event_found(
    slot: D3D12_CPU_DESCRIPTOR_HANDLE,
    found: Result<(Arc<RegistryTexture>, [u32; 10]), NoTexture>,
) -> Option<EventView> {
    let device = &host()?.device;
    let (hosted, described) = found
        .map_err(|_miss| {
            #[cfg(feature = "diagnostics")]
            nv::made(match _miss {
                NoTexture::NothingThere => nv::NULL_NO_RECORD,
                NoTexture::Other => nv::OTHER_DESC,
                NoTexture::AddressZero => nv::NO_MEMORY,
                NoTexture::HandleUnfilled => nv::CREATION,
            });
        })
        .ok()?;
    // The texture is created here if neither the texture thread nor a drain
    // has needed it yet; there is none if the host was out of memory.
    let refused = || {
        #[cfg(feature = "diagnostics")]
        nv::made(nv::REFUSED);
    };
    let Some(texture) = hosted.texture(FirstNeed::SlotMaking) else {
        refused();
        return None;
    };
    let mut desc = srv_desc(&described);
    if !fits(texture, Some(&mut desc.Format), false, &[])
        || !in_texture(texture, &view_words(&desc), 4, false)
    {
        refused();
        return None;
    }
    #[cfg(feature = "diagnostics")]
    nv::made(if hosted.has_drained() {
        0
    } else {
        nv::NOT_FILLED
    });
    // SAFETY: a live texture and a slot of one of our heaps.
    unsafe { device.CreateShaderResourceView(texture, Some(&desc), slot) };
    crate::shows::wrote(slot, Some(texture), "as a view of a placed texture");
    let kept = Some(texture.clone());
    Some((kept, hosted))
}

/// Resolved host target for `ClearUnorderedAccessViewUint` / `ClearUnorderedAccessViewFloat`.
pub(crate) enum ClearUavTarget {
    /// Host texture resource and its title object pointer for state tracking.
    Texture {
        title_resource: crate::object::This,
        host_resource: ID3D12Resource,
    },
    /// Host shadow buffer copy and title byte range `[address, address + len)`.
    Buffer {
        copy: crate::shadow::Found,
        address: u64,
        len: u64,
    },
}

/// Builds a D3D12-valid clearable UAV in both a non-shader-visible (`cpu_slot`)
/// and a shader-visible (`gpu_cpu_slot`) descriptor heap for
/// `ClearUnorderedAccessViewUint` / `ClearUnorderedAccessViewFloat`.
///
/// Raw (`R32_TYPELESS`) and structured (`StructureByteStride > 0`) buffer UAVs
/// are recast cleanly to typed `R32_UINT` / `R32_FLOAT` because PC D3D12
/// forbids clearing raw or structured UAVs directly.
pub(crate) fn make_clear_uav(
    view: Option<&View>,
    resource: crate::object::This,
    as_float: bool,
    cpu_slot: D3D12_CPU_DESCRIPTOR_HANDLE,
    gpu_cpu_slot: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<ClearUavTarget> {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT};

    let device = &host()?.device;
    let placed_resolved = view.and_then(|v| placed_texture_with(v, true));
    let shown = placed_resolved.as_ref().or(view);

    let (title_res, tex_words) = match shown {
        Some(View::Unordered(id, _, words)) => (*id as crate::object::This, words.as_ref()),
        _ => (resource, None),
    };

    if let Some(own) = crate::resource::host_resource(title_res) {
        let mut desc = tex_words.map(uav_desc);
        fn twinned<'a>(
            twin: Option<&'a ID3D12Resource>,
            desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
        ) -> Option<(&'a ID3D12Resource, D3D12_UNORDERED_ACCESS_VIEW_DESC)> {
            let twin = twin?;
            Some((twin, twin_uav(twin, desc)?))
        }
        let target = match twinned(crate::resource::twin_resource(title_res), desc.as_ref())
            .or_else(|| {
                twinned(
                    crate::resource::twin_plane_resource(title_res),
                    desc.as_ref(),
                )
            }) {
            Some((twin, as_twin)) => {
                desc = Some(as_twin);
                twin
            }
            None => {
                if crate::resource::native_depth_uav(title_res)
                    && let Some(as_colour) = twin_uav(own, desc.as_ref())
                {
                    desc = Some(as_colour);
                }
                own
            }
        };
        if !fits(target, desc.as_mut().map(|d| &mut d.Format), true, &[]) {
            return None;
        }
        if desc
            .as_ref()
            .is_some_and(|d| !in_texture(target, &view_words(d), 2, true))
        {
            return None;
        }
        let effective_fmt = match &desc {
            Some(d) => d.Format.0 as u32,
            // SAFETY: `target` is a live host texture.
            None => unsafe { target.GetDesc() }.Format.0 as u32,
        };
        if effective_fmt != 0 && is_typeless(effective_fmt) {
            return None;
        }
        let desc_ptr = desc.as_ref().map(|d| d as *const _);
        // SAFETY: live texture and valid slots in dedicated clear heaps.
        unsafe {
            device.CreateUnorderedAccessView(target, None::<&ID3D12Resource>, desc_ptr, cpu_slot);
            device.CreateUnorderedAccessView(
                target,
                None::<&ID3D12Resource>,
                desc_ptr,
                gpu_cpu_slot,
            );
        }
        return Some(ClearUavTarget::Texture {
            title_resource: title_res,
            host_resource: target.clone(),
        });
    }

    let (copy, from, range_bytes, raw_desc) = if let Some(v) = shown
        && let Some((copy, from, len)) = buffer_copy(v)
    {
        let desc = match v {
            View::Unordered(_, _, Some(w)) => Some(uav_desc(w)),
            View::Placed(true, _, w) => Some(uav_desc(&plain(w))),
            _ => None,
        };
        (copy, from, len, desc)
    } else if let Some((ptr, size)) = crate::resource::buffer_bytes(resource) {
        let copy = crate::shadow::found(ptr as u64, size)?;
        (copy, ptr as u64, size, None)
    } else {
        return None;
    };

    if copy.host_shape().1.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        return None;
    }

    let width = copy.host_shape().0;
    let offset = copy.offset(from);
    let mut typed_desc = None;
    if let Some(mut d) = raw_desc
        && d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER
    {
        // SAFETY: `ViewDimension` is `D3D12_UAV_DIMENSION_BUFFER`.
        let buf = unsafe { d.Anonymous.Buffer };
        let fmt_code = d.Format.0 as u32;
        let is_raw = buf.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        if !is_raw
            && buf.StructureByteStride == 0
            && fmt_code != 0
            && !is_typeless(fmt_code)
            && let Some((elem_bytes, 1)) = crate::resource::element(fmt_code)
            && elem_bytes != 0
            && offset.is_multiple_of(elem_bytes)
        {
            let first = offset / elem_bytes;
            let count = elements_inside(first, buf.NumElements, elem_bytes, width);
            let end = first
                .checked_add(u64::from(count))
                .and_then(|e| e.checked_mul(elem_bytes));
            if count > 0 && end.is_some_and(|b| b <= width) {
                d.Anonymous.Buffer = D3D12_BUFFER_UAV {
                    FirstElement: first,
                    NumElements: count,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                };
                typed_desc = Some(d);
            }
        }
    }

    let clear_desc = match typed_desc {
        Some(d) => d,
        None => {
            if !offset.is_multiple_of(4) || range_bytes < 4 {
                return None;
            }
            let first = offset / 4;
            let req = u32::try_from(range_bytes / 4).unwrap_or(u32::MAX);
            let count = elements_inside(first, req, 4, width);
            let end = first
                .checked_add(u64::from(count))
                .and_then(|e| e.checked_mul(4));
            if count == 0 || !end.is_some_and(|b| b <= width) {
                return None;
            }
            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: if as_float {
                    DXGI_FORMAT_R32_FLOAT
                } else {
                    DXGI_FORMAT_R32_UINT
                },
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: first,
                        NumElements: count,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                    },
                },
            }
        }
    };

    // SAFETY: live shadow buffer and valid slots in dedicated clear heaps.
    unsafe {
        device.CreateUnorderedAccessView(
            &copy.buffer,
            None::<&ID3D12Resource>,
            Some(&clear_desc),
            cpu_slot,
        );
        device.CreateUnorderedAccessView(
            &copy.buffer,
            None::<&ID3D12Resource>,
            Some(&clear_desc),
            gpu_cpu_slot,
        );
    }
    Some(ClearUavTarget::Buffer {
        copy,
        address: from,
        len: range_bytes,
    })
}
