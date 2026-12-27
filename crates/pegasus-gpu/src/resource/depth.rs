//! Depth textures the title also asks unordered access for. The console
//! allows both on one texture. A host card with native unordered access to
//! depth (Agility 1.621 `UAVOfDepthStencil`) gets the same for depth formats
//! of one plane without multisampling; every other such texture loses the
//! unordered access on its host copy and gets a colour twin that shaders
//! write instead ([`Twin`]).

use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_STATES, ID3D12Resource,
};

use super::*;

/// The resource flags of a depth target (2) and of unordered access (4).
const DEPTH_FLAG: u32 = 0x2;
const UNORDERED_FLAG: u32 = 0x4;
const DEPTH_AND_UNORDERED: u32 = DEPTH_FLAG | UNORDERED_FLAG;
/// The legacy state twins rest in: unordered access.
const TWIN_REST: u32 = 0x8;

/// Typeless families of the depth formats: of one plane (R32, R16), and
/// with a stencil plane (R32G8X24, R24G8).
const SINGLE_PLANE: [u32; 2] = [39, 53];
const DEPTH_STENCIL: [u32; 2] = [19, 44];
/// The twin formats: R8 typeless for a stencil plane; for a depth plane
/// R16 typeless after the console's 16-bit depth-stencil formats (118 to
/// 120), R32 typeless after the others.
const STENCIL_TWIN: u32 = 60;
const SHORT_DEPTH_TWIN: u32 = 53;
const WIDE_DEPTH_TWIN: u32 = 39;

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
pub(crate) static TWINS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// How many depth planes our pass drew from their twins since the last
/// frame-rate line; and, since the start, how often a depth plane held
/// writes its twin did not have (and so were lost to it).
pub(crate) static PLANES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// How a texture gets the access the title asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DepthAccess {
    /// Not depth and unordered access both: nothing to arrange.
    Plain,
    /// Both on the host copy itself.
    Native,
    /// Depth on the host copy, unordered access through a twin.
    Twin,
}

/// Whether `d` asks for depth and unordered access both (the card is not
/// asked).
pub(super) fn asks_depth_and_unordered(d: &ResourceDesc) -> bool {
    d.flags & DEPTH_AND_UNORDERED == DEPTH_AND_UNORDERED
}

/// How a texture described by `d` gets depth and unordered access.
pub(super) fn depth_access(d: &ResourceDesc) -> DepthAccess {
    if !asks_depth_and_unordered(d) {
        return DepthAccess::Plain;
    }
    let one_plane = SINGLE_PLANE.contains(&family(pc_format(d.format)));
    if d.dimension != BUFFER && d.sample_count <= 1 && one_plane && card_native() {
        DepthAccess::Native
    } else {
        DepthAccess::Twin
    }
}

// Tests: the card's answer for native unordered access to depth, set per
// thread to pin both kinds of card.
#[cfg(test)]
thread_local! {
    pub(super) static CARD_NATIVE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the host card gives depth textures native unordered access.
fn card_native() -> bool {
    #[cfg(test)]
    if let Some(forced) = CARD_NATIVE.with(std::cell::Cell::get) {
        return forced;
    }
    crate::agility12::uav_of_depth_stencil_enabled()
}

/// Whether the title asked for both depth and unordered access for `this`.
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && asks_depth_and_unordered(&resource(this).desc)
}

/// Whether a texture described by `desc` has depth and unordered access on
/// its host copy itself (no colour twin).
pub(crate) fn native_depth_uav_desc(desc: &ResourceDesc) -> bool {
    depth_access(desc) == DepthAccess::Native
}

/// Whether title resource `this` has native unordered access to depth.
pub(crate) fn native_depth_uav(this: This) -> bool {
    !this.is_null() && native_depth_uav_desc(&resource(this).desc)
}

/// Whether title resource `this` is a depth texture with unordered access
/// that shaders reach through a colour twin.
pub(crate) fn uses_depth_twin(this: This) -> bool {
    !this.is_null() && depth_access(&resource(this).desc) == DepthAccess::Twin
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. Shaders write a colour texture of the same size and format
/// family instead, and one is copied into the other where the title's
/// barriers take the depth texture into the unordered access layout and out
/// of it (`crate::barriers`, `HostList::twin_in`, `twin_out`). Its textures
/// are the layer's own: they rest in the unordered access state, and each
/// copy brackets them in its list.
/// A depth texture with a stencil plane gets a twin for each plane (the
/// title's tiled lighting writes each pixel's material class into the depth
/// plane and masks into the stencil plane, then draws each class with the
/// depth test "equal"): the stencil plane's is copied through a buffer, the
/// depth plane's is drawn into the plane by a pass of ours
/// (`HostList::twin_out`). Unordered access views of a multisampled texture
/// stay null.
pub(crate) struct Twin {
    /// What shaders write in place of the depth texture.
    pub(crate) colour: Arc<HostTexture>,
    /// With a stencil plane, `colour` stands for that plane (8 bits a
    /// texel), and this buffer carries copies between the two: no colour
    /// format is in a depth-stencil format's family, but the host copies
    /// between a buffer and a single plane.
    pub(crate) through: Option<ID3D12Resource>,
    /// The stencil plane's mips and slices as laid out in
    /// [`Twin::through`], worked out once when the twin is made.
    pub(crate) through_rows: Box<[D3D12_PLACED_SUBRESOURCE_FOOTPRINT]>,
    /// With a stencil plane, the twin of the depth plane: 16 bits a texel
    /// after the console's 16-bit depth-stencil formats, a 32-bit float
    /// after the others. No host colour format can hold a 24-bit depth
    /// plane's bits, so nothing is copied; a pass of ours draws this twin
    /// into the plane instead.
    pub(crate) plane: Option<Arc<HostTexture>>,
    /// Always-compiled defense-in-depth flag: true only after a shader UAV
    /// actually requested `TwinPart::DepthPlane` (`twin_plane_resource`).
    /// Gates `HostList::twin_out`'s `record_plane_pass` so stencil-only UAVs
    /// can never overwrite live depth with an untouched zeroed `plane` twin.
    pub(crate) plane_uav_used: AtomicBool,
    /// Diagnostics: whether `colour` and `plane` were ever handed out, for
    /// an unordered access view or barrier ([`twin_resource`],
    /// [`twin_plane_resource`]); that is how shaders reach a twin. The
    /// memory line (`census`) counts the twins nobody asked for.
    #[cfg(feature = "diagnostics")]
    pub(super) asked: [std::sync::atomic::AtomicBool; 2],
}

impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, Relaxed);
    }
}

#[cfg(test)]
impl Twin {
    /// Stand-in depth twin for unit tests without a live D3D12 device.
    pub(crate) fn mock_for_test(colour: Arc<HostTexture>) -> Twin {
        TWINS[0].fetch_add(1, Relaxed);
        Twin {
            colour,
            through: None,
            through_rows: Box::new([]),
            plane: None,
            plane_uav_used: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            asked: [AtomicBool::new(false), AtomicBool::new(false)],
        }
    }
}

/// Which of a depth texture's twins: the one unordered access views of
/// the texture (or of its stencil plane) get, or that of its depth plane.
#[derive(Clone, Copy)]
enum TwinPart {
    Colour,
    DepthPlane,
}

/// The texture of `this`'s twin `part`, made with the host copy if it is
/// not there yet; noted as asked for (diagnostics).
fn twin_part<'a>(this: This, part: TwinPart) -> Option<&'a ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let twin = hosted(this, true)?.1?;
    let texture = match part {
        TwinPart::Colour => Some(&twin.colour),
        TwinPart::DepthPlane => twin.plane.as_ref(),
    }?;
    if matches!(part, TwinPart::DepthPlane) {
        twin.plane_uav_used.store(true, Release);
    }
    #[cfg(feature = "diagnostics")]
    twin.asked[part as usize].store(true, Relaxed);
    // SAFETY: the twin lives as long as the host copy, which a depth
    // texture keeps until the title releases it (as in `host_resource`).
    Some(unsafe { &*std::ptr::from_ref(&texture.texture) })
}

/// The twin's texture, for the unordered access views of `this`.
pub(crate) fn twin_resource<'a>(this: This) -> Option<&'a ID3D12Resource> {
    twin_part(this, TwinPart::Colour)
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
pub(crate) fn twin_plane_resource<'a>(this: This) -> Option<&'a ID3D12Resource> {
    twin_part(this, TwinPart::DepthPlane)
}

/// One twin texture of `shape` (a description in the host's layout), in
/// default memory, resting in unordered access: counted with the textures'
/// memory, kept resident and named. `None` (said) if the host refuses it.
fn make_twin_texture(
    host: &crate::host::Host,
    heap: &D3D12_HEAP_PROPERTIES,
    shape: &ResourceDesc,
    part: TwinPart,
) -> Option<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout (as in `host_texture`);
    // the out pointer is ours.
    let answer = unsafe {
        host.device.CreateCommittedResource(
            heap,
            D3D12_HEAP_FLAG_NONE,
            std::ptr::from_ref(shape).cast(),
            D3D12_RESOURCE_STATES(TWIN_REST as i32),
            None,
            &mut made,
        )
    };
    if let Err(refusal) = answer {
        match part {
            TwinPart::Colour => {
                tracing::warn!(error = %refusal, desc = ?shape, "no colour twin for a depth texture");
            }
            TwinPart::DepthPlane => {
                tracing::warn!(error = %refusal, desc = ?shape, "no twin for a depth plane");
            }
        }
    }
    let twin = made?;
    crate::hostmem::committed(crate::hostmem::HostPool::Textures, heap, &twin);
    crate::residency::set_resource(&host.device, &twin, crate::residency::Rank::Critical);
    let label = match part {
        TwinPart::Colour => "depth twin",
        TwinPart::DepthPlane => "depth plane twin",
    };
    crate::host::name(&twin, || {
        format!("{label} {}x{} f{}", shape.width, shape.height, shape.format)
    });
    Some(twin)
}

/// The buffer a stencil plane and its twin are copied through, and the
/// plane's subresources as laid out in it: as big as the plane's mips and
/// slices laid out for a copy (they follow the depth plane's in the
/// texture's subresources).
fn stencil_buffer(
    host: &crate::host::Host,
    depth: &ID3D12Resource,
) -> Option<(ID3D12Resource, Box<[D3D12_PLACED_SUBRESOURCE_FOOTPRINT]>)> {
    // SAFETY: a live texture.
    let described = unsafe { depth.GetDesc() };
    let per_plane = u32::from(described.MipLevels) * u32::from(described.DepthOrArraySize);
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); per_plane as usize];
    let mut total = 0;
    // SAFETY: a plain query; `footprints` has room for `per_plane` entries
    // and `total` is ours.
    unsafe {
        host.device.GetCopyableFootprints(
            &described,
            per_plane,
            per_plane,
            0,
            Some(footprints.as_mut_ptr()),
            None,
            None,
            Some(&mut total),
        );
    }
    let buffer = host.uav_buffer(crate::hostmem::HostPool::Textures, total)?;
    Some((buffer, footprints.into_boxed_slice()))
}

/// The twin for a texture described by `desc` whose host copy is `depth`,
/// if the title asks for depth and unordered access both, the card has no
/// native access to depth for it, and the host can copy between the two:
/// the same size, mips and slices in the depth format's typeless family
/// (R16 for 16-bit depth, R32 for 32-bit), or R8 for the stencil plane of a
/// format that has one, with unordered access only. A format with a
/// stencil plane gets a twin for its depth plane too ([`Twin::plane`]).
/// Without a twin such views stay null.
pub(super) fn twin_texture(desc: &ResourceDesc, depth: &ID3D12Resource) -> Option<Arc<Twin>> {
    if desc.dimension == BUFFER {
        return None;
    }
    match depth_access(desc) {
        DepthAccess::Plain => return None,
        DepthAccess::Native => {
            crate::agility12::record_native_depth_uav();
            return None;
        }
        DepthAccess::Twin => {}
    }
    let left_without = || {
        TWINS[1].fetch_add(1, Relaxed);
        None
    };
    let depth_family = family(pc_format(desc.format));
    let with_stencil = DEPTH_STENCIL.contains(&depth_family);
    if desc.sample_count > 1 || !(with_stencil || SINGLE_PLANE.contains(&depth_family)) {
        return left_without();
    }
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut shape = *desc;
    shape.alignment = 0;
    shape.layout = 0;
    shape.flags = UNORDERED_FLAG;
    shape.format = if with_stencil {
        STENCIL_TWIN
    } else {
        depth_family
    };
    let Some(colour) = make_twin_texture(host, &heap, &shape, TwinPart::Colour) else {
        return left_without();
    };
    crate::host::note_texture("depth twin", &colour);
    let mut through = None;
    let mut stencil_rows = Box::default();
    let mut plane = None;
    if with_stencil {
        let Some((buffer, rows)) = stencil_buffer(host, depth) else {
            return left_without();
        };
        (through, stencil_rows) = (Some(buffer), rows);
        let short = (118..=120).contains(&desc.format);
        shape.format = if short {
            SHORT_DEPTH_TWIN
        } else {
            WIDE_DEPTH_TWIN
        };
        plane = make_twin_texture(host, &heap, &shape, TwinPart::DepthPlane)
            .map(|texture| Arc::new(HostTexture::own(texture, TWIN_REST)));
    }
    TWINS[0].fetch_add(1, Relaxed);
    Some(Arc::new(Twin {
        colour: Arc::new(HostTexture::own(colour, TWIN_REST)),
        through,
        through_rows: stencil_rows,
        plane,
        plane_uav_used: AtomicBool::new(false),
        #[cfg(feature = "diagnostics")]
        asked: [const { std::sync::atomic::AtomicBool::new(false) }; 2],
    }))
}
