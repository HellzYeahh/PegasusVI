//! Texture views: whether the host can make the view the title asks for,
//! in which format, of which texture.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::View;
use super::bufview::warn_once;
use super::classify::{BUFFER, object_is_buffer, placed_at, plain};
use crate::formatviews::{self, Metric};
use crate::host::host;
use crate::resource::ViaCopy;

/// Whether the levels and slices a view names are ones `texture` has.
/// `dwords` holds the view description laid out as the host lays it out;
/// `first` is the dword where its per-dimension union starts (4 for a
/// shader view, 2 for an unordered one).
/// The console takes a view of a level its texture lacks; the host makes a
/// view of memory that is not the texture's, and a shader using it stops
/// the card (under vkd3d-proton an MMU fault and a submission that never
/// ends; breadcrumbs named a dispatch of CS_MinMaxDilate5x5 with seven
/// unordered views of two 128x512 textures).
pub(crate) fn in_texture(
    texture: &ID3D12Resource,
    dwords: &[u32; 10],
    first: usize,
    unordered: bool,
) -> bool {
    // SAFETY: a live resource.
    let shape = unsafe { texture.GetDesc() };
    let levels = u32::from(shape.MipLevels).max(1);
    let layers = u32::from(shape.DepthOrArraySize).max(1);
    // `count` of `total` from `start` (u32::MAX: all the rest).
    let fits = |start: u32, count: u32, total: u32| {
        start < total && (count == u32::MAX || (count != 0 && count <= total - start))
    };
    let field = |k: usize| dwords[first + k];
    let ok = match (unordered, dwords[1]) {
        // Unordered 1D and 2D: one level.
        (true, 2 | 4) => field(0) < levels,
        // Their arrays: the level and the slices.
        (true, 3 | 5) => field(0) < levels && fits(field(1), field(2), layers),
        // 3D: the level and the depth slices of that level.
        (true, 8) => {
            field(0) < levels && fits(field(1), field(2), (layers >> field(0).min(31)).max(1))
        }
        // Shader 1D, 2D, 3D and cube views: the levels.
        (false, 2 | 4 | 8 | 9) => fits(field(0), field(1), levels),
        // 1D and 2D arrays: the levels and the slices.
        (false, 3 | 5) => fits(field(0), field(1), levels) && fits(field(2), field(3), layers),
        _ => true,
    };
    if !ok {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            tracing::warn!(
                unordered,
                dwords = ?dwords,
                width = shape.Width,
                height = shape.Height,
                depth_or_array = shape.DepthOrArraySize,
                mips = shape.MipLevels,
                format = shape.Format.0,
                "texture view: names a level or slice its host texture lacks, made null"
            );
        }
    }
    ok
}

/// A view description as ten dwords (zeros past a smaller one).
pub(crate) fn view_words<T>(raw: &T) -> [u32; 10] {
    let mut out = [0u32; 10];
    let bytes = size_of::<T>().min(size_of_val(&out));
    // SAFETY: at most 40 bytes of plain data into the 40 bytes of `out`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (raw as *const T).cast::<u8>(),
            out.as_mut_ptr().cast::<u8>(),
            bytes,
        )
    };
    out
}

/// Whether the host can make a shader (or unordered) view of `texture` in
/// `format` (none: the texture's own), adjusting the format where the host
/// needs another. The console allows any view; the host refuses (and
/// removes the device for) views the resource does not permit, of typed
/// depth, and in another format than a typed resource's. A view in a format
/// the texture was made castable to (`castable`, `crate::formatviews`)
/// keeps it; a view of a typed texture in another format of its family
/// takes the texture's.
/// Known gap: that substitution drops the conversion (an sRGB view of a
/// UNORM texture reads raw values). Making such textures castable would fix
/// it if colours look off; the format views' line counts each such pair.
pub(super) fn fits(
    texture: &ID3D12Resource,
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
    castable: &[u32],
) -> bool {
    use crate::resource::family;
    // SAFETY: a live resource.
    let shape = unsafe { texture.GetDesc() };
    let native = shape.Format.0 as u32;
    let permitted = match unordered {
        true => shape.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0,
        false => shape.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0,
    };
    let typed_depth = crate::resource::DEPTH_FORMATS
        .iter()
        .any(|&(depth, _)| depth == native);
    if typed_depth || !permitted {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        warn_once!(
            unordered,
            format = native,
            flags = shape.Flags.0,
            "texture view: not permitted for its texture on the host, not made"
        );
        return false;
    }
    // Families list their typeless member first.
    let native_typeless = family(native) == native && family(native + 1) == native;
    // Unordered views do not store sRGB: the linear format instead.
    if unordered && let Some(asked) = format.as_deref_mut() {
        let linear = crate::resource::SRGB
            .iter()
            .find(|&&(srgb, _)| srgb == asked.0 as u32);
        if let Some(&(_, linear)) = linear {
            asked.0 = linear as i32;
        }
    }
    let asked = format.as_deref().map_or(0, |f| f.0 as u32);
    if asked == 0 {
        return !native_typeless && stores(native, unordered);
    }
    if asked != native {
        if castable.contains(&asked) {
            return stores(asked, unordered);
        }
        // The title's view of a render target in a format the host will not
        // create: view the stand-in format its host copy was made with.
        if crate::resource::target_format(asked) == native {
            if let Some(slot) = format {
                *slot = shape.Format;
            }
            return stores(native, unordered);
        }
    }
    if family(asked) != family(native) {
        formatviews::add(Metric::OtherFamily, 1);
        warn_once!(
            view = asked,
            texture = native,
            "texture view: of another format family than its texture, not made"
        );
        return false;
    }
    match format {
        Some(slot) if !native_typeless => {
            #[cfg(feature = "diagnostics")]
            if asked != native {
                formatviews::same_family(native, asked);
            }
            *slot = shape.Format;
            stores(native, unordered)
        }
        _ => stores(asked, unordered),
    }
}

/// Whether the host has typed unordered views in `code`, asked once per
/// format.
fn typed_store(code: u32) -> bool {
    static ANSWERS: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let mut answers = ANSWERS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(&(_, answer)) = answers.iter().find(|(asked, _)| *asked == code) {
        return answer;
    }
    let mut query = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(code as i32),
        ..Default::default()
    };
    let answer = host().is_some_and(|host| {
        // SAFETY: a query into a structure of the size given.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                std::ptr::addr_of_mut!(query).cast(),
                size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
            )
        };
        asked.is_ok() && query.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
    });
    answers.push((code, answer));
    answer
}

/// Whether a view in format `code` can be made: any shader view can; an
/// unordered one needs typed stores to the format, without which the host
/// removes the device (NVIDIA and B5G5R5A1_UNORM: DXGI_ERROR_INVALID_CALL).
/// Such a view is made null instead and its writes are dropped.
fn stores(code: u32, unordered: bool) -> bool {
    let ok = !unordered || typed_store(code);
    if !ok {
        warn_once!(
            format = code,
            "unordered texture view: the host cannot store its format, its writes are dropped"
        );
    }
    ok
}

/// The title's unordered view of a depth texture as a view of its colour
/// twin `twin` ([`crate::resource::Twin`]): the same level and slices, in
/// the colour format of the twin's family for a depth or typeless format
/// (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the bits are the
/// same). With no description: level 0 of every slice.
///
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; a view of the depth
/// plane gets `None` from it. The depth plane has a twin of its own, viewed
/// as a depth texture's without stencil: a view in the format of the depth
/// plane of a depth-stencil format (21, 46) takes the twin's colour format
/// too.
pub(super) fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let shape = unsafe { twin.GetDesc() };
    let mut uav = match desc {
        Some(given) => *given,
        None if shape.DepthOrArraySize > 1 => {
            let mut every = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                ..Default::default()
            };
            every.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(shape.DepthOrArraySize),
                ..Default::default()
            };
            every
        }
        None => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        },
    };
    const R8_TYPELESS: i32 = 60;
    const R8_UINT: i32 = 62;
    if shape.Format.0 == R8_TYPELESS {
        // A stencil plane's twin: the title's view is of that plane if it
        // names plane 1 or a stencil view format (22, 47). The twin has one
        // plane, so the plane is taken out of the view.
        // SAFETY: the members the dimensions name.
        let plane = unsafe {
            match uav.ViewDimension {
                D3D12_UAV_DIMENSION_TEXTURE2D => {
                    std::mem::take(&mut uav.Anonymous.Texture2D.PlaneSlice)
                }
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                    std::mem::take(&mut uav.Anonymous.Texture2DArray.PlaneSlice)
                }
                _ => 0,
            }
        };
        if plane != 1 && uav.Format.0 != 22 && uav.Format.0 != 47 {
            return None;
        }
        uav.Format.0 = R8_UINT;
        return Some(uav);
    }
    // No format, the typeless and depth formats of the twin's family (R16:
    // 0, 53, 55; R32: 0, 39, 40), and those of a depth-stencil format's
    // depth plane (19 to 21, 44 to 46), for the twin of such a plane.
    let depth_plane = |f: i32| matches!(f, 19..=21 | 44..=46);
    let asked = uav.Format.0;
    let colour = match shape.Format.0 {
        53 if matches!(asked, 0 | 53 | 55) || depth_plane(asked) => Some(56),
        39 if matches!(asked, 0 | 39 | 40) || depth_plane(asked) => Some(41),
        _ => None,
    };
    uav.Format.0 = colour.unwrap_or(asked);
    Some(uav)
}

/// Resolves a shader view the title placed over texture memory it manages
/// itself. Normally that becomes a view of the resource created for that
/// memory (created on first use). If the view's format differs and the
/// memory belongs to a texture the host writes, and the pair table allows
/// the cast (`crate::formatviews`), it becomes a view of that texture.
pub(crate) fn placed_texture(asked: &View) -> Option<View> {
    placed_texture_with(asked, false)
}

/// [`placed_texture`]; `counted`: for the making of a slot, which is
/// counted.
pub(super) fn placed_texture_with(asked: &View, counted: bool) -> Option<View> {
    let View::Placed(false, desc, words) = asked else {
        return None;
    };
    // Textures the registry tracks never share memory with a texture the
    // host writes (`crate::texevents::takes`), so none of them can be a cast.
    if desc[0] == BUFFER || crate::texevents::takes(asked) {
        return None;
    }
    let at = placed_at(words);
    let described = Some(plain(words));
    // The view's format, else the resource description's.
    let format = match words[0] {
        0 => desc[8],
        named => named,
    };
    match crate::resource::cast_view_at(at, desc, format) {
        Some(Ok((target, host_copy))) => {
            if counted {
                formatviews::add(Metric::Views, 1);
                host_copy.cast_view_made();
            }
            return Some(View::Shader(target as usize, described));
        }
        Some(Err(why)) if counted => {
            let left = match why {
                ViaCopy::ShapeDiffers => Metric::LeftShape,
                ViaCopy::NoCast => Metric::LeftNotCastable,
            };
            formatviews::add(left, 1);
        }
        _ => {}
    }
    crate::resource::texture_at(at, desc).map(|made| View::Shader(made as usize, described))
}

/// What a use of a texture view finds it to be (`crate::draw`'s
/// `readable`): the view a placed one stands for, and that view's texture
/// on the host. A staged view of a texture keeps this from its making
/// (`super::super::stage`'s `Kept`), so that a use does only what belongs to
/// its list. Keeping it is sound because:
/// - whether a placed view resolves, casts or aliases, and whether the
///   title's events track it, depend only on what lives at the view's
///   address (a texture the host writes, a texture object); every change
///   there is reported (`crate::resource`'s `object_changed`) and remakes
///   the staged views of that address (`super::super::stage::changed`);
/// - the host copy, and its twin, exist before the staged view's host view
///   is built on them and last until the title releases the
///   texture, which ends the views of it (`super::super::stage::forgot`;
///   the textures made for placed views are kept for the run).
pub(crate) struct TextureInUse {
    /// For a title-placed view, the view it resolves to: the texture
    /// created for its memory or cast over it ([`placed_texture`]). `None`
    /// for any other view.
    pub(crate) resolved_view: Option<View>,
    /// The host-side objects behind the (resolved) view.
    pub(crate) host_objects: TextureHostObjects,
}

/// The host objects a use of a texture view relies on ([`TextureInUse`]).
#[derive(Default)]
pub(crate) struct TextureHostObjects {
    /// A view the title placed in another format, standing for a view of
    /// the texture the host writes there (`crate::formatviews`).
    pub(crate) other_format: bool,
    /// Host copy of the texture, if one exists.
    pub(crate) host_copy: Option<std::sync::Arc<crate::resource::HostTexture>>,
    /// Of an unordered view of a depth texture: its colour twin, which
    /// receives the writes (`crate::resource::Twin`).
    pub(crate) colour_twin: Option<std::sync::Arc<crate::resource::Twin>>,
    /// For a shader view of a texture created for a placed view: the host-
    /// written texture sharing that memory, whose texels the view really
    /// shows (`crate::resource::alias_of`).
    pub(crate) shares_with: Option<usize>,
}

impl TextureHostObjects {
    /// The host objects behind `resolved`, a view after [`placed_texture`]
    /// had its say (`from_placed` when that function produced it). Looked up
    /// the way a real use does, so a missing host copy is created here. All
    /// empty for anything but a shader or unordered view.
    pub(crate) fn of(resolved: &View, from_placed: bool) -> Self {
        let object = |handle: &usize| *handle as crate::object::This;
        match resolved {
            View::Shader(handle, _) => Self {
                other_format: from_placed && !crate::resource::made_for_views(object(handle)),
                host_copy: crate::resource::host_side(object(handle)).map(|(copy, _)| copy),
                shares_with: crate::resource::alias_of(object(handle))
                    .map(|written| written as usize),
                ..Self::default()
            },
            View::Unordered(handle, ..) => match crate::resource::host_side(object(handle)) {
                Some((copy, twin)) => Self {
                    host_copy: Some(copy),
                    colour_twin: twin,
                    ..Self::default()
                },
                None => Self::default(),
            },
            _ => Self::default(),
        }
    }

    /// True when both describe the very same host objects.
    #[cfg(feature = "diagnostics")]
    fn same(&self, other: &Self) -> bool {
        use std::sync::Arc;
        fn same_arc<T>(mine: Option<&Arc<T>>, theirs: Option<&Arc<T>>) -> bool {
            match (mine, theirs) {
                (Some(x), Some(y)) => Arc::ptr_eq(x, y),
                (x, y) => x.is_none() && y.is_none(),
            }
        }
        other.other_format == self.other_format
            && other.shares_with == self.shares_with
            && same_arc(self.host_copy.as_ref(), other.host_copy.as_ref())
            && same_arc(self.colour_twin.as_ref(), other.colour_twin.as_ref())
    }
}

/// What a use of `asked` finds it to be ([`TextureInUse`]), asked as a use
/// asks, when it is a view of a texture: a shader or unordered view of one,
/// or a view the title placed in a texture's memory. None for views of
/// buffers and of nothing.
pub(crate) fn texture_use(asked: &View) -> Option<TextureInUse> {
    let placed = placed_texture(asked);
    let target = placed.as_ref().unwrap_or(asked);
    let of_texture = match target {
        View::Shader(object, _) | View::Unordered(object, ..) => {
            *object != 0 && !object_is_buffer(*object)
        }
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        _ => false,
    };
    if !of_texture {
        return None;
    }
    let side = TextureHostObjects::of(target, placed.is_some());
    Some(TextureInUse {
        host_objects: side,
        resolved_view: placed,
    })
}

/// Diagnostics builds: at every use of a staged view's kept
/// [`TextureInUse`], it is compared with what a use finds now
/// ([`texture_use`]); differences are counted (`super::drawstat`) and the
/// first few said. What a use finds now is asked as a use asks: the host
/// copy of a texture the kept one does not name is made if it is not yet,
/// as the use would have made it.
#[cfg(feature = "diagnostics")]
pub(crate) mod kept_texture_check {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::super::drawstat;
    use super::{TextureInUse, View};

    /// Checks `kept`, what a staged view of `staged` remembered, against a
    /// fresh lookup.
    pub(crate) fn compare(staged: &View, kept: &TextureInUse) {
        drawstat::add(drawstat::KEPT_TEXTURE_CHECKS, 1);
        let now = super::texture_use(staged);
        if now.as_ref().is_some_and(|now| {
            now.resolved_view == kept.resolved_view && now.host_objects.same(&kept.host_objects)
        }) {
            return;
        }
        drawstat::add(drawstat::KEPT_TEXTURE_MISMATCHES, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) >= 16 {
            return;
        }
        let words = |found: Option<&TextureInUse>| {
            found.map_or_else(
                || "no texture".to_owned(),
                |found| {
                    let side = &found.host_objects;
                    format!(
                        "resolved {:?}; cast: {}; host copy at {:?}; has twin: {}; aliases {:x?}",
                        found.resolved_view,
                        side.other_format,
                        side.host_copy.as_ref().map(std::sync::Arc::as_ptr),
                        side.colour_twin.is_some(),
                        side.shares_with,
                    )
                },
            )
        };
        tracing::warn!(
            view = ?staged,
            "bind path check: a staged view kept another texture than a use finds now: kept {}, now {} (the first 16 \
             are said)",
            words(Some(kept)),
            words(now.as_ref()),
        );
    }
}
