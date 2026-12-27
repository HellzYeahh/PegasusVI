//! Host textures: the description the host makes a title texture's copy
//! with, the making itself (committed, in the alias pool's heap, or in the
//! texture heap for textures the title placed), and what a host texture
//! keeps about itself while it lives ([`HostTexture`]).

use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_LAYOUT, D3D12_FEATURE_DATA_FORMAT_INFO, D3D12_FEATURE_FORMAT_INFO,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_MIP_REGION,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_STATES, ID3D12Device, ID3D12Device10, ID3D12Heap,
    ID3D12ProtectedResourceSession, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::*;
use crate::formatviews::{self, Metric};
use crate::poolheap;

/// Resource flags: render target, depth, unordered access, no shader
/// access; the first four are all a host description keeps.
const TARGET: u32 = 0x1;
const DEPTH: u32 = 0x2;
const UNORDERED: u32 = 0x4;
const NO_SHADER_ACCESS: u32 = 0x8;
const HOST_FLAGS: u32 = TARGET | DEPTH | UNORDERED | NO_SHADER_ACCESS;
/// What the host GPU writes: a target, depth or unordered access.
#[cfg(feature = "diagnostics")]
const GPU_WRITTEN: u32 = TARGET | DEPTH | UNORDERED;

/// How many host textures live (the title's copies and the layer's own)
/// and their bytes on the card, for the memory line.
pub(crate) static HOST_TEXTURES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What a [`HostTexture`] has been told since it was made.
const FED: u8 = 1;
const CAST_VIEWED: u8 = 2;
#[cfg(feature = "diagnostics")]
const LIST_WROTE: u8 = 4;
const POOLED: u8 = 8;

/// A texture on the host card: a title texture's copy, or one of the
/// layer's own (a depth texture's twin, a loaded handle's texture). The
/// title's barriers speak of console states, which are looser than the
/// host's, so transitions start from what this records. A list holds the
/// textures it uses until it is reset, because the title may release a
/// resource whose commands are recorded but not submitted yet: console
/// memory outlives its object, and a host texture has to outlive the
/// lists that use it.
pub(crate) struct HostTexture {
    pub(crate) texture: ID3D12Resource,
    /// Per subresource, the host layout the title's barriers had reached
    /// at the end of the lists submitted so far. Lists apply their barriers
    /// here as they are submitted (`HostList::layouts_submitted`, under the
    /// submission lock), and what the layer records on the texture itself
    /// at a submission starts from here (`crate::barriers::bracket`).
    layouts: Mutex<Layouts>,
    /// Mip levels, array layers (1 for a volume) and planes.
    extent: [u32; 3],
    /// What the card gives it, in bytes.
    pub(super) bytes: u64,
    /// The resource flags it was made with. A description cannot change,
    /// so the lists and [`HostTexture::title_written`] read this instead
    /// of calling `GetDesc` each time.
    made_flags: u32,
    /// Whether the title fills it from its memory (`fills`), for the
    /// memory line (`census`).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) filled: bool,
    /// [`FED`]: a title event (`crate::texevents`, or the video write-back)
    /// has uploaded its contents since it was made. [`CAST_VIEWED`]: a view
    /// in a format of [`HostTexture::castable`] was made of it (`cast_at`);
    /// counted while it lives. With diagnostics, `LIST_WROTE`: a list put
    /// it in a write state since the last upload at a lock of a texture the
    /// host writes (`crate::texevents` `lock_written`, set by
    /// `HostList::uses`).
    told: Notes,
    /// Formats from outside its family that it can be viewed in
    /// (`crate::formatviews`); views in those are made of this texture
    /// itself (`crate::descriptor::host` `fits`). Usually none.
    pub(super) castable: Box<[u32]>,
    /// The legacy state a texture of the layer's own sits in between uses.
    /// The title's barriers never reach such a texture, so a list that
    /// needs it in another state moves it there and back before closing
    /// (`HostList::own_use`) and every list can count on finding it here.
    /// Used by a depth texture's twins (unordered access) and by the
    /// texture behind a loaded handle (`crate::mips`, see
    /// [`HostTexture::at_handle`]): there it is the state the handle's
    /// upload drains leave, good for the views' reads and for copies out.
    /// `None` for a title texture's copy.
    resting: Option<u32>,
}

/// Where a host texture's subresources stand ([`HostTexture::barrier_ranges`]).
enum Layouts {
    /// All of them in one layout.
    All(u32),
    /// Each its own, indexed mip first, then layer, then plane; used once
    /// the title's barriers split them.
    Each(Vec<u32>),
}

impl Layouts {
    /// As barrier ranges: the whole texture, or each subresource by index.
    fn ranges(&self) -> Vec<([u32; 6], u32)> {
        match self {
            Layouts::All(layout) => vec![(crate::barriers::WHOLE, *layout)],
            Layouts::Each(each) => each
                .iter()
                .zip(0u32..)
                .map(|(&layout, at)| ([at, 0, 0, 0, 0, 0], layout))
                .collect(),
        }
    }

    /// The subresources `range` (a barrier's: all of them when its count of
    /// mips is 0 and its first is `u32::MAX`; one by index when that count
    /// is 0; else mips, slices and planes as first and count each) of a
    /// texture of `extent` are in `layout` now.
    fn set(&mut self, extent: [u32; 3], range: [u32; 6], layout: u32) {
        let [mips, slices, planes] = extent;
        let [
            first_mip,
            mip_count,
            first_slice,
            slice_count,
            first_plane,
            plane_count,
        ] = range;
        if mip_count == 0 && first_mip == u32::MAX {
            *self = Layouts::All(layout);
            return;
        }
        if let Layouts::All(before) = *self {
            if before == layout {
                return;
            }
            *self = Layouts::Each(vec![before; (mips * slices * planes) as usize]);
        }
        let Layouts::Each(each) = self else {
            return;
        };
        if mip_count == 0 {
            if let Some(one) = each.get_mut(first_mip as usize) {
                *one = layout;
            }
        } else {
            let per_plane = mips * slices;
            for plane in first_plane..(first_plane + plane_count).min(planes) {
                for slice in first_slice..(first_slice + slice_count).min(slices) {
                    for mip in first_mip..(first_mip + mip_count).min(mips) {
                        each[(plane * per_plane + slice * mips + mip) as usize] = layout;
                    }
                }
            }
        }
        if each.iter().all(|&l| l == layout) {
            *self = Layouts::All(layout);
        }
    }
}

impl HostTexture {
    /// Wraps a texture made on the host, all of it in host layout
    /// `layout`, and counts it.
    pub(super) fn new(texture: ID3D12Resource, layout: u32) -> HostTexture {
        // SAFETY: asking a live resource for its description.
        let made_as = unsafe { texture.GetDesc() };
        let bytes = host_bytes(made_as);
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        let extent = shape_of(&texture, &made_as);
        HostTexture {
            texture,
            layouts: Mutex::new(Layouts::All(layout)),
            extent,
            bytes,
            made_flags: made_as.Flags.0 as u32,
            filled: false,
            told: Notes::none(),
            castable: Box::default(),
            resting: None,
        }
    }

    /// One of the layer's own textures, sitting in legacy state `rest`
    /// between uses.
    pub(super) fn own(texture: ID3D12Resource, rest: u32) -> HostTexture {
        let mut layer_owned = HostTexture::new(texture, crate::barriers::LAYOUT_COMMON);
        layer_owned.resting = Some(rest);
        layer_owned
    }

    /// The texture behind a loaded handle (`crate::mips`), standing as the
    /// copy of the resource object the title made at that handle; it sits
    /// in `rest` between uses. Its card bytes are already counted with the
    /// handle's texture (`crate::texevents`), so none are counted here.
    pub(super) fn at_handle(texture: ID3D12Resource, rest: u32) -> HostTexture {
        let mut behind_handle = HostTexture::own(texture, rest);
        HOST_TEXTURES[1].fetch_sub(behind_handle.bytes, Relaxed);
        behind_handle.bytes = 0;
        behind_handle
    }

    /// A title texture's copy, made in host layout `layout` (`hosted`):
    /// whether the title fills it, whether it was placed in the alias pool
    /// (`crate::poolheap`), and the formats it can be viewed in (counted while
    /// it lives).
    pub(super) fn of_title(
        made: ID3D12Resource,
        layout: u32,
        filled: bool,
        pooled: bool,
        viewable_as: Box<[u32]>,
    ) -> HostTexture {
        let mut title_copy = HostTexture::new(made, layout);
        title_copy.filled = filled;
        if pooled {
            title_copy.told.set(POOLED);
        }
        if !viewable_as.is_empty() {
            for (counter, amount) in [
                (Metric::Created, 1),
                (Metric::Alive, 1),
                (Metric::AliveBytes, title_copy.bytes),
            ] {
                formatviews::add(counter, amount);
            }
            title_copy.castable = viewable_as;
        }
        title_copy
    }

    /// For a texture of the layer's own, the state it sits in between uses.
    pub(crate) fn resting_state(&self) -> Option<u32> {
        self.resting
    }

    /// Where each subresource stands after the lists submitted so far, as
    /// barrier ranges: one for the whole texture, or one per subresource
    /// index.
    pub(crate) fn barrier_ranges(&self) -> Vec<([u32; 6], u32)> {
        self.layouts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ranges()
    }

    /// A title barrier in a list that has now been submitted puts the
    /// subresources of `range` into `host_layout`.
    pub(crate) fn stated(&self, range: [u32; 6], host_layout: u32) {
        let mut standing = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        standing.set(self.extent, range, host_layout);
    }

    /// Mip levels, array layers and planes.
    pub(crate) fn extent(&self) -> [u32; 3] {
        self.extent
    }

    /// The formats from outside its family it can be viewed in.
    pub(crate) fn cast_formats(&self) -> &[u32] {
        &self.castable
    }

    /// Notes that a view in one of those formats was made; counted the
    /// first time only.
    pub(crate) fn cast_view_made(&self) {
        if !self.told.set(CAST_VIEWED) {
            formatviews::add(Metric::AliveViewed, 1);
        }
    }

    /// The resource flags it was made with.
    pub(crate) fn bind_flags(&self) -> u32 {
        self.made_flags
    }

    /// Whether the title, not the host GPU, writes its contents: made with
    /// no target, depth or unordered access flag (the question
    /// `crate::texture::title_written` puts to the texture itself).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn title_fills(&self) -> bool {
        self.made_flags & GPU_WRITTEN == 0
    }

    /// Whether the host texture was placed in the shared alias pool heap
    /// (`crate::poolheap`), where distinct `ID3D12Resource`s may alias the same memory.
    #[inline]
    pub(crate) fn pool_placed(&self) -> bool {
        self.told.has(POOLED)
    }

    /// Whether the title's events upload its contents.
    pub(crate) fn event_fed(&self) -> bool {
        self.told.has(FED)
    }

    /// From now on the title's events upload its contents; returns whether
    /// that was already so.
    pub(crate) fn start_feeding(&self) -> bool {
        self.told.set(FED)
    }

    /// Diagnostics: a list puts it in a write state.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn list_wrote(&self) {
        self.told.set(LIST_WROTE);
    }

    /// Diagnostics: whether a list put it in a write state since this was
    /// last asked; asking forgets it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn take_list_wrote(&self) -> bool {
        self.told.unset(LIST_WROTE)
    }

    /// Stand-in texture for unit tests without a live D3D12 device.
    #[cfg(test)]
    pub(crate) fn mock_for_test(texture: ID3D12Resource, resting: Option<u32>) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HostTexture {
            texture,
            layouts: Mutex::new(Layouts::All(crate::barriers::LAYOUT_COMMON)),
            extent: [1, 1, 1],
            bytes: 0,
            made_flags: 0,
            filled: false,
            told: Notes::none(),
            castable: Box::default(),
            resting,
        }
    }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.castable.is_empty() {
            return;
        }
        formatviews::sub(Metric::Alive, 1);
        formatviews::sub(Metric::AliveBytes, self.bytes);
        if self.told.has(CAST_VIEWED) {
            formatviews::sub(Metric::AliveViewed, 1);
        }
    }
}

/// What the card allocates, in bytes, for a texture made as `made_as`; 0
/// without a host device.
fn host_bytes(made_as: D3D12_RESOURCE_DESC) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: asking a live device about a description.
    unsafe { host.device.GetResourceAllocationInfo(0, &[made_as]) }.SizeInBytes
}

/// Mip levels, array layers (1 for a volume) and planes of `texture`, made
/// as `made_as`. The planes come from the texture's device; 1 if it cannot
/// tell.
fn shape_of(texture: &ID3D12Resource, made_as: &D3D12_RESOURCE_DESC) -> [u32; 3] {
    let mut planes = D3D12_FEATURE_DATA_FORMAT_INFO {
        Format: made_as.Format,
        PlaneCount: 1,
    };
    let mut owner: Option<ID3D12Device> = None;
    // SAFETY: two queries: the device that made the texture, and the plane
    // count of a format, written into a structure of the size passed.
    unsafe {
        if texture.GetDevice(&mut owner).is_ok()
            && let Some(device) = &owner
            && device
                .CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_INFO,
                    (&raw mut planes).cast(),
                    size_of_val(&planes) as u32,
                )
                .is_err()
        {
            planes.PlaneCount = 1;
        }
    }
    let layers = match made_as.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 1,
        _ => u32::from(made_as.DepthOrArraySize),
    };
    [
        u32::from(made_as.MipLevels).max(1),
        layers.max(1),
        u32::from(planes.PlaneCount).max(1),
    ]
}

/// Whether the title texture `this` has a copy in a stand-in format
/// ([`target_format`]), whose texels are laid out unlike the title's.
/// Asking makes the copy.
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let title_format = pc_format(resource(this).desc.format);
    let stand_in = target_format(title_format);
    stand_in != title_format
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|copy| unsafe { copy.GetDesc() }.Format.0 as u32 == stand_in)
}

/// The description the host makes the copy of a title texture described by
/// `asked` with ([`host_texture`]). The console's layout and alignment go;
/// of the flags only the four the host knows stay. A depth texture the
/// title also asks unordered access for keeps it only on a card with
/// native unordered access to depth (`depth`), where its format is the
/// typeless family; elsewhere it loses it (its twin has it), and a depth
/// format shaders may read is made typeless. Targets and unordered access
/// take the stand-in format, and sRGB unordered access the plain family.
pub(super) fn host_desc(asked: &ResourceDesc) -> ResourceDesc {
    let native = native_depth_uav_desc(asked);
    let mut flags = asked.flags & HOST_FLAGS;
    if flags & DEPTH != 0 && !native {
        flags &= !UNORDERED;
    }
    let mut format = pc_format(asked.format);
    if flags & (TARGET | UNORDERED) != 0 {
        format = target_format(format);
    }
    if native {
        format = family(format);
    } else if flags & NO_SHADER_ACCESS == 0
        && let Some(&(_, readable)) = DEPTH_FORMATS.iter().find(|&&(depth, _)| depth == format)
    {
        format = readable;
    }
    let srgb = SRGB.iter().any(|&(with_srgb, _)| with_srgb == format);
    if flags & UNORDERED != 0 && srgb {
        format = family(format);
    }
    ResourceDesc {
        alignment: 0,
        layout: 0,
        flags,
        format,
        ..*asked
    }
}

/// A description in the host's layout as the windows crate's type.
pub(super) fn as_host(d: &ResourceDesc) -> D3D12_RESOURCE_DESC {
    // SAFETY: the description is laid out as `D3D12_RESOURCE_DESC` (checked
    // size, same fields).
    unsafe { std::ptr::from_ref(d).cast::<D3D12_RESOURCE_DESC>().read() }
}

/// What making a title texture's copy through `ID3D12Device10` needs: the
/// description, the layout and clear value it starts with, and its place
/// in the alias pool's heap if it has one.
struct Recipe<'a> {
    device: &'a ID3D12Device10,
    made_as: &'a ResourceDesc,
    with_region: D3D12_RESOURCE_DESC1,
    layout: u32,
    clear: Option<[u32; 5]>,
    in_pool: Option<(ID3D12Heap, u64)>,
}

impl Recipe<'_> {
    /// One try at the texture, viewable in `formats_asked`: in the alias
    /// pool's heap if it has a place there and the heap takes it
    /// (`pooled`), committed otherwise.
    fn make(
        &self,
        formats_asked: &[u32],
        pooled: &mut bool,
    ) -> windows::core::Result<Option<ID3D12Resource>> {
        let listed: Vec<DXGI_FORMAT> = formats_asked
            .iter()
            .map(|&number| DXGI_FORMAT(number as i32))
            .collect();
        let listed = (!listed.is_empty()).then_some(listed.as_slice());
        let clear = self
            .clear
            .as_ref()
            .map(|value| std::ptr::from_ref(value).cast());
        let layout = D3D12_BARRIER_LAYOUT(self.layout as i32);
        if let Some((heap, at_offset)) = &self.in_pool {
            let _zone = pegasus_tracy::zone!("host texture: CreatePlacedResource2");
            let mut placed: Option<ID3D12Resource> = None;
            // SAFETY: what the committed creation below passes, plus a live
            // heap and an offset its layout gave.
            let answer = unsafe {
                self.device.CreatePlacedResource2(
                    heap,
                    *at_offset,
                    &self.with_region,
                    layout,
                    clear,
                    listed,
                    &mut placed,
                )
            };
            let pool_took_it = match (&answer, &placed) {
                (Ok(()), Some(texture)) => poolheap::hold(texture, heap),
                _ => false,
            };
            if pool_took_it {
                *pooled = true;
                return Ok(placed);
            }
            // (A texture the heap did not hold is released after the word
            // below, at the end of this block.)
            poolheap::count_placement_failure();
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    error = ?answer.err(),
                    desc = ?self.made_as,
                    offset = at_offset,
                    "the alias pool's heap did not take a texture of the pool, so it was committed instead \
                     (said once; each one counted)"
                );
            });
        }
        let _zone = pegasus_tracy::zone!("host texture: CreateCommittedResource3");
        let mut committed: Option<ID3D12Resource> = None;
        // SAFETY: the description is in the host's layout, the clear value
        // too (its format first, then colour or depth and stencil), the
        // list of formats as long as given, and the out pointer is ours.
        unsafe {
            self.device.CreateCommittedResource3(
                &DEFAULT_MEMORY,
                D3D12_HEAP_FLAG_NONE,
                &self.with_region,
                layout,
                clear,
                None::<&ID3D12ProtectedResourceSession>,
                listed,
                &mut committed,
            )
        }
        .map(|()| committed)
    }
}

/// The host's default memory, where host textures are committed.
const DEFAULT_MEMORY: D3D12_HEAP_PROPERTIES = D3D12_HEAP_PROPERTIES {
    Type: D3D12_HEAP_TYPE_DEFAULT,
    // SAFETY: the remaining fields are plain numbers, 0 meaning the default.
    ..unsafe { std::mem::zeroed::<D3D12_HEAP_PROPERTIES>() }
};

/// Makes the host copy of a title texture described by `desc` ([`host_desc`]
/// gives the host's description) and returns it with the formats from
/// outside its family it can be viewed in (`formatviews::casts_for`).
/// `title_casts` is the title's own castable list; `None` means a texture made
/// for views the title placed in memory, which is never castable.
///
/// A title texture's copy is made through `ID3D12Device10` in host layout
/// `state` (the layout its barriers name, `crate::barriers`), castable
/// where the host allows it; if the host refuses the castable texture it
/// is made again without the list. A texture for placed views is the
/// layer's own and is placed in the texture heap in legacy state `state`.
/// `at` is the address of the title's object at an address (0 if none): if
/// that lies in the alias pool, the copy goes into the pool's heap, where
/// copies of overlapping objects share memory (`crate::poolheap`); every
/// other copy is committed.
pub(super) fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title_casts: Option<&[u32]>,
    at: usize,
) -> Option<(ID3D12Resource, Box<[u32]>, bool)> {
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let made_as = host_desc(desc);
    if desc.flags & (DEPTH | UNORDERED) == DEPTH | UNORDERED {
        DEPTH_UNORDERED[0].fetch_add(1, Relaxed);
    }
    // How `crate::host::note_texture` files it: a title texture object's
    // copy, or a texture for views the title placed in its own memory.
    let kind_noted = if title_casts.is_some() {
        "texture"
    } else {
        "placed texture"
    };
    let label = |made: &ID3D12Resource, castable: bool| {
        crate::host::name(made, || {
            let castable = if castable { " castable" } else { "" };
            format!(
                "texture {}x{} f{} flags {:#x}{castable}",
                made_as.width, made_as.height, made_as.format, made_as.flags
            )
        });
    };
    // For views the title placed ([`placed_host_texture`]): a slice of the
    // long-lived texture heap (`crate::texheap`). The title's streaming
    // would otherwise commit thousands of textures a second.
    let Some(listed_by_title) = title_casts else {
        let _zone = pegasus_tracy::zone!("host texture: placed in a heap");
        let legal = crate::host::legal_for(made_as.flags, crate::host::texture_state(state));
        let in_heap = crate::texheap::texture(
            host,
            std::ptr::from_ref(&made_as).cast(),
            D3D12_RESOURCE_STATES(legal as i32),
        )?;
        label(&in_heap, false);
        crate::host::note_texture(kind_noted, &in_heap);
        return Some((in_heap, Box::new([]), false));
    };
    // The clear value, whose first word is a format, in the host's format.
    let clear = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value (5 words).
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if made_as.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let device10 = host.device10()?;
    let mut viewable_as = formatviews::casts_for(
        made_as.format,
        made_as.flags,
        made_as.sample_count,
        listed_by_title,
    );
    // (The host is asked whether it casts only when there is a list.)
    if !viewable_as.is_empty() && formatviews::casting().is_none() {
        formatviews::add(Metric::NoCap, 1);
        viewable_as.clear();
    }
    let host_plain = as_host(&made_as);
    let recipe = Recipe {
        device: device10,
        made_as: &made_as,
        with_region: D3D12_RESOURCE_DESC1 {
            Dimension: host_plain.Dimension,
            Alignment: host_plain.Alignment,
            Width: host_plain.Width,
            Height: host_plain.Height,
            DepthOrArraySize: host_plain.DepthOrArraySize,
            MipLevels: host_plain.MipLevels,
            Format: host_plain.Format,
            SampleDesc: host_plain.SampleDesc,
            Layout: host_plain.Layout,
            Flags: host_plain.Flags,
            SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
        },
        layout: state,
        clear,
        in_pool: if at == 0 {
            None
        } else {
            poolheap::texture(at, &host_plain)
        },
    };
    let mut pooled = false;
    let mut answer = recipe.make(&viewable_as, &mut pooled);
    if !viewable_as.is_empty() && !matches!(answer, Ok(Some(_))) {
        formatviews::add(Metric::Failed, 1);
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                error = ?answer.as_ref().err(),
                desc = ?made_as,
                casts = ?viewable_as,
                "format views: a castable texture was refused, so it was made without its list and its views in \
                 other formats are copied into (said once; each one counted)"
            );
        });
        viewable_as.clear();
        answer = recipe.make(&viewable_as, &mut pooled);
    }
    let made = match answer {
        Ok(Some(made)) => made,
        refused => {
            tracing::warn!(error = ?refused.err(), desc = ?made_as, layout = state, "no host texture");
            return None;
        }
    };
    // The pool's heap is counted as a whole, so a texture in it is not.
    if !pooled {
        crate::hostmem::committed(crate::hostmem::HostPool::Textures, &DEFAULT_MEMORY, &made);
        if let Some(priority) = crate::residency::for_committed_texture(made_as.flags) {
            crate::residency::set_resource(&host.device, &made, priority);
        }
    }
    label(&made, !viewable_as.is_empty());
    crate::host::note_texture(kind_noted, &made);
    Some((made, viewable_as.into_boxed_slice(), pooled))
}

/// A set of yes-or-no marks, each a bit, read and set without a lock.
pub(super) struct Notes(std::sync::atomic::AtomicU8);

impl Notes {
    pub(super) const fn none() -> Notes {
        Notes(std::sync::atomic::AtomicU8::new(0))
    }

    /// Whether `mark` is set.
    pub(super) fn has(&self, mark: u8) -> bool {
        self.0.load(Relaxed) & mark != 0
    }

    /// Sets `mark`; whether it was set before.
    pub(super) fn set(&self, mark: u8) -> bool {
        self.0.fetch_or(mark, Relaxed) & mark != 0
    }

    /// Clears `mark`; whether it was set before.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) fn unset(&self, mark: u8) -> bool {
        self.0.fetch_and(!mark, Relaxed) & mark != 0
    }
}
