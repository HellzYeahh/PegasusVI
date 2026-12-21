//! What the title's descriptions say about sizes: element sizes and format
//! families, a texture's console layout, the bytes and alignment a resource
//! takes, where its subresources go in an upload buffer, and the device
//! methods that answer those questions.

use pegasus_formats::texture;

use crate::object::{Iid, This, guid};

/// The interfaces every device child answers for besides its own:
/// `ID3D12Pageable`, `ID3D12DeviceChild`, `ID3D12Object`.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee_58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905d_b94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fe_c28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];

/// `ID3D12Heap` first, then the pageable ones.
pub(super) const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b_2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// `ID3D12Resource` first, then the pageable ones.
pub(super) const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x6964_42be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The smallest placement alignment, and that of multisampled resources.
pub(super) const KIB_64: u64 = 0x1_0000;
pub(super) const MIB_4: u64 = 0x40_0000;

/// `D3D12_RESOURCE_DIMENSION_BUFFER` and `_TEXTURE3D`.
pub(super) const BUFFER: u32 = 1;
pub(super) const TEXTURE_3D: u32 = 4;

/// `D3D12_HEAP_PROPERTIES`: type, CPU page property, memory pool, creation
/// and visible node masks.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    pub(super) kind: u32,
    pub(super) cpu_pages: u32,
    pub(super) pool: u32,
    pub(super) creation_nodes: u32,
    pub(super) visible_nodes: u32,
}

/// `D3D12_HEAP_DESC`: bytes, properties, alignment, flags.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    pub(super) size: u64,
    pub(super) properties: HeapProperties,
    pub(super) alignment: u64,
    pub(super) flags: u32,
}

/// `D3D12_RESOURCE_DESC`, field for field.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    pub(super) dimension: u32,
    pub(super) alignment: u64,
    pub(super) width: u64,
    pub(super) height: u32,
    pub(super) depth_or_array_size: u16,
    pub(super) mip_levels: u16,
    pub(super) format: u32,
    pub(super) sample_count: u32,
    pub(super) sample_quality: u32,
    pub(super) layout: u32,
    pub(super) flags: u32,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO`: bytes and alignment.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    pub(super) size: u64,
    pub(super) alignment: u64,
}

const _: () = assert!(
    size_of::<HeapProperties>() == 20
        && size_of::<HeapDesc>() == 48
        && size_of::<ResourceDesc>() == 56
);

/// Diagnostics: a description in brief, as (width, height, depth or
/// slices, levels, format).
#[cfg(feature = "diagnostics")]
pub(crate) type Brief = (u64, u32, u32, u32, u32);

impl ResourceDesc {
    // What other modules read of a description.
    /// Diagnostics: the description in brief.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief(&self) -> Brief {
        let (wide, tall, layers, levels) = (
            self.width,
            self.height,
            self.depth_or_array_size,
            self.mip_levels,
        );
        (wide, tall, layers.into(), levels.into(), self.format)
    }

    /// Diagnostics: [`ResourceDesc::brief`] of a description given as the
    /// title's 14 words.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief_of(raw: &[u32; 14]) -> Brief {
        // SAFETY: the 14 words are the description's 56 bytes.
        let described: ResourceDesc = unsafe { std::ptr::read_unaligned(raw.as_ptr().cast()) };
        described.brief()
    }

    /// Its bind flags: 1 render target, 2 depth, 4 unordered access.
    pub(crate) fn bind_flags(&self) -> u32 {
        let ResourceDesc { flags: bind, .. } = *self;
        bind
    }

    /// Samples per texel as the title asked.
    pub(crate) fn sample_count(&self) -> u32 {
        let ResourceDesc {
            sample_count: per_texel,
            ..
        } = *self;
        per_texel
    }
}

/// Element sizes by DXGI format number: the inclusive range of formats, the
/// bytes of one element, and the texels an element spans across (4 for the
/// block-compressed formats). The console adds 116 and 117 (10-bit float
/// colour), 118 to 120 (16-bit depth with 8-bit stencil in two planes, 3
/// bytes a texel), 189 (signed 10-bit colour), 190 (two 4-bit channels)
/// and 191 (24/8 colour). Formats of 1 bit and video formats have none.
const ELEMENTS: [(u32, u32, u64, u64); 21] = [
    (1, 4, 16, 1),
    (5, 8, 12, 1),
    (9, 22, 8, 1),
    (23, 47, 4, 1),
    (48, 59, 2, 1),
    (60, 65, 1, 1),
    (67, 67, 4, 1),
    (68, 69, 2, 1),
    (70, 72, 8, 4),
    (73, 78, 16, 4),
    (79, 81, 8, 4),
    (82, 84, 16, 4),
    (85, 86, 2, 1),
    (87, 93, 4, 1),
    (94, 99, 16, 4),
    (115, 115, 2, 1),
    (116, 117, 4, 1),
    (118, 120, 3, 1),
    (189, 189, 4, 1),
    (190, 190, 1, 1),
    (191, 191, 4, 1),
];

/// Bytes per element of `format` and the texels one element spans across.
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    ELEMENTS
        .iter()
        .find(|e| e.0 <= format && format <= e.1)
        .map(|e| (e.2, e.3))
}

/// The families of typed formats as (typeless first member, last member).
/// The sRGB BGRA formats 91 and 93 belong to 90 and 92, which 87 and 88
/// (their typed linear forms) join too.
const FAMILIES: [(u32, u32); 22] = [
    (1, 4),
    (5, 8),
    (9, 14),
    (15, 18),
    (19, 22),
    (23, 25),
    (27, 32),
    (33, 38),
    (39, 43),
    (44, 47),
    (48, 52),
    (53, 59),
    (60, 65),
    (70, 72),
    (73, 75),
    (76, 78),
    (79, 81),
    (82, 84),
    (90, 91),
    (92, 93),
    (94, 96),
    (97, 99),
];

/// The typeless format heading the family of `format` (itself without one).
pub(crate) fn family(format: u32) -> u32 {
    let member = match format {
        87 => 90,
        88 => 92,
        other => other,
    };
    FAMILIES
        .iter()
        .find(|f| f.0 <= member && member <= f.1)
        .map_or(member, |f| f.0)
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// Depth formats and their typeless families: depth textures that shaders
/// read are made typeless on the host, which allows views of typeless depth
/// resources only.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// A format as the host has it. The console's 16-bit depth with stencil and
/// its typeless views (118 to 120) have no PC format; the 24-bit ones
/// (45 to 47) stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    if (118..=120).contains(&format) {
        format - 73
    } else {
        format
    }
}

/// The formats the console's GPU renders to and writes as unordered access
/// that a host may refuse for either use, with what stands in for each.
/// B5G5R5A1 (86) and B4G4R4A4 (115): the title has full-screen targets in
/// both, and a host that refused them (NVIDIA) refused the whole texture, so
/// every pass that wrote one drew nothing. 8-bit RGBA (28) holds the same
/// channels in the same order, every 4-bit level exact and every 5-bit level
/// within 1/510. R9G9B9E5 (67): the title's FidelityFX path writes its
/// output in it (one run: the host refused it and the upscaler had nothing
/// to write). 16-bit float RGBA (10) holds every value of it exactly (nine
/// bits of mantissa, 2^-24 to 65408).
const STAND_INS: [(u32, u32); 3] = [(0x56, 0x1c), (0x73, 0x1c), (0x43, 0x0a)];

/// Whether the host refuses to render to `format` or write it as unordered
/// access. Asked once per stand-in format; before the host exists, nothing
/// counts as refused (and that answer is kept).
fn host_refuses(asked_format: u32) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_FORMAT_SUPPORT,
        D3D12_FORMAT_SUPPORT1_RENDER_TARGET, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let Some(gpu) = crate::host::host() else {
        return false;
    };
    let mut asked = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(asked_format as i32),
        ..Default::default()
    };
    // SAFETY: a query that writes into `asked`, which is ours and as big as
    // the size we pass.
    let answer = unsafe {
        gpu.device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            std::ptr::from_mut(&mut asked).cast(),
            size_of_val(&asked) as u32,
        )
    };
    let wanted =
        D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
    answer.is_err() || asked.Support1.0 & wanted != wanted
}

#[cfg(test)]
thread_local! {
    pub(super) static STAND_IN_REFUSED_OVERRIDE: std::cell::Cell<Option<[bool; 3]>> =
        const { std::cell::Cell::new(None) };
}

/// The format of a texture the host renders to or writes as unordered
/// access for the title's `format`: the format itself, or what stands in for
/// it where the host refuses it ([`STAND_INS`]). The title's pipelines and
/// views of such targets name the stand-in too ([`view_format`] and the host
/// view checks). Copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped (`stands_in`); convert them if a
/// pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
    let Some(slot) = STAND_INS.iter().position(|s| s.0 == format) else {
        return format;
    };
    #[cfg(test)]
    if let Some(forced) = STAND_IN_REFUSED_OVERRIDE.with(std::cell::Cell::get) {
        return if forced[slot] {
            STAND_INS[slot].1
        } else {
            format
        };
    }
    let refused = REFUSED.get_or_init(|| {
        STAND_INS.map(|(own, stand_in)| {
            let refuses = host_refuses(own);
            if refuses {
                tracing::debug!(
                    format = own,
                    replaced_by = stand_in,
                    "formats: the host will not render to this one, so another stands in (28: 8-bit RGBA, 10: 16-bit float RGBA)"
                );
            }
            refuses
        })
    });
    if refused[slot] {
        STAND_INS[slot].1
    } else {
        format
    }
}

/// The format a view of the title texture `this` must name when its host
/// copy is typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own.
/// `None` when the host copy is typed, a stand-in target included, or there
/// is none (a typed null view).
pub(crate) fn view_format(this: This) -> Option<u32> {
    let host = super::host_resource(this)?;
    let own = pc_format(super::resource(this).desc.format);
    // SAFETY: a live host resource.
    let made = unsafe { host.GetDesc() }.Format.0 as u32;
    (made != own && made != target_format(own)).then_some(own)
}

/// A texture's layout in console memory as the console's layout library
/// gives it (the HLE layer's `xg` serves the same). The description's layout
/// field is `0x100 | swizzle mode`, 1 for linear, 0 for the library's own
/// pick: linear for 1D, 64 KiB Z order for depth, 64 KiB render order for
/// targets, 4 KiB standard otherwise.
pub(crate) fn texture_layout(described: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    let kind_of_texture = match described.dimension {
        2 => Dimension::Tex1d,
        3 => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let (target, depth) = (described.flags & 1 != 0, described.flags & 2 != 0);
    let swizzle = match described.layout {
        0 if kind_of_texture == Dimension::Tex1d => Swizzle::LINEAR,
        0 if depth => Swizzle::SW_64KB_Z_X,
        0 if target => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        mode if mode >> 8 == 1 => Swizzle(mode & 0xff),
        _ => return None,
    };
    let wide = u32::try_from(described.width).ok()?;
    let (tall, layers, level_count) = (
        described.height,
        u32::from(described.depth_or_array_size),
        u32::from(described.mip_levels),
    );
    let asked = TextureDesc {
        dimension: kind_of_texture,
        width: wide,
        height: tall,
        depth_or_array: layers,
        mips: level_count,
        format: described.format,
        samples: described.sample_count.max(1),
        swizzle,
    };
    texture::Texture::new(&asked).ok()
}

/// Mip levels of the description: the full chain when it says 0.
pub(super) fn mip_count(described: &ResourceDesc) -> u32 {
    if described.mip_levels != 0 {
        return described.mip_levels.into();
    }
    let deep = if described.dimension == TEXTURE_3D {
        u64::from(described.depth_or_array_size)
    } else {
        1
    };
    let largest = [described.width, described.height.into(), deep, 1]
        .into_iter()
        .max()
        .unwrap_or(1);
    largest.ilog2() + 1
}

/// The bytes of every level of every slice and sample packed together, for
/// formats the layout library does not know.
fn packed_bytes(described: &ResourceDesc) -> Option<u64> {
    let (per_element, span) = element(described.format)?;
    let layers = u64::from(described.depth_or_array_size);
    let (deep, slices) = if described.dimension == TEXTURE_3D {
        (layers, 1)
    } else {
        (1, layers)
    };
    let tall = u64::from(described.height);
    let mut chain: u64 = 0;
    for level in 0..mip_count(described).min(64) {
        let across = (described.width >> level).max(1).div_ceil(span);
        let down = (tall >> level).max(1).div_ceil(span);
        let level_bytes = across
            .checked_mul(down)?
            .checked_mul((deep >> level).max(1))?
            .checked_mul(per_element)?;
        chain = chain.checked_add(level_bytes)?;
    }
    chain
        .checked_mul(slices)?
        .checked_mul(u64::from(described.sample_count.max(1)))
}

/// The bytes and alignment a resource takes. A texture the layout library
/// knows takes its console layout, aligned as the layout asks unless the
/// description asks more (4 KiB for the 4 KiB modes, where a PC says 64 KiB):
/// the title keeps these sizes in its texture tables, and its streaming
/// asserts when they disagree with the streamed layout. Buffers take their
/// width, other textures every level packed; both in 64 KiB steps, aligned
/// to 64 KiB (4 MiB multisampled) or more if asked.
pub(super) fn footprint(described: &ResourceDesc) -> Option<AllocationInfo> {
    // `bytes` rounded up in `step`s, at `alignment` (a power of two).
    let sized = |bytes: u64, step: u64, alignment: u64| match alignment.is_power_of_two() {
        true => Some(AllocationInfo {
            size: bytes.checked_next_multiple_of(step)?,
            alignment,
        }),
        false => None,
    };
    let is_buffer = described.dimension == BUFFER;
    if let Some(laid) = texture_layout(described).filter(|_| !is_buffer) {
        let alignment = described.alignment.max(laid.alignment);
        return sized(laid.size, alignment, alignment);
    }
    let bytes = if is_buffer {
        described.width
    } else {
        packed_bytes(described)?
    };
    let least = if described.sample_count > 1 {
        MIB_4
    } else {
        KIB_64
    };
    (bytes > 0)
        .then(|| sized(bytes, KIB_64, described.alignment.max(least)))
        .flatten()
}

/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT`: offset, then the format, extent and
/// row pitch of `D3D12_SUBRESOURCE_FOOTPRINT`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    pub(super) format: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
    pub(super) row_pitch: u32,
}

const _: () = assert!(size_of::<PlacedFootprint>() == 32);

/// What an unknown subresource is given: the documented all-ones offset.
pub(super) const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

impl PlacedFootprint {
    /// Rows of elements across all its slices, and the bytes of one row.
    fn rows_and_row(&self) -> Option<(u64, u64)> {
        let (per_element, span) = element(self.format)?;
        let rows = u64::from(self.height).div_ceil(span) * u64::from(self.depth);
        Some((rows, u64::from(self.width).div_ceil(span) * per_element))
    }

    /// The bytes it spans in a buffer: every row at its pitch but the last,
    /// which ends where its data does.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (rows, row) = self.rows_and_row()?;
        Some(rows.saturating_sub(1) * u64::from(self.row_pitch) + row)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with rows pitched as the host wants them (256-byte steps), and then
    /// the bytes that buffer needs, the bytes of a row, the rows, and the
    /// title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (rows, row) = self.rows_and_row()?;
        let rows = rows.max(1);
        let pitch = row.max(1).next_multiple_of(256);
        let at_start = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((at_start, [rows * pitch, row, rows, self.row_pitch.into()]))
    }
}

/// One subresource in an upload buffer: its footprint at offset 0, its rows
/// and the bytes of a row. The planes of depth-stencil formats are not told
/// apart; a buffer has the one subresource 0.
pub(super) fn subresource(
    described: &ResourceDesc,
    index: u32,
) -> Option<(PlacedFootprint, u32, u64)> {
    const ROW_STEP: u64 = 256;
    if described.dimension == BUFFER {
        let wide = u32::try_from(described.width).ok()?;
        let pitch = u32::try_from(described.width.next_multiple_of(ROW_STEP)).ok()?;
        let whole = PlacedFootprint {
            offset: 0,
            format: 0,
            width: wide,
            height: 1,
            depth: 1,
            row_pitch: pitch,
        };
        return (index == 0).then_some((whole, 1, described.width));
    }
    let volume = described.dimension == TEXTURE_3D;
    let levels = mip_count(described);
    let slices = if volume {
        1
    } else {
        u32::from(described.depth_or_array_size).max(1)
    };
    let level = index % levels;
    if index / levels >= slices {
        return None;
    }
    let (per_element, span) = element(described.format)?;
    let across = (described.width >> level).max(1).next_multiple_of(span);
    let down = (u64::from(described.height) >> level)
        .max(1)
        .next_multiple_of(span);
    let deep = if volume {
        (u32::from(described.depth_or_array_size) >> level).max(1)
    } else {
        1
    };
    let row = across / span * per_element;
    let placed = PlacedFootprint {
        offset: 0,
        format: described.format,
        width: across.try_into().ok()?,
        height: down.try_into().ok()?,
        depth: deep,
        row_pitch: row.next_multiple_of(ROW_STEP).try_into().ok()?,
    };
    Some((placed, (down / span).try_into().ok()?, row))
}

/// Device method (`GetCopyableFootprints`): where each subresource goes in
/// an upload buffer, rows in 256-byte and subresources in 512-byte steps as
/// on a PC. Unknown sizes get the documented all-ones values, and the total
/// is then all ones too.
#[allow(clippy::too_many_arguments)]
pub(crate) extern "system" fn copyable_footprints(
    _device: This,
    described: *const ResourceDesc,
    first_index: u32,
    how_many: u32,
    start_at: u64,
    out_layouts: *mut PlacedFootprint,
    out_rows: *mut u32,
    out_row_bytes: *mut u64,
    out_total: *mut u64,
) {
    const SUBRESOURCE_STEP: u64 = 512;
    // SAFETY: the title passes a description or null.
    let described = unsafe { described.as_ref() };
    let mut cursor = start_at;
    let mut all_known = described.is_some();
    for k in 0..how_many as usize {
        let found = described.and_then(|d| subresource(d, first_index + k as u32));
        let (placed, rows, row) = match found {
            Some((mut placed, rows, row)) => {
                placed.offset = cursor.next_multiple_of(SUBRESOURCE_STEP);
                let lines = u64::from(rows) * u64::from(placed.depth);
                cursor =
                    placed.offset + u64::from(placed.row_pitch) * lines.saturating_sub(1) + row;
                (placed, rows, row)
            }
            None => {
                all_known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        // SAFETY: every output is null or has room for `how_many` entries.
        unsafe {
            put(out_layouts, k, placed);
            put(out_rows, k, rows);
            put(out_row_bytes, k, row);
        }
    }
    if !all_known {
        tracing::warn!(desc = ?described, "copyable footprints: a subresource of unknown size");
    }
    // SAFETY: null or room for one value.
    if let Some(total) = unsafe { out_total.as_mut() } {
        *total = if all_known {
            cursor - start_at
        } else {
            u64::MAX
        };
    }
}

/// Writes `value` as entry `k` of the array at `to`, unless `to` is null.
///
/// # Safety
/// `to` is null or has room for entry `k`.
unsafe fn put<T>(to: *mut T, k: usize, value: T) {
    if !to.is_null() {
        // SAFETY: room for entry `k`, as the caller promised.
        unsafe { to.add(k).write(value) };
    }
}

/// Where one resource goes in [`allocation_info2`]'s placement
/// (`D3D12_RESOURCE_ALLOCATION_INFO1`: offset, alignment, bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo1 {
    pub(super) offset: u64,
    pub(super) alignment: u64,
    pub(super) size: u64,
}

/// Resources placed one after another: the bytes and alignment of the lot,
/// with `told` hearing where each one goes. A resource of unknown size ends
/// it: it is told all ones and so is the caller.
pub(super) fn place(
    described: impl Iterator<Item = Option<ResourceDesc>>,
    mut told: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut whole = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (k, one) in described.enumerate() {
        let sized = one.and_then(|d| {
            let taken = footprint(&d);
            if taken.is_none() {
                tracing::warn!(desc = ?d, "allocation info: a resource of unknown size");
            }
            Some((d, taken?))
        });
        let Some((d, taken)) = sized else {
            told(
                k,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::trace!(desc = ?d, info = ?taken, "allocation info");
        let at = whole.size.next_multiple_of(taken.alignment);
        told(
            k,
            AllocationInfo1 {
                offset: at,
                alignment: taken.alignment,
                size: taken.size,
            },
        );
        whole = AllocationInfo {
            size: at + taken.size,
            alignment: whole.alignment.max(taken.alignment),
        };
    }
    whole
}

/// Device method (`GetResourceAllocationInfo`): the footprint of resources
/// placed one after another. The 16-byte value comes back through a hidden
/// first argument; unknown sizes give the documented `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    result: *mut AllocationInfo,
    _device: This,
    _node_mask: u32,
    how_many: u32,
    described: *const ResourceDesc,
) -> *mut AllocationInfo {
    let list: &[ResourceDesc] = if described.is_null() {
        &[]
    } else {
        // SAFETY: the title passes `how_many` descriptions.
        unsafe { std::slice::from_raw_parts(described, how_many as usize) }
    };
    let whole = place(list.iter().map(|d| Some(*d)), |_, _| {});
    // SAFETY: the caller gives room for the value.
    unsafe { result.write(whole) };
    result
}

/// `D3D12_RESOURCE_DESC1`: the plain description followed by the sampler
/// feedback mip region (its layout is checked against the windows crate's
/// type below).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDescV1 {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
    mip_region: [u32; 3],
}

/// Whether [`ResourceDescV1`] is laid out as the windows crate's
/// `D3D12_RESOURCE_DESC1`, field for field.
const fn desc1_matches_theirs() -> bool {
    use std::mem::{align_of, offset_of};
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1 as Theirs};
    type Ours = ResourceDescV1;
    if size_of::<Ours>() != 64
        || size_of::<Ours>() != size_of::<Theirs>()
        || align_of::<Ours>() != align_of::<Theirs>()
    {
        return false;
    }
    // Each of our fields where theirs is.
    let pairs = [
        (offset_of!(Ours, dimension), offset_of!(Theirs, Dimension)),
        (offset_of!(Ours, alignment), offset_of!(Theirs, Alignment)),
        (offset_of!(Ours, width), offset_of!(Theirs, Width)),
        (offset_of!(Ours, height), offset_of!(Theirs, Height)),
        (
            offset_of!(Ours, depth_or_array_size),
            offset_of!(Theirs, DepthOrArraySize),
        ),
        (offset_of!(Ours, mip_levels), offset_of!(Theirs, MipLevels)),
        (offset_of!(Ours, format), offset_of!(Theirs, Format)),
        (
            offset_of!(Ours, sample_count),
            offset_of!(Theirs, SampleDesc.Count),
        ),
        (
            offset_of!(Ours, sample_quality),
            offset_of!(Theirs, SampleDesc.Quality),
        ),
        (offset_of!(Ours, layout), offset_of!(Theirs, Layout)),
        (offset_of!(Ours, flags), offset_of!(Theirs, Flags)),
        (
            offset_of!(Ours, mip_region),
            offset_of!(Theirs, SamplerFeedbackMipRegion),
        ),
    ];
    let mut k = 0;
    while k < pairs.len() {
        if pairs[k].0 != pairs[k].1 {
            return false;
        }
        k += 1;
    }
    size_of::<D3D12_MIP_REGION>() == 12
}

const _: () = assert!(desc1_matches_theirs());

impl ResourceDescV1 {
    // Its plain part, and what it describes.
    /// Whether it describes a sampler feedback map, which this layer does not
    /// make: such descriptions are turned away at every entry point that takes
    /// a [`ResourceDescV1`] (`u64::MAX` from [`allocation_info2`], `E_NOTIMPL`
    /// from `create_committed3` and `create_at_address`) before
    /// [`ResourceDescV1::as_desc`] drops the mip region.
    pub(super) fn is_sampler_feedback(&self) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE as MIN_MIP,
            DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE as REGION_USED,
        };
        [MIN_MIP.0 as u32, REGION_USED.0 as u32].contains(&self.format)
    }

    /// The plain description it carries.
    pub(super) fn as_desc(self) -> ResourceDesc {
        let h = self;
        ResourceDesc {
            dimension: h.dimension,
            alignment: h.alignment,
            width: h.width,
            height: h.height,
            depth_or_array_size: h.depth_or_array_size,
            mip_levels: h.mip_levels,
            format: h.format,
            sample_count: h.sample_count,
            sample_quality: h.sample_quality,
            layout: h.layout,
            flags: h.flags,
        }
    }

    /// A plain description with no mip region.
    pub(super) fn from_desc(d: ResourceDesc) -> Self {
        Self {
            dimension: d.dimension,
            alignment: d.alignment,
            width: d.width,
            height: d.height,
            depth_or_array_size: d.depth_or_array_size,
            mip_levels: d.mip_levels,
            format: d.format,
            sample_count: d.sample_count,
            sample_quality: d.sample_quality,
            layout: d.layout,
            flags: d.flags,
            mip_region: [0u32; 3],
        }
    }
}

/// The 14 words of a plain description read straight from a 64-byte
/// `D3D12_RESOURCE_DESC1`, before any conversion of the struct. Word 1 is
/// the padding after the dimension and is never read (it stays 0, since
/// padding bytes need not be initialized), and word 13, the mip region's
/// width in `DESC1` and tail padding in `DESC`, is 0 too. Sampler feedback
/// descriptions are turned away before this is reached (see
/// [`ResourceDescV1::is_sampler_feedback`]).
///
/// # Safety
/// `described` points at a readable 64-byte description.
pub(super) unsafe fn desc1_words(described: *const ResourceDescV1) -> [u32; 14] {
    // SAFETY: 64 readable bytes, as the caller promised; read as words
    // that may be uninitialized.
    let raw: [std::mem::MaybeUninit<u32>; 16] =
        unsafe { std::ptr::read_unaligned(described.cast()) };
    let mut plain_words: [u32; 14] = [0; 14];
    for (k, word) in plain_words
        .iter_mut()
        .enumerate()
        .filter(|&(k, _)| k != 1 && k != 13)
    {
        // SAFETY: words 0 and 2 to 12 are the dimension and the fields from
        // the alignment to the flags, all initialized.
        *word = unsafe { raw[k].assume_init() };
    }
    plain_words
}

/// Device method at 0x360 (`ID3D12Device8::GetResourceAllocationInfo2`, as
/// the title's calls show it): [`allocation_info`] for 64-byte
/// `D3D12_RESOURCE_DESC1` descriptions, also saying where each one goes.
pub(crate) extern "system" fn allocation_info2(
    result: *mut AllocationInfo,
    _device: This,
    _node_mask: u32,
    how_many: u32,
    described: *const ResourceDescV1,
    out_each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let count = if described.is_null() {
        0
    } else {
        how_many as usize
    };
    let plain = (0..count).map(|k| {
        // SAFETY: the title passes `how_many` 64-byte descriptions in a row.
        let one = unsafe { described.add(k).read_unaligned() };
        if one.is_sampler_feedback() {
            tracing::warn!(desc1 = ?one, "allocation info: sampler feedback maps are not made");
            return None;
        }
        Some(one.as_desc())
    });
    let whole = place(plain, |k, info| {
        if !out_each.is_null() {
            // SAFETY: the title gives room for `how_many` entries.
            unsafe { out_each.add(k).write(info) };
        }
    });
    // SAFETY: the caller gives room for the value.
    unsafe { result.write(whole) };
    result
}
