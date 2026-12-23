//! The entry points that take a `D3D12_RESOURCE_DESC1`: its layout against
//! the windows crate's, placing several in one allocation, reading one the
//! title passes at an address that is only 4-byte aligned, and turning
//! away sampler feedback maps.

use std::mem::{MaybeUninit, align_of, offset_of, size_of};

use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC as Plain;
use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1 as Desc1;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_MIP_REGION, D3D12_RESOURCE_DIMENSION, D3D12_RESOURCE_DIMENSION_BUFFER as AS_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D as AS_2D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_TEXTURE_LAYOUT, D3D12_TEXTURE_LAYOUT_ROW_MAJOR as ROW_MAJOR,
    D3D12_TEXTURE_LAYOUT_UNKNOWN as UNKNOWN_LAYOUT,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM as RGBA8;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use super::*;

/// The two sampler feedback formats (min mip, mip region used).
const FEEDBACK_FORMATS: [DXGI_FORMAT; 2] = [
    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE,
    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE,
];

/// A description of one level and one layer, single-sampled.
fn one_level(
    dimension: D3D12_RESOURCE_DIMENSION,
    size: (u64, u32),
    format: DXGI_FORMAT,
    layout: D3D12_TEXTURE_LAYOUT,
    region: [u32; 3],
) -> Desc1 {
    let [across, down, deep] = region;
    Desc1 {
        Dimension: dimension,
        Width: size.0,
        Height: size.1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: layout,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION {
            Width: across,
            Height: down,
            Depth: deep,
        },
        ..Default::default()
    }
}

/// A buffer of `bytes` with a mip region of `region` (which a buffer ignores).
fn buffer(bytes: u64, region: [u32; 3]) -> Desc1 {
    one_level(
        AS_BUFFER,
        (bytes, 1),
        DXGI_FORMAT::default(),
        ROW_MAJOR,
        region,
    )
}

/// A 512x256 RGBA8 texture.
fn rgba_512x256(region: [u32; 3]) -> Desc1 {
    one_level(AS_2D, (512, 256), RGBA8, UNKNOWN_LAYOUT, region)
}

/// The plain part of `d`: its first 56 bytes.
fn without_region(d: &Desc1) -> Plain {
    // SAFETY: the plain description is the start of `Desc1`, field for
    // field (checked by the first test).
    unsafe { std::ptr::from_ref(d).cast::<Plain>().read() }
}

/// Bytes kept 4 bytes past an 8-byte boundary, as the title may pass a
/// description.
#[repr(C, align(8))]
struct OffByFour<const N: usize>([u8; N]);

impl<const N: usize> OffByFour<N> {
    /// A copy of `items` at 4 bytes past the boundary (`N` is their size
    /// plus 4).
    fn holding<T>(items: &[T]) -> Self {
        let bytes = size_of_val(items);
        assert_eq!(bytes + 4, N);
        let mut raw = [0u8; N];
        // SAFETY: `items` is `bytes` initialized bytes, and the room past
        // the first 4 of `raw` is as large.
        unsafe {
            std::ptr::copy_nonoverlapping(items.as_ptr().cast::<u8>(), raw[4..].as_mut_ptr(), bytes)
        };
        OffByFour(raw)
    }

    /// The copy, as descriptions.
    fn descs(&self) -> *const ResourceDescV1 {
        let start = self.0[4..].as_ptr().cast::<ResourceDescV1>();
        assert_eq!(start as usize % 8, 4);
        start
    }
}

fn info(size: u64, alignment: u64) -> AllocationInfo {
    AllocationInfo { size, alignment }
}

fn info1(offset: u64, alignment: u64, size: u64) -> AllocationInfo1 {
    AllocationInfo1 {
        offset,
        alignment,
        size,
    }
}

/// What a description that cannot be placed gets.
const REFUSED: (u64, u64) = (u64::MAX, 0);

const DEFAULT_HEAP: HeapProperties = HeapProperties {
    kind: 1,
    cpu_pages: 0,
    pool: 0,
    creation_nodes: 1,
    visible_nodes: 1,
};

/// `allocation_info2` for `count` descriptions at `first`, into `each`.
fn lay_out(
    whole: &mut AllocationInfo,
    count: u32,
    first: *const ResourceDescV1,
    each: *mut AllocationInfo1,
) {
    allocation_info2(whole, std::ptr::null(), 0, count, first, each);
}

/// Places `count` descriptions at `first` one after another.
fn place_all(count: usize, first: *const ResourceDescV1) -> (AllocationInfo, Vec<AllocationInfo1>) {
    let mut whole = info(123, 456);
    let mut each = vec![info1(0, 0, 0); count];
    lay_out(&mut whole, count as u32, first, each.as_mut_ptr());
    (whole, each)
}

/// Device method 0x3f8 with no clear value, the castable formats passed as
/// a count and a pointer (both as given).
fn committed3(
    desc_at: *const ResourceDescV1,
    count: u32,
    formats: *const u32,
    made: &mut This,
) -> HRESULT {
    let no: This = std::ptr::null();
    let iid = &RESOURCE_IIDS[0];
    create_committed3(
        no,
        &DEFAULT_HEAP,
        0,
        desc_at,
        0,
        no.cast(),
        no,
        count,
        formats,
        iid,
        made,
    )
}

/// Device method 0x428 at `address` without a device or a clear value.
fn at(address: u64, desc_at: *const ResourceDescV1, made: &mut This) -> HRESULT {
    let no: This = std::ptr::null();
    create_at_address(no, address, desc_at, 0, no.cast(), &RESOURCE_IIDS[0], made)
}

#[test]
fn version_one_desc_has_the_d3d12_layout_and_the_allocation_info2_stride() {
    assert_eq!((size_of::<ResourceDesc>(), size_of::<Plain>()), (56, 56));
    assert_eq!((size_of::<ResourceDescV1>(), size_of::<Desc1>()), (64, 64));
    assert_eq!(align_of::<ResourceDescV1>(), align_of::<Desc1>());
    // The mip region sits in what is the plain description's tail padding.
    let after_flags = offset_of!(Desc1, Flags) + 4;
    assert_eq!(after_flags, offset_of!(Desc1, SamplerFeedbackMipRegion));

    let three = [
        buffer(256, [1, 2, 3]),
        rgba_512x256([4, 4, 1]),
        buffer(192 << 10, [8, 8, 1]),
    ];
    assert_eq!(size_of_val(&three), 3 * 64);
    let plain = three.each_ref().map(without_region);
    let mut as_plain = info(123, 456);
    let first_plain = plain.as_ptr().cast::<ResourceDesc>();
    allocation_info(&mut as_plain, std::ptr::null(), 0, 3, first_plain);

    let (whole, each) = place_all(3, three.as_ptr().cast::<ResourceDescV1>());
    let [small, texture, large] = [each[0], each[1], each[2]];
    assert_eq!(small, info1(0, KIB_64, KIB_64));
    assert!(texture.size >= 512 * 256 * 4);
    assert_eq!(texture.offset, KIB_64.next_multiple_of(texture.alignment));
    assert_eq!(
        large.offset,
        (texture.offset + texture.size).next_multiple_of(KIB_64)
    );
    assert_eq!((large.size, large.alignment), (192 << 10, KIB_64));
    assert_eq!(whole, as_plain);
    assert_eq!(whole.size, large.offset + large.size);

    // The same from an address 4 bytes past an 8-byte boundary.
    let shifted = OffByFour::<{ 4 + 3 * 64 }>::holding(&three);
    let (shifted_whole, shifted_each) = place_all(3, shifted.descs());
    assert_eq!(shifted_whole, whole);
    assert_eq!(shifted_each, each);
}

#[test]
fn create_committed3_and_create_at_address_accept_desc1_without_reading_padding_or_requiring_align8()
 {
    // A 2D texture's 16 words with the padding word (1) never written and a
    // mip region in words 13 to 15.
    let mut image = [MaybeUninit::<u32>::uninit(); 16];
    let given: [(usize, u32); 15] = [
        (0, 3),
        (2, 0x1_0000),
        (3, 0),
        (4, 512),
        (5, 0),
        (6, 256),
        (7, 1 | (4 << 16)),
        (8, 28),
        (9, 1),
        (10, 0),
        (11, 0),
        (12, 0x4),
        (13, 0xCAFE_BABE),
        (14, 0xBAAD_F00D),
        (15, 0x1234_5678),
    ];
    for (index, value) in given {
        image[index].write(value);
    }
    // SAFETY: 64 bytes laid out as `ResourceDescV1`, every field written.
    let read = unsafe { desc1_words(image.as_ptr().cast::<ResourceDescV1>()) };
    let expected: [(usize, u32, &str); 10] = [
        (0, 3, "dimension"),
        (1, 0, "the padding word reads as zero"),
        (2, 0x1_0000, "alignment"),
        (4, 512, "width"),
        (6, 256, "height"),
        (7, 1 | (4 << 16), "layers and levels"),
        (8, 28, "format"),
        (9, 1, "samples"),
        (12, 0x4, "flags"),
        (13, 0, "the mip region stays out of the 14 words"),
    ];
    for (index, value, what) in expected {
        assert_eq!(read[index], value, "{what}");
    }
    assert_eq!(placed_desc_key(&read), read);

    let shifted = OffByFour::<{ 4 + 64 }>::holding(&[buffer(4096, [4, 8, 1])]);
    let one_buffer = shifted.descs();
    let two_casts = [28u32, 29];

    let mut made: This = std::ptr::null();
    assert_eq!(
        committed3(std::ptr::null(), 0, std::ptr::null(), &mut made),
        E_INVALIDARG
    );
    assert_eq!(
        committed3(one_buffer, 2, two_casts.as_ptr(), &mut made),
        S_OK
    );
    assert!(!made.is_null());
    let r = resource(made);
    assert_eq!((r.desc.dimension, r.desc.width), (BUFFER, 4096));
    assert_eq!(&*r.host.casts, &two_casts);
    assert_eq!(resource_release(made), 0);

    let memory = [0u8; 4096];
    let start = memory.as_ptr() as u64;
    let mut placed: This = std::ptr::null();
    assert_eq!(at(start, std::ptr::null(), &mut placed), E_INVALIDARG);
    assert_eq!(at(0, one_buffer, &mut placed), E_INVALIDARG);
    assert_eq!(at(start, one_buffer, &mut placed), S_OK);
    assert!(!placed.is_null());
    let r = resource(placed);
    assert_eq!((r.desc.dimension, r.desc.width), (BUFFER, 4096));
    assert_eq!(gpu_address(placed), start);
    assert_eq!(resource_release(placed), 0);
}

#[test]
fn entry_points_taking_a_version_one_desc_turn_sampler_feedback_away() {
    let usable_buffer = buffer(256, [0, 0, 0]);
    let usable_texture = rgba_512x256([0, 0, 0]);
    let memory = [0u8; 4096];
    let start = memory.as_ptr() as u64;
    // Anything but null, to see the entry points clear the out pointer.
    let marker = DEFAULT_HEAP;
    let not_yet: This = (&raw const marker).cast::<Object>();

    for feedback in FEEDBACK_FORMATS {
        let mut map = rgba_512x256([4, 4, 1]);
        map.MipLevels = 4;
        map.Format = feedback;
        map.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let shifted = OffByFour::<{ 4 + 3 * 64 }>::holding(&[usable_buffer, map, usable_texture]);
        let first = shifted.descs();
        // SAFETY: the second of the three descriptions.
        let second = unsafe { first.add(1) };
        assert_eq!(second as usize % 8, 4);
        // SAFETY: both point at whole descriptions.
        let (first_read, second_read) =
            unsafe { (first.read_unaligned(), second.read_unaligned()) };
        assert!(!first_read.is_sampler_feedback());
        assert!(second_read.is_sampler_feedback());

        // Alone: nothing placed, and each answer says so.
        let mut whole = info(123, 456);
        let mut one = info1(1, 2, 3);
        lay_out(&mut whole, 1, second, &mut one);
        assert_eq!(whole, info(REFUSED.0, REFUSED.1));
        assert_eq!(one, info1(REFUSED.0, REFUSED.1, REFUSED.0));

        // Among others: those before it are placed, it is refused, and so
        // is the whole.
        let mut whole = info(123, 456);
        let mut each = [info1(11, 22, 33); 3];
        lay_out(&mut whole, 3, first, each.as_mut_ptr());
        assert_eq!(whole, info(REFUSED.0, REFUSED.1));
        assert_eq!(each[0], info1(0, KIB_64, KIB_64));
        assert_eq!(each[1], info1(REFUSED.0, REFUSED.1, REFUSED.0));

        let one_cast = [28u32];
        let mut after_committed3 = not_yet;
        assert_eq!(
            committed3(second, 1, one_cast.as_ptr(), &mut after_committed3),
            E_NOTIMPL
        );
        assert!(after_committed3.is_null());

        let mut after_at_address = not_yet;
        assert_eq!(at(start, second, &mut after_at_address), E_NOTIMPL);
        assert!(after_at_address.is_null());
    }
}
