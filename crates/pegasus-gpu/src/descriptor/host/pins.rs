//! Behaviour of the host heaps' code that runs without a GPU, written
//! against the code before its rewrite and kept with the same expected
//! values after it: buffer view arithmetic, which views count as buffers or
//! textures, the null kinds, the dynamic slot search, and the numbers other
//! files do arithmetic on.

use windows::Win32::Graphics::Dxgi::Common::*;

use super::bufview::{
    buffer_extent, buffer_view_ok, constant_bytes, elements_inside, raw_window, refusal,
    typeless_as_float,
};
use super::classify::{buffer_fields as view_elements, view_kind, view_stride};
use super::layout::{GPU_SPANS, GpuSpan};
use super::nulls::{
    buffer_write_desc, kind, kind_for as null_kind_for, raw_write,
    texture_write_desc as null_uav_desc,
};
use super::ring::find_free_run;
use super::*;

/// The empty unordered buffer view used in place of `standing_for`.
fn null_raw_or_typed_uav(standing_for: &View) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    buffer_write_desc(raw_write(standing_for))
}

/// A shader view's words: format, dimension, mapping, pad, first element
/// (two words), count, stride, flags, pad.
fn srv_words(
    format: u32,
    dimension: u32,
    first: u64,
    count: u32,
    stride: u32,
    flags: u32,
) -> [u32; 10] {
    [
        format,
        dimension,
        0x1688,
        0,
        first as u32,
        (first >> 32) as u32,
        count,
        stride,
        flags,
        0,
    ]
}

/// An unordered view's words: format, dimension, first element (two words),
/// count, stride, counter offset (two words), flags, pad.
fn uav_words(
    format: u32,
    dimension: u32,
    first: u64,
    count: u32,
    stride: u32,
    flags: u32,
) -> [u32; 10] {
    [
        format,
        dimension,
        first as u32,
        (first >> 32) as u32,
        count,
        stride,
        0,
        0,
        flags,
        0,
    ]
}

/// A placed view of memory at `address`: a resource of `dimension` and
/// `width` bytes.
fn placed(unordered: bool, dimension: u32, width: u64, words: [u32; 10], address: u64) -> View {
    let mut shape = [0u32; 14];
    shape[0] = dimension;
    shape[4] = width as u32;
    shape[5] = (width >> 32) as u32;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&words);
    desc[10] = address as u32;
    desc[11] = (address >> 32) as u32;
    View::Placed(unordered, shape, desc)
}

#[test]
fn raw_windows_begin_on_16_bytes_and_say_their_shift() {
    assert_eq!(raw_window(0, 0, 4, 4), Some((0, 4, 0)));
    assert_eq!(raw_window(4, 0, 4, 4), Some((0, 5, 4)));
    assert_eq!(raw_window(0, 3, 2, 4), Some((0, 5, 12)));
    assert_eq!(raw_window(0, 1, 3, 12), Some((0, 12, 12)));
    assert_eq!(raw_window(32, 2, 1, 8), Some((12, 2, 0)));
    assert_eq!(raw_window(0, 0, 0, 16), Some((0, 0, 0)));
    assert_eq!(raw_window(2, 0, 4, 4), None, "not on a dword");
    assert_eq!(raw_window(0, 0, 3, 2), None, "not whole dwords");
    assert_eq!(raw_window(0, 0, 4, 0), None, "no element size");
    assert_eq!(raw_window(0, u64::MAX, 1, 4), None, "overflow");
    assert_eq!(raw_window(0, 0, u32::MAX, 16), None, "too many dwords");
}

#[test]
fn the_host_refuses_buffer_views_as_before() {
    let ok = |format: u32, first, count, stride, raw, width| {
        buffer_view_ok(DXGI_FORMAT(format as i32), first, count, stride, raw, width)
    };
    // Raw: R32 typeless, no stride, first on 4 dwords.
    assert!(ok(39, 0, 4, 0, true, 16));
    assert!(ok(39, 4, 4, 0, true, 32));
    assert!(!ok(39, 4, 5, 0, true, 32), "past the end");
    assert!(!ok(39, 2, 1, 0, true, 64), "first not on 16 bytes");
    assert!(!ok(41, 0, 1, 0, true, 64), "raw of another format");
    assert!(!ok(39, 0, 1, 4, true, 64), "raw with a stride");
    // Structured: no format, a stride of whole dwords up to 2048.
    assert!(ok(0, 1, 2, 12, false, 36));
    assert!(!ok(0, 1, 3, 12, false, 36));
    assert!(!ok(0, 0, 1, 6, false, 64), "stride not on 4");
    assert!(!ok(0, 0, 1, 2052, false, 1 << 20), "stride past 2048");
    assert!(ok(0, 0, 1, 2048, false, 2048));
    assert!(!ok(2, 0, 1, 16, false, 64), "structured with a format");
    // Typed: a format with a size, not typeless.
    assert!(ok(2, 0, 4, 0, false, 64));
    assert!(ok(42, 3, 1, 0, false, 16));
    assert!(!ok(1, 0, 1, 0, false, 64), "typeless");
    assert!(!ok(39, 0, 1, 0, false, 64), "R32 typeless, not raw");
    assert!(!ok(0, 0, 1, 0, false, 64), "no format and no stride");
    assert!(!ok(71, 0, 1, 0, false, 64), "block compressed");
    assert!(!ok(2, 0, 0, 0, false, 64), "no elements");
    assert!(!ok(2, u64::MAX, 1, 0, false, u64::MAX), "overflow");
}

#[test]
fn elements_are_cut_at_the_copys_end_unless_none_is_inside() {
    assert_eq!(elements_inside(0, 10, 4, 64), 10);
    assert_eq!(elements_inside(0, 20, 4, 64), 16);
    assert_eq!(elements_inside(10, 20, 4, 64), 6);
    assert_eq!(
        elements_inside(16, 20, 4, 64),
        20,
        "none inside: the count stays"
    );
    assert_eq!(elements_inside(40, 3, 4, 64), 3);
    assert_eq!(
        elements_inside(0, 5, 0, 3),
        3,
        "an element of no bytes counts as one"
    );
    assert_eq!(elements_inside(0, 7, 1, u64::MAX), 7);
}

#[test]
fn refusals_are_named_in_order() {
    use super::buffer_null_notes as w;
    let why = |format: u32, first, count, raw, unit, width| {
        refusal(DXGI_FORMAT(format as i32), first, count, raw, unit, width)
    };
    assert_eq!(why(2, 0, 0, false, 16, 64), w::EMPTY_RANGE);
    assert_eq!(why(2, 4, 1, false, 16, 64), w::PAST_END);
    assert_eq!(why(2, 64, 1, false, 0, 64), w::PAST_END);
    assert_eq!(why(39, 1, 1, true, 4, 64), w::RAW_REFUSED);
    assert_eq!(why(1, 0, 1, false, 16, 64), w::TYPELESS);
    assert_eq!(why(0, 0, 1, false, 16, 64), w::REFUSED);
    assert_eq!(why(71, 0, 1, false, 8, 64), w::REFUSED);
}

#[test]
fn buffer_null_reasons_keep_their_numbers() {
    use super::buffer_null_notes as w;
    assert_eq!(
        [
            w::NO_COPY,
            w::OFF_ELEMENT,
            w::OFF_ELEMENT_NO_ALIAS,
            w::TYPELESS,
            w::EMPTY_RANGE
        ],
        [10, 11, 12, 13, 14]
    );
    assert_eq!(
        [w::PAST_END, w::RAW_REFUSED, w::REFUSED, w::NOT_WRITABLE],
        [15, 16, 17, 18]
    );
    #[cfg(feature = "diagnostics")]
    assert_eq!([w::STRUCTURED_OFF_16, w::ROOT_OFF_16], [19, 20]);
}

#[test]
fn only_32_bit_typeless_formats_read_as_float() {
    let float = |f: u32| typeless_as_float(DXGI_FORMAT(f as i32)).map(|f| f.0);
    assert_eq!(
        [float(1), float(5), float(15), float(39)],
        [Some(2), Some(6), Some(16), Some(41)]
    );
    assert_eq!([float(9), float(27), float(2), float(0)], [None; 4]);
}

#[test]
fn constant_views_take_whole_256s_up_to_64k() {
    assert_eq!(constant_bytes(0), 0);
    assert_eq!(constant_bytes(1), 256);
    assert_eq!(constant_bytes(256), 256);
    assert_eq!(constant_bytes(257), 512);
    assert_eq!(constant_bytes(65_536), 65_536);
    assert_eq!(constant_bytes(65_537), 65_536);
    assert_eq!(constant_bytes(u32::MAX), 65_536);
}

#[test]
fn the_view_heap_layout_is_as_before() {
    assert_eq!(PORTABLE_VIEWS, 1_000_000);
    assert_eq!(UNCAPPED_VIEWS, 2_097_152);
    assert_eq!(title_end(PORTABLE_VIEWS), 606_782);
    assert_eq!(title_end(UNCAPPED_VIEWS), 1_703_934);
    assert_eq!(title_end(1000), 0);
    assert_eq!(title_end(0), 0);
    assert_eq!(title_end(393_218), 0);
    assert_eq!(title_end(393_219), 1);
}

#[test]
fn null_texture_uavs_take_the_titles_dimension() {
    let dims = |d: Option<u32>| {
        let desc = null_uav_desc(d);
        assert_eq!(desc.Format, DXGI_FORMAT_R32_UINT);
        desc.ViewDimension.0
    };
    assert_eq!(dims(None), 4);
    assert_eq!(dims(Some(2)), 2);
    assert_eq!(dims(Some(3)), 3);
    assert_eq!(dims(Some(4)), 4);
    assert_eq!(dims(Some(5)), 5);
    assert_eq!(dims(Some(8)), 8);
    assert_eq!(dims(Some(1)), 4, "a buffer dimension: 2D");
    assert_eq!(dims(Some(99)), 4);
    // SAFETY: the members the dimensions name.
    unsafe {
        assert_eq!(null_uav_desc(Some(3)).Anonymous.Texture1DArray.ArraySize, 1);
        assert_eq!(null_uav_desc(Some(5)).Anonymous.Texture2DArray.ArraySize, 1);
        assert_eq!(null_uav_desc(Some(8)).Anonymous.Texture3D.WSize, u32::MAX);
        assert_eq!(null_uav_desc(Some(8)).Anonymous.Texture3D.FirstWSlice, 0);
    }
}

#[test]
fn a_typed_null_unordered_buffer_view_is_r32_uint() {
    let typed = null_raw_or_typed_uav(&View::Unordered(0, 0, Some(uav_words(2, 1, 0, 4, 0, 0))));
    assert_eq!(
        (typed.Format, typed.ViewDimension),
        (DXGI_FORMAT_R32_UINT, D3D12_UAV_DIMENSION_BUFFER)
    );
    // SAFETY: a buffer view's union member.
    let b = unsafe { typed.Anonymous.Buffer };
    assert_eq!(
        (
            b.FirstElement,
            b.NumElements,
            b.StructureByteStride,
            b.Flags.0
        ),
        (0, 0, 0, 0)
    );
    let raw = null_raw_or_typed_uav(&View::Unordered(0, 0, None));
    // SAFETY: as above.
    let b = unsafe { raw.Anonymous.Buffer };
    assert_eq!(
        (b.FirstElement, b.NumElements, b.StructureByteStride),
        (0, 1, 0)
    );
    assert_eq!(b.Flags, D3D12_BUFFER_UAV_FLAG_RAW);
    assert_eq!(raw.Format, DXGI_FORMAT_R32_TYPELESS);
}

/// Which views count as buffers and which as textures, by each of the
/// functions that ask (they do not all ask the same way).
#[test]
fn buffer_and_texture_views_are_told_apart_as_before() {
    let raw_srv = srv_words(39, 1, 0, 4, 0, 1);
    let tex_srv = srv_words(28, 4, 0, 1, 0, 0);
    let raw_uav = uav_words(39, 1, 0, 4, 0, 1);
    let typed_uav = uav_words(42, 1, 0, 4, 0, 0);
    let tex_uav = uav_words(28, 4, 0, 0, 0, 0);
    let cases: Vec<(&str, View)> = vec![
        (
            "shader, no object, buffer words",
            View::Shader(0, Some(raw_srv)),
        ),
        (
            "shader, no object, texture words",
            View::Shader(0, Some(tex_srv)),
        ),
        ("shader, no object, no words", View::Shader(0, None)),
        (
            "unordered, no object, raw buffer words",
            View::Unordered(0, 0, Some(raw_uav)),
        ),
        (
            "unordered, no object, typed buffer words",
            View::Unordered(0, 0, Some(typed_uav)),
        ),
        (
            "unordered, no object, texture words",
            View::Unordered(0, 0, Some(tex_uav)),
        ),
        (
            "unordered, no object, no words",
            View::Unordered(0, 0, None),
        ),
        (
            "placed shader buffer",
            placed(false, 1, 64, raw_srv, 0x10_0000),
        ),
        (
            "placed shader texture",
            placed(false, 3, 64, tex_srv, 0x10_0000),
        ),
        (
            "placed unordered buffer",
            placed(true, 1, 64, raw_uav, 0x10_0000),
        ),
        (
            "placed unordered typed buffer",
            placed(true, 1, 64, typed_uav, 0x10_0000),
        ),
        (
            "placed unordered texture",
            placed(true, 3, 64, tex_uav, 0x10_0000),
        ),
        ("constant", View::Constant(0x1000, 256)),
        ("sampler", View::Sampler([0; 13])),
    ];
    let seen: Vec<(u8, bool, bool, bool)> = cases
        .iter()
        .map(|(_, v)| {
            (
                null_kind_for(v),
                view_elements(v).is_some(),
                is_texture_view(v),
                buffer_range(v).is_some(),
            )
        })
        .collect();
    let want = [
        (2, true, true, false),
        (0, false, true, false),
        (0, false, true, false),
        (5, true, false, false),
        (3, true, false, false),
        (0, false, false, false),
        (0, false, false, false),
        (2, true, false, true),
        (0, false, true, false),
        (5, true, false, true),
        (3, true, false, true),
        (0, false, false, false),
        (1, false, false, false),
        (0, false, false, false),
    ];
    for ((name, _), (seen, want)) in cases.iter().zip(seen.iter().zip(want)) {
        assert_eq!(*seen, want, "{name}");
    }
    // A view of no object reads no texture whatever its words say.
    assert!(texture_use(&View::Shader(0, Some(tex_srv))).is_none());
    assert!(texture_use(&View::Unordered(0, 0, None)).is_none());
    assert!(texture_use(&View::Constant(0x1000, 256)).is_none());
    assert!(texture_use(&placed(false, 1, 64, raw_srv, 0x10_0000)).is_none());
    assert!(texture_use(&placed(true, 3, 64, tex_uav, 0x10_0000)).is_none());
    assert!(placed_texture(&placed(false, 1, 64, raw_srv, 0x10_0000)).is_none());
    assert!(placed_texture(&View::Shader(0, Some(tex_srv))).is_none());
}

#[test]
fn null_kinds_keep_their_numbers() {
    assert_eq!(
        [
            kind::NOT_NULL,
            kind::CONSTANTS,
            kind::BUFFER_READ,
            kind::BUFFER_TYPED_WRITE,
            kind::PLAIN,
            kind::BUFFER_RAW_WRITE
        ],
        [0, 1, 2, 3, 4, 5]
    );
}

#[test]
fn placed_buffer_views_read_their_ranges() {
    let at = 0x7700_0000_0000;
    // Raw: dwords.
    assert_eq!(
        buffer_range(&placed(false, 1, 256, srv_words(39, 1, 4, 8, 0, 1), at)),
        Some((at + 16, 32))
    );
    // Structured: the stride.
    assert_eq!(
        buffer_range(&placed(false, 1, 256, srv_words(0, 1, 2, 3, 12, 0), at)),
        Some((at + 24, 36))
    );
    // Typed: the format's bytes.
    assert_eq!(
        buffer_range(&placed(false, 1, 256, srv_words(2, 1, 1, 2, 0, 0), at)),
        Some((at + 16, 32))
    );
    // A typed view of a format with no size reads nothing.
    assert_eq!(
        buffer_range(&placed(false, 1, 256, srv_words(0, 1, 1, 2, 0, 0), at)),
        Some((at, 0))
    );
    // Unordered views, as above; one of a format with no size has no range.
    assert_eq!(
        buffer_range(&placed(true, 1, 256, uav_words(39, 1, 4, 8, 0, 1), at)),
        Some((at + 16, 32))
    );
    assert_eq!(
        buffer_range(&placed(true, 1, 256, uav_words(0, 1, 2, 3, 12, 0), at)),
        Some((at + 24, 36))
    );
    assert_eq!(
        buffer_range(&placed(true, 1, 256, uav_words(42, 1, 3, 2, 0, 0), at)),
        Some((at + 12, 8))
    );
    assert_eq!(
        buffer_range(&placed(true, 1, 256, uav_words(0, 1, 3, 2, 0, 0), at)),
        None
    );
    // The console's 16-bit depth formats as the host's stand-ins.
    assert_eq!(
        buffer_range(&placed(false, 1, 256, srv_words(118, 1, 1, 1, 0, 0), at)),
        Some((at + 4, 4))
    );
    // A raw flag with a stride: the stride wins.
    assert_eq!(
        buffer_range(&placed(false, 1, 256, srv_words(39, 1, 1, 1, 8, 1), at)),
        Some((at + 8, 8))
    );
}

#[test]
fn the_watched_range_of_a_buffer_view_covers_the_view_and_its_buffer() {
    // Nothing registered at these addresses: the watch covers the range
    // read and the whole buffer.
    let at = 0x7710_0000_0000;
    let view = placed(false, 1, 0x100, srv_words(39, 1, 4, 8, 0, 1), at);
    let (_, watch) = buffer_copy_and_watch(&view).expect("a buffer view");
    assert_eq!(watch, (at, at + 0x100));
    assert_eq!(buffer_extent(&view), Some((at, 0x100)));
    // A view reaching past its buffer's end.
    let view = placed(false, 1, 0x20, srv_words(39, 1, 4, 32, 0, 1), at);
    assert_eq!(
        buffer_copy_and_watch(&view).expect("a buffer view").1,
        (at, at + 16 + 128)
    );
    // A view of no bytes has none.
    let empty = placed(false, 1, 0x20, srv_words(39, 1, 4, 0, 0, 1), at);
    assert!(buffer_copy_and_watch(&empty).is_none());
    assert!(buffer_copy(&empty).is_none());
    // Not a buffer view.
    assert!(buffer_copy_and_watch(&View::Constant(at, 256)).is_none());
    assert_eq!(buffer_extent(&View::Constant(at, 256)), None);
}

#[test]
fn fed_bytes_turns_typed_views_away_first() {
    let resource = |width: u64| {
        let mut r = [0u32; 14];
        r[0] = 1;
        r[4] = width as u32;
        r[5] = (width >> 32) as u32;
        r
    };
    let desc = |words: [u32; 10], address: u64| {
        let mut packed = [0u32; 16];
        packed[..10].copy_from_slice(&words);
        packed[10] = address as u32;
        packed[11] = (address >> 32) as u32;
        packed
    };
    let at = 0x7720_0000_0000;
    assert!(matches!(
        fed_bytes(&resource(256), &desc(srv_words(2, 1, 0, 4, 0, 0), at)),
        Err(NotFed::Typed)
    ));
    assert!(matches!(
        fed_bytes(&resource(256), &desc(srv_words(39, 1, 0, 4, 0, 0), at)),
        Err(NotFed::Typed)
    ));
    assert!(matches!(
        fed_bytes(&resource(256), &desc(srv_words(0, 1, 0, 4, 0, 0), at)),
        Err(NotFed::Typed)
    ));
    // Raw and structured views outside a fed heap (none is fed here).
    assert!(matches!(
        fed_bytes(&resource(256), &desc(srv_words(39, 1, 0, 4, 0, 1), at)),
        Err(NotFed::BeyondHeap)
    ));
    assert!(matches!(
        fed_bytes(&resource(256), &desc(srv_words(0, 1, 0, 4, 16, 0), at)),
        Err(NotFed::BeyondHeap)
    ));
    assert!(matches!(
        fed_bytes(&resource(256), &desc(srv_words(39, 1, 0, 0, 0, 1), at)),
        Err(NotFed::BeyondHeap)
    ));
}

#[test]
fn strides_and_marks_by_kind_of_buffer_view() {
    use pegasus_shader::emit::VIEW_INTEGER;
    use pegasus_shader::emit::VIEW_SIGNED;
    let srv = |words| View::Shader(0, Some(words));
    assert_eq!(
        view_stride(&srv(srv_words(39, 1, 0, 4, 0, 1))),
        Some(1),
        "raw: the index is the byte"
    );
    assert_eq!(view_stride(&srv(srv_words(0, 1, 0, 4, 24, 0))), Some(24));
    assert_eq!(view_stride(&srv(srv_words(41, 1, 0, 4, 0, 0))), Some(4));
    assert_eq!(
        view_stride(&srv(srv_words(0, 1, 0, 4, 0, 0))),
        Some(0),
        "no format, no stride"
    );
    assert_eq!(view_stride(&srv(srv_words(28, 4, 0, 1, 0, 0))), None);
    assert_eq!(view_stride(&View::Shader(0, None)), None);
    assert_eq!(
        view_stride(&placed(false, 1, 64, srv_words(0, 1, 0, 4, 8, 0), 0x1000)),
        Some(8)
    );
    assert_eq!(
        view_stride(&placed(true, 1, 64, uav_words(42, 1, 0, 4, 0, 0), 0x1000)),
        Some(4)
    );
    assert_eq!(
        view_stride(&placed(false, 3, 64, srv_words(0, 1, 0, 4, 8, 0), 0x1000)),
        None
    );
    assert_eq!(view_kind(&srv(srv_words(3, 1, 0, 4, 0, 0))), VIEW_INTEGER);
    assert_eq!(
        view_kind(&srv(srv_words(64, 1, 0, 4, 0, 0))),
        VIEW_INTEGER | VIEW_SIGNED
    );
    assert_eq!(view_kind(&srv(srv_words(62, 1, 0, 4, 0, 0))), VIEW_INTEGER);
    assert_eq!(
        view_kind(&srv(srv_words(3, 1, 0, 4, 4, 0))),
        0,
        "structured"
    );
    assert_eq!(
        view_kind(&placed(true, 1, 64, uav_words(43, 1, 0, 4, 0, 0), 0x1000)),
        VIEW_INTEGER | VIEW_SIGNED
    );
    for f in [3, 7, 12, 17, 25, 30, 36, 42, 50, 57, 62] {
        assert_eq!(
            view_kind(&srv(srv_words(f, 1, 0, 4, 0, 0))),
            VIEW_INTEGER,
            "format {f}"
        );
    }
    for f in [4, 8, 14, 18, 32, 38, 43, 52, 59, 64] {
        assert_eq!(
            view_kind(&srv(srv_words(f, 1, 0, 4, 0, 0))),
            VIEW_INTEGER | VIEW_SIGNED,
            "format {f}"
        );
    }
    for f in [
        1, 2, 5, 6, 9, 10, 11, 13, 16, 26, 28, 29, 31, 37, 41, 49, 51, 56, 58, 61, 63, 65,
    ] {
        assert_eq!(
            view_kind(&srv(srv_words(f, 1, 0, 4, 0, 0))),
            0,
            "format {f}"
        );
    }
}

#[test]
fn view_words_copy_a_description_and_pad_with_zeros() {
    assert_eq!(
        view_words(&[0x5678_9abc_u32, 0x1234, 512]),
        [0x5678_9abc, 0x1234, 512, 0, 0, 0, 0, 0, 0, 0]
    );
    let big = [7u32; 12];
    assert_eq!(view_words(&big), [7; 10]);
}

#[test]
fn the_dynamic_slot_search_finds_runs_from_next_and_never_across_the_end() {
    let taken = |s: &str| s.chars().map(|c| c == 'x').collect::<Vec<bool>>();
    let ring = taken("x..x...x");
    assert_eq!(find_free_run(&ring, 0, 8, 2, true), Some(1));
    assert_eq!(find_free_run(&ring, 0, 8, 3, true), Some(4));
    assert_eq!(find_free_run(&ring, 3, 8, 1, true), Some(4));
    assert_eq!(find_free_run(&ring, 5, 8, 2, true), Some(5));
    assert_eq!(
        find_free_run(&ring, 6, 8, 2, true),
        Some(1),
        "wrapped to the start"
    );
    assert_eq!(
        find_free_run(&ring, 6, 8, 3, true),
        None,
        "the walk ends at `next` before the run is whole"
    );
    assert_eq!(find_free_run(&ring, 0, 8, 4, true), None);
    assert_eq!(
        find_free_run(&ring, 0, 8, 1, false),
        None,
        "not enough free: no search"
    );
    // Free at the end and the start: a run does not wrap across the end.
    let edges = taken("..xxxx..");
    assert_eq!(find_free_run(&edges, 6, 8, 2, true), Some(6));
    assert_eq!(find_free_run(&edges, 6, 8, 3, true), None);
    assert_eq!(find_free_run(&edges, 7, 8, 2, true), Some(0));
    assert_eq!(find_free_run(&edges, 7, 8, 1, true), Some(7));
    // A run is found only once the search has walked it from its start:
    // starting inside a free run, the part before `next` comes last.
    let open = taken("........");
    assert_eq!(find_free_run(&open, 3, 8, 5, true), Some(3));
    assert_eq!(find_free_run(&open, 4, 8, 5, true), None);
    assert_eq!(find_free_run(&open, 4, 8, 4, true), Some(4));
    assert_eq!(find_free_run(&open, 0, 8, 8, true), Some(0));
    assert_eq!(
        find_free_run(&open, 1, 8, 8, true),
        None,
        "the run lies across the start of the search"
    );
    assert_eq!(find_free_run(&[], 0, 0, 1, true), None);
}

#[test]
fn the_heaps_ranges_are_named_against_an_address() {
    let start = 0x7730_0000_0000;
    let span = GpuSpan {
        start,
        bytes: 0x100,
        step: 0x20,
        sampler: false,
    };
    GPU_SPANS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(span);
    let text = near_heaps(start + 0x40);
    assert!(
        text.contains("; view heap 0x773000000000+0x100: inside, slot 2"),
        "{text}"
    );
    let text = near_heaps(start + 0x120);
    assert!(
        text.contains("; view heap 0x773000000000+0x100: 0x20 past its end (slot 9)"),
        "{text}"
    );
    let text = near_heaps(start - 8);
    assert!(
        text.contains("; view heap 0x773000000000+0x100: 0x8 below"),
        "{text}"
    );
}

#[cfg(feature = "diagnostics")]
#[test]
fn drawstat_counters_keep_their_numbers() {
    use drawstat::*;
    assert_eq!(
        [
            TABLES,
            TABLES_T,
            STRIPE_LOOKS,
            MIRRORS_MADE,
            MADE_BUFFERS,
            MIRRORS_MADE_T,
            LOCK_WAITS,
            LOCK_T
        ],
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(
        [
            READABLE,
            READABLE_T,
            BUFFER_OWNED,
            BUFFER_REFRESH,
            BUFFER_NONE,
            TEXTURE
        ],
        [8, 9, 10, 11, 12, 13]
    );
    assert_eq!(
        [TEXTURE_UNORDERED, OTHER, FIND_ROOT_SRV, SLOTS_ROOT_UAVS],
        [15, 16, 17, 18]
    );
    assert_eq!(
        [LIST_BINDS, LIST_T, LIST_NONE, LIST_DROPPED, LIST_TABLES],
        [19, 20, 21, 22, 23]
    );
    assert_eq!(
        [
            LIST_STAGED,
            LIST_CONSTANT,
            LIST_SINGLE,
            LIST_NULL,
            LIST_ELSEWHERE,
            LIST_SINGLES
        ],
        [24, 25, 26, 27, 28, 29]
    );
    assert_eq!(
        [FINDS, FIND_KINDS, RESOLVED_STAGED, RESOLVED_MEMO],
        [30, 8, 38, 39]
    );
    assert_eq!(
        [CHECK_COMPARED, CHECK_DIFFERENT, CHECK_DIFFERENT_TOLD],
        [40, 41, 42]
    );
    assert_eq!(
        [
            TEXTURE_RESOLVED,
            KEPT_TEXTURE_CHECKS,
            KEPT_TEXTURE_MISMATCHES
        ],
        [43, 44, 45]
    );
    assert_eq!(
        [
            TARGETS_NOTED,
            TARGETS_SKIPPED,
            TARGETS_COMPARED,
            TARGETS_DIFFERENT
        ],
        [46, 47, 48, 49]
    );
    assert_eq!(
        [
            REFRESHES,
            COPIES_HELD,
            COPIES_HELD_AGAIN,
            REPEAT_COMPARED,
            REPEAT_DIFFERENT,
            SIGHTS
        ],
        [53, 54, 55, 56, 57, 58]
    );
    assert_eq!(
        [
            CONSTANTS_OFF_256,
            CONSTANTS_NOT_VIEWED,
            CONSTANTS_FILLED,
            CONSTANTS_MADE
        ],
        [64, 65, 66, 67]
    );
    assert_eq!(
        [CONSTANTS_OTHER_RECORD, CONSTANTS_OTHER_KIND, CONSTANTS_NULL],
        [68, 69, 70]
    );
    assert_eq!(
        [
            OWNED_FIRST,
            OWNED_AGAIN,
            OWNED_OBJECT,
            UNORDERED_DECLARED,
            RESOLVED_FED,
            TEXTURE_KEPT
        ],
        [71, 72, 73, 74, 75, 76]
    );
    // The ranges other files index: the finds by asker, the sights.
    const {
        assert!(FINDS + FIND_KINDS <= RESOLVED_STAGED);
        assert!(SIGHTS + 6 <= CONSTANTS_OFF_256);
    }
}
