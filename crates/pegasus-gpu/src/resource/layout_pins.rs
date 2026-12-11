//! Pins of the sizes, formats and footprints, taken from the code before its
//! rewrite: descriptions are built as the title's 14 words, and the answers
//! are compared as text or as a hash of their text.

use super::*;
use core::fmt::Write;

/// The placements of `descs` one after another, into `out`.
fn place_all(out: &mut AllocationInfo, descs: &[ResourceDesc]) {
    let count = descs.len() as u32;
    allocation_info(out, std::ptr::null(), 0, count, descs.as_ptr());
}

/// The placements of the first `count` of `descs`, into `out` and each into `each`.
fn place_each(
    out: &mut AllocationInfo,
    descs: &[ResourceDescV1],
    count: u32,
    each: &mut [AllocationInfo1],
) {
    let firsts = each.as_mut_ptr();
    allocation_info2(out, std::ptr::null(), 0, count, descs.as_ptr(), firsts);
}

/// The base offset the footprints are asked at.
const BASE_OFFSET: u64 = 0x1234;
/// What an output holds before a call that should overwrite it.
const UNWRITTEN: u64 = 1;

/// A description from its fields, laid out as `D3D12_RESOURCE_DESC`.
#[allow(clippy::too_many_arguments)]
fn words(
    dimension: u32,
    align: u64,
    width: u64,
    height: u32,
    depth: u16,
    mips: u16,
    format: u32,
    samples: u32,
    layout: u32,
    flags: u32,
) -> [u32; 14] {
    let mut w = [0u32; 14];
    w[0] = dimension;
    w[2] = align as u32;
    w[3] = (align >> 32) as u32;
    w[4] = width as u32;
    w[5] = (width >> 32) as u32;
    w[6] = height;
    w[7] = u32::from(depth) | u32::from(mips) << 16;
    w[8] = format;
    w[9] = samples;
    w[11] = layout;
    w[12] = flags;
    w
}

fn desc(w: [u32; 14]) -> ResourceDesc {
    // SAFETY: 56 bytes laid out as the description.
    unsafe { w.as_ptr().cast::<ResourceDesc>().read_unaligned() }
}

/// FNV-1a of a text.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Descriptions of every kind the pins ask about.
fn cases() -> Vec<[u32; 14]> {
    let mut all = vec![
        words(1, 0, 1000, 1, 1, 1, 0, 1, 1, 0),
        words(1, 0, 0, 1, 1, 1, 0, 1, 1, 0),
        words(1, 0x10000, 0x20_0000, 1, 1, 1, 0, 1, 1, 4),
        words(1, 3, 64, 1, 1, 1, 0, 1, 1, 0),
        words(3, 0, 256, 256, 1, 1, 28, 1, 0, 0),
        words(3, 0, 256, 256, 1, 0, 28, 1, 0, 0),
        words(3, 0, 1920, 1080, 1, 1, 28, 1, 0, 1),
        words(3, 0, 1920, 1080, 1, 1, 40, 1, 0, 2),
        words(3, 0, 1920, 1080, 1, 1, 40, 1, 0, 6),
        words(3, 0, 1024, 1024, 6, 11, 71, 1, 0, 0),
        words(3, 0, 1024, 1024, 1, 0, 77, 1, 0x100 | 9, 0),
        words(3, 0, 1024, 512, 1, 1, 98, 1, 1, 0),
        words(3, 0, 1280, 720, 1, 1, 10, 4, 0, 1),
        words(3, 0x40_0000, 1280, 720, 1, 1, 28, 4, 0, 1),
        words(3, 0, 333, 77, 3, 4, 2, 1, 0, 0),
        words(3, 0, 64, 64, 1, 1, 118, 1, 0, 2),
        words(3, 0, 64, 64, 1, 1, 0, 1, 0, 0),
        words(3, 0, 64, 64, 1, 1, 130, 1, 0, 0),
        words(3, 0, 64, 64, 1, 1, 28, 1, 0x200, 0),
        words(3, 0x3000, 64, 64, 1, 1, 28, 1, 0, 0),
        words(2, 0, 4096, 1, 4, 0, 28, 1, 0, 0),
        words(4, 0, 128, 128, 32, 0, 28, 1, 0, 0),
        words(4, 0, 128, 128, 32, 3, 72, 1, 1, 0),
        words(5, 0, 128, 128, 1, 1, 28, 1, 0, 0),
        words(3, 0, 1 << 40, 1, 1, 1, 28, 1, 0, 0),
        words(3, 0, 7, 9, 2, 3, 189, 1, 0, 0),
        words(3, 0, 7, 9, 2, 3, 190, 1, 0, 0),
    ];
    for format in [1, 9, 24, 49, 61, 67, 70, 80, 83, 86, 95, 115, 116, 119, 191] {
        all.push(words(3, 0, 100, 60, 2, 0, format, 1, 0, 0));
        all.push(words(3, 0, 100, 60, 1, 1, format, 1, 1, 0));
    }
    all
}

fn one_info(w: [u32; 14]) -> AllocationInfo {
    let d = desc(w);
    let mut out = AllocationInfo {
        size: 1,
        alignment: 1,
    };
    allocation_info(&mut out, std::ptr::null(), 0, 1, &d);
    out
}

#[test]
fn pin_formats_by_number() {
    let elements: String = (0..=200)
        .map(|f| format!("{f}:{:?};", element(f)))
        .collect();
    let families: String = (0..=200).map(|f| format!("{f}:{};", family(f))).collect();
    assert_eq!(fnv(&elements), 9924727409851890861, "elements {elements}");
    assert_eq!(fnv(&families), 11912588691511757560, "families {families}");
    for f in 0..=200 {
        let want = match f {
            118 => 45,
            119 => 46,
            120 => 47,
            other => other,
        };
        assert_eq!(pc_format(f), want);
    }
    assert_eq!(SRGB, [(29, 28), (91, 87), (93, 88)]);
    assert_eq!(DEPTH_FORMATS, [(20, 19), (40, 39), (45, 44), (55, 53)]);
}

#[test]
fn pin_allocation_info_one_by_one_and_placed() {
    let each: String = cases()
        .into_iter()
        .map(|w| format!("{:?};", one_info(w)))
        .collect();
    assert_eq!(fnv(&each), 10397675600352888859, "each {each}");
    // Placed one after another, and with an unknown one among them.
    let mut descs: Vec<ResourceDesc> = cases()
        .into_iter()
        .map(desc)
        .filter(|d| footprint(d).is_some())
        .collect();
    let mut out = AllocationInfo {
        size: 1,
        alignment: 1,
    };
    place_all(&mut out, &descs);
    assert_eq!(
        format!("{out:?}"),
        "AllocationInfo { size: 4398137409536, alignment: 4194304 }",
        "all placed"
    );
    descs.insert(3, desc(words(1, 0, 0, 1, 1, 1, 0, 1, 1, 0)));
    place_all(&mut out, &descs);
    assert_eq!(
        out,
        AllocationInfo {
            size: u64::MAX,
            alignment: 0
        }
    );
    allocation_info(&mut out, std::ptr::null(), 0, 0, std::ptr::null());
    assert_eq!(
        out,
        AllocationInfo {
            size: 0,
            alignment: 64 << 10
        }
    );
}

#[test]
fn pin_allocation_info2_places_each() {
    let picked: Vec<ResourceDescV1> = cases()
        .into_iter()
        .map(|w| ResourceDescV1::from_desc(desc(w)))
        .collect();
    let mut each = vec![
        AllocationInfo1 {
            offset: UNWRITTEN,
            alignment: UNWRITTEN,
            size: UNWRITTEN
        };
        picked.len()
    ];
    let mut out = AllocationInfo {
        size: 1,
        alignment: 1,
    };
    place_each(&mut out, &picked, 4, &mut each);
    assert_eq!(
        format!("{out:?} {:?}", &each[..4]),
        "AllocationInfo { size: 18446744073709551615, alignment: 0 } [AllocationInfo1 { offset: 0, alignment: 65536, size: 65536 }, AllocationInfo1 { offset: 18446744073709551615, alignment: 0, size: 18446744073709551615 }, AllocationInfo1 { offset: 1, alignment: 1, size: 1 }, AllocationInfo1 { offset: 1, alignment: 1, size: 1 }]"
    );
    let known: Vec<ResourceDescV1> = picked
        .iter()
        .copied()
        .filter(|d| footprint(&d.as_desc()).is_some() && !d.is_sampler_feedback())
        .collect();
    place_each(&mut out, &known, known.len() as u32, &mut each);
    assert_eq!(
        fnv(&format!("{out:?} {:?}", &each[..known.len()])),
        9861522468007510668
    );
}

#[test]
fn pin_copyable_footprints() {
    let mut text = String::new();
    for w in cases() {
        let d = desc(w);
        for (first, count) in [(0u32, 1u32), (0, 4), (2, 3), (10, 2), (60, 8)] {
            let n = count as usize;
            let mut layouts = vec![NO_FOOTPRINT; n];
            let mut rows = vec![7u32; n];
            let mut sizes = vec![7u64; n];
            let mut sum = 7u64;
            let outputs = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            let (into_layouts, into_rows, into_sizes) = outputs;
            copyable_footprints(
                std::ptr::null(),
                &d,
                first,
                count,
                BASE_OFFSET,
                into_layouts,
                into_rows,
                into_sizes,
                &raw mut sum,
            );
            let _ = write!(
                text,
                "{first}+{count}: {layouts:?} {rows:?} {sizes:?} {sum};"
            );
            for l in &layouts {
                let _ = write!(text, "{:?} {:?};", l.bytes(), l.host_rows());
            }
        }
    }
    assert_eq!(fnv(&text), 15213824719969119674, "{text}");
    // Null outputs and a null description.
    let mut sum = 7u64;
    copyable_footprints(
        std::ptr::null(),
        std::ptr::null(),
        0,
        3,
        0,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        &raw mut sum,
    );
    assert_eq!(sum, u64::MAX);
    let d = desc(words(3, 0, 64, 64, 1, 1, 28, 1, 0, 0));
    copyable_footprints(
        std::ptr::null(),
        &d,
        0,
        1,
        0,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
}

/// What a texture layout says, through its public fields and methods only: its description
/// and shape, and per level its place, size and the offsets of a few elements.
fn layout_meaning(layout: &pegasus_formats::texture::Layout) -> String {
    let mut text = format!(
        "{:?} block {:?} thick {} slices {} slice {} size {} align {} tail from {} addressable {}:",
        layout.desc,
        layout.block,
        layout.thick,
        layout.slices,
        layout.slice_size,
        layout.size,
        layout.alignment,
        layout.first_tail_mip,
        layout.addressable()
    );
    for (level, mip) in (0u32..).zip(&layout.mips) {
        let _ = write!(
            text,
            " {mip:?} depth {} from {}",
            layout.subresource_depth(level),
            layout.bytes_from(level)
        );
        let last = |n: u32| n.saturating_sub(1);
        for (x, y, z) in [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (last(mip.width), last(mip.height), last(mip.depth)),
        ] {
            let _ = write!(text, " {:?}", layout.offset(level, x, y, z));
        }
    }
    text
}

#[test]
fn pin_placed_descriptions() {
    let mut text = String::new();
    for w in cases() {
        let mut dirty = w;
        dirty[1] = 0xdead_beef;
        dirty[13] = 0x1234;
        let _ = write!(
            text,
            "{:?} {:?} {};",
            placed_desc_key(&dirty) == w,
            placed_bytes(&w),
            placed_layout(&w).map_or_else(|| "no layout".to_owned(), |l| layout_meaning(&l))
        );
        for first in [0u32, 1, 3, 9, 70] {
            let _ = write!(
                text,
                "{first}: {:?} {:?};",
                placed_desc_from(&w, first, 11),
                placed_bytes_from(&w, first)
            );
        }
        let _ = write!(text, "{:?};", placed_host_desc(&w));
    }
    assert_eq!(fnv(&text), 350109355645755263, "{text}");
    let views: Vec<[u32; 6]> = (0..=12)
        .flat_map(|kind| [[0, kind, 0, 0, 3, 0], [0, kind, 0, 0, 40, 0]])
        .collect();
    let firsts: Vec<u32> = views.iter().map(|v| first_mip(v)).collect();
    assert_eq!(
        format!("{firsts:?}"),
        "[0, 0, 0, 0, 0, 0, 0, 0, 3, 15, 3, 15, 0, 0, 0, 0, 3, 15, 3, 15, 3, 15, 0, 0, 0, 0]"
    );
    assert_eq!(first_mip(&[0, 4, 0]), 0);
    assert_eq!(first_mip(&[]), 0);
}

#[test]
fn pin_memory_and_heaps() {
    let mut text = String::new();
    for size in [1u64, 0xffff, 0x1_0000, (2 << 20) - 1, 2 << 20, 1 << 33] {
        for alignment in [0u64, 1, 0x1000, 0x1_0000, 0x40_0000] {
            for kind in [0u32, 1, 2, 3, 4] {
                let _ = write!(
                    text,
                    "{:#x};",
                    resource_attributes(AllocationInfo { size, alignment }, kind)
                );
            }
        }
    }
    assert_eq!(fnv(&text), 10214116720011489309, "{text}");
    assert_eq!(Memory::zeroed(0, 16).err(), Some(E_INVALIDARG));
    assert_eq!(Memory::zeroed(64, 3).err(), Some(E_INVALIDARG));
    let m = Memory::zeroed(0x3000, 0x1000).unwrap();
    assert_eq!(m.address() % 0x1000, 0);
    // SAFETY: the memory is ours, 0x3000 bytes.
    assert!(
        unsafe { std::slice::from_raw_parts(m.address() as *const u8, 0x3000) }
            .iter()
            .all(|&b| b == 0)
    );
    drop(m);

    let mut heap_made: This = std::ptr::null();
    let out = &mut heap_made;
    assert_eq!(
        create_heap(std::ptr::null(), std::ptr::null(), &HEAP_IIDS[0], out),
        E_INVALIDARG
    );
    let props = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let odd = HeapDesc {
        size: 0x10000,
        properties: props,
        alignment: 3,
        flags: 0,
    };
    assert_eq!(
        create_heap(std::ptr::null(), &odd, &HEAP_IIDS[0], out),
        E_INVALIDARG
    );
    let empty = HeapDesc {
        size: 0,
        properties: props,
        alignment: 0,
        flags: 0,
    };
    assert_eq!(
        create_heap(std::ptr::null(), &empty, &HEAP_IIDS[0], out),
        E_INVALIDARG
    );
    let good = HeapDesc {
        size: 0x30000,
        properties: props,
        alignment: 0,
        flags: 0x4,
    };
    assert_eq!(
        create_heap(std::ptr::null(), &good, &HEAP_IIDS[0], out),
        S_OK
    );
    assert!(!heap_made.is_null());
    let out = heap_made;
    let mut back = HeapDesc {
        size: 1,
        properties: props,
        alignment: 1,
        flags: 1,
    };
    heap_desc(out, &mut back);
    assert_eq!(format!("{back:?}"), format!("{good:?}"));
    heap_desc(out, std::ptr::null_mut());
    let mut again: This = std::ptr::null();
    assert_eq!(heap_query(out, &PAGEABLE_IIDS[1], &mut again), S_OK);
    assert_eq!(again, out);
    assert_eq!(heap_release(out), 1);
    assert_eq!(heap_release(out), 0);
}

#[test]
fn pin_layout_and_mips() {
    let text: String = cases()
        .into_iter()
        .map(|raw| {
            let d = desc(raw);
            let t = texture_layout(&d).map(|t| (t.size, t.alignment));
            format!("{t:?} {} {:?};", mip_count(&d), footprint(&d))
        })
        .collect();
    assert_eq!(fnv(&text), 13935391106191936404, "{text}");
}
