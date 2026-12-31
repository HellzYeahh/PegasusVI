//! Pins of the title objects' bookkeeping, taken from the code before its
//! rewrite: what the creation entry points leave behind and what the
//! functions other modules call answer for it, the host copies and twins made
//! on the test machine's card, and the host description of every kind of
//! texture. Run once as is and once with `PEGASUS_UAV_DEPTH=0` to pin both
//! kinds of card (native unordered access to depth, or a colour twin). The
//! layout tracking of a host texture is pinned on a WARP device.

use super::*;

/// A description from its fields, laid made as `D3D12_RESOURCE_DESC` words.
#[allow(clippy::too_many_arguments)]
fn words(
    dimension: u32,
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
    // SAFETY: 56 bytes laid made as the description.
    unsafe { w.as_ptr().cast::<ResourceDesc>().read_unaligned() }
}

fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

const DEFAULT_HEAP: HeapProperties = HeapProperties {
    kind: 1,
    cpu_pages: 0,
    pool: 0,
    creation_nodes: 1,
    visible_nodes: 1,
};

fn committed_of(w: [u32; 14]) -> This {
    let d = desc(w);
    let mut made: This = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &DEFAULT_HEAP,
        0x4,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut made,
    );
    assert_eq!(hr, S_OK);
    assert!(!made.is_null());
    made
}

/// Device method 0x428 at `address` for `device` (null: an object of the
/// layer's own), with no clear value; the object goes to `made`.
fn at_address(device: This, address: u64, desc: &ResourceDescV1, made: &mut This) -> HRESULT {
    let iid = &RESOURCE_IIDS[0];
    create_at_address(device, address, desc, 0, std::ptr::null(), iid, made)
}

/// What the answers to a title object say, as one line.
fn answers(this: This) -> String {
    format!(
        "creation {:?} evented {} addressed {} fills {} views {} waits {} made {} wrote {} lock {:?} depth+ua {} twin {} \
         native {} memory {} bytes {:?} resource {} stands {}",
        creation(this),
        evented(this),
        addressed(this),
        title_fills(this),
        made_for_views(this),
        host_waits(this),
        host_copy_made(this).is_some(),
        host_wrote(this),
        lock_excluded(this),
        depth_and_unordered(this),
        uses_depth_twin(this),
        native_depth_uav(this),
        texture_memory(this).is_some(),
        buffer_bytes(this).map(|(_, n)| n),
        is_resource(this),
        stands_in(this),
    )
}

#[test]
fn pin_null_answers() {
    let null: This = std::ptr::null();
    assert!(!stands_in(null));
    assert!(!depth_and_unordered(null));
    assert!(!native_depth_uav(null));
    assert!(!uses_depth_twin(null));
    assert!(twin_resource(null).is_none());
    assert!(twin_plane_resource(null).is_none());
    assert!(!evented(null));
    assert!(!addressed(null));
    assert!(alias_of(null).is_none());
    assert!(!made_for_views(null));
    assert!(!title_fills(null));
    assert!(!follow_locks(null));
    assert!(!host_waits(null));
    assert!(host_resource(null).is_none());
    assert!(host_copy(null).is_none());
    assert!(host_side(null).is_none());
    assert!(!host_wrote(null));
    assert!(!note_host_written(null));
    assert!(host_copy_made(null).is_none());
    assert!(!is_resource(null));
    assert!(texture_memory(null).is_none());
    assert!(buffer_bytes(null).is_none());
}

#[test]
fn pin_committed_buffer() {
    let this = committed_of(words(1, 4096, 1, 1, 1, 0, 1, 1, 0));
    assert_eq!(
        answers(this),
        "creation Committed evented false addressed false fills false views false waits false made false wrote false \
         lock None depth+ua false twin false native false memory false bytes Some(4096) resource true stands false"
    );
    let (data, _) = buffer_bytes(this).unwrap();
    assert_eq!(gpu_address(this), data as u64);
    let mut props = HeapProperties {
        kind: 9,
        cpu_pages: 9,
        pool: 9,
        creation_nodes: 9,
        visible_nodes: 9,
    };
    let mut flags = 7u32;
    assert_eq!(heap_properties(this, &mut props, &mut flags), S_OK);
    assert_eq!(format!("{props:?} {flags}"), format!("{DEFAULT_HEAP:?} 4"));
    assert_eq!(
        heap_properties(this, std::ptr::null_mut(), std::ptr::null_mut()),
        S_OK
    );
    let mut back = desc([0; 14]);
    resource_desc(this, &mut back);
    assert_eq!(
        format!("{back:?}"),
        format!("{:?}", desc(words(1, 4096, 1, 1, 1, 0, 1, 1, 0)))
    );
    resource_desc(this, std::ptr::null_mut());
    let mut mapped: *mut u8 = std::ptr::null_mut();
    assert_eq!(map(this, 0, std::ptr::null(), &mut mapped), S_OK);
    assert_eq!(mapped, data);
    assert_eq!(map(this, 0, std::ptr::null(), std::ptr::null_mut()), S_OK);
    unmap(this, 0, std::ptr::null());
    let mut again: This = std::ptr::null();
    assert_eq!(resource_query(this, &RESOURCE_IIDS[0], &mut again), S_OK);
    assert_eq!(again, this);
    assert_eq!(resource_release(this), 1);
    assert_eq!(resource_release(this), 0);
}

/// Runs `f` as on a card that gives depth textures native unordered access
/// (`native`) or one that does not, whatever the test machine's card says.
/// The host device is made first.
fn on_card<T>(native: bool, f: impl FnOnce() -> T) -> T {
    let _ = crate::host::host();
    CARD_NATIVE.with(|c| c.set(Some(native)));
    let answer = f();
    CARD_NATIVE.with(|c| c.set(None));
    answer
}

/// Whether the test machine's card really gives depth textures native
/// unordered access (it makes such a host copy).
fn card_makes_native() -> bool {
    let _ = crate::host::host();
    crate::agility12::uav_of_depth_stencil_enabled()
}

/// The host texture's format and flags.
fn host_format(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> (i32, i32) {
    // SAFETY: asking a live texture for its description.
    let d = unsafe { texture.GetDesc() };
    (d.Format.0, d.Flags.0)
}

/// A title texture's host side as one line: its host copy's format, flags,
/// shape and rest; its twins' formats, flags, rests, and through buffer.
fn host_line(this: This) -> String {
    let Some((host, twin)) = host_side(this) else {
        return String::from("none");
    };
    let mut described = format!(
        "host {:?} {:?} {:?} {:?}",
        host_format(&host.texture),
        host.bind_flags(),
        host.extent(),
        host.resting_state()
    );
    if let Some(t) = twin {
        described += &format!(
            "; twin {:?} {:?} {:?} plane {:?} through {} rows {}",
            host_format(&t.colour.texture),
            t.colour.resting_state(),
            t.colour.extent(),
            t.plane
                .as_ref()
                .map(|p| (host_format(&p.texture), p.resting_state())),
            t.through.is_some(),
            t.through_rows.len()
        );
        assert_eq!(
            twin_resource(this).map(|r| r as *const _),
            Some(&raw const t.colour.texture)
        );
        assert_eq!(
            twin_plane_resource(this).map(|r| r as *const _),
            t.plane.as_ref().map(|p| &raw const p.texture)
        );
    } else {
        assert!(twin_resource(this).is_none());
        assert!(twin_plane_resource(this).is_none());
    }
    described
}

#[test]
fn pin_committed_textures() {
    // A plain texture the title fills.
    let plain = committed_of(words(3, 256, 128, 1, 1, 28, 1, 0, 0));
    assert_eq!(
        answers(plain),
        "creation Committed evented true addressed false fills true views false waits true made false wrote false \
         lock None depth+ua false twin false native false memory true bytes None resource true stands false"
    );
    assert_eq!(
        shape(plain),
        "2D 256x128x1 levels 1 format 28 flags 0x0 samples 1"
    );
    assert_eq!(texture_memory(plain).unwrap().0 as u64, gpu_address(plain));
    assert!(host_resource(plain).is_some());
    assert!(!host_waits(plain));
    assert!(host_copy_made(plain).is_some());
    assert_eq!(host_line(plain), "host (28, 0) 0 [1, 1, 1] None");
    assert!(std::sync::Arc::ptr_eq(
        &host_copy(plain).unwrap(),
        &host_copy_made(plain).unwrap()
    ));
    assert!(follow_locks(plain));
    assert!(!follow_locks(plain));
    assert!(note_host_written(plain));
    assert!(!note_host_written(plain));
    assert!(host_wrote(plain));
    assert_eq!(resource_release(plain), 0);

    // An sRGB target the host writes as unordered access, a stand-in format.
    let srgb = committed_of(words(3, 64, 64, 1, 2, 29, 1, 0, 5));
    assert_eq!(host_line(srgb), "host (27, 5) 5 [2, 1, 1] None");
    assert!(!stands_in(srgb));
    assert_eq!(resource_release(srgb), 0);

    for native in [false, true] {
        on_card(native, || depth_on_card(native));
    }
    // Plain depth without unordered access.
    let plain_depth = committed_of(words(3, 64, 64, 1, 1, 40, 1, 0, 2));
    assert_eq!(host_line(plain_depth), PLAIN_DEPTH_LINE);
    assert!(!depth_and_unordered(plain_depth));
    assert_eq!(resource_release(plain_depth), 0);

    let msaa = committed_of(words(3, 64, 64, 1, 1, 28, 4, 0, 1));
    assert_eq!(lock_excluded(msaa), Some("multisampled"));
    assert_eq!(
        shape(msaa),
        "2D 64x64x1 levels 1 format 28 flags 0x1 samples 4"
    );
    assert_eq!(resource_release(msaa), 0);

    let volume = committed_of(words(4, 32, 16, 8, 3, 28, 1, 0, 0));
    assert_eq!(
        shape(volume),
        "3D 32x16x8 levels 3 format 28 flags 0x0 samples 1"
    );
    assert_eq!(host_line(volume), "host (28, 0) 0 [3, 1, 1] None");
    assert_eq!(resource_release(volume), 0);
    let line = committed_of(words(2, 32, 1, 4, 1, 28, 1, 0, 0));
    assert_eq!(
        shape(line),
        "1D 32x1x4 levels 1 format 28 flags 0x0 samples 1"
    );
    assert_eq!(resource_release(line), 0);
}

// Not observed: the test machine's card gives no native unordered access to
// depth. From the host description pinned above (flags kept, typeless format).
/// A depth texture shaders write too, on either kind of card: a colour twin
/// on one without native unordered access to depth.
fn depth_on_card(native: bool) {
    let depth = committed_of(words(3, 64, 64, 1, 1, 40, 1, 0, 6));
    let twin_answers = if native {
        "creation Committed evented false addressed false fills false views false waits true made false wrote false \
         lock Some(\"depth\") depth+ua true twin false native true memory true bytes None resource true stands false"
    } else {
        "creation Committed evented false addressed false fills false views false waits true made false wrote false \
         lock Some(\"depth\") depth+ua true twin true native false memory true bytes None resource true stands false"
    };
    assert_eq!(answers(depth), twin_answers);
    assert_eq!(object_at(gpu_address(depth)), Some(ObjectThere::HostTarget));
    // As a native card, a card that has no such access refuses the host copy.
    let want = match (native, card_makes_native()) {
        (true, true) => NATIVE_DEPTH_LINE,
        (true, false) => "none",
        (false, _) => TWIN_DEPTH_LINE,
    };
    assert_eq!(host_line(depth), want, "native {native}");
    assert!(!host_waits(depth));
    let address = gpu_address(depth);
    assert_eq!(resource_release(depth), 0);
    assert_eq!(object_at(address), None);

    // Depth with a stencil plane: twins for both planes on every card.
    for (format, want) in [(45u32, STENCIL_LINE_24), (118, STENCIL_LINE_16)] {
        let stencil = committed_of(words(3, 64, 32, 2, 3, format, 1, 0, 6));
        assert!(uses_depth_twin(stencil));
        assert!(!native_depth_uav(stencil));
        assert_eq!(host_line(stencil), want, "format {format}");
        assert_eq!(resource_release(stencil), 0);
    }
    // A single-plane 16-bit depth texture and a multisampled one.
    let d16 = committed_of(words(3, 64, 64, 1, 1, 55, 1, 0, 6));
    assert_eq!(
        (native_depth_uav(d16), uses_depth_twin(d16)),
        (native, !native)
    );
    assert_eq!(resource_release(d16), 0);
    let msaa = committed_of(words(3, 64, 64, 1, 1, 40, 4, 0, 6));
    assert_eq!(
        (native_depth_uav(msaa), uses_depth_twin(msaa)),
        (false, true)
    );
    assert_eq!(host_side(msaa).map(|(_, twin)| twin.is_some()), Some(false));
    assert_eq!(resource_release(msaa), 0);
}

const NATIVE_DEPTH_LINE: &str = "host (39, 6) 6 [1, 1, 1] None";
const TWIN_DEPTH_LINE: &str =
    "host (39, 2) 2 [1, 1, 1] None; twin (39, 4) Some(8) [1, 1, 1] plane None through false rows 0";
const STENCIL_LINE_24: &str = "host (44, 2) 2 [3, 2, 2] None; twin (60, 4) Some(8) [3, 2, 1] plane Some(((39, 4), Some(8))) through true rows 6";
const STENCIL_LINE_16: &str = "host (44, 2) 2 [3, 2, 2] None; twin (60, 4) Some(8) [3, 2, 1] plane Some(((53, 4), Some(8))) through true rows 6";
const PLAIN_DEPTH_LINE: &str = "host (39, 2) 2 [1, 1, 1] None";

#[test]
fn pin_objects_at_addresses() {
    let address = title_memory(0x3_0000);
    let device = 0x10usize as This;
    let texture = ResourceDescV1::from_desc(desc(words(3, 64, 64, 1, 1, 28, 1, 0, 0)));
    let mut made: This = std::ptr::null();
    assert_eq!(object_at(address), None);
    assert_eq!(at_address(device, address, &texture, &mut made), S_OK);
    assert_eq!(
        answers(made),
        "creation Address evented true addressed true fills true views false waits true made false wrote false \
         lock None depth+ua false twin false native false memory true bytes None resource true stands false"
    );
    assert_eq!(gpu_address(made), address);
    assert_eq!(object_at(address), Some(ObjectThere::TitleObject));
    let found = textures_at(address);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].resource, made);
    assert!(!found[0].for_views);
    assert!(found[0].host.is_none());
    // A second object there, and a target the title does not fill.
    let mut second: This = std::ptr::null();
    assert_eq!(at_address(device, address, &texture, &mut second), S_OK);
    assert_eq!(textures_at(address).len(), 2);
    assert_eq!(resource_release(made), 0);
    assert_eq!(object_at(address), Some(ObjectThere::TitleObject));
    assert_eq!(resource_release(second), 0);
    assert_eq!(object_at(address), None);
    assert!(textures_at(address).is_empty());

    // Without a device the object is not the title's own at that address.
    let mut loose: This = std::ptr::null();
    assert_eq!(
        at_address(std::ptr::null(), address, &texture, &mut loose),
        S_OK
    );
    assert_eq!(object_at(address), None);
    assert!(addressed(loose));
    assert_eq!(creation(loose), MadeBy::Address);
    assert_eq!(resource_release(loose), 0);
}

#[test]
fn pin_views_placed_over_a_target() {
    // R32_UINT target, then a view of it as R9G9B9E5 placed at its memory.
    let target = committed_of(words(3, 32, 32, 1, 1, 42, 1, 0, 1));
    let address = gpu_address(target);
    let view = words(3, 32, 32, 1, 1, 67, 1, 0, 0);
    let placed = texture_at(address, &view).expect("a texture for the view");
    assert!(made_for_views(placed));
    assert_eq!(creation(placed), MadeBy::PlacedView);
    assert_eq!(alias_of(placed), Some(target));
    assert_eq!(alias_of(target), None);
    let other_shape = texture_at(address, &words(3, 16, 32, 1, 1, 67, 1, 0, 0)).unwrap();
    assert_eq!(alias_of(other_shape), None);
    assert_eq!(
        cast_view_at(address, &view, 67).map(|r| r.map(|(t, _)| t)),
        crate::formatviews::pair(42, 67).then_some(Err(ViaCopy::NoCast))
    );
    assert_eq!(
        cast_view_at(address + 0x100, &view, 67).map(|r| r.map(|(t, _)| t)),
        None
    );
    let wide = words(3, 64, 32, 1, 1, 67, 1, 0, 0);
    assert_eq!(
        cast_view_at(address, &wide, 67).map(|r| r.map(|(t, _)| t)),
        crate::formatviews::pair(42, 67).then_some(Err(ViaCopy::ShapeDiffers))
    );
    assert_eq!(resource_release(target), 0);
    assert_eq!(alias_of(placed), None);
}

#[test]
fn pin_placed_in_heap() {
    let props = DEFAULT_HEAP;
    let heap_words = HeapDesc {
        size: 0x4_0000,
        properties: props,
        alignment: 0,
        flags: 0x4,
    };
    let mut heap: This = std::ptr::null();
    assert_eq!(
        create_heap(std::ptr::null(), &heap_words, &HEAP_IIDS[0], &mut heap),
        S_OK
    );
    let tex = desc(words(3, 64, 64, 1, 1, 28, 1, 0, 0));
    let mut made: This = std::ptr::null();
    let place = |offset: u64, made: &mut This| {
        create_placed(
            std::ptr::null(),
            heap,
            offset,
            &tex,
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            made,
        )
    };
    assert_eq!(place(0x100, &mut made), E_INVALIDARG);
    assert_eq!(place(0x4_0000, &mut made), E_INVALIDARG);
    assert_eq!(
        create_placed(
            std::ptr::null(),
            std::ptr::null(),
            0,
            &tex,
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut made
        ),
        E_INVALIDARG
    );
    assert_eq!(
        create_placed(
            std::ptr::null(),
            heap,
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut made
        ),
        E_INVALIDARG
    );
    assert_eq!(place(0x1_0000, &mut made), S_OK);
    assert_eq!(
        answers(made),
        "creation Heap evented true addressed false fills true views false waits true made false wrote false \
         lock None depth+ua false twin false native false memory true bytes None resource true stands false"
    );
    let mut props_out = HeapProperties {
        kind: 0,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let mut heap_flags = 0;
    heap_properties(made, &mut props_out, &mut heap_flags);
    assert_eq!(
        format!("{props_out:?} {heap_flags}"),
        format!("{props:?} 4")
    );
    // The resource holds a reference of the heap.
    assert_eq!(heap_release(heap), 1);
    assert_eq!(resource_release(made), 0);
}

#[test]
fn pin_committed_refusals() {
    let mut made: This = std::ptr::null();
    let d = desc(words(3, 64, 64, 1, 1, 28, 1, 0, 0));
    assert_eq!(
        create_committed(
            std::ptr::null(),
            std::ptr::null(),
            0,
            &d,
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut made
        ),
        E_INVALIDARG
    );
    let unknown = desc(words(1, 0, 1, 1, 1, 0, 1, 1, 0));
    assert_eq!(
        create_committed(
            std::ptr::null(),
            &DEFAULT_HEAP,
            0,
            &unknown,
            0,
            std::ptr::null(),
            &RESOURCE_IIDS[0],
            &mut made
        ),
        E_INVALIDARG
    );
}

#[test]
fn pin_custom_heap_properties() {
    let mut text = String::new();
    for nodes in [0u32, 1, 3] {
        for kind in 0u32..6 {
            let mut made = HeapProperties {
                kind: 9,
                cpu_pages: 9,
                pool: 9,
                creation_nodes: 9,
                visible_nodes: 9,
            };
            let back = custom_heap_properties(&mut made, std::ptr::null(), nodes, kind);
            assert_eq!(back, &raw mut made);
            text += &format!("{made:?};");
        }
    }
    assert_eq!(fnv(&text), fnv_expected_custom(), "{text}");
    assert!(custom_heap_properties(std::ptr::null_mut(), std::ptr::null(), 1, 1).is_null());
}

fn fnv_expected_custom() -> u64 {
    CUSTOM_HEAPS_FNV
}

const CUSTOM_HEAPS_FNV: u64 = 15167707985034924579;

/// The host description of every kind of title texture, on a card that
/// refuses stand-in formats (with or without native unordered access to depth).
#[test]
fn pin_host_descriptions_on_both_kinds_of_card() {
    for (native, want) in [(false, HOST_DESCS_TWIN_FNV), (true, HOST_DESCS_NATIVE_FNV)] {
        let text = on_card(native, || {
            layout::STAND_IN_REFUSED_OVERRIDE.with(|c| c.set(Some([true, true, true])));
            let mut text = String::new();
            for dimension in [2u32, 3, 4] {
                for title_format in [
                    2u32, 10, 19, 20, 28, 29, 39, 40, 41, 44, 45, 53, 55, 67, 87, 91, 93, 118, 119,
                    120,
                ] {
                    for flags in [0u32, 1, 2, 4, 5, 6, 8, 0xa, 0xe, 0x10, 0x30] {
                        for samples in [1u32, 4] {
                            let w =
                                words(dimension, 64, 32, 1, 1, title_format, samples, 0x100, flags);
                            text += &format!("{:?};", host_desc(&desc(w)));
                        }
                    }
                }
            }
            layout::STAND_IN_REFUSED_OVERRIDE.with(|c| c.set(None));
            text
        });
        assert_eq!(fnv(&text), want, "native {native} (len={})", text.len());
    }
}

const HOST_DESCS_NATIVE_FNV: u64 = 7972194067155931235;
const HOST_DESCS_TWIN_FNV: u64 = 7378701531494479981;

/// A WARP device, where the test machine has one.
fn warp() -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
    use windows::Win32::Graphics::Dxgi::IDXGIAdapter;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory4};
    // SAFETY: plain DXGI and device creation calls.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
        device
    }
}

fn warp_texture(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    mips: u16,
    slices: u16,
    flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
) -> windows::Win32::Graphics::Direct3D12::ID3D12Resource {
    use windows::Win32::Graphics::Direct3D12::*;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 16,
        Height: 16,
        DepthOrArraySize: slices,
        MipLevels: mips,
        Format: format,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a plain creation with our own made pointer.
    unsafe {
        (*device).CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &d,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut made,
        )
    }
    .expect("a WARP texture");
    made.unwrap()
}

#[test]
fn pin_host_texture_layouts_on_warp() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    let Some(device) = warp() else {
        eprintln!("no WARP device: host texture layouts not checked");
        return;
    };
    // 3 mips, 2 slices, one plane.
    let colour = HostTexture::new(
        warp_texture(
            &device,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            3,
            2,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        7,
    );
    assert_eq!(colour.extent(), [3, 2, 1]);
    assert_eq!(colour.bind_flags(), 1);
    assert_eq!(colour.resting_state(), None);
    assert!(colour.cast_formats().is_empty());
    assert!(!colour.event_fed());
    assert!(!colour.start_feeding());
    assert!(colour.start_feeding());
    assert!(colour.event_fed());
    colour.cast_view_made();
    let mut text = format!("{:?};", colour.barrier_ranges());
    let steps: [([u32; 6], u32); 9] = [
        ([1, 0, 0, 0, 0, 0], 7),
        ([1, 0, 0, 0, 0, 0], 3),
        ([4, 0, 0, 0, 0, 0], 2),
        ([0, 2, 1, 1, 0, 1], 5),
        ([99, 0, 0, 0, 0, 0], 9),
        ([0, 9, 0, 9, 0, 9], 4),
        ([u32::MAX, 0, 0, 0, 0, 0], 6),
        ([2, 1, 0, 2, 0, 1], 8),
        ([u32::MAX, 1, 0, 0, 0, 0], 1),
    ];
    for (sub, layout) in steps {
        colour.stated(sub, layout);
        text += &format!("{:?};", colour.barrier_ranges());
    }
    assert_eq!(fnv(&text), LAYOUTS_FNV, "{text}");

    // A depth-stencil format has two planes; one of the layer's own rests.
    let depth = HostTexture::own(
        warp_texture(
            &device,
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            1,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        0x8,
    );
    assert_eq!(depth.extent(), [1, 1, 2]);
    assert_eq!(depth.resting_state(), Some(0x8));
    assert_eq!(
        format!("{:?}", depth.barrier_ranges()),
        format!(
            "{:?}",
            vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON)]
        )
    );
    depth.stated([0, 1, 0, 1, 1, 1], 3);
    assert_eq!(
        format!("{:?}", depth.barrier_ranges()),
        "[([0, 0, 0, 0, 0, 0], 0), ([1, 0, 0, 0, 0, 0], 3)]"
    );
    let handle = HostTexture::at_handle(
        warp_texture(
            &device,
            DXGI_FORMAT_R8_UNORM,
            1,
            1,
            D3D12_RESOURCE_FLAG_NONE,
        ),
        0x40,
    );
    assert_eq!(handle.resting_state(), Some(0x40));
    assert_eq!(handle.bind_flags(), 0);
    assert_eq!(handle.extent(), [1, 1, 1]);
}

const LAYOUTS_FNV: u64 = 9511496232011237506;

/// Memory of our own for objects at an address, 64 KiB aligned.
/// `bytes` of zeroed title memory at an address no other test in the process is given, on
/// 64 KiB.
///
/// The tables these pins read are process-wide and keyed by address, and some entries outlive
/// the memory they name: a texture made for views placed in memory stays for the run
/// (`placed::PLACED`, and `TARGETS_AT` for a placed target), as it does in the game. Memory
/// taken from the Rust heap and dropped is handed to the next test that allocates, which then
/// finds another test's placed textures at its address. So this memory comes from one region
/// that is never freed, and each call gets a part of it no one else has had.
fn title_memory(bytes: usize) -> u64 {
    const REGION: usize = 8 << 20;
    const STEP: usize = 0x1_0000;
    static START: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    static USED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let start = *START.get_or_init(|| {
        let region: &'static mut [u8] = Vec::leak(vec![0u8; REGION + STEP]);
        (region.as_ptr() as usize).next_multiple_of(STEP)
    });
    let taken = bytes.next_multiple_of(STEP);
    let at = USED.fetch_add(taken, std::sync::atomic::Ordering::Relaxed);
    assert!(at + taken <= REGION, "the pins' title memory is used up");
    (start + at) as u64
}

#[test]
fn pin_events_reach_views_placed_at_an_object() {
    let device = 0x10usize as This;
    // Views placed first, then the title's object there.
    let address = title_memory(0x4_0000);
    let small = texture_at(address, &words(3, 32, 32, 1, 1, 28, 1, 0, 0)).unwrap();
    let large = texture_at(address, &words(3, 256, 256, 1, 1, 28, 1, 0, 0)).unwrap();
    assert_eq!((evented(small), evented(large)), (false, false));
    let object = ResourceDescV1::from_desc(desc(words(3, 64, 64, 1, 1, 28, 1, 0, 0)));
    let mut made: This = std::ptr::null();
    assert_eq!(at_address(device, address, &object, &mut made), S_OK);
    assert_eq!((evented(small), evented(large)), (true, false));
    let found: Vec<(bool, bool)> = textures_at(address)
        .iter()
        .map(|t| (t.for_views, t.resource == made))
        .collect();
    assert_eq!(found, [(true, false), (true, false), (false, true)]);

    // The title's object first, then a view placed there.
    let address2 = title_memory(0x4_0000);
    let mut out2: This = std::ptr::null();
    assert_eq!(at_address(device, address2, &object, &mut out2), S_OK);
    let after = texture_at(address2, &words(3, 16, 16, 1, 1, 28, 1, 0, 0)).unwrap();
    let wider = texture_at(address2, &words(3, 512, 512, 1, 1, 28, 1, 0, 0)).unwrap();
    assert_eq!((evented(after), evented(wider)), (true, false));
    assert_eq!(
        (creation(after), creation(wider)),
        (MadeBy::PlacedView, MadeBy::PlacedView)
    );
    // A target placed there is no texture the title fills: not evented.
    let target = texture_at(address2, &words(3, 16, 16, 1, 1, 28, 1, 0, 1)).unwrap();
    assert!(!evented(target));
    assert_eq!(textures_at(address2).len(), 3);
    assert_eq!(resource_release(made), 0);
    assert_eq!(resource_release(out2), 0);
}

#[test]
fn pin_two_targets_at_one_address() {
    let address = title_memory(0x2_0000);
    let target = ResourceDescV1::from_desc(desc(words(3, 64, 64, 1, 1, 28, 1, 0, 1)));
    let make = || {
        let mut made: This = std::ptr::null();
        assert_eq!(
            at_address(std::ptr::null(), address, &target, &mut made),
            S_OK
        );
        made
    };
    let first = make();
    let second = make();
    assert_eq!(object_at(address), Some(ObjectThere::HostTarget));
    // The table holds the second: releasing the first leaves it.
    assert_eq!(resource_release(first), 0);
    assert_eq!(object_at(address), Some(ObjectThere::HostTarget));
    assert_eq!(resource_release(second), 0);
    assert_eq!(object_at(address), None);
    // The other way round.
    let first = make();
    let second = make();
    assert_eq!(resource_release(second), 0);
    assert_eq!(object_at(address), None);
    assert_eq!(resource_release(first), 0);
    assert_eq!(object_at(address), None);
}

#[cfg(feature = "diagnostics")]
#[test]
fn pin_describe_at() {
    let device = 0x10usize as This;
    let address = title_memory(0x4_0000);
    let object = ResourceDescV1::from_desc(desc(words(3, 64, 64, 1, 1, 28, 1, 0, 0)));
    let mut made: This = std::ptr::null();
    assert_eq!(at_address(device, address, &object, &mut made), S_OK);
    let placed = texture_at(address, &words(3, 32, 32, 1, 1, 28, 1, 0, 0)).unwrap();
    let text = |viewed: Option<This>| {
        describe_at(address, viewed)
            .replace(&format!("{made:?}"), "OBJECT")
            .replace(&format!("{placed:?}"), "PLACED")
    };
    let none = text(None);
    let by_object = text(Some(made));
    let by_placed = text(Some(placed));
    assert!(
        none.starts_with(
            "the title's object lies there; object OBJECT 64x64x1 format 28 levels 1 flags 0x0"
        ),
        "{none}"
    );
    assert!(
        none.contains("; for placed views PLACED 32x32x1 format 28 levels 1 flags 0x0"),
        "{none}"
    );
    assert!(
        by_object.starts_with("the title's object lies there; the slot's view names OBJECT"),
        "{by_object}"
    );
    assert!(!by_object.contains("; object OBJECT"), "{by_object}");
    assert!(
        by_object.contains("; for placed views PLACED"),
        "{by_object}"
    );
    assert!(
        by_placed.starts_with("the title's object lies there; the slot's view names PLACED"),
        "{by_placed}"
    );
    assert!(by_placed.contains("; object OBJECT"), "{by_placed}");
    assert!(
        !by_placed.contains("for placed views PLACED"),
        "{by_placed}"
    );
    // Each texture's own words, up to what the texture events add.
    for (text, part) in [
        (
            &none,
            "OBJECT 64x64x1 format 28 levels 1 flags 0x0 (the title's object at an address; the title fills it), \
             contents from the title's events, host copy none, the host wrote it false, ",
        ),
        (
            &none,
            "PLACED 32x32x1 format 28 levels 1 flags 0x0 (made for placed views at an object's memory; the title \
             fills it), contents from the title's events, host copy none, the host wrote it false, ",
        ),
    ] {
        assert!(text.contains(part), "{text}");
    }
    assert_eq!(resource_release(made), 0);
    assert_eq!(
        describe_at(address, None).split("; ").next(),
        Some("no texture object lies there")
    );
}

#[test]
fn twin_plane_uav_used_tracks_stencil_only_vs_depth_plane_requests() {
    use std::sync::atomic::Ordering::Acquire;
    // Depth+stencil texture with ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS (flags = 6).
    // Format 45 = D24_UNORM_S8_UINT -> creates both colour (stencil) and plane (depth) twins.
    let stencil = committed_of(words(3, 64, 32, 1, 1, 45, 1, 0, 6));
    assert!(uses_depth_twin(stencil));
    let Some((_, Some(twin))) = host_side(stencil) else {
        // Test machine without a D3D12 device available: nothing to assert.
        assert_eq!(resource_release(stencil), 0);
        return;
    };
    assert!(twin.plane.is_some());
    assert!(
        !twin.plane_uav_used.load(Acquire),
        "fresh Twin must start with plane_uav_used == false"
    );

    // Binding only stencil (`TwinPart::Colour`) must leave `plane_uav_used == false`.
    assert!(twin_resource(stencil).is_some());
    assert!(
        !twin.plane_uav_used.load(Acquire),
        "stencil-only TwinPart::Colour request must NOT set plane_uav_used"
    );

    // Binding depth plane (`TwinPart::DepthPlane`) must set `plane_uav_used == true`.
    assert!(twin_plane_resource(stencil).is_some());
    assert!(
        twin.plane_uav_used.load(Acquire),
        "TwinPart::DepthPlane request MUST set plane_uav_used"
    );

    assert_eq!(resource_release(stencil), 0);
}

fn texture_alias(address: u64, width: u64) -> This {
    let d = ResourceDescV1::from_desc(desc(words(3, width, 64, 1, 1, 28, 1, 0, 1)));
    let mut made = std::ptr::null();
    assert_eq!(at_address(std::ptr::null(), address, &d, &mut made), S_OK);
    made
}

#[test]
fn native_texture_refused_or_probe_creation_never_displaces_live_target() {
    let address = title_memory(0x1_0000);
    let target = texture_alias(address, 64);
    let d = ResourceDescV1::from_desc(desc(words(3, 64, 64, 1, 1, 28, 1, 0, 1)));
    let create =
        |iid, out| create_at_address(std::ptr::null(), address, &d, 0, std::ptr::null(), iid, out);
    let mut rejected = target;
    assert_eq!(create(&[0x55; 16], &mut rejected), object::E_NOINTERFACE);
    assert!(rejected.is_null());
    let after_refusal = object_at(address);
    assert_eq!(
        create(&RESOURCE_IIDS[0], std::ptr::null_mut()),
        object::S_FALSE
    );
    let after_probe = object_at(address);
    assert_eq!(resource_release(target), 0);
    assert_eq!(after_refusal, Some(ObjectThere::HostTarget));
    assert_eq!(after_probe, Some(ObjectThere::HostTarget));
    assert_eq!(object_at(address), None);
}

#[test]
fn native_texture_final_release_drains_inspection_and_unpublishes_once() {
    use crate::native_book::{global_book, register_title_texture};
    let address = title_memory(0x1_0000);
    let ptr = texture_alias(address, 64);
    let key = ptr as usize;
    let h = register_title_texture(key, address, "reader");
    assert!(h.is_valid());
    assert_eq!(object::add_ref(ptr), 2);
    assert_eq!(resource_release(ptr), 1);

    std::thread::scope(|scope| {
        let (ready, started) = std::sync::mpsc::sync_channel(0);
        // Start the last release while the inspection owns the live read guard.
        // Do not acquire another COM reference to keep the reader alive.
        let releaser = with_title_texture(ptr, |(va, _, _), claim| {
            let releaser = scope.spawn(move || {
                ready.send(()).unwrap();
                resource_release(key as This)
            });
            started.recv().unwrap();
            assert_eq!(va, address);
            assert_eq!(*claim, h);
            assert!(!releaser.is_finished());
            assert_eq!(global_book().lookup_span(address, 1).unwrap().handle, h);
            releaser
        })
        .unwrap();
        assert_eq!(releaser.join().unwrap(), 0);
    });
    assert!(with_live_texture(key, || ()).is_none());
    assert!(global_book().lookup_span(address, 1).is_none());
    assert_eq!(object_at(address), None);
}

#[test]
fn native_texture_shared_registration_lasts_until_both_aliases_leave() {
    use crate::native_book::{global_book, register_title_texture};
    let address = title_memory(0x1_0000);
    for reverse in [false, true] {
        let a = texture_alias(address, 64);
        let b = texture_alias(address, 64);
        let h = register_title_texture(a as usize, 0, "first");
        assert!(h.is_valid());
        assert_eq!(h, register_title_texture(a as usize, address, "repeat"));
        assert_eq!(h, register_title_texture(b as usize, 0, "second"));
        let (first, last) = if reverse { (b, a) } else { (a, b) };
        assert_eq!(resource_release(first), 0);
        assert_eq!(
            global_book().lookup_span(address, 1).map(|r| r.handle),
            Some(h)
        );
        assert_eq!(resource_release(last), 0);
        assert!(global_book().lookup_span(address, 1).is_none());
    }
}

#[test]
fn native_texture_unregistered_and_superseded_aliases_cannot_retire_replacement() {
    use crate::native_book::{global_book, register_title_texture};
    let address = title_memory(0x8_0000);
    let unregistered = texture_alias(address, 64);
    let a = texture_alias(address, 64);
    let b = texture_alias(address, 1024);
    let old = register_title_texture(a as usize, 0, "small");
    let new = register_title_texture(b as usize, 0, "large");
    assert!(old.is_valid() && new.is_valid() && old != new);
    for obsolete in [a, unregistered] {
        assert_eq!(resource_release(obsolete), 0);
        assert_eq!(
            global_book().lookup_span(address, 1).map(|r| r.handle),
            Some(new)
        );
    }
    assert_eq!(resource_release(b), 0);
    assert!(global_book().lookup_span(address, 1).is_none());
}

#[test]
fn native_texture_rebinding_moves_ownership_to_the_hinted_va() {
    use crate::native_book::{global_book, register_title_texture};
    let address = title_memory(0x2_0000);
    let hint = address + 0x1_0000;
    let a = texture_alias(address, 64);
    let old = register_title_texture(a as usize, 0, "original");
    let new = register_title_texture(a as usize, hint, "placed");
    assert!(old.is_valid() && new.is_valid() && old != new);
    assert!(global_book().lookup_span(address, 1).is_none());
    assert_eq!(global_book().lookup_span(hint, 1).unwrap().handle, new);
    assert_eq!(resource_release(a), 0);
    assert!(global_book().lookup_span(hint, 1).is_none());
}

#[test]
fn native_texture_and_address_owners_release_independently() {
    use crate::native_book::{
        NativeEntryDesc, global_book, register_title_texture, retire_by_va_current,
    };
    let address = title_memory(0x1_0000);
    for texture_first in [false, true] {
        let a = texture_alias(address, 64);
        let b = texture_alias(address, 64);
        let h = register_title_texture(a as usize, 0, "texture");
        assert_eq!(h, register_title_texture(b as usize, 0, "alias"));
        let book = global_book();
        let r = book.lookup_span(address, 1).unwrap();
        assert_eq!(
            h,
            book.register(NativeEntryDesc::new(
                address, r.size, r.purpose, r.backing, true, 0, 0, "address",
            ))
        );
        assert_eq!(resource_release(b), 0);
        if texture_first {
            assert_eq!(resource_release(a), 0);
            assert_eq!(book.lookup_span(address, 1).unwrap().handle, h);
            retire_by_va_current(address);
        } else {
            retire_by_va_current(address);
            assert_eq!(book.lookup_span(address, 1).unwrap().handle, h);
            assert_eq!(resource_release(a), 0);
        }
        assert!(book.lookup_span(address, 1).is_none());
    }
}

fn inspect_title_texture(ptr: This) -> Option<(u64, u64, u32)> {
    with_title_texture(ptr, |info, _| info)
}

#[test]
fn native_texture_inspection_requires_a_live_table_entry() {
    // A well-formed, unlisted header makes the stale-pointer regression safe to exercise.
    let detached = Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        backing: Backing::Address(title_memory(0x1_0000) as *mut u8),
        host: HostSide::waiting(0, std::ptr::null(), &[]),
        desc: desc(words(3, 64, 64, 1, 1, 28, 1, 0, 1)),
        heap: DEFAULT_HEAP,
        heap_flags: 0,
        gpu_only_taken: false,
        native_texture: std::sync::Mutex::new(crate::native_book::NativeHandle::INVALID),
    };
    assert!(inspect_title_texture((&raw const detached).cast()).is_none());
}

#[test]
fn inspect_title_texture_rejects_handle_backing_and_uses_exact_footprint() {
    // 1. VA-backed 64x64 RGBA16F (format 10, 8 bytes/texel) texture:
    //    `width * height * depth` would be 4096, whereas `footprint(&desc)?.size` is >= 64 KiB.
    let tex_words = words(3, 64, 64, 1, 1, 10, 1, 0, 1);
    let tex_desc = desc(tex_words);
    let expected_bytes = footprint(&tex_desc)
        .expect("valid 64x64 RGBA16F footprint")
        .size;
    assert!(
        expected_bytes > 64 * 64,
        "footprint ({expected_bytes}) must reflect real pixel/alignment layout, not W*H*D"
    );

    let committed = committed_of(tex_words);
    let (va, bytes, flags) =
        inspect_title_texture(committed).expect("VA-backed texture must inspect");
    assert_ne!(va, 0);
    assert_eq!(bytes, expected_bytes);
    assert_eq!(flags, 1);

    // 2. Linear buffer (dimension=1) must return None.
    let buf = committed_of(words(1, 4096, 1, 1, 1, 0, 1, 1, 0));
    assert!(inspect_title_texture(buf).is_none());

    // 3. Handle-backed mip-streamed texture (`Backing::Handle(_)`) MUST return None so
    //    synthetic `LoadedHandle` IDs are NEVER registered as VAs in `NativeResourceBook`!
    // SAFETY: Clone header from `committed` with `Backing::Handle(0xDEAD_BEEF)` on stack
    // solely for read-only inspection (never released through COM).
    let handle_backed = Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        backing: Backing::Handle(0xDEAD_BEEF),
        host: HostSide::waiting(0, std::ptr::null(), &[]),
        desc: tex_desc,
        heap: DEFAULT_HEAP,
        heap_flags: 0,
        gpu_only_taken: false,
        native_texture: std::sync::Mutex::new(crate::native_book::NativeHandle::INVALID),
    };
    let handle_ptr = (&raw const handle_backed).cast::<object::Object>();
    assert!(is_resource(handle_ptr));
    enter_texture(&handle_backed);
    assert!(
        inspect_title_texture(handle_ptr).is_none(),
        "Backing::Handle(_) MUST return None from inspect_title_texture"
    );
    // This stack fixture bypasses COM Release, so unpublish it explicitly.
    leave(&handle_backed);

    assert_eq!(resource_release(buf), 0);
    assert_eq!(resource_release(committed), 0);
}
