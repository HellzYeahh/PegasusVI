//! The switch, the tier values against D3D12's range, the texture
//! classification, and (with a device) one call per tier.

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12 as d3d;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::{Rank, calls, flag_on, for_texture_flags, set_heap, set_resource, value_of};

#[test]
fn switch_on_by_default_off_by_its_words() {
    assert!(flag_on(None), "unset");
    for word in ["", "1", "on", "true"] {
        assert!(
            flag_on(Some(std::ffi::OsStr::new(word))),
            "{word:?} leaves it on"
        );
    }
    const OFF: [&str; 10] = [
        "0", "off", "OFF", "false", "FALSE", "no", "NO", " 0 ", "off\r\n", "\tfalse ",
    ];
    for word in OFF {
        assert!(
            !flag_on(Some(std::ffi::OsStr::new(word))),
            "{word:?} should disable residency priorities"
        );
    }
}

#[test]
fn tiers_inside_the_guaranteed_range() {
    let value = |p: d3d::D3D12_RESIDENCY_PRIORITY| p.0 as u32;
    let tiers = [Rank::Low, Rank::Elevated, Rank::Critical].map(|t| value(value_of(t)));
    assert_eq!(tiers[0], value(d3d::D3D12_RESIDENCY_PRIORITY_LOW));
    assert_eq!(tiers[2], value(d3d::D3D12_RESIDENCY_PRIORITY_HIGH));
    // Strictly rising: minimum, low, WDDM's normal, elevated, critical, maximum.
    let rising = [
        value(d3d::D3D12_RESIDENCY_PRIORITY_MINIMUM),
        tiers[0],
        value(d3d::D3D12_RESIDENCY_PRIORITY_NORMAL),
        tiers[1],
        tiers[2],
        value(d3d::D3D12_RESIDENCY_PRIORITY_MAXIMUM),
    ];
    assert!(rising.windows(2).all(|w| w[0] < w[1]), "{rising:x?}");
}

#[test]
fn texture_flags_by_kind() {
    let cases = [
        // Read-only or streamed: WDDM's normal, untouched.
        (0, None),
        // Deny-shader-resource alone: untouched.
        (0x8, None),
        // A target or depth, with or without unordered access: critical.
        (0x1, Some(Rank::Critical)),
        (0x2, Some(Rank::Critical)),
        (0x1 | 0x4, Some(Rank::Critical)),
        (0x2 | 0x4, Some(Rank::Critical)),
        // Unordered access alone (compute): elevated.
        (0x4, Some(Rank::Elevated)),
    ];
    for (bits, tier) in cases {
        assert_eq!(for_texture_flags(bits), tier, "flags {bits:#x}");
    }
}

/// A 64 KiB committed buffer on `kind`, in `state`.
fn buffer(
    device: &d3d::ID3D12Device,
    kind: d3d::D3D12_HEAP_TYPE,
    flags: d3d::D3D12_RESOURCE_FLAGS,
    state: d3d::D3D12_RESOURCE_STATES,
) -> d3d::ID3D12Resource {
    let heap = d3d::D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    };
    let shape = d3d::D3D12_RESOURCE_DESC {
        Flags: flags,
        Layout: d3d::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Dimension: d3d::D3D12_RESOURCE_DIMENSION_BUFFER,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Width: 64 << 10,
        Height: 1,
        MipLevels: 1,
        DepthOrArraySize: 1,
        ..Default::default()
    };
    let mut out = None;
    // SAFETY: a plain committed buffer; the out pointer is a local.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            d3d::D3D12_HEAP_FLAG_NONE,
            &shape,
            state,
            None,
            &mut out,
        )
    }
    .expect("committed buffer");
    out.expect("committed buffer returned")
}

#[test]
#[ignore = "needs a D3D12 device"]
fn one_call_per_tier_on_a_device() {
    let mut device: Option<d3d::ID3D12Device> = None;
    // SAFETY: a device on the default adapter; the out pointer is a local.
    unsafe { d3d::D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }
        .expect("D3D12CreateDevice");
    let device = device.expect("a device");
    let at_start = calls();

    // A card buffer shaders write: elevated.
    let written = buffer(
        &device,
        d3d::D3D12_HEAP_TYPE_DEFAULT,
        d3d::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        d3d::D3D12_RESOURCE_STATE_COMMON,
    );
    set_resource(&device, &written, Rank::Elevated);
    // An upload buffer: low.
    let upload = buffer(
        &device,
        d3d::D3D12_HEAP_TYPE_UPLOAD,
        d3d::D3D12_RESOURCE_FLAG_NONE,
        d3d::D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    set_resource(&device, &upload, Rank::Low);
    // A card heap for buffers: critical.
    let heap_shape = d3d::D3D12_HEAP_DESC {
        Flags: d3d::D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        Properties: d3d::D3D12_HEAP_PROPERTIES {
            Type: d3d::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        SizeInBytes: 64 << 10,
        Alignment: 0,
    };
    let mut heap: Option<d3d::ID3D12Heap> = None;
    // SAFETY: a plain heap; the out pointer is a local.
    unsafe { device.CreateHeap(&heap_shape, &mut heap) }.expect("CreateHeap");
    set_heap(&device, heap.as_ref().expect("a heap"), Rank::Critical);

    let at_end = calls();
    let grew: [u64; 4] = std::array::from_fn(|i| at_end[i] - at_start[i]);
    assert_eq!(grew[0], 1, "Critical heap priority should succeed");
    assert_eq!(grew[1], 1, "Elevated resource priority should succeed");
    assert_eq!(grew[2], 1, "Low resource priority should succeed");
    assert_eq!(grew[3], 0, "no SetResidencyPriority errors expected");
}
