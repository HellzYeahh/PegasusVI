//! Opt-in software D3D12 check. No window, swap chain, title or physical GPU.
use super::*;
use crate::overlay;
use d3d12::*;
use dxgi::*;
use std::time::{Duration, Instant};
use windows::Win32::Graphics::{
    Direct3D::D3D_FEATURE_LEVEL_11_0,
    Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4},
};
use windows::core::Interface;

#[test]
fn transparency_steps_and_limit() {
    assert_eq!(overlay::DEFAULT_TRANSPARENCY, 50);
    let initial_menu = overlay::menu_transparency();
    let initial_hud = overlay::hud_transparency();
    overlay::set_hud_transparency(30);
    for (given, want) in [
        (0, 0),
        (4, 0),
        (5, 10),
        (20, 20),
        (64, 60),
        (65, 70),
        (70, 70),
        (255, 70),
    ] {
        overlay::set_menu_transparency(given);
        assert_eq!(overlay::menu_transparency(), want);
        assert_eq!(overlay::hud_transparency(), 30);
    }
    overlay::set_menu_transparency(50);
    for (given, want) in [
        (0, 0),
        (4, 0),
        (5, 10),
        (20, 20),
        (64, 60),
        (65, 70),
        (70, 70),
        (255, 70),
    ] {
        overlay::set_hud_transparency(given);
        assert_eq!(overlay::hud_transparency(), want);
        assert_eq!(overlay::menu_transparency(), 50);
    }
    assert_eq!(
        layer_transparency(AnchorSlot::Center, Content::Menu, 50, 20),
        50
    );
    assert_eq!(
        layer_transparency(AnchorSlot::CustomMod, Content::Bitmap(4, 0, 0), 50, 20),
        50
    );
    assert_eq!(
        layer_transparency(AnchorSlot::CustomMod, Content::Bitmap(3, 0, 0), 50, 20),
        0
    );
    assert_eq!(
        layer_transparency(AnchorSlot::TopLeft, Content::Card, 50, 20),
        20
    );
    assert_eq!(
        layer_transparency(AnchorSlot::TopCenter, Content::Card, 50, 20),
        0
    );
    assert_eq!(
        layer_transparency(AnchorSlot::BottomCenter, Content::Card, 50, 20),
        0
    );
    overlay::set_menu_transparency(initial_menu);
    overlay::set_hud_transparency(initial_hud);
}

fn resource(device: &ID3D12Device, desc: D3D12_RESOURCE_DESC, upload: bool) -> ID3D12Resource {
    let (kind, state) = if upload {
        (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)
    } else {
        (D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST)
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    };
    let mut out = None;
    // SAFETY: caller supplies a complete description of a test resource.
    unsafe {
        device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
            .unwrap()
    };
    out.unwrap()
}

fn frame(
    device: &ID3D12Device,
    format: DXGI_FORMAT,
    fmt: SurfaceFormat,
    pic: &Bitmap,
    anchor: AnchorSlot,
    content: Content,
    dest: Rect,
) -> Prepared {
    let pitch = (pic.width * fmt.stride_bytes() as u32).next_multiple_of(256);
    let buffer = resource(
        device,
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(pitch) * u64::from(pic.height),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        },
        true,
    );
    let mut ptr = std::ptr::null_mut();
    // SAFETY: mapped buffer has pitch * height bytes. No GPU use until unmap.
    unsafe {
        buffer.Map(0, None, Some(&mut ptr)).unwrap();
        pack_rgb_surface(pic, fmt, ptr.cast(), pitch as usize);
        buffer.Unmap(0, None);
    }
    Prepared {
        hold: OverlayHold {
            backing: buffer,
            _lease: Arc::new(()),
            pipeline: None,
        },
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: format,
                Width: pic.width,
                Height: pic.height,
                Depth: 1,
                RowPitch: pitch,
            },
        },
        anchor,
        content,
        dest,
        scale: 1.0,
    }
}

fn render(
    device: &ID3D12Device,
    format: DXGI_FORMAT,
    fmt: SurfaceFormat,
    background: &Bitmap,
    rt: bool,
    layers: Vec<(Prepared, u8, u8, bool)>,
) -> Vec<u8> {
    let (w, h) = (background.width, background.height);
    let back = resource(
        device,
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(w),
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: if rt {
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        },
        false,
    );
    // SAFETY: the test owns all recording objects, keeps uploads and pipelines
    // until fence completion and maps only the completed test readback.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .unwrap();
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(ty).unwrap();
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, ty, &allocator, None).unwrap();
        let bg = frame(
            device,
            format,
            fmt,
            background,
            AnchorSlot::TopCenter,
            Content::Card,
            Rect::new(0, 0, w as i32, h as i32),
        );
        emit_copy(&bg, &list, &back);
        let mut holds = Vec::new();
        for (item, menu_percent, hud_percent, expect_blend) in layers {
            let hold = draw(item, device, &list, &back, fmt, menu_percent, hud_percent);
            assert_eq!(hold.pipeline.is_some(), expect_blend);
            holds.push(hold);
        }
        list.ResourceBarrier(&[crate::host::transition(
            &back,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let (read, fp) = crate::capture::read_back(device, &list, &back).unwrap();
        list.Close().unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        wait_for(|| fence.GetCompletedValue() == 1);
        let mut ptr = std::ptr::null_mut();
        read.Map(0, None, Some(&mut ptr)).unwrap();
        let mut bytes = Vec::new();
        for y in 0..h {
            let start = fp.Offset as usize + (y * fp.Footprint.RowPitch) as usize;
            bytes.extend_from_slice(std::slice::from_raw_parts(
                ptr.cast::<u8>().add(start),
                w as usize * fmt.stride_bytes(),
            ));
        }
        read.Unmap(0, None);
        bytes
    }
}

fn wait_for(mut ready: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ready() {
        assert!(start.elapsed() < Duration::from_secs(10), "WARP timeout");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
#[ignore = "isolated D3D12 WARP device, run alone with --ignored"]
fn offscreen_blend() {
    // SAFETY: this opt-in test runs alone. Enable validation before device creation.
    let device: ID3D12Device = unsafe {
        let mut debug: Option<ID3D12Debug> = None;
        if D3D12GetDebugInterface(&mut debug).is_ok()
            && let Some(debug) = debug
        {
            debug.EnableDebugLayer();
        }
        let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
        let mut device = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap();
        device.unwrap()
    };
    let info = device.cast::<ID3D12InfoQueue>().ok();
    for (format, fmt) in [
        (DXGI_FORMAT_R8G8B8A8_UNORM, SurfaceFormat::Rgba8Unorm),
        (DXGI_FORMAT_B8G8R8A8_UNORM, SurfaceFormat::Bgra8Unorm),
        (DXGI_FORMAT_R10G10B10A2_UNORM, SurfaceFormat::Rgb10A2Unorm),
        (
            DXGI_FORMAT_R10G10B10A2_UNORM,
            SurfaceFormat::Rgb10A2Pq(200f32.to_bits()),
        ),
        (DXGI_FORMAT_R16G16B16A16_FLOAT, SurfaceFormat::Rgba16Float),
    ] {
        wait_for(|| blend::pipeline(&device, format).is_some());
        let bg = Bitmap {
            width: 19,
            height: 4,
            texels: vec![[220, 160, 110]; 76],
        };
        let pic = Bitmap {
            width: 2,
            height: 2,
            texels: vec![[14, 16, 20], [229, 184, 105], [242, 244, 248], [5, 10, 25]],
        };
        let tile = |x, a, c| frame(&device, format, fmt, &pic, a, c, Rect::new(x, 1, 2, 2));
        let pixels = render(
            &device,
            format,
            fmt,
            &bg,
            true,
            vec![
                (tile(1, AnchorSlot::Center, Content::Menu), 0, 0, false),
                (tile(3, AnchorSlot::Center, Content::Menu), 40, 0, true),
                (
                    tile(5, AnchorSlot::CustomMod, Content::Bitmap(4, 5, 1)),
                    70,
                    0,
                    true,
                ),
                (
                    tile(7, AnchorSlot::CustomMod, Content::Bitmap(3, 7, 1)),
                    70,
                    70,
                    false,
                ),
                // Non-HUD cards (top pipeline bar / bottom toast) stay opaque regardless of sliders.
                (tile(9, AnchorSlot::TopCenter, Content::Card), 70, 70, false),
                // F2 HUD stays opaque at 0% even when menu transparency is 70%.
                (tile(11, AnchorSlot::TopLeft, Content::Card), 70, 0, false),
                // F2 HUD blends independently at 40% and 70% even when menu transparency is 0%.
                (tile(13, AnchorSlot::TopLeft, Content::Card), 0, 40, true),
                (tile(15, AnchorSlot::TopLeft, Content::Card), 0, 70, true),
            ],
        );
        let fallback = render(
            &device,
            format,
            fmt,
            &bg,
            false,
            vec![
                (tile(1, AnchorSlot::Center, Content::Menu), 70, 0, false),
                (tile(3, AnchorSlot::TopLeft, Content::Card), 0, 70, false),
            ],
        );
        let stride = fmt.stride_bytes();
        let pixel = |x: usize, y: usize| {
            let i = (y * 19 + x) * stride;
            &pixels[i..i + stride]
        };
        let fb_pixel = |x: usize, y: usize| {
            let i = (y * 19 + x) * stride;
            &fallback[i..i + stride]
        };
        assert_eq!(pixel(0, 0), pixel(18, 3));
        assert_eq!(pixel(1, 1), fb_pixel(1, 1));
        assert_eq!(pixel(1, 1), fb_pixel(3, 1));
        for x in [3, 5, 7, 9, 11, 13, 15] {
            assert_eq!(pixel(x + 1, 1), pixel(2, 1), "gold");
            assert_eq!(pixel(x, 2), pixel(1, 2), "text");
            assert_eq!(pixel(x, 0), pixel(0, 0), "scissor");
        }
        assert_eq!(pixel(1, 1), pixel(7, 1));
        assert_eq!(pixel(1, 1), pixel(9, 1));
        assert_eq!(pixel(1, 1), pixel(11, 1));
        let rgb = |bytes: &[u8]| -> [f32; 3] {
            match fmt {
                SurfaceFormat::Rgba16Float => [0, 2, 4].map(|i| {
                    let half = u16::from_le_bytes([bytes[i], bytes[i + 1]]);
                    // Test colors are positive normalized half floats.
                    f32::from_bits((u32::from(half) << 13) + (112 << 23))
                }),
                SurfaceFormat::Rgb10A2Unorm | SurfaceFormat::Rgb10A2Pq(_) => {
                    crate::hdr_color::unpack_rgb10(u32::from_le_bytes(bytes.try_into().unwrap()))
                        .map(|v| v as f32 / 1023.)
                }
                _ => [0, 1, 2].map(|i| bytes[i] as f32 / 255.),
            }
        };
        for (x, t) in [(3, 0.4), (5, 0.7), (13, 0.4), (15, 0.7)] {
            for (dx, y) in [(0, 1), (1, 2)] {
                for i in 0..3 {
                    let expected = rgb(pixel(1 + dx, y))[i] * (1. - t) + rgb(pixel(0, 0))[i] * t;
                    let got = rgb(pixel(x + dx, y))[i];
                    assert!(
                        (expected - got).abs() < 0.005,
                        "{fmt:?} x={x}: expected {expected}, got {got}"
                    );
                }
            }
        }
        // Verify real rasterized Simple, Medium, and Extended F2 HUD cards blend cleanly on WARP.
        for style in [
            overlay::perf::OverlayStyle::Simple,
            overlay::perf::OverlayStyle::Medium,
            overlay::perf::OverlayStyle::Extended,
        ] {
            let hud_pic = raster_panel(&overlay::perf::sample_card(style), 0.75);
            let scene_w = hud_pic.width + 4;
            let scene_h = hud_pic.height + 4;
            let scene = Bitmap {
                width: scene_w,
                height: scene_h,
                texels: vec![[220, 160, 110]; (scene_w * scene_h) as usize],
            };
            let dest = Rect::new(2, 2, hud_pic.width as i32, hud_pic.height as i32);
            let opaque = render(
                &device,
                format,
                fmt,
                &scene,
                true,
                vec![(
                    frame(
                        &device,
                        format,
                        fmt,
                        &hud_pic,
                        AnchorSlot::TopLeft,
                        Content::Card,
                        dest,
                    ),
                    0,
                    0,
                    false,
                )],
            );
            let blended = render(
                &device,
                format,
                fmt,
                &scene,
                true,
                vec![(
                    frame(
                        &device,
                        format,
                        fmt,
                        &hud_pic,
                        AnchorSlot::TopLeft,
                        Content::Card,
                        dest,
                    ),
                    0,
                    50,
                    true,
                )],
            );
            fn slice_at(buf: &[u8], scene_w: u32, stride: usize, x: u32, y: u32) -> &[u8] {
                let i = ((y * scene_w + x) as usize) * stride;
                &buf[i..i + stride]
            }
            // Border outside the scissor stays identical to scene background.
            assert_eq!(
                slice_at(&opaque, scene_w, stride, 0, 0),
                slice_at(&blended, scene_w, stride, 0, 0)
            );
            let scene_rgb = rgb(slice_at(&opaque, scene_w, stride, 0, 0));
            let mut checked_bg = 0usize;
            let mut checked_ink = 0usize;
            for y in 0..hud_pic.height {
                for x in 0..hud_pic.width {
                    let src = hud_pic.texels[(y * hud_pic.width + x) as usize];
                    let op_rgb = rgb(slice_at(&opaque, scene_w, stride, x + 2, y + 2));
                    let bl_rgb = rgb(slice_at(&blended, scene_w, stride, x + 2, y + 2));
                    if src == overlay::CARD_BG
                        || src == overlay::HEADER_BG
                        || src == overlay::GRAPH_BG
                    {
                        for c in 0..3 {
                            let want = op_rgb[c] * 0.5 + scene_rgb[c] * 0.5;
                            assert!(
                                (want - bl_rgb[c]).abs() < 0.006,
                                "{fmt:?} {style:?} bg ({x},{y}) ch{c}: want {want}, got {}",
                                bl_rgb[c]
                            );
                        }
                        checked_bg += 1;
                    } else if src[0].max(src[1]).max(src[2]) >= 140 {
                        for c in 0..3 {
                            assert!(
                                (op_rgb[c] - bl_rgb[c]).abs() < 0.005,
                                "{fmt:?} {style:?} ink ({x},{y}) ch{c}: opaque {} vs blended {}",
                                op_rgb[c],
                                bl_rgb[c]
                            );
                        }
                        checked_ink += 1;
                    }
                }
            }
            assert!(checked_bg > 100 && checked_ink > 50, "{style:?} {fmt:?}");
        }
        println!(
            "{fmt:?}: scene {:?}, 0% {:?}, menu40 {:?}, hud40 {:?}, hud70 {:?}, ink {:?}",
            pixel(0, 0),
            pixel(1, 1),
            pixel(3, 1),
            pixel(13, 1),
            pixel(15, 1),
            pixel(13, 2)
        );
    }
    if let Some(dir) = std::env::var_os("PEGASUS_COMPOSITOR_PROOF") {
        previews(&device, std::path::Path::new(&dir));
    }
    if let Some(queue) = info {
        // SAFETY: the queue belongs to the surviving test device.
        let count = unsafe { queue.GetNumStoredMessages() };
        println!("D3D12 debug messages = {count}");
        assert_eq!(count, 0);
    } else {
        println!("D3D12 debug layer unavailable");
    }
}

/// Optional real-renderer inputs: two tightly packed 352 x 720 RGB8 panels.
/// Composite each over a synthetic gradient with the live Simple FG raster.
fn previews(device: &ID3D12Device, dir: &std::path::Path) {
    use overlay::{Card, Line, PillSegment, RowStyle, Shade};
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    let fmt = SurfaceFormat::Rgba8Unorm;
    let bg = Bitmap {
        width: 1280,
        height: 720,
        texels: (0..720)
            .flat_map(|y| {
                (0..1280).map(move |x| {
                    let v = ((x + y / 2) % 640 - 320i32).abs() as f32 / 320.;
                    let sky =
                        overlay::draw::lerp_rgb([28, 52, 91], [245, 155, 95], y as f32 / 540.);
                    let ridge = 420 + (x % 320 - 160).abs() / 2;
                    if y < ridge {
                        overlay::draw::lerp_rgb(sky, [58, 106, 143], v * 0.5)
                    } else {
                        overlay::draw::lerp_rgb(
                            [41, 72, 98],
                            [13, 17, 36],
                            (y - ridge) as f32 / 240.,
                        )
                    }
                })
            })
            .collect(),
    };
    let segments = [
        ("", "60 FPS"),
        ("FG", "4x"),
        ("FRAME", "16.67"),
        ("CPU", "36%"),
        ("GPU", "89%"),
        ("RAM", "12 GB"),
        ("VRAM", "8 GB"),
    ]
    .map(|(k, v)| PillSegment {
        label: k.into(),
        value: v.into(),
        value_tone: Shade::Value,
    });
    let card = Card {
        columns: 0,
        rows: vec![Line {
            look: RowStyle::Pill(segments.into()),
            pieces: vec![],
        }],
    };
    for (name, content, anchor, percent) in [
        ("f1", Content::Menu, AnchorSlot::Center, 40),
        ("f5", Content::Bitmap(4, 0, 0), AnchorSlot::CustomMod, 70),
    ] {
        let input = std::fs::read(dir.join(format!("{name}.rgb"))).unwrap();
        assert_eq!(input.len(), 352 * 720 * 3);
        let panel = Bitmap {
            width: 352,
            height: 720,
            texels: input.as_chunks::<3>().0.to_vec(),
        };
        let output = [bg.width, bg.height];
        let r = content.destination(anchor, output, [352, 720], 0).unwrap();
        let s = placement::card_scale(
            2.25,
            [placement::hud_width(bg.width, Some(r)), bg.height],
            panel_logical_size(&card),
        );
        let hud = raster_panel(&card, s);
        let pad = (s * CORNER_MARGIN).round() as u32;
        let original = Content::Card
            .destination(AnchorSlot::TopLeft, output, [hud.width, hud.height], pad)
            .unwrap();
        let moved = clear_panels(original, output, [Some(r), None]).unwrap();
        let data = render(
            device,
            format,
            fmt,
            &bg,
            true,
            vec![
                (
                    frame(device, format, fmt, &panel, anchor, content, r),
                    percent,
                    0,
                    true,
                ),
                (
                    frame(
                        device,
                        format,
                        fmt,
                        &hud,
                        AnchorSlot::TopLeft,
                        Content::Card,
                        moved,
                    ),
                    percent,
                    0,
                    false,
                ),
            ],
        );
        let picture = Bitmap {
            width: bg.width,
            height: bg.height,
            texels: data.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect(),
        };
        std::fs::write(
            dir.join(format!("{name}-{percent}.png")),
            overlay::encode_picture_png(&picture),
        )
        .unwrap();
        println!("{name} {percent}% {r:?}, Simple FG {moved:?}");
    }
}
