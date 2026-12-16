//! Tests written against the pipeline creation path before its rewrite:
//! the root signature a set of stages yields and where each stage's
//! bindings land in it, the compute and graphics descriptions, and the
//! pipeline-state streams of the depth bounds and mesh pipelines, read
//! back the way D3D12 reads them. None of it needs a device. Their
//! expected values are those the old code gave.

use std::fmt::Write as _;
use std::mem::ManuallyDrop;
use std::sync::{Arc, OnceLock};

use pegasus_shader::emit::{
    HostShader, SLOT_FAULTS, SLOT_MEMORY, SLOT_TABLES, StaticSampler, UserData, sites,
};
use pegasus_shader::{HwStage, RootType};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use super::super::{Shader, Translated};
use super::TitleGraphics;

/// FNV-1a over `bytes`: a short, fixed digest for the expected values.
fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A translated program for these tests: its stage, code and bindings
/// (also used by `device_tests`).
pub(super) struct Fixture {
    stage: HwStage,
    dxil: Vec<u8>,
    pub(super) user_dwords: u32,
    pub(super) cbvs: Vec<u8>,
    pub(super) srvs: Vec<u8>,
    pub(super) uavs: Vec<u8>,
    pub(super) samplers: Vec<StaticSampler>,
}

impl Fixture {
    pub(super) fn new(stage: HwStage, dxil: Vec<u8>) -> Fixture {
        Fixture {
            stage,
            dxil,
            user_dwords: 0,
            cbvs: Vec::new(),
            srvs: Vec::new(),
            uavs: Vec::new(),
            samplers: Vec::new(),
        }
    }

    fn host(self) -> HostShader {
        let user_data = (0..self.user_dwords)
            .map(|index| UserData {
                index,
                slot: 0,
                root: RootType::Constants,
                dword: index,
            })
            .collect();
        HostShader {
            stage: self.stage,
            dxil: self.dxil,
            user_data,
            samplers: Vec::new(),
            static_samplers: self.samplers,
            root_cbvs: self.cbvs,
            root_srvs: self.srvs,
            root_uavs: self.uavs,
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }
}

fn translated(program: Fixture) -> Translated {
    Translated {
        host: program.host(),
        used: Vec::new(),
        writes: false,
        writes_by_address: false,
        writes_images: false,
        group_size: None,
        from_override: false,
        override_variant: "stock",
    }
}

/// A shader already translated: its plain program and, when given, its
/// quad mask variant.
pub(super) fn shader(
    kind: &'static str,
    id: &str,
    plain: Fixture,
    quad: Option<Fixture>,
) -> Arc<Shader> {
    Arc::new(Shader {
        stage: kind,
        hash: id.to_owned(),
        console_code: Vec::new(),
        translated: OnceLock::from(Some(translated(plain))),
        masked: OnceLock::from(quad.map(translated)),
    })
}

fn sampler(filter: u32, border: u32) -> StaticSampler {
    StaticSampler {
        filter,
        address: [1, 3, 4],
        mip_lod_bias: -0.5,
        max_anisotropy: 8,
        comparison: 4,
        border,
        min_lod: 0.0,
        max_lod: 13.0,
    }
}

/// What the stages' root signature comes to: each bound stage's
/// bindings, then the counts and a digest of the serialized signature.
fn layout(stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)], compute: bool) -> String {
    let (layout, bound) = super::root::Layout::of(stages).expect("laid out");
    let mut text = String::new();
    for stage in &bound {
        let _ = write!(
            text,
            "{} user {:?} cbv {:?} srv {:?} uav {:?} walks {} heap {} quad {}\n",
            stage.shader.hash,
            stage.user_data,
            stage.root_cbvs,
            stage.root_srvs,
            stage.root_uavs,
            stage.walks_by_sites,
            stage.heap_holds_structures,
            stage.masked
        );
    }
    let bytes = layout.serialize(compute).expect("serialized");
    let _ = write!(
        text,
        "params {} samplers {} bytes {} digest {:#018x}",
        layout.counts().0,
        layout.counts().1,
        bytes.len(),
        digest(&bytes)
    );
    text
}

#[test]
fn a_compute_stage_lays_out_its_root_signature() {
    let mut cs = Fixture::new(HwStage::Cs, vec![1; 16]);
    cs.user_dwords = 5;
    cs.cbvs = vec![0, 3];
    cs.srvs = vec![SLOT_TABLES, 2, SLOT_MEMORY];
    // A title UAV (a table of one), then ours that stay root views: the
    // fault notes, ray tracing's counts, the pool and an instance array.
    cs.uavs = vec![
        1,
        SLOT_FAULTS,
        sites::SLOT_RT_COUNTS,
        254,
        sites::SLOT_RTAS + 1,
    ];
    cs.samplers = vec![sampler(0x15, 0), sampler(0x55, 2)];
    let cs = shader("compute", "00000000000000c5", cs, None);
    let text = layout(&[(&cs, D3D12_SHADER_VISIBILITY_ALL, false)], true);
    assert_eq!(
        text,
        [
            "00000000000000c5 user Some((0, 8)) cbv [(0, 1), (3, 2)] srv [(252, 3), (2, 4), (254, 5)] ",
            "uav [(1, 6), (253, 7), (252, 8), (254, 9), (249, 10)] walks false heap false quad false\n",
            "params 11 samplers 2 bytes 476 digest 0xf8d0ea54e51f5bb3",
        ].concat(),
    );
}

#[test]
fn vertex_and_pixel_stages_lay_out_their_root_signature() {
    let mut vs = Fixture::new(HwStage::Vs, vec![2; 8]);
    vs.user_dwords = 9;
    vs.srvs = vec![4, SLOT_TABLES];
    vs.cbvs = vec![1];
    // No user data at all, root UAVs and samplers.
    let mut ps = Fixture::new(HwStage::Ps, vec![3; 8]);
    ps.uavs = vec![0, 6];
    ps.srvs = vec![sites::SLOT_RTAS];
    ps.samplers = vec![sampler(0x14, 1)];
    // The first program of the sites table: it walks listed structures
    // unless it binds a structure view itself.
    let vs = shader("vertex", "f607780aa8e502d0", vs, None);
    let ps = shader("pixel", "f607780aa8e502d0", ps, None);
    let text = layout(
        &[
            (&vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
            (&ps, D3D12_SHADER_VISIBILITY_PIXEL, false),
        ],
        false,
    );
    assert_eq!(
        text,
        [
            "f607780aa8e502d0 user Some((0, 12)) cbv [(1, 1)] srv [(4, 2), (252, 3)] uav [] ",
            "walks true heap false quad false\n",
            "f607780aa8e502d0 user None cbv [] srv [(248, 4)] uav [(0, 5), (6, 6)] ",
            "walks false heap false quad false\n",
            "params 7 samplers 1 bytes 348 digest 0xb67bce80be9949af",
        ]
        .concat(),
    );
}

#[test]
fn a_mesh_stage_and_a_quad_pixel_stage_lay_out_their_root_signature() {
    let mut ms = Fixture::new(HwStage::Ms, vec![4; 8]);
    ms.user_dwords = 2;
    ms.cbvs = vec![7];
    let mut plain = Fixture::new(HwStage::Ps, vec![5; 8]);
    plain.user_dwords = 3;
    // The quad variant binds differently from the plain program.
    let mut quad = Fixture::new(HwStage::Ps, vec![6; 8]);
    quad.user_dwords = 4;
    quad.uavs = vec![2];
    quad.samplers = vec![sampler(0x95, 0), sampler(0x00, 0)];
    let ms = shader("mesh", "00000000000000d1", ms, None);
    let ps = shader("pixel", "00000000000000d2", plain, Some(quad));
    let text = layout(
        &[
            (&ms, D3D12_SHADER_VISIBILITY_MESH, false),
            (&ps, D3D12_SHADER_VISIBILITY_PIXEL, true),
        ],
        false,
    );
    assert_eq!(
        text,
        [
            "00000000000000d1 user Some((0, 4)) cbv [(7, 1)] srv [] uav [] ",
            "walks false heap false quad false\n",
            "00000000000000d2 user Some((2, 4)) cbv [] srv [] uav [(2, 3)] ",
            "walks false heap false quad true\n",
            "params 4 samplers 2 bytes 288 digest 0x80d8fb47b53caa43",
        ]
        .concat(),
    );
}

/// A stand-in interface: only its address is read, it is never called and
/// never released.
fn stand_in<T: Interface>(address: usize) -> ManuallyDrop<T> {
    // SAFETY: never called or dropped (above).
    ManuallyDrop::new(unsafe { T::from_raw(address as *mut std::ffi::c_void) })
}

/// Hands the state one subobject of type `kind` with `data` 4 bytes in,
/// laid out as the title's stream lays it out.
fn subobject<T: Copy>(state: &mut TitleGraphics, kind: u32, data: T) {
    let mut words = vec![0u64; 2 + size_of::<T>().div_ceil(8)];
    let base = words.as_mut_ptr().cast::<u8>();
    // SAFETY: the buffer holds the type and the data; a whole subobject.
    unsafe {
        base.cast::<u32>().write_unaligned(kind);
        base.add(4).cast::<T>().write_unaligned(data);
        assert!(state.read(kind, base));
    }
}

/// Graphics states that between them set every field a description takes.
fn states() -> Vec<TitleGraphics> {
    let mut plain = TitleGraphics::default();
    let names = ["POSITION", "TEXCOORD"]
        .map(|n| std::ffi::CString::new(n).unwrap())
        .to_vec();
    plain.lay_out_inputs(names, vec![[0, 6, 0, 0, 0, 0], [1, 28, 1, 8, 1, 2]]);
    subobject(&mut plain, 9, 0x0fu32);
    subobject(&mut plain, 13, 1i32);
    subobject(&mut plain, 14, 3i32);
    subobject(&mut plain, 16, 45u32);
    subobject(
        &mut plain,
        17,
        DXGI_SAMPLE_DESC {
            Count: 4,
            Quality: 0,
        },
    );
    let mut targets = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: 2,
        ..Default::default()
    };
    targets.RTFormats[0] = DXGI_FORMAT(28);
    targets.RTFormats[1] = DXGI_FORMAT(2);
    subobject(&mut plain, 15, targets);

    // Rectangles, blending into an integer target, depth bounds on.
    let mut rects = TitleGraphics::default();
    subobject(&mut rects, 14, 19i32);
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].BlendEnable = true.into();
    blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
    blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
    subobject(&mut rects, 8, blend);
    let mut targets = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: 2,
        ..Default::default()
    };
    targets.RTFormats[0] = DXGI_FORMAT(28);
    targets.RTFormats[1] = DXGI_FORMAT(62);
    subobject(&mut rects, 15, targets);
    let depth = D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: true.into(),
        DepthFunc: D3D12_COMPARISON_FUNC_GREATER_EQUAL,
        StencilEnable: true.into(),
        StencilReadMask: 0x3c,
        DepthBoundsTestEnable: true.into(),
        ..Default::default()
    };
    subobject(&mut rects, 21, depth);
    let raster = D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: D3D12_CULL_MODE_FRONT,
        FrontCounterClockwise: true.into(),
        DepthBias: -3,
        SlopeScaledDepthBias: 1.5,
        ..Default::default()
    };
    subobject(&mut rects, 10, raster);

    // Quads.
    let mut quads = TitleGraphics::default();
    subobject(&mut quads, 14, 32i32);
    subobject(&mut quads, 9, 0x3u32);
    subobject(
        &mut quads,
        17,
        DXGI_SAMPLE_DESC {
            Count: 2,
            Quality: 0,
        },
    );
    vec![plain, rects, quads]
}

fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    }
}

/// The bytes a stage's code points at, by digest (`-` for none).
fn code_text(code: &D3D12_SHADER_BYTECODE) -> String {
    if code.pShaderBytecode.is_null() {
        return format!("- {}", code.BytecodeLength);
    }
    // SAFETY: points at the test's live code.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength)
    };
    format!("{:#018x}", digest(bytes))
}

const ROOT: usize = 0x5000;

/// A description as text with its pointers taken out: the root
/// signature checked against the stand-in, the code by what it points at,
/// the input layout against the state's own elements.
fn graphics_text(desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC, g: &TitleGraphics) -> String {
    let mut desc = desc;
    let root = std::mem::replace(&mut desc.pRootSignature, ManuallyDrop::new(None));
    assert_eq!(root.as_ref().map(|r| r.as_raw() as usize), Some(ROOT));
    let codes = format!(
        "vs {} ps {} gs {} ds {} hs {}",
        code_text(&desc.VS),
        code_text(&desc.PS),
        code_text(&desc.GS),
        code_text(&desc.DS),
        code_text(&desc.HS)
    );
    for code in [&mut desc.VS, &mut desc.PS, &mut desc.GS] {
        code.pShaderBytecode = std::ptr::null();
    }
    assert_eq!(desc.InputLayout.pInputElementDescs, g.inputs.as_ptr());
    assert_eq!(desc.InputLayout.NumElements as usize, g.inputs.len());
    desc.InputLayout.pInputElementDescs = std::ptr::null();
    format!("{codes} {desc:?}")
}

#[test]
fn graphics_and_compute_descriptions_take_these_fields() {
    let vs = vec![0x11u8; 40];
    let ps = vec![0x22u8; 24];
    let gs = vec![0x33u8; 12];
    let root = stand_in::<ID3D12RootSignature>(ROOT);
    let mut found = Vec::new();
    for (n, g) in states().iter().enumerate() {
        for (rect_gs, mask) in [(None, g.sample_mask), (Some(&gs), u32::MAX)] {
            let desc = super::graphics_desc(&root, code(&vs), code(&ps), rect_gs, g, mask);
            let text = graphics_text(desc, g);
            found.push(format!("{n} {:#018x}", digest(text.as_bytes())));
        }
    }
    // No pixel stage: an empty one.
    let g = &states()[0];
    let desc = super::graphics_desc(&root, code(&vs), Default::default(), None, g, 1);
    found.push(format!(
        "no ps {:#018x}",
        digest(graphics_text(desc, g).as_bytes())
    ));
    assert_eq!(
        found,
        [
            "0 0x9faab7a698255b1f",
            "0 0x6db25461ff6c0892",
            "1 0x0d97408148d2b935",
            "1 0xd478852741ca374f",
            "2 0x31010613adf3ea52",
            "2 0x87470598e8ad8bb8",
            "no ps 0xe37c5abe203ba02d",
        ]
    );

    let mut compute = super::compute_desc(&root, code(&vs));
    let taken = std::mem::replace(&mut compute.pRootSignature, ManuallyDrop::new(None));
    assert_eq!(taken.as_ref().map(|r| r.as_raw() as usize), Some(ROOT));
    let cs = code_text(&compute.CS);
    compute.CS.pShaderBytecode = std::ptr::null();
    assert_eq!(
        format!("{cs} {compute:?}"),
        [
            "0x69b0734c07d6168d D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: ManuallyDrop { ",
            "value: MaybeDangling(None) }, CS: D3D12_SHADER_BYTECODE { pShaderBytecode: 0x0, ",
            "BytecodeLength: 40 }, NodeMask: 0, CachedPSO: D3D12_CACHED_PIPELINE_STATE { ",
            "pCachedBlob: 0x0, CachedBlobSizeInBytes: 0 }, Flags: D3D12_PIPELINE_STATE_FLAGS(0) }",
        ].concat()
    );
}

#[test]
fn the_state_listing_reads_so() {
    let found: Vec<String> = states()
        .iter()
        .flat_map(|g| [super::listing(g, false), super::listing(g, true)])
        .collect();
    let flat = [
        "depth true write 1 func 2; stencil false read 0xff write 0xff ",
        "front [fail 1 depth-fail 1 pass 1 func 8] back [fail 1 depth-fail 1 pass 1 func 8]; ",
        "cull 3 front-ccw false; blend false src 2 dst 1 op 1 mask 0xf",
    ]
    .concat();
    let plain_bounds = flat.replacen("func 2;", "func 2 bounds true;", 1);
    let rects = [
        "depth true write 0 func 7; stencil true read 0x3c write 0x0 ",
        "front [fail 0 depth-fail 0 pass 0 func 0] back [fail 0 depth-fail 0 pass 0 func 0]; ",
        "cull 2 front-ccw true; blend true src 5 dst 0 op 0 mask 0xf",
    ]
    .concat();
    let rects_bounds = rects.replacen("func 7;", "func 7 bounds true;", 1);
    // The quad state lists as the plain one: neither sets depth, cull or blend.
    assert_eq!(
        found,
        [
            &flat,
            &plain_bounds,
            &rects,
            &rects_bounds,
            &flat,
            &plain_bounds
        ]
        .map(String::clone)
    );
}

/// A stream as D3D12 reads it: at each 8-byte step a subobject's type,
/// its data after it (8 bytes in for data holding pointers), the next
/// subobject at the next 8-byte step after the data. One line each:
/// offset, type and the data as text.
fn walk(base: *const u8, size: usize, g: &TitleGraphics) -> Vec<String> {
    let mut at = 0;
    let mut lines = Vec::new();
    while at < size {
        // SAFETY: each read is inside the kept stream, of the data the
        // subobject's type says is there.
        let (text, end) = unsafe {
            let kind = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(base.add(at).cast::<i32>().read());
            fn data<T: Copy>(base: *const u8, at: usize) -> (T, usize) {
                let offset = at + 4usize.next_multiple_of(align_of::<T>());
                // SAFETY: as the caller's.
                (
                    unsafe { base.add(offset).cast::<T>().read_unaligned() },
                    offset + size_of::<T>(),
                )
            }
            match kind {
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE => {
                    let (root, end) = data::<usize>(base, at);
                    assert_eq!(root, ROOT);
                    ("root".to_owned(), end)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS => {
                    let (code, end) = data::<D3D12_SHADER_BYTECODE>(base, at);
                    (code_text(&code), end)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND => {
                    let (blend, end) = data::<D3D12_BLEND_DESC>(base, at);
                    (format!("{blend:?}"), end)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK => {
                    let (mask, end) = data::<u32>(base, at);
                    (format!("{mask:#x}"), end)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER => {
                    let (raster, end) = data::<D3D12_RASTERIZER_DESC>(base, at);
                    (format!("{raster:?}"), end)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL => {
                    let (depth, end) = data::<D3D12_DEPTH_STENCIL_DESC>(base, at);
                    (format!("{depth:?}"), end)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 => {
                    let (depth, end) = data::<D3D12_DEPTH_STENCIL_DESC1>(base, at);
                    (format!("{depth:?}"), end)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT => {
                    let (layout, end) = data::<D3D12_INPUT_LAYOUT_DESC>(base, at);
                    assert_eq!(layout.pInputElementDescs, g.inputs.as_ptr());
                    (format!("{} elements", layout.NumElements), end)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT => {
                    let (value, end) = data::<i32>(base, at);
                    (value.to_string(), end)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS => {
                    let (targets, end) = data::<D3D12_RT_FORMAT_ARRAY>(base, at);
                    (format!("{targets:?}"), end)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC => {
                    let (samples, end) = data::<DXGI_SAMPLE_DESC>(base, at);
                    (format!("{samples:?}"), end)
                }
                other => panic!("subobject type {} at {at}", other.0),
            }
        };
        let kind = unsafe { base.add(at).cast::<i32>().read() };
        lines.push(format!("{at} {kind} {text}"));
        at = end.next_multiple_of(8);
    }
    assert_eq!(at, size, "the stream ends where its last subobject does");
    lines
}

/// A stream walked: the offsets and types, a digest of the whole walk,
/// and the stream's size, its cached form's size and where the cached
/// subobject is in that.
fn kept(g: &TitleGraphics, stream: super::stream::Stream) -> String {
    let (base, size) = stream.bytes();
    let lines = walk(base, size, g);
    let layout: Vec<String> = lines
        .iter()
        .map(|line| line.split(' ').take(2).collect::<Vec<_>>().join(":"))
        .collect();
    let blob = [7u8; 5];
    let held = stream.holding(Some(&blob));
    let (held_base, cached_size) = held.bytes();
    // SAFETY: inside the held stream: the cached subobject after the others.
    let (kind, cached) = unsafe {
        let at = held_base.add(size);
        (
            at.cast::<i32>().read(),
            at.add(8)
                .cast::<D3D12_CACHED_PIPELINE_STATE>()
                .read_unaligned(),
        )
    };
    assert_eq!(kind, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO.0);
    assert_eq!(
        (cached.pCachedBlob, cached.CachedBlobSizeInBytes),
        (blob.as_ptr().cast(), 5)
    );
    assert_eq!(
        walk(held_base, size, g),
        lines,
        "the subobjects before it as they were"
    );
    let cached_at = size;
    format!(
        "{} | {:#018x} | size {size} cached {cached_size} at {cached_at}",
        layout.join(" "),
        digest(lines.join("\n").as_bytes())
    )
}

#[test]
fn depth_bounds_and_mesh_streams_hold_these_subobjects() {
    let vs = vec![0x44u8; 32];
    let ps = vec![0x55u8; 16];
    let gs = vec![0x66u8; 8];
    let root = stand_in::<ID3D12RootSignature>(ROOT);
    let mut found = Vec::new();
    for g in &states() {
        for rect_gs in [None, Some(&gs)] {
            let desc = super::graphics_desc(&root, code(&vs), code(&ps), rect_gs, g, 0x7);
            found.push(kept(
                g,
                super::stream::depth_bounds(&root, &desc, g.depth1()),
            ));
        }
        for (mask, bounds) in [(0x9, false), (u32::MAX, true)] {
            let stream = super::stream::mesh(&root, code(&vs), code(&ps), g, mask, bounds);
            found.push(kept(g, stream));
        }
    }
    let db = "0:0 16:1 40:2 64:8 400:9 408:10 456:21 520:12 544:13 552:14 560:15 600:16 608:17";
    let db_gs = format!("{db} 624:5");
    let mesh = "0:0 16:25 40:2 64:8 400:9 408:10 456:11 512:15 552:16 560:17 576:14";
    let mesh_db = "0:0 16:25 40:2 64:8 400:9 408:10 456:21 520:15 560:16 568:17 584:14";
    let (db_size, gs_size) = ("size 624 cached 648 at 624", "size 648 cached 672 at 648");
    let (mesh_size, mesh_db_size) = ("size 584 cached 608 at 584", "size 592 cached 616 at 592");
    let expected = [
        (db, "0x93cae32f72c20a33", db_size),
        (&db_gs, "0x5b344f9dca259b74", gs_size),
        (mesh, "0x55bd08efe0750d9a", mesh_size),
        (mesh_db, "0x53298e2cb539ece4", mesh_db_size),
        (db, "0x774b80ffa60a97d7", db_size),
        (&db_gs, "0xde69f9d1a503e158", gs_size),
        (mesh, "0x02c3e51752681f3e", mesh_size),
        (mesh_db, "0xbb3d0e244606c0f3", mesh_db_size),
        (db, "0x0fd618b79c5f9ccf", db_size),
        (&db_gs, "0x04427183aa735810", gs_size),
        (mesh, "0xa76d4cde3b4404a7", mesh_size),
        (mesh_db, "0x63ff060566df5893", mesh_db_size),
    ]
    .map(|(layout, digest, size)| format!("{layout} | {digest} | {size}"));
    assert_eq!(found, expected);
}

#[test]
fn pipelines_are_named_on_disk_so() {
    let (vs, ps, gs) = ([1u8, 2, 3], [4u8; 9], [5u8; 2]);
    let root = b"root bytes then sampler places";
    let found = [
        super::super::blobs::name("compute", root, &[&vs], ""),
        super::super::blobs::name("graphics", root, &[&vs, &ps], "state"),
        super::super::blobs::name("graphics", root, &[&vs, &[]], "state"),
        super::super::blobs::name("graphics rectangles", root, &[&vs, &ps, &gs], "state"),
        super::super::blobs::name("mesh triangles", root, &[&vs, &ps], "mesh state"),
    ];
    assert_eq!(
        found,
        [
            "9d0cf64466b7838768a22bde737b05a9",
            "324fb3dd280cf5d3bacf8ae8eff7519c",
            "b0c3416d714031ab510b5c377a3fb10a",
            "1b1a39f1befb84c772cea70c9d0c063d",
            "0e02ffc296fc6b7768fdbc635a0af3ca",
        ]
    );
}
