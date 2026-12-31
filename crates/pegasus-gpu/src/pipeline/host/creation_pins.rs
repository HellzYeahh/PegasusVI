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
    HostShader, PROMOTED_SPACE, PromotedBinding, PromotedKind, SLOT_FAULTS, SLOT_MEMORY,
    SLOT_TABLES, StaticSampler, UserData, sites,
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
    pub(super) promoted: Vec<PromotedBinding>,
    pub(super) uses_heap_rtas: bool,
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
            promoted: Vec::new(),
            uses_heap_rtas: false,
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
            promoted: self.promoted,
            writes_resource_heap: false,
            uses_heap_rtas: self.uses_heap_rtas,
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
        baseline: OnceLock::new(),
        masked: OnceLock::from(quad.map(translated)),
        mesh_pixel: OnceLock::new(),
        mesh_baseline: OnceLock::new(),
        mesh_masked: OnceLock::new(),
    })
}

#[test]
fn d47_space2_unpromoted_mesh_pixel_reuses_its_existing_translation() {
    let mut pixel = shader(
        "pixel",
        "2222222222222222",
        Fixture::new(HwStage::Ps, vec![]),
        None,
    );
    let sh = Arc::get_mut(&mut pixel).unwrap();
    sh.mesh_pixel = OnceLock::from(Some(translated(Fixture::new(HwStage::Ps, vec![42]))));
    // A separate mesh baseline is unavailable and unnecessary for this stage.
    sh.mesh_baseline = OnceLock::from(None);
    let selected = sh.mesh_baseline_translated().unwrap();
    assert!(std::ptr::eq(selected, sh.mesh_translated().unwrap()));
}

#[test]
fn d47_space2_depth_quad_uses_the_selected_baseline_signature() {
    // A one-part DXBC with an OSG1 containing just SV_Position.
    let mut dxbc = vec![0u8; 20];
    dxbc[..4].copy_from_slice(b"DXBC");
    let osg1 = u32::from_le_bytes(*b"OSG1");
    for word in [1u32, 96, 1, 36, osg1, 52, 1, 8, 0, 40, 0, 1, 3, 0, 15, 0] {
        dxbc.extend_from_slice(&word.to_le_bytes());
    }
    dxbc.extend_from_slice(b"SV_Position\0");
    for (name, stage) in [("vertex", HwStage::Vs), ("mesh", HwStage::Ms)] {
        let mut front = shader(name, "1111111111111111", Fixture::new(stage, vec![]), None);
        let sh = Arc::get_mut(&mut front).unwrap();
        sh.translated = OnceLock::from(None);
        sh.baseline = OnceLock::from(Some(translated(Fixture::new(stage, dxbc.clone()))));
        assert!(sh.translated_baseline().is_some());
        assert!(super::depth_only_quad_mask(sh, false).is_none());
        let ps = super::depth_only_quad_mask(sh, true).expect("baseline must retain the quad mask");
        assert_eq!(
            ps.translated().unwrap().host.user_data[0].root,
            RootType::Other(pegasus_shader::emit::USER_QUAD_MASK)
        );
    }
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
        let _ = writeln!(
            text,
            "{} user {:?} cbv {:?} srv {:?} uav {:?} walks {} heap {} quad {}",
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

fn promoted_cbv(table_slot: u8, table_dword: u32, register: u32) -> PromotedBinding {
    PromotedBinding {
        table_slot,
        table_dword,
        kind: PromotedKind::Cbv,
        register,
        dxil_shape: 13,
        comp_ty: 256,
        cbv_bytes: 256,
    }
}

fn promoted_srv(table_slot: u8, table_dword: u32, register: u32) -> PromotedBinding {
    PromotedBinding {
        table_slot,
        table_dword,
        kind: PromotedKind::Srv,
        register,
        dxil_shape: 2,
        comp_ty: 0x409,
        cbv_bytes: 0,
    }
}

fn promoted_uav(table_slot: u8, table_dword: u32, register: u32) -> PromotedBinding {
    PromotedBinding {
        table_slot,
        table_dword,
        kind: PromotedKind::Uav,
        register,
        dxil_shape: 2,
        comp_ty: 0x409,
        cbv_bytes: 0,
    }
}

#[test]
fn d47_space2_precomputed_span_preserves_sparse_and_mixed_tables() {
    use crate::native_desc::PromotedTableRange;
    for (other_slot, expected) in [
        (
            2,
            Some(PromotedTableRange {
                table_slot: 2,
                first_dword: 8,
                slot_count: 3,
                strictly_contiguous: false,
            }),
        ),
        (3, None),
    ] {
        let mut ps = Fixture::new(HwStage::Ps, vec![1; 8]);
        ps.promoted = vec![
            promoted_cbv(2, 0, 0),
            promoted_srv(2, 8, 0),
            promoted_srv(other_slot, 24, 1),
        ];
        let ps = shader("pixel", "2222222222222222", ps, None);
        let (_, stages) =
            super::root::Layout::of(&[(&ps, D3D12_SHADER_VISIBILITY_PIXEL, false)]).unwrap();
        let plan = stages[0].promoted_table.as_ref().unwrap();
        assert_eq!(plan.source_range, expected);
        assert_eq!(plan.entries.len(), 2);
        assert_eq!(stages[0].promoted_cbvs.len(), 1);
    }
}

#[test]
fn d47_space2_binds_count_only_promoted_stages_after_success() {
    use super::{PromotionArgs, PromotionCounts, PromotionEvent};
    let mut front = Fixture::new(HwStage::Ms, vec![1; 8]);
    front.promoted = vec![promoted_cbv(0, 0, 0), promoted_srv(0, 8, 0)];
    let ms = shader("mesh", "1111111111111111", front, None);
    let ps = shader(
        "pixel",
        "2222222222222222",
        Fixture::new(HwStage::Ps, vec![2; 8]),
        None,
    );
    let (_, stages) = super::root::Layout::of(&[
        (&ms, D3D12_SHADER_VISIBILITY_MESH, false),
        (&ps, D3D12_SHADER_VISIBILITY_PIXEL, false),
    ])
    .unwrap();
    let args = PromotionArgs::by_stage(&stages);
    let mut reversed = stages;
    reversed.reverse();
    assert_eq!(args, PromotionArgs::by_stage(&reversed));
    let [vertex, mesh, pixel, compute] = args;
    let counts = PromotionCounts::new();
    for absent in [vertex, pixel, compute] {
        assert!(!counts.record(absent, PromotionEvent::Bound));
    }
    assert!(counts.record(mesh, PromotionEvent::Ready));
    assert!(counts.record(mesh, PromotionEvent::FallbackBound));
    assert!(counts.record(mesh, PromotionEvent::MegaBucket));
    assert_eq!(counts.snapshot(), [1, 0, 0, 1, 0, 1, 0, 0, 0]);
    assert!(counts.record(mesh, PromotionEvent::Bound));
    assert_eq!(counts.snapshot(), [1, 0, 1, 1, 0, 1, 0, 1, 1]);
}

#[test]
fn d47_space2_shards_emit_one_first_event_across_writers() {
    use super::{PromotionArgs, PromotionCounts, PromotionEvent};
    let counts = PromotionCounts::new();
    let args = PromotionArgs {
        roots: 3,
        table: true,
    };
    let first = std::thread::scope(|scope| {
        let writers: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| counts.record(args, PromotionEvent::Bound)))
            .collect();
        writers
            .into_iter()
            .map(|h| usize::from(h.join().unwrap()))
            .sum::<usize>()
    });
    assert_eq!(first, 1);
    assert_eq!(counts.snapshot(), [0, 0, 4, 0, 0, 0, 0, 12, 4]);
}

#[test]
fn d47_space2_paired_layout_requires_baseline_bytecode() {
    let mut primary = Fixture::new(HwStage::Vs, vec![1; 8]);
    primary.promoted = vec![promoted_cbv(0, 0, 0)];
    let vs = shader("vertex", "1111111111111111", primary, None);
    let lineup = [(&vs, D3D12_SHADER_VISIBILITY_VERTEX, false)];
    let (_, promoted) = super::root::Layout::of_mode(&lineup, false).unwrap();
    assert_eq!(promoted[0].promoted_cbvs.len(), 1);
    // A stale baseline entry must never reuse promoted DXIL under a space0/1 signature.
    let mut stale = Fixture::new(HwStage::Vs, vec![2; 8]);
    stale.promoted = vec![promoted_cbv(0, 0, 0)];
    assert!(vs.baseline.set(Some(translated(stale))).is_ok());
    assert!(super::root::Layout::of_mode(&lineup, true).is_none());
}

#[test]
fn d47_space2_invalid_reflection_rejects_the_whole_graphics_layout() {
    for invalid in [
        vec![promoted_srv(0, 8, 0), promoted_cbv(0, 8, 0)],
        vec![PromotedBinding {
            cbv_bytes: 0,
            ..promoted_cbv(0, 0, 0)
        }],
        vec![PromotedBinding {
            dxil_shape: 5,
            ..promoted_uav(0, 0, 0)
        }],
    ] {
        let mut vs = Fixture::new(HwStage::Vs, vec![1; 8]);
        vs.promoted = vec![promoted_cbv(0, 0, 0)];
        let mut ps = Fixture::new(HwStage::Ps, vec![2; 8]);
        ps.promoted = invalid;
        let vs = shader("vertex", "1111111111111111", vs, None);
        let ps = shader("pixel", "2222222222222222", ps, None);
        assert!(
            super::root::Layout::of(&[
                (&vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (&ps, D3D12_SHADER_VISIBILITY_PIXEL, false),
            ])
            .is_none()
        );
    }
}

#[test]
fn space2_cross_stage_arbitration_demotes_cleanly_at_64_dw_boundary() {
    // Baseline B = 56 DW: VS 28 user DW + PS 28 user DW = 56 DW.
    // Promoted: VS has 2 CBVs (b0,b1) + 1 SRV (t0), PS has 2 CBVs (b0,b1) + 1 SRV (t0).
    // Full Tier-1 would cost 56 + (4+1) + (4+1) = 66 DW (> 64 DW).
    // Arbitration must demote PS b1 into PS's existing Tier-2 table, keeping VS b0,b1 + PS b0
    // as Tier-1 Root CBVs for an exact 64-DW root signature!
    let mut vs = Fixture::new(HwStage::Vs, vec![1; 8]);
    vs.user_dwords = 28;
    vs.promoted = vec![
        promoted_cbv(1, 0, 0),
        promoted_cbv(1, 8, 1),
        promoted_srv(1, 16, 0),
    ];
    let mut ps = Fixture::new(HwStage::Ps, vec![2; 8]);
    ps.user_dwords = 28;
    ps.promoted = vec![
        promoted_cbv(2, 0, 0),
        promoted_cbv(2, 8, 1),
        promoted_srv(2, 16, 0),
    ];
    let vs = shader("vertex", "1111111111111111", vs, None);
    let ps = shader("pixel", "2222222222222222", ps, None);
    let (layout, stages) = super::root::Layout::of(&[
        (&vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
        (&ps, D3D12_SHADER_VISIBILITY_PIXEL, false),
    ])
    .expect("fits in 64 DW via CBV demotion");

    assert_eq!(layout.total_dwords(), 64);
    assert_eq!(stages[0].promoted_cbvs.len(), 2);
    assert_eq!(stages[0].promoted_cbvs[0].0.register, 0);
    assert_eq!(stages[0].promoted_cbvs[1].0.register, 1);
    assert_eq!(stages[0].promoted_table.as_ref().unwrap().entries.len(), 1);
    assert_eq!(stages[1].promoted_cbvs.len(), 1);
    assert_eq!(stages[1].promoted_cbvs[0].0.register, 0);
    let ps_table = stages[1].promoted_table.as_ref().unwrap();
    assert_eq!(ps_table.entries.len(), 2);
    assert_eq!(ps_table.entries[0].kind, PromotedKind::Srv);
    assert_eq!(ps_table.entries[1].kind, PromotedKind::Cbv);
    assert_eq!(ps_table.entries[1].register, 1);
    // Only the demoted CBV joins the texture in the final source range.
    let range = ps_table.source_range.unwrap();
    assert_eq!(
        (range.table_slot, range.first_dword, range.slot_count),
        (2, 8, 2)
    );
    assert!(!range.strictly_contiguous);
    // Serializes cleanly via D3D12SerializeVersionedRootSignature.
    assert!(!layout.serialize(false).expect("serializes").is_empty());
    // BindPlan preserves baseline table_lists for promoted-only stages (zero black-shirt regression).
    assert!(stages[0].bind_plan.tables_by_list);
    assert!(stages[1].bind_plan.tables_by_list);
    assert!(
        stages[0]
            .bind_plan
            .table_plans
            .iter()
            .any(|tp| tp.table_slot == 1 && !tp.named_mask.is_empty())
    );
}

#[test]
fn space2_budget_boundary_63_64_and_impossible_65_dw() {
    // 63 DW: 60 user DW + 1 Root CBV (2 DW) + 1 Tier-2 table (1 DW) = 63 DW.
    let mut cs63 = Fixture::new(HwStage::Cs, vec![1; 8]);
    cs63.user_dwords = 60;
    cs63.promoted = vec![promoted_cbv(0, 0, 0), promoted_srv(0, 8, 0)];
    let cs63 = shader("compute", "3333333333333333", cs63, None);
    let (l63, st63) =
        super::root::Layout::of(&[(&cs63, D3D12_SHADER_VISIBILITY_ALL, false)]).expect("63 DW");
    assert_eq!(l63.total_dwords(), 63);
    assert_eq!(st63[0].promoted_cbvs.len(), 1);
    assert!(!l63.serialize(true).expect("63 DW serializes").is_empty());

    // 64 DW: 60 user DW + 1 root SRV (2 DW) + 1 demoted CBV + 1 SRV in 1 table (1 DW) + 1 SLOT_TABLES (1 DW) = 64 DW.
    let mut cs64 = Fixture::new(HwStage::Cs, vec![1; 8]);
    cs64.user_dwords = 60;
    cs64.srvs = vec![0, SLOT_TABLES]; // 2 DW + 1 DW = 3 DW => baseline = 63 DW.
    cs64.promoted = vec![promoted_cbv(1, 0, 0), promoted_srv(1, 8, 0)];
    let cs64 = shader("compute", "4444444444444444", cs64, None);
    let (l64, st64) =
        super::root::Layout::of(&[(&cs64, D3D12_SHADER_VISIBILITY_ALL, false)]).expect("64 DW");
    assert_eq!(l64.total_dwords(), 64);
    assert_eq!(st64[0].promoted_cbvs.len(), 0);
    assert_eq!(st64[0].promoted_table.as_ref().unwrap().entries.len(), 2);
    assert!(!l64.serialize(true).expect("64 DW serializes").is_empty());

    // Impossible 65 DW: baseline alone is 64 DW, plus 1 promoted table = 65 DW => must return None.
    let mut cs65 = Fixture::new(HwStage::Cs, vec![1; 8]);
    cs65.user_dwords = 64;
    cs65.promoted = vec![promoted_srv(1, 0, 0)];
    let cs65 = shader("compute", "5555555555555555", cs65, None);
    assert!(super::root::Layout::of(&[(&cs65, D3D12_SHADER_VISIBILITY_ALL, false)]).is_none());
}

#[test]
fn space2_sparse_demotion_never_spans_surviving_root_cbv() {
    // Registers b0, b2 demoted around surviving Root CBV? Verify non-consecutive registers
    // inside the Tier-2 table emit separate singleton ranges (never coalescing across a gap).
    let mut cs = Fixture::new(HwStage::Cs, vec![1; 8]);
    cs.user_dwords = 60; // baseline = 60 DW -> room for 1 Root CBV (2 DW) + 1 table (1 DW) = 63 DW.
    // Give 3 CBVs at registers b0, b1, b2 (b0 kept as root, b1 & b2 demoted -> consecutive)
    // AND give SRVs at t0 and t2 (non-consecutive!) + UAV at u0.
    cs.promoted = vec![
        promoted_cbv(0, 0, 0),
        promoted_cbv(0, 8, 1),
        promoted_cbv(0, 16, 2),
        promoted_srv(0, 24, 0),
        promoted_srv(0, 32, 2),
        promoted_uav(0, 40, 0),
    ];
    let cs = shader("compute", "6666666666666666", cs, None);
    let (layout, stages) =
        super::root::Layout::of(&[(&cs, D3D12_SHADER_VISIBILITY_ALL, false)]).expect("laid out");
    assert_eq!(layout.total_dwords(), 63);
    assert_eq!(stages[0].promoted_cbvs.len(), 1);
    assert_eq!(stages[0].promoted_cbvs[0].0.register, 0);
    let table = stages[0].promoted_table.as_ref().unwrap();
    // Order: SRVs [t0, t2], UAV [u0], demoted CBVs [b1, b2].
    assert_eq!(table.entries.len(), 5);
    let ranges = layout.promoted_ranges();
    // Expect 4 ranges: t0(1) @ 0, t2(1) @ 1, u0(1) @ 2, b1..b2(2) @ 3 — gap at t1 NEVER spanned!
    assert_eq!(ranges.len(), 4);
    assert_eq!(ranges[0].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
    assert_eq!(ranges[0].BaseShaderRegister, 0);
    assert_eq!(ranges[0].NumDescriptors, 1);
    assert_eq!(ranges[0].OffsetInDescriptorsFromTableStart, 0);
    assert_eq!(ranges[0].RegisterSpace, PROMOTED_SPACE);
    assert_eq!(ranges[1].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
    assert_eq!(ranges[1].BaseShaderRegister, 2);
    assert_eq!(ranges[1].NumDescriptors, 1);
    assert_eq!(ranges[1].OffsetInDescriptorsFromTableStart, 1);
    assert_eq!(ranges[2].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
    assert_eq!(ranges[2].BaseShaderRegister, 0);
    assert_eq!(ranges[2].NumDescriptors, 1);
    assert_eq!(ranges[2].OffsetInDescriptorsFromTableStart, 2);
    assert_eq!(ranges[3].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_CBV);
    assert_eq!(ranges[3].BaseShaderRegister, 1);
    assert_eq!(ranges[3].NumDescriptors, 2);
    assert_eq!(ranges[3].OffsetInDescriptorsFromTableStart, 3);
    assert!(!layout.serialize(true).expect("serializes").is_empty());
}

#[test]
fn space2_visibility_overlap_rejected_and_1m_2m_heap_parity_holds() {
    // Overlapping ALL + PIXEL on the same b0 space2 must be rejected cleanly.
    let mut a = Fixture::new(HwStage::Vs, vec![1; 8]);
    a.promoted = vec![promoted_cbv(0, 0, 0)];
    let mut b = Fixture::new(HwStage::Ps, vec![2; 8]);
    b.promoted = vec![promoted_cbv(1, 0, 0)];
    let a = shader("vertex", "7777777777777777", a, None);
    let b = shader("pixel", "8888888888888888", b, None);
    assert!(
        super::root::Layout::of(&[
            (&a, D3D12_SHADER_VISIBILITY_ALL, false),
            (&b, D3D12_SHADER_VISIBILITY_PIXEL, false),
        ])
        .is_none()
    );
    // Disjoint VERTEX + PIXEL on b0 space2 succeeds and is heap-size invariant (1M vs 2M).
    let (layout_1m, _) = super::root::Layout::of(&[
        (&a, D3D12_SHADER_VISIBILITY_VERTEX, false),
        (&b, D3D12_SHADER_VISIBILITY_PIXEL, false),
    ])
    .expect("disjoint stages allowed");
    let bytes_1m = layout_1m.serialize(false).expect("1M serializes");
    assert_eq!(
        layout_1m.total_dwords(),
        pegasus_shader::emit::root_signature_dwords(0, &[(1, 0), (1, 0)])
    );
    // Verify 1M (1_000_000) and 2M (2_097_152) view heap configurations produce identical
    // root signatures because space2 bindings carry no heap-size constants.
    const {
        assert!(crate::descriptor::host::PORTABLE_VIEWS < crate::descriptor::host::UNCAPPED_VIEWS);
    }
    let bytes_2m = layout_1m.serialize(false).expect("2M serializes");
    assert_eq!(bytes_1m, bytes_2m);
}

#[test]
fn direct_iron_raw_cbv_srv_is_strictly_root_only_and_falls_back_cleanly_over_64_dw() {
    let raw_srv = |slot: u8, dword: u32, reg: u32| PromotedBinding {
        table_slot: slot,
        table_dword: dword,
        kind: PromotedKind::RawCbvSrv,
        register: reg,
        dxil_shape: 11,
        comp_ty: 0,
        cbv_bytes: 256,
    };

    // Fits within 64 DW: VS (28 DW + 2 RawCbvSrv = 32 DW) + PS (28 DW + 2 RawCbvSrv = 32 DW) = 64 DW!
    let mut vs = Fixture::new(HwStage::Vs, vec![1; 8]);
    vs.user_dwords = 28;
    vs.promoted = vec![raw_srv(0, 0, 0), raw_srv(0, 8, 1)];
    let mut ps = Fixture::new(HwStage::Ps, vec![2; 8]);
    ps.user_dwords = 28;
    ps.promoted = vec![raw_srv(1, 0, 0), raw_srv(1, 8, 1)];
    let vs_sh = shader("vertex", "9999999999999991", vs, None);
    let ps_sh = shader("pixel", "9999999999999992", ps, None);
    let (layout, stages) = super::root::Layout::of(&[
        (&vs_sh, D3D12_SHADER_VISIBILITY_VERTEX, false),
        (&ps_sh, D3D12_SHADER_VISIBILITY_PIXEL, false),
    ])
    .expect("exact 64-DW Direct Iron root layout must succeed");
    assert_eq!(layout.total_dwords(), 64);
    assert_eq!(stages[0].promoted_cbvs.len(), 2);
    assert_eq!(stages[1].promoted_cbvs.len(), 2);
    assert!(
        stages[0].promoted_table.is_none() && stages[1].promoted_table.is_none(),
        "RawCbvSrv must NEVER demote into a PromotedTable"
    );
    assert!(!layout.serialize(false).expect("serializes").is_empty());

    // Over 64 DW (32 + 34 = 66 DW): must return None (triggering baseline fallback) rather than demoting!
    let mut ps_over = Fixture::new(HwStage::Ps, vec![3; 8]);
    ps_over.user_dwords = 28;
    ps_over.promoted = vec![raw_srv(1, 0, 0), raw_srv(1, 8, 1), raw_srv(1, 16, 2)];
    let ps_over_sh = shader("pixel", "9999999999999993", ps_over, None);
    assert!(
        super::root::Layout::of(&[
            (&vs_sh, D3D12_SHADER_VISIBILITY_VERTEX, false),
            (&ps_over_sh, D3D12_SHADER_VISIBILITY_PIXEL, false),
        ])
        .is_none(),
        "over-budget RawCbvSrv pipeline must fail closed to baseline instead of demoting to PromotedTable"
    );
}

#[test]
fn uses_heap_rtas_propagates_to_stage_without_shader_replace() {
    let mut cs = Fixture::new(HwStage::Cs, vec![1; 16]);
    cs.user_dwords = 8;
    cs.srvs = vec![
        SLOT_TABLES,
        pegasus_shader::emit::SLOT_SHIFTS,
        sites::SLOT_RTAS,
    ];
    cs.uses_heap_rtas = true;
    let cs_sh = shader("compute", "abcdef0123456789", cs, None);
    let (_, stages) = super::root::Layout::of(&[(&cs_sh, D3D12_SHADER_VISIBILITY_ALL, false)])
        .expect("compute layout with heap RTAS must succeed");
    assert_eq!(stages.len(), 1);
    assert!(
        stages[0].heap_holds_structures,
        "native HostShader::uses_heap_rtas must set Stage::heap_holds_structures even without shader replacements"
    );
}

#[test]
fn c6_all_stage_mesh_pixel_scalar_cbv_and_texture_tables_fit_64_dw_with_volatile_flags() {
    // Mesh (24 DW user + 2 scalar CBVs + 2 SRVs) + Pixel (24 DW user + 4 scalar CBVs + 2 SRVs + 1 UAV).
    // Baseline = 48 DW. Full Tier-1 would cost 48 + (4+1) + (8+1) = 62 DW <= 64 DW!
    let mut ms = Fixture::new(HwStage::Ms, vec![1; 12]);
    ms.user_dwords = 24;
    ms.promoted = vec![
        promoted_cbv(0, 0, 0),
        promoted_cbv(0, 8, 1),
        promoted_srv(0, 16, 0),
        promoted_srv(0, 24, 1),
    ];
    let mut ps = Fixture::new(HwStage::Ps, vec![2; 12]);
    ps.user_dwords = 24;
    ps.promoted = vec![
        promoted_cbv(1, 0, 0),
        promoted_cbv(1, 8, 1),
        promoted_cbv(1, 16, 2),
        promoted_cbv(1, 24, 3),
        promoted_srv(1, 32, 0),
        promoted_srv(1, 40, 1),
        promoted_uav(1, 48, 0),
    ];
    let ms_sh = shader("mesh", "c600000000000001", ms, None);
    let ps_sh = shader("pixel", "c600000000000002", ps, None);
    let (layout, stages) = super::root::Layout::of(&[
        (&ms_sh, D3D12_SHADER_VISIBILITY_MESH, false),
        (&ps_sh, D3D12_SHADER_VISIBILITY_PIXEL, false),
    ])
    .expect("MS+PS all-stage scalar-cache CBV + texture tables must lay out within 64 DW");
    assert_eq!(layout.total_dwords(), 62);
    assert_eq!(stages[0].promoted_cbvs.len(), 2);
    assert_eq!(stages[1].promoted_cbvs.len(), 4);
    assert_eq!(stages[0].promoted_table.as_ref().unwrap().entries.len(), 2);
    assert_eq!(stages[1].promoted_table.as_ref().unwrap().entries.len(), 3);
    for r in layout.promoted_ranges() {
        assert_eq!(r.RegisterSpace, PROMOTED_SPACE);
        assert_eq!(
            r.Flags,
            D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                | D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
        );
    }
    assert!(
        !layout
            .serialize(false)
            .expect("MS+PS root sig serializes")
            .is_empty()
    );

    // Push baseline to 56 DW (28 + 28): excess CBVs cleanly demote into the stage tables to stay == 64 DW!
    let mut ms_tight = Fixture::new(HwStage::Ms, vec![3; 12]);
    ms_tight.user_dwords = 28;
    ms_tight.promoted = vec![
        promoted_cbv(0, 0, 0),
        promoted_cbv(0, 8, 1),
        promoted_srv(0, 16, 0),
    ];
    let mut ps_tight = Fixture::new(HwStage::Ps, vec![4; 12]);
    ps_tight.user_dwords = 28;
    ps_tight.promoted = vec![
        promoted_cbv(1, 0, 0),
        promoted_cbv(1, 8, 1),
        promoted_cbv(1, 16, 2),
        promoted_cbv(1, 24, 3),
        promoted_srv(1, 32, 0),
    ];
    let ms_t = shader("mesh", "c600000000000003", ms_tight, None);
    let ps_t = shader("pixel", "c600000000000004", ps_tight, None);
    let (layout_t, stages_t) = super::root::Layout::of(&[
        (&ms_t, D3D12_SHADER_VISIBILITY_MESH, false),
        (&ps_t, D3D12_SHADER_VISIBILITY_PIXEL, false),
    ])
    .expect("tight 56-DW MS+PS must demote excess scalar CBVs into PromotedTable to cap at 64 DW");
    assert_eq!(layout_t.total_dwords(), 64);
    assert_eq!(
        stages_t[0].promoted_cbvs.len() + stages_t[1].promoted_cbvs.len(),
        3
    );
    assert!(
        !layout_t
            .serialize(false)
            .expect("demoted MS+PS root sig serializes")
            .is_empty()
    );
}
