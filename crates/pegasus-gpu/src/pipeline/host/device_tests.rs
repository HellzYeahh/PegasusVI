//! Pipeline states made on the card from generated title descriptions.
//!
//! Each case is a title pipeline description given as the title's stream
//! gives it: subobjects read into a `TitleGraphics` with `read`. The test
//! builds what the host would hand D3D12 for it (the graphics description,
//! the depth bounds stream or the mesh stream, and the compute description
//! for a few compute cases), with trivial shaders compiled here to match
//! the case's stages, vertex inputs and render targets, under a root
//! signature laid out by `root::Layout`. Every creation must succeed with
//! no message from the debug layer, and a cached blob a pipeline hands back
//! must make it again.
//!
//! Ignored: it needs a D3D12 device. Run it alone, so that the debug layer
//! is on before any device exists:
//! `cargo test -p pegasus-gpu -- --ignored --exact pipeline::host::device_tests::generated_pipelines_are_made_on_the_card`

use std::ffi::CString;
use std::fmt::Write;
use std::sync::Arc;

use pegasus_shader::{
    HwStage,
    emit::{SLOT_FAULTS, SLOT_TABLES, StaticSampler, sites},
};
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, Fxc::D3DCompile, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

use super::super::Shader;
use super::creation_pins::{Fixture, shader};
use super::{TakesBlob, TitleGraphics, compute_desc, graphics_desc, root, stream};

/// A small deterministic generator (splitmix64), so every run sees the
/// same cases.
pub(super) struct Dice(u64);

impl Dice {
    pub(super) fn new(seed: u64) -> Dice {
        Dice(seed)
    }

    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    /// A number below `bound`.
    pub(super) fn below(&mut self, bound: u64) -> u64 {
        self.next().rem_euclid(bound)
    }

    pub(super) fn coin(&mut self) -> bool {
        self.next() & 1 == 1
    }

    pub(super) fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }
}

/// The depth state a case gives: none (D3D12's default stays), the first
/// form, or the second (which carries the bounds test).
#[derive(Clone, Copy)]
pub(super) enum Depth {
    Left,
    One(D3D12_DEPTH_STENCIL_DESC),
    Two(D3D12_DEPTH_STENCIL_DESC1),
}

/// Hands subobjects, each in a buffer of its own laid out as in a stream,
/// to a reader.
struct Giver<'a, F: FnMut(u32, *const u8) -> bool>(&'a mut F);

impl<F: FnMut(u32, *const u8) -> bool> Giver<'_, F> {
    /// Hands `data` as a subobject of type `kind`, if there is any.
    fn maybe<T: Copy>(&mut self, kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, data: Option<T>) {
        let Some(data) = data else { return };
        let mut buffer = vec![0u64; 2 + size_of::<T>().div_ceil(8)];
        let start = buffer.as_mut_ptr().cast::<u8>();
        // SAFETY: the buffer holds the type, and the data at its alignment
        // after it.
        unsafe {
            start.cast::<i32>().write_unaligned(kind.0);
            start
                .add(4usize.next_multiple_of(align_of::<T>()))
                .cast::<T>()
                .write_unaligned(data);
        }
        assert!(
            (self.0)(kind.0 as u32, start),
            "subobject {} not taken",
            kind.0
        );
    }
}

/// One title pipeline description and how it is made.
#[derive(Clone)]
pub(super) struct Case {
    pub(super) blend: Option<D3D12_BLEND_DESC>,
    pub(super) sample_mask: Option<u32>,
    pub(super) raster: Option<D3D12_RASTERIZER_DESC>,
    pub(super) depth: Depth,
    /// Per element: semantic name, then semantic index, console format,
    /// slot, byte offset, slot class and step rate.
    pub(super) inputs: Option<Vec<(&'static str, [u32; 6])>>,
    pub(super) strip_cut: Option<i32>,
    pub(super) topology: Option<i32>,
    /// Console formats.
    pub(super) targets: Option<D3D12_RT_FORMAT_ARRAY>,
    pub(super) depth_format: Option<u32>,
    pub(super) samples: Option<DXGI_SAMPLE_DESC>,
    /// The quad mask variant: every sample on.
    pub(super) quad: bool,
    pub(super) mesh: bool,
    /// A geometry stage (triangles in, triangles out).
    pub(super) gs: bool,
    /// A pixel stage.
    pub(super) ps: bool,
}

impl Case {
    /// Hands each subobject the case gives to `take`, laid out as the
    /// title's stream lays it out: the type, then the data 4 bytes in (8
    /// for the input layout, which holds a pointer).
    pub(super) fn feed(&self, mut take: impl FnMut(u32, *const u8) -> bool) {
        let mut give = Giver(&mut take);
        give.maybe(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, self.blend);
        give.maybe(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
            self.sample_mask,
        );
        give.maybe(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, self.raster);
        match self.depth {
            Depth::Left => {}
            Depth::One(first) => give.maybe(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
                Some(first),
            ),
            Depth::Two(second) => give.maybe(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                Some(second),
            ),
        }
        // The elements point at their names, and the layout at the
        // elements: all kept here until the layout is handed over.
        let named: Vec<(CString, [u32; 6])> = self
            .inputs
            .iter()
            .flatten()
            .map(|&(semantic, fields)| (CString::new(semantic).expect("a plain name"), fields))
            .collect();
        let elements: Vec<D3D12_INPUT_ELEMENT_DESC> = named
            .iter()
            .map(
                |(semantic, [index, format, slot, at, class, rate])| D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: PCSTR(semantic.as_ptr().cast()),
                    SemanticIndex: *index,
                    Format: DXGI_FORMAT(*format as i32),
                    InputSlot: *slot,
                    AlignedByteOffset: *at,
                    InputSlotClass: D3D12_INPUT_CLASSIFICATION(*class as i32),
                    InstanceDataStepRate: *rate,
                },
            )
            .collect();
        let layout = self.inputs.as_ref().map(|_| D3D12_INPUT_LAYOUT_DESC {
            // An empty layout still points somewhere: a null one is no layout.
            pInputElementDescs: match elements.is_empty() {
                true => std::ptr::dangling(),
                false => elements.as_ptr(),
            },
            NumElements: elements.len() as u32,
        });
        give.maybe(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, layout);
        give.maybe(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
            self.strip_cut,
        );
        give.maybe(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            self.topology,
        );
        give.maybe(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            self.targets,
        );
        give.maybe(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            self.depth_format,
        );
        give.maybe(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            self.samples,
        );
    }

    /// The case's state as the host keeps it.
    pub(super) fn state(&self) -> TitleGraphics {
        let mut g = TitleGraphics::default();
        // SAFETY: `feed` hands whole subobjects of the type it names.
        self.feed(|kind, at| unsafe { g.read(kind, at) });
        g
    }

    /// The bound render targets' formats as the host has them.
    fn host_targets(&self) -> Vec<DXGI_FORMAT> {
        let state = self.state();
        let count = state.targets.NumRenderTargets.min(8) as usize;
        state.targets.RTFormats[..count].to_vec()
    }
}

/// Render target formats by what a pixel shader writes to them.
pub(super) const FLOAT_TARGETS: [u32; 10] = [28, 29, 10, 2, 24, 26, 61, 41, 34, 87];
pub(super) const UINT_TARGETS: [u32; 5] = [30, 62, 57, 42, 3];
pub(super) const SINT_TARGETS: [u32; 2] = [32, 43];
/// Depth formats: none, D32, D24S8, D16, D32S8.
pub(super) const DEPTH_FORMATS: [u32; 5] = [0, 40, 45, 55, 20];
/// Vertex input formats.
pub(super) const VERTEX_FORMATS: [u32; 13] = [2, 6, 16, 41, 28, 10, 30, 3, 42, 43, 13, 87, 24];
const SEMANTICS: [&str; 6] = [
    "POSITION",
    "NORMAL",
    "TEXCOORD",
    "COLOR",
    "TANGENT",
    "BLENDWEIGHT",
];
/// Blend factors for colour, and those allowed for alpha (no colour ones,
/// no second source).
const COLOR_FACTORS: [i32; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 5, 6];
const ALPHA_FACTORS: [i32; 9] = [1, 2, 5, 6, 7, 8, 11, 14, 15];

fn sint_format(format: u32) -> bool {
    SINT_TARGETS.contains(&format)
}

/// What a shader reads or writes for a format: `float4`, `uint4` or `int4`.
fn shader_type(format: u32) -> &'static str {
    if [30, 62, 57, 42, 3, 32, 43].contains(&format) {
        if sint_format(format) { "int4" } else { "uint4" }
    } else {
        "float4"
    }
}

fn has_stencil(format: u32) -> bool {
    matches!(format, 45 | 20)
}

/// A case made within D3D12's rules, from `dice`; `n` steers it so that
/// every value of the swept fields comes up.
pub(super) fn valid_case(dice: &mut Dice, n: usize) -> Case {
    let mesh = n % 7 == 3;
    let logic = n % 11 == 5;
    let topology = if mesh { 3 } else { [1, 2, 3, 19, 32][n % 5] };
    let triangles = matches!(topology, 3 | 19 | 32);
    let count = (n / 5 % 9) as u32;
    let mut targets = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: count,
        ..Default::default()
    };
    for target in 0..count as usize {
        let format = match (logic, dice.below(4)) {
            (true, _) => dice.pick(&UINT_TARGETS),
            (false, 0) => dice.pick(&UINT_TARGETS),
            (false, 1) => dice.pick(&SINT_TARGETS),
            _ => dice.pick(&FLOAT_TARGETS),
        };
        targets.RTFormats[target] = DXGI_FORMAT(format as i32);
    }
    let mut blend = D3D12_BLEND_DESC::default();
    if logic {
        blend.RenderTarget[0].LogicOpEnable = true.into();
        blend.RenderTarget[0].LogicOp = D3D12_LOGIC_OP((n / 11 % 16) as i32);
        for target in &mut blend.RenderTarget {
            target.RenderTargetWriteMask = dice.below(16) as u8;
        }
    } else {
        let first_float = count > 0 && shader_type(targets.RTFormats[0].0 as u32) == "float4";
        blend.AlphaToCoverageEnable = (first_float && dice.below(4) == 0).into();
        blend.IndependentBlendEnable = dice.coin().into();
        for target in &mut blend.RenderTarget {
            *target = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: dice.coin().into(),
                LogicOpEnable: false.into(),
                SrcBlend: D3D12_BLEND(dice.pick(&COLOR_FACTORS)),
                DestBlend: D3D12_BLEND(dice.pick(&COLOR_FACTORS)),
                BlendOp: D3D12_BLEND_OP(1 + dice.below(5) as i32),
                SrcBlendAlpha: D3D12_BLEND(dice.pick(&ALPHA_FACTORS)),
                DestBlendAlpha: D3D12_BLEND(dice.pick(&ALPHA_FACTORS)),
                BlendOpAlpha: D3D12_BLEND_OP(1 + dice.below(5) as i32),
                LogicOp: D3D12_LOGIC_OP_NOOP,
                RenderTargetWriteMask: dice.below(16) as u8,
            };
            // MIN and MAX ignore the factors, and D3D12 warns unless they
            // are ONE.
            if target.BlendOp.0 >= D3D12_BLEND_OP_MIN.0 {
                (target.SrcBlend, target.DestBlend) = (D3D12_BLEND_ONE, D3D12_BLEND_ONE);
            }
            if target.BlendOpAlpha.0 >= D3D12_BLEND_OP_MIN.0 {
                (target.SrcBlendAlpha, target.DestBlendAlpha) = (D3D12_BLEND_ONE, D3D12_BLEND_ONE);
            }
        }
    }
    let depth_format = DEPTH_FORMATS[n % DEPTH_FORMATS.len()];
    let samples = [1, 2, 4, 8][n / 3 % 4];
    let face = |dice: &mut Dice| D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP(1 + dice.below(8) as i32),
        StencilDepthFailOp: D3D12_STENCIL_OP(1 + dice.below(8) as i32),
        StencilPassOp: D3D12_STENCIL_OP(1 + dice.below(8) as i32),
        StencilFunc: D3D12_COMPARISON_FUNC(1 + dice.below(8) as i32),
    };
    let depth_on = depth_format != 0 && dice.below(4) != 0;
    let stencil_on = has_stencil(depth_format) && dice.coin();
    let two = D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: depth_on.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK(dice.below(2) as i32),
        DepthFunc: D3D12_COMPARISON_FUNC(1 + (n / 2 % 8) as i32),
        StencilEnable: stencil_on.into(),
        StencilReadMask: dice.below(256) as u8,
        StencilWriteMask: dice.below(256) as u8,
        FrontFace: face(dice),
        BackFace: face(dice),
        DepthBoundsTestEnable: (depth_format != 0 && dice.coin()).into(),
    };
    let depth = match (depth_format, n % 3) {
        (0, _) | (_, 1) => Depth::Two(two),
        (_, 0) => Depth::One(D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: two.DepthEnable,
            DepthWriteMask: two.DepthWriteMask,
            DepthFunc: two.DepthFunc,
            StencilEnable: two.StencilEnable,
            StencilReadMask: two.StencilReadMask,
            StencilWriteMask: two.StencilWriteMask,
            FrontFace: two.FrontFace,
            BackFace: two.BackFace,
        }),
        _ => Depth::Left,
    };
    let solid = dice.coin();
    let multisample = dice.coin();
    let lines_smooth = !multisample && topology == 2 && dice.coin();
    let raster = D3D12_RASTERIZER_DESC {
        FillMode: if solid {
            D3D12_FILL_MODE_SOLID
        } else {
            D3D12_FILL_MODE_WIREFRAME
        },
        CullMode: D3D12_CULL_MODE(1 + dice.below(3) as i32),
        FrontCounterClockwise: dice.coin().into(),
        DepthBias: dice.below(200) as i32 - 100,
        DepthBiasClamp: [0.0, 0.5, -0.25][dice.below(3) as usize],
        SlopeScaledDepthBias: [0.0, 1.5, -2.0][dice.below(3) as usize],
        DepthClipEnable: dice.coin().into(),
        MultisampleEnable: multisample.into(),
        AntialiasedLineEnable: lines_smooth.into(),
        ForcedSampleCount: 0,
        ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE(
            (solid && triangles && !lines_smooth && dice.below(3) == 0) as i32,
        ),
    };
    let inputs = (!mesh).then(|| {
        let elements = if n.is_multiple_of(13) {
            32
        } else {
            dice.below(12) as usize
        };
        (0..elements)
            .map(|at| {
                let slot = dice.below(16) as u32;
                // A slot steps per vertex or per instance, never both: one
                // in three slots steps per instance, at a rate of its own.
                let per_instance = slot % 3 == 2;
                let steps_every = if per_instance { slot / 3 + 1 } else { 0 };
                let byte = match dice.coin() {
                    true => D3D12_APPEND_ALIGNED_ELEMENT,
                    false => 4 * dice.below(64) as u32,
                };
                let semantic_index = (at / SEMANTICS.len()) as u32;
                let element = [
                    semantic_index,
                    dice.pick(&VERTEX_FORMATS),
                    slot,
                    byte,
                    u32::from(per_instance),
                    steps_every,
                ];
                (SEMANTICS[at % SEMANTICS.len()], element)
            })
            .collect()
    });
    Case {
        blend: Some(blend),
        sample_mask: dice.coin().then(|| dice.next() as u32),
        raster: Some(raster),
        depth,
        inputs,
        strip_cut: Some(dice.below(3) as i32),
        topology: Some(topology),
        targets: Some(targets),
        depth_format: Some(depth_format),
        samples: Some(DXGI_SAMPLE_DESC {
            Count: samples,
            Quality: 0,
        }),
        quad: dice.below(4) == 0,
        mesh,
        gs: !mesh && triangles && dice.below(3) == 0,
        ps: count > 0 || dice.coin(),
    }
}

/// The cases made on the card.
pub(super) fn valid_cases(how_many: usize) -> Vec<Case> {
    let mut dice = Dice::new(0x5eed_0001);
    (0..how_many).map(|n| valid_case(&mut dice, n)).collect()
}

/// A shader fixture for a root signature layout: user data, root views and
/// static samplers, its code never run.
pub(super) fn bound_shader(stage: &'static str, dice: &mut Dice, hash: &str) -> Arc<Shader> {
    let hw = match stage {
        "compute" => HwStage::Cs,
        "mesh" => HwStage::Ms,
        "pixel" => HwStage::Ps,
        _ => HwStage::Vs,
    };
    let registers = |count: u64, special: &[u8], dice: &mut Dice| {
        let mut picked: Vec<u8> = Vec::new();
        for _ in 0..dice.below(count + 1) {
            let register = if dice.below(3) == 0 {
                dice.pick(special)
            } else {
                dice.below(16) as u8
            };
            if !picked.contains(&register) {
                picked.push(register);
            }
        }
        picked
    };
    let srvs = registers(3, &[SLOT_TABLES, sites::SLOT_RTAS, 254, 255], dice);
    let uavs = registers(
        3,
        &[
            SLOT_FAULTS,
            sites::SLOT_RT_COUNTS,
            254,
            sites::SLOT_RTAS + 1,
            250,
        ],
        dice,
    );
    let cbvs = registers(2, &[7, 13], dice);
    let mut program = Fixture::new(hw, vec![0; 4]);
    program.user_dwords = [0, 1, 4, 9, 16][dice.below(5) as usize];
    program.samplers = (0..dice.below(3))
        .map(|_| StaticSampler {
            filter: dice.pick(&[0x0, 0x15, 0x55, 0x95, 0x14]),
            address: [(); 3].map(|()| 1 + dice.below(5) as u32),
            mip_lod_bias: -0.5,
            max_anisotropy: 1 + dice.below(16) as u32,
            comparison: 1 + dice.below(8) as u32,
            border: dice.below(3) as u32,
            min_lod: 0.0,
            max_lod: 13.0,
        })
        .collect();
    (program.cbvs, program.srvs, program.uavs) = (cbvs, srvs, uavs);
    shader(stage, hash, program, None)
}

/// A lineup of stages with bindings, as a host pipeline has them.
pub(super) fn lineup_shaders(
    dice: &mut Dice,
    n: usize,
) -> (Vec<(Arc<Shader>, D3D12_SHADER_VISIBILITY)>, bool) {
    let hash = format!("{:016x}", dice.next());
    match n % 3 {
        0 => (
            vec![(
                bound_shader("compute", dice, &hash),
                D3D12_SHADER_VISIBILITY_ALL,
            )],
            true,
        ),
        1 => (
            vec![
                (
                    bound_shader("vertex", dice, &hash),
                    D3D12_SHADER_VISIBILITY_VERTEX,
                ),
                (
                    bound_shader("pixel", dice, &hash),
                    D3D12_SHADER_VISIBILITY_PIXEL,
                ),
            ],
            false,
        ),
        _ => (
            vec![
                (
                    bound_shader("mesh", dice, &hash),
                    D3D12_SHADER_VISIBILITY_MESH,
                ),
                (
                    bound_shader("pixel", dice, &hash),
                    D3D12_SHADER_VISIBILITY_PIXEL,
                ),
            ],
            false,
        ),
    }
}

/// The card, with the debug layer on when it is installed.
pub(super) struct Card {
    pub(super) device: ID3D12Device,
    pub(super) device2: ID3D12Device2,
    messages: Option<ID3D12InfoQueue>,
    pub(super) depth_bounds: bool,
    pub(super) mesh: bool,
    pub(super) conservative: bool,
}

impl Card {
    pub(super) fn new() -> Card {
        // SAFETY: plain D3D12 calls with our own out pointers.
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok()
                && let Some(debug) = debug
            {
                debug.EnableDebugLayer();
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("a D3D12 device");
            let device = device.expect("a D3D12 device");
            let messages = device.cast::<ID3D12InfoQueue>().ok();
            let two: Option<D3D12_FEATURE_DATA_D3D12_OPTIONS2> =
                answer(&device, D3D12_FEATURE_D3D12_OPTIONS2, Default::default());
            let seven: Option<D3D12_FEATURE_DATA_D3D12_OPTIONS7> =
                answer(&device, D3D12_FEATURE_D3D12_OPTIONS7, Default::default());
            let one: Option<D3D12_FEATURE_DATA_D3D12_OPTIONS> =
                answer(&device, D3D12_FEATURE_D3D12_OPTIONS, Default::default());
            let bounds = two.is_some_and(|two| two.DepthBoundsTestSupported.as_bool());
            let mesh = seven.is_some_and(|seven| seven.MeshShaderTier.0 > 0);
            let conservative = one.is_some_and(|one| one.ConservativeRasterizationTier.0 > 0);
            Card {
                device2: device.cast().expect("ID3D12Device2"),
                device,
                messages,
                depth_bounds: bounds,
                mesh,
                conservative,
            }
        }
    }

    pub(super) fn debug_layer(&self) -> bool {
        self.messages.is_some()
    }

    /// The debug layer's messages since the last call, cleared.
    pub(super) fn messages(&self) -> Vec<String> {
        let Some(queue) = &self.messages else {
            return Vec::new();
        };
        let mut found = Vec::new();
        // SAFETY: each message is read into a buffer of the size asked.
        unsafe {
            for index in 0..queue.GetNumStoredMessages() {
                let mut size = 0usize;
                if queue.GetMessage(index, None, &mut size).is_err() {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(index, Some(message), &mut size).is_ok() {
                    let message = &*message;
                    let text = std::slice::from_raw_parts(
                        message.pDescription,
                        message.DescriptionByteLength,
                    );
                    found.push(format!(
                        "severity {} id {}: {}",
                        message.Severity.0,
                        message.ID.0,
                        String::from_utf8_lossy(text).trim_end_matches('\0')
                    ));
                }
            }
            queue.ClearStoredMessages();
        }
        found
    }

    /// Whether `format` takes `count` samples as a render target or depth.
    pub(super) fn samples(&self, format: DXGI_FORMAT, count: u32) -> bool {
        if count == 1 || format == DXGI_FORMAT_UNKNOWN {
            return true;
        }
        use D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS as LEVELS;
        let wanted = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
            Format: format,
            SampleCount: count,
            ..Default::default()
        };
        let reply = answer(&self.device, LEVELS, wanted);
        reply.is_some_and(|levels| levels.NumQualityLevels > 0)
    }

    /// Makes the pipeline a stream of `bytes` describes.
    pub(super) fn make_stream(
        &self,
        (start, size): (*const u8, usize),
    ) -> windows::core::Result<ID3D12PipelineState> {
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            pPipelineStateSubobjectStream: start.cast_mut().cast(),
            SizeInBytes: size,
        };
        // SAFETY: the stream is whole and its pointers point at live data.
        unsafe { self.device2.CreatePipelineState(&desc) }
    }
}

/// The device's answer to a feature question asked with `question`, none if
/// it has no answer.
fn answer<T>(device: &ID3D12Device, feature: D3D12_FEATURE, question: T) -> Option<T> {
    let mut reply = question;
    let bytes = size_of::<T>() as u32;
    // SAFETY: the device writes at most `bytes` into our own structure.
    let asked = unsafe { device.CheckFeatureSupport(feature, (&raw mut reply).cast(), bytes) };
    asked.is_ok().then_some(reply)
}

/// The bytes of a pipeline's cached blob.
pub(super) fn blob_of(pso: &ID3D12PipelineState) -> Vec<u8> {
    // SAFETY: the blob's own bytes, copied while it lives.
    unsafe {
        let blob: ID3DBlob = pso.GetCachedBlob().expect("a cached blob");
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
            .to_vec()
    }
}

/// Compiles `source` with the system's compiler (shader model 5.1).
fn fxc(source: &str, target: &str) -> Vec<u8> {
    let target = CString::new(target).unwrap();
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("generated"),
            None,
            None,
            windows::core::s!("main"),
            PCSTR(target.as_ptr().cast()),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    // SAFETY: the blobs' own bytes.
    let bytes = |blob: &ID3DBlob| unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
            .to_vec()
    };
    if let Err(failure) = compiled {
        let said = errors.as_ref().map(bytes).unwrap_or_default();
        let said = String::from_utf8_lossy(&said);
        unreachable!("{source}\n{failure}: {said}");
    }
    bytes(&code.expect("code"))
}

/// The newest `dxc.exe` of the installed Windows Kits, for mesh shaders.
fn dxc_exe() -> Option<std::path::PathBuf> {
    let kits = std::path::Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let found: Vec<std::path::PathBuf> = std::fs::read_dir(kits)
        .ok()?
        .filter_map(|entry| Some(entry.ok()?.path().join("x64").join("dxc.exe")))
        .filter(|path| path.exists())
        .collect();
    // The kits are named by version, so the last name is the newest.
    found.into_iter().max()
}

/// Compiles `source` with `dxc.exe` (signed DXIL).
fn dxc(exe: &std::path::Path, source: &str, profile: &str) -> Vec<u8> {
    let folder = std::env::temp_dir().join(format!("pegasus-device-tests-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in source.bytes().chain(profile.bytes()) {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    let input = folder.join(format!("{hash:016x}.hlsl"));
    let output = folder.join(format!("{hash:016x}.dxil"));
    std::fs::write(&input, source).unwrap();
    let run = std::process::Command::new(exe)
        .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
        .arg(&output)
        .arg(&input)
        .output()
        .expect("dxc runs");
    assert!(
        run.status.success(),
        "{source}\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    std::fs::read(&output).unwrap()
}

/// The shaders cases need, compiled once per signature.
pub(super) struct Codes {
    dxc: Option<std::path::PathBuf>,
    made: std::collections::HashMap<String, Vec<u8>>,
}

impl Codes {
    pub(super) fn new() -> Codes {
        Codes {
            dxc: dxc_exe(),
            made: Default::default(),
        }
    }

    pub(super) fn can_mesh(&self) -> bool {
        self.dxc.is_some()
    }

    fn get(&mut self, key: String, make: impl FnOnce(&Self) -> Vec<u8>) -> &[u8] {
        if !self.made.contains_key(&key) {
            let code = make(self);
            self.made.insert(key.clone(), code);
        }
        &self.made[&key]
    }

    /// A vertex shader reading every input element with a matching type.
    pub(super) fn vertex(&mut self, case: &Case) -> Vec<u8> {
        let inputs = case.inputs.clone().unwrap_or_default();
        let fields: Vec<String> = inputs
            .iter()
            .enumerate()
            .map(|(at, (name, [index, format, ..]))| {
                let format = crate::resource::pc_format(*format);
                format!(" {} v{at} : {name}{index};", shader_type(format))
            })
            .collect();
        let sum: String = (0..inputs.len())
            .map(|at| format!(" s += (float4)i.v{at};"))
            .collect();
        // The vertex index too while an input register is left for it.
        let (id_field, id) = match inputs.len() < 32 {
            true => (" uint id : SV_VertexID;", "i.id"),
            false => ("", "0"),
        };
        let source = format!(
            "struct I {{{}{id_field} }};\nfloat4 main(I i) : SV_Position {{ float4 s = float4({id}, 0, 0, 1);{sum} return s; }}",
            fields.concat()
        );
        self.get(source.clone(), |_| fxc(&source, "vs_5_1"))
            .to_vec()
    }

    fn pixel_source(targets: &[DXGI_FORMAT]) -> String {
        let outs: Vec<String> = targets
            .iter()
            .enumerate()
            .map(|(at, format)| {
                format!("out {} o{at} : SV_Target{at}", shader_type(format.0 as u32))
            })
            .collect();
        let sets: String = targets
            .iter()
            .enumerate()
            .map(|(at, format)| format!(" o{at} = ({})p;", shader_type(format.0 as u32)))
            .collect();
        let params = std::iter::once("float4 p : SV_Position".to_owned())
            .chain(outs)
            .collect::<Vec<_>>();
        format!("void main({}) {{{sets} }}", params.join(", "))
    }

    /// A pixel shader writing each bound target with its type.
    pub(super) fn pixel(&mut self, case: &Case, dxil: bool) -> Vec<u8> {
        let source = Self::pixel_source(&case.host_targets());
        match dxil {
            false => self
                .get(format!("5 {source}"), |_| fxc(&source, "ps_5_1"))
                .to_vec(),
            true => self
                .get(format!("6 {source}"), |codes| {
                    dxc(codes.dxc.as_ref().unwrap(), &source, "ps_6_5")
                })
                .to_vec(),
        }
    }

    pub(super) fn geometry(&mut self) -> Vec<u8> {
        let source = "struct V { float4 p : SV_Position; };\n[maxvertexcount(3)] void main(triangle V v[3], inout TriangleStream<V> s) { for (uint k = 0; k < 3; k++) s.Append(v[k]); }";
        self.get(source.to_owned(), |_| fxc(source, "gs_5_1"))
            .to_vec()
    }

    pub(super) fn mesh(&mut self) -> Vec<u8> {
        let source = "struct V { float4 p : SV_Position; };\n[outputtopology(\"triangle\")] [numthreads(1, 1, 1)] void main(out vertices V v[3], out indices uint3 t[1]) { SetMeshOutputCounts(3, 1); v[0].p = float4(0, 0, 0, 1); v[1].p = float4(1, 0, 0, 1); v[2].p = float4(0, 1, 0, 1); t[0] = uint3(0, 1, 2); }";
        self.get(source.to_owned(), |codes| {
            dxc(codes.dxc.as_ref().unwrap(), source, "ms_6_5")
        })
        .to_vec()
    }

    pub(super) fn compute(&mut self) -> Vec<u8> {
        let source = "groupshared uint seen; [numthreads(8, 1, 1)] void main(uint i : SV_DispatchThreadID) { InterlockedAdd(seen, i); }";
        self.get(source.to_owned(), |_| fxc(source, "cs_5_1"))
            .to_vec()
    }
}

pub(super) fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    }
}

/// Whether the card can make the case at all: its sample count on its
/// formats, and the features it uses.
pub(super) fn card_takes(card: &Card, codes: &Codes, case: &Case) -> bool {
    let g = case.state();
    let count = g.samples.Count;
    let formats_take = case
        .host_targets()
        .into_iter()
        .all(|format| card.samples(format, count))
        && card.samples(g.depth_format, count);
    let bounds = matches!(case.depth, Depth::Two(d) if d.DepthBoundsTestEnable.as_bool());
    let conservative = case.raster.is_some_and(|r| r.ConservativeRaster.0 != 0);
    formats_take
        && (!bounds || card.depth_bounds)
        && (!case.mesh || (card.mesh && codes.can_mesh()))
        && (!conservative || card.conservative)
}

/// What one case made on the card: the pipeline, by which path.
pub(super) enum Made {
    Description(ID3D12PipelineState),
    Stream(ID3D12PipelineState),
}

/// The shaders a case's pipeline is made with.
pub(super) struct Stages {
    pub(super) front: Vec<u8>,
    pub(super) pixel: Option<Vec<u8>>,
    pub(super) geometry: Option<Vec<u8>>,
}

pub(super) fn stages_for(codes: &mut Codes, case: &Case) -> Stages {
    let front = if case.mesh {
        codes.mesh()
    } else {
        codes.vertex(case)
    };
    Stages {
        front,
        pixel: case.ps.then(|| codes.pixel(case, case.mesh)),
        geometry: case.gs.then(|| codes.geometry()),
    }
}

/// Makes the case as the host does: the sample mask of the quad mask
/// variant, a stream for mesh pipelines and for the bounds test, else the
/// graphics description; `blob` handed to the driver when given.
pub(super) fn make_new(
    card: &Card,
    root: &ID3D12RootSignature,
    case: &Case,
    g: &TitleGraphics,
    stages: &Stages,
    blob: Option<&[u8]>,
) -> windows::core::Result<Made> {
    let mask = if case.quad { u32::MAX } else { g.sample_mask };
    let pixel = stages
        .pixel
        .as_deref()
        .map_or_else(D3D12_SHADER_BYTECODE::default, code);
    if case.mesh {
        let built = stream::mesh(root, code(&stages.front), pixel, g, mask, g.depth_bounds);
        let built = match blob {
            Some(_) => built.holding(blob),
            None => built,
        };
        return card.make_stream(built.bytes()).map(Made::Stream);
    }
    let desc = graphics_desc(
        root,
        code(&stages.front),
        pixel,
        stages.geometry.as_ref(),
        g,
        mask,
    );
    if g.depth_bounds {
        let built = stream::depth_bounds(root, &desc, g.depth1());
        let built = match blob {
            Some(_) => built.holding(blob),
            None => built,
        };
        return card.make_stream(built.bytes()).map(Made::Stream);
    }
    // SAFETY: the description and the blob are alive for the call.
    unsafe {
        card.device
            .CreateGraphicsPipelineState(&*desc.holding(blob))
    }
    .map(Made::Description)
}

impl Made {
    pub(super) fn pso(&self) -> &ID3D12PipelineState {
        match self {
            Made::Description(pso) | Made::Stream(pso) => pso,
        }
    }
}

/// A root signature laid out for a lineup of `stages` (`root::Layout`).
pub(super) fn laid_out_root(card: &Card, dice: &mut Dice, mesh: bool) -> ID3D12RootSignature {
    let hash = format!("{:016x}", dice.next());
    let front = if mesh { "mesh" } else { "vertex" };
    let seen = if mesh {
        D3D12_SHADER_VISIBILITY_MESH
    } else {
        D3D12_SHADER_VISIBILITY_VERTEX
    };
    let shaders = [
        bound_shader(front, dice, &hash),
        bound_shader("pixel", dice, &hash),
    ];
    let lineup = [
        (&shaders[0], seen, false),
        (&shaders[1], D3D12_SHADER_VISIBILITY_PIXEL, false),
    ];
    let (layout, _) = root::Layout::of(&lineup).expect("laid out");
    layout.make(&card.device, false).expect("root signature").0
}

/// What a set of cases covers, as one line per field.
pub(super) fn coverage(cases: &[Case]) -> String {
    use std::collections::BTreeSet;
    let mut seen: std::collections::BTreeMap<&str, BTreeSet<i64>> = Default::default();
    let mut note = |field: &'static str, value: i64| {
        seen.entry(field).or_default().insert(value);
    };
    for case in cases {
        let g = case.state();
        note("mesh", case.mesh as i64);
        note("geometry stage", case.gs as i64);
        note("pixel stage", case.ps as i64);
        note("quad mask variant", case.quad as i64);
        note("topology", case.topology.unwrap_or(-1) as i64);
        note("targets", g.targets.NumRenderTargets as i64);
        note("samples", g.samples.Count as i64);
        note("depth format", g.depth_format.0 as i64);
        note("depth bounds", g.depth_bounds as i64);
        note("depth func", g.depth.DepthFunc.0 as i64);
        note("stencil", g.depth.StencilEnable.0 as i64);
        let form = match case.depth {
            Depth::Left => 0,
            Depth::One(_) => 1,
            Depth::Two(_) => 2,
        };
        note("depth form", form);
        note("stencil func", g.depth.FrontFace.StencilFunc.0 as i64);
        note("stencil op", g.depth.BackFace.StencilPassOp.0 as i64);
        note("independent blend", g.blend.IndependentBlendEnable.0 as i64);
        note("alpha to coverage", g.blend.AlphaToCoverageEnable.0 as i64);
        let first = g.blend.RenderTarget[0];
        if first.LogicOpEnable.as_bool() {
            note("logic op", first.LogicOp.0 as i64);
        }
        note("blend op", first.BlendOp.0 as i64);
        note("fill", g.rasterizer.FillMode.0 as i64);
        note("cull", g.rasterizer.CullMode.0 as i64);
        note("conservative", g.rasterizer.ConservativeRaster.0 as i64);
        note(
            "line antialiasing",
            g.rasterizer.AntialiasedLineEnable.0 as i64,
        );
        note("multisample", g.rasterizer.MultisampleEnable.0 as i64);
        note("input elements", g.inputs.len() as i64);
        note(
            "per-instance elements",
            g.inputs.iter().any(|e| e.InputSlotClass.0 == 1) as i64,
        );
        note("strip cut", g.strip_cut.0 as i64);
    }
    let mut text = format!("{} cases cover", cases.len());
    for (field, values) in &seen {
        let _ = write!(text, "\n  {field}: {values:?}");
    }
    text
}

#[test]
#[ignore = "needs a D3D12 device; run alone so the debug layer is on"]
fn generated_pipelines_are_made_on_the_card() {
    let card = Card::new();
    let mut codes = Codes::new();
    println!(
        "debug layer {}, depth bounds {}, mesh {} (dxc {}), conservative {}",
        card.debug_layer(),
        card.depth_bounds,
        card.mesh,
        codes.can_mesh(),
        card.conservative
    );
    let _ = card.messages();

    // The debug layer is heard: a logic op on a normalized target is refused
    // and said so.
    if card.debug_layer() {
        let mut wrong = valid_cases(1).remove(0);
        let mut targets = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: 1,
            ..Default::default()
        };
        targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        wrong.targets = Some(targets);
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].LogicOpEnable = true.into();
        blend.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_XOR;
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        wrong.blend = Some(blend);
        wrong.mesh = false;
        wrong.depth = Depth::One(D3D12_DEPTH_STENCIL_DESC::default());
        wrong.ps = true;
        let mut dice = Dice::new(9);
        let root = laid_out_root(&card, &mut dice, false);
        let g = wrong.state();
        let stages = stages_for(&mut codes, &wrong);
        assert!(
            make_new(&card, &root, &wrong, &g, &stages, None).is_err(),
            "a wrong pipeline is refused"
        );
        let said = card.messages();
        assert!(!said.is_empty(), "the debug layer says why");
        println!("control: refused, {}", said[0]);
    }

    println!("{}", coverage(&valid_cases(480)));
    let mut dice = Dice::new(0x0dd_ba11);
    let (mut made, mut skipped, mut streams, mut reloaded) = (0, 0, 0, 0);
    let mut failures = Vec::new();
    for (n, case) in valid_cases(480).iter().enumerate() {
        if !card_takes(&card, &codes, case) {
            skipped += 1;
            continue;
        }
        let root = laid_out_root(&card, &mut dice, case.mesh);
        let g = case.state();
        let stages = stages_for(&mut codes, case);
        let first = make_new(&card, &root, case, &g, &stages, None);
        let said = card.messages();
        let pso = match first {
            Ok(pso) if said.is_empty() => pso,
            Ok(_) => {
                failures.push(format!("case {n}: made, but the debug layer said {said:?}"));
                continue;
            }
            Err(error) => {
                failures.push(format!("case {n}: refused ({error}) {said:?}"));
                continue;
            }
        };
        made += 1;
        streams += matches!(pso, Made::Stream(_)) as usize;
        // Its cached blob makes it again.
        let blob = blob_of(pso.pso());
        match make_new(&card, &root, case, &g, &stages, Some(&blob)) {
            Ok(_) if card.messages().is_empty() => reloaded += 1,
            other => failures.push(format!(
                "case {n}: not made again from its blob ({:?})",
                other.err()
            )),
        }
    }

    // A few compute pipelines under laid-out root signatures.
    let cs = codes.compute();
    for n in 0..24 {
        let hash = format!("{n:016x}");
        let shader = bound_shader("compute", &mut dice, &hash);
        let (layout, _) =
            root::Layout::of(&[(&shader, D3D12_SHADER_VISIBILITY_ALL, false)]).expect("laid out");
        let (root, _) = layout.make(&card.device, true).expect("root signature");
        let desc = compute_desc(&root, code(&cs));
        // SAFETY: the description is alive for the call.
        let made_cs = unsafe {
            card.device
                .CreateComputePipelineState::<ID3D12PipelineState>(&desc)
        };
        let said = card.messages();
        match made_cs {
            Ok(_) if said.is_empty() => made += 1,
            other => failures.push(format!("compute {n}: {:?} {said:?}", other.err())),
        }
    }
    println!(
        "made {made} ({streams} from streams), {reloaded} again from their blobs, {skipped} skipped (the card lacks a sample count or feature), {} failed",
        failures.len()
    );
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
#[ignore = "needs a D3D12 device; run alone so the debug layer is on"]
fn laid_out_root_signatures_are_made_on_the_card() {
    let card = Card::new();
    let _ = card.messages();
    // The debug layer is heard: bytes that are no root signature are
    // refused and said so.
    if card.debug_layer() {
        // SAFETY: the bytes are ours and alive for the call.
        let wrong = unsafe {
            card.device
                .CreateRootSignature::<ID3D12RootSignature>(0, &[0x5a; 64])
        };
        assert!(wrong.is_err(), "no root signature from noise");
        assert!(!card.messages().is_empty(), "the debug layer says why");
    }
    let mut dice = Dice::new(0x0400_7001);
    let mut failures = Vec::new();
    let mut made = 0;
    for n in 0..300 {
        let (shaders, compute) = lineup_shaders(&mut dice, n);
        let lineup: Vec<_> = shaders
            .iter()
            .map(|(shader, seen)| (shader, *seen, false))
            .collect();
        let (layout, _) = root::Layout::of(&lineup).expect("laid out");
        let outcome = layout.make(&card.device, compute);
        let said = card.messages();
        match outcome {
            Ok(_) if said.is_empty() => made += 1,
            other => failures.push(format!("layout {n}: {:?} {said:?}", other.err())),
        }
    }
    println!("root signatures made: {made} of 300");
    assert!(failures.is_empty(), "{failures:#?}");
}
