//! Native GFX10 programs that the console compiler stores in a `DXIL` part.
//!
//! An `XDAT` index after the program header lists blobs stored around the
//! bitcode; one or more of them hold native programs, zlib-packed (a vertex
//! shader can carry two: compiled for use with and without a geometry
//! shader). Layout as observed in shipped titles (index offsets are relative
//! to the part data):
//!
//! ```text
//! +0x18 "XDAT"  u32 entry count, u32 (0x24 seen), then per entry:
//!               u32 kind, u32 offset, u32 size
//! kind 0x0d     "XBCH" u32 version (3), u64 packed size, u64 unpacked size,
//!               zlib stream
//! unpacked      "FSSM" u32 version (0x101), u64 payload size, payload
//! payload +0x00 u64 graphics slot count (6)
//!         +0x08 u64 record offsets: LS HS ES GS VS PS (0x08..0x30),
//!               mesh 0x48, compute 0x60; unused ones are 0xDEADBEEF_DEADBEEF
//! record  +0x00 u64 code offset, +0x08 u64 code size (payload-relative),
//!         +0x14 u32 flags: bit 5 wave32 (else wave64)
//!         +0x28 u64 root layout table, +0x30 u64 used-resource table
//!               (payload-relative), +0x38 u32 and +0x3c u32 their counts
//!         +0x50 u32 bits 0-9 VGPRs used, bits 20-27 SGPRs used
//! layout  20 B: u32 root type, u32 table offset (dwords), u32 user SGPRs,
//!               u32 base register, u8 first user-data dword, u8 root slot,
//!               u16 0
//! used    20 B: u8 resource type, u8 root type, u16 0, u32 table offset
//!               (dwords), u32 lower bound, u32 stride, u8 descriptor
//!               dwords, u8 first user-data dword, u8 root slot, u8 0
//! ```
//!
//! Stage data follows the record; offsets from its end (E = record + 0x54):
//!
//! ```text
//! PS  E+0x24  32 inputs of 8 B: u8 usage, u8 signature row, u8 channel
//!             mask, u8 attribute (v_interp `attr`), u8 default, u8 second
//!             row (of a packed pair), u8 parameter slot, u8 flags (bit 0
//!             flat, 1 linear, 3 fp16, 4 fp16 packed); E+0x124 u32 count
//!     E+0x134 u32 SPI_PS_INPUT_ADDR, E+0x138 u32 DB_SHADER_CONTROL
//!     E+0x148 u32 export patch size (dwords), E+0x14c 8 patches, one per
//!             MRT: u32 code offset (dwords, -1 none), then the export code
//!             for each color format in 10 slots of 10 dwords (ZERO, 32_R,
//!             32_GR, 32_AR, FP16, UNORM16, SNORM16, UINT16, SINT16, 32_ABGR)
//! VS  E+0x24  32 inputs of 5 B: u8 usage, u8 row, u8 channel mask, u8 VGPR
//!             of channel 0 (channel k in VGPR + k), u8 highest channel;
//!             E+0xc4 u32 count
//!     E+0xc8  32 outputs of 6 B: u8 usage, u8 row, u8 parameter (`exp
//!             param<n>`), u8 row again, u8 slot, u8 flags (bit 0 fp16,
//!             bit 1 two fp16 values per dword); E+0x188 u32 count
//! CS  E+0x24  u32 COMPUTE_PGM_RSRC2, E+0x28 u32 x3 thread-group size
//! MS  E+0xc8  outputs as VS, E+0x188 count; the param byte's bit 7 marks a
//!             per-primitive output (`PSG1` row); the 3 bytes more are the
//!             second row of a packed pair, a slot, flags (bit 0 fp16, bit 1
//!             two fp16 elements packed)
//!     E+0x18c u32 SPI_VS_OUT_CONFIG, SPI_SHADER_POS_FORMAT,
//!             PA_CL_VS_OUT_CNTL, VGT_STRMOUT_CONFIG, SPI_SHADER_PGM_RSRC2_GS,
//!             VGT_GS_OUT_PRIM_TYPE, VGT_GS_INSTANCE_CNT, SPI_SHADER_IDX_FORMAT
//!     E+0x448 u16 thread-group size in lanes, u16 maximum vertices,
//!             u16 maximum primitives, u8 user SGPRs, u8 output topology
//!             (2 triangles); code follows at E+0x45c
//! record +0x4c u32 LDS bytes (`lds_byte_size`; mesh programs read it here)
//! ```
//!
//! Rows are registers of the container's signature parts (`ISG1`, `OSG1`).
//! Merged stages keep their stage data in another layout (not read).
//!
//! Other kinds seen: 0x07 program header + bitcode (or a stub when stripped),
//! 0x0a `xbop` (compiler options), 0x0e a table not decoded yet, 0x10 and
//! 0x12 16-byte blobs (0x10 is the shader hash).
//! Unknown versions are rejected so a format change shows up as an error.

use crate::ShaderError::{self, Malformed};
use crate::dxbc::{u32_at, u64_at};

const XDAT_OFFSET: usize = 0x18;
const MAX_XDAT_ENTRIES: usize = 64;
const KIND_NATIVE: u32 = 0x0d;
const XBCH_VERSION: u32 = 3;
const XBCH_HEADER: usize = 0x18;
const FSSM_VERSION: u32 = 0x101;
const FSSM_HEADER: usize = 0x10;
const GRAPHICS_SLOT_COUNT: u64 = 6;
/// Where each stage's record offset sits in the FSSM payload.
const SLOTS: [(HwStage, usize); 8] = [
    (HwStage::Ls, 0x08),
    (HwStage::Hs, 0x10),
    (HwStage::Es, 0x18),
    (HwStage::Gs, 0x20),
    (HwStage::Vs, 0x28),
    (HwStage::Ps, 0x30),
    (HwStage::Ms, 0x48),
    (HwStage::Cs, 0x60),
];
const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const RECORD_SIZE: u64 = 0x54;
const RECORD_FLAGS: usize = 0x14;
const FLAG_WAVE32: u32 = 1 << 5;
const RECORD_REGS: usize = 0x50;
const RECORD_LAYOUT: usize = 0x28;
const RECORD_USED: usize = 0x30;
const RECORD_COUNTS: usize = 0x38;
const ENTRY_SIZE: u64 = 20;
const MAX_SEMANTICS: u32 = 32;
const PS_INPUTS: usize = 0x24;
const PS_INPUT_COUNT: usize = 0x124;
const PS_INPUT_ADDR: usize = 0x134;
const PS_DB_SHADER_CONTROL: usize = 0x138;
const PS_PATCH_SIZE: usize = 0x148;
const PS_PATCHES: usize = 0x14c;
const PATCH_SLOT_DWORDS: usize = 10;
/// The variant that exports every channel as a raw 32-bit value.
const PATCH_FULL: usize = 9;
const PATCH_BYTES: usize = 4 + 10 * PATCH_SLOT_DWORDS * 4;
const MRTS: usize = 8;
const VS_INPUTS: usize = 0x24;
const VS_INPUT_COUNT: usize = 0xc4;
const VS_OUTPUTS: usize = 0xc8;
const VS_OUTPUT_COUNT: usize = 0x188;
const CS_RSRC2: usize = 0x24;
const CS_THREADS: usize = 0x28;
const RECORD_LDS: usize = 0x4c;
const MS_CLIP_CNTL: usize = 0x194;
const MS_INFO: usize = 0x448;
/// Unpacked blobs are a few KiB; refuse to allocate for absurd sizes.
const MAX_UNPACKED: u64 = 16 << 20;

/// Hardware shader stage a native program runs as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HwStage {
    Ls,
    Hs,
    Es,
    Gs,
    Vs,
    Ps,
    /// Mesh shader.
    Ms,
    Cs,
}

impl HwStage {
    /// The SGPR holding user-data dword `index`: merged stages (and mesh
    /// shaders, which run as one) have 8 system SGPRs first.
    pub fn user_sgpr(self, index: u8) -> u8 {
        match self {
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs | HwStage::Ms => index + 8,
            HwStage::Vs | HwStage::Ps | HwStage::Cs => index,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProgram {
    pub stage: HwStage,
    /// Runs as 64 lanes per wave (else 32); sizes lane masks.
    pub wave64: bool,
    /// VGPRs the program uses (v0 up to this), the bound of indexed access.
    pub vgprs: u16,
    /// Where the root signature's parameters arrive (user SGPRs).
    pub layout: Vec<RootParam>,
    /// The descriptors the program reads, by root parameter.
    pub used: Vec<UsedResource>,
    pub io: StageIo,
    /// GFX10 machine code, as stored.
    pub code: Vec<u8>,
}

impl NativeProgram {
    /// Returns machine code with per-hash host overrides ([`crate::emit::by_hash`])
    /// and full 32-bit render-target export patches applied in sequence.
    pub fn patched_code(&self) -> Vec<u8> {
        let mut patched = self.code.clone();
        crate::emit::by_hash::replace_code(&mut patched);
        if let StageIo::Ps { patches, .. } = &self.io {
            for patch in patches {
                let base = patch.offset as usize * 4;
                for (idx, word) in patch.code.iter().enumerate() {
                    let dst = base + idx * 4;
                    patched[dst..dst + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        patched
    }
}

/// What a semantic is, as the stage data names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Usage {
    Generic,
    ClipDistance,
    Other(u8),
}

impl Usage {
    fn from_raw(raw: u8) -> Self {
        match raw {
            6 => Usage::Generic,
            7 => Usage::ClipDistance,
            n => Usage::Other(n),
        }
    }
}

/// A pixel shader input: what `v_interp` of attribute `attr` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsInput {
    pub usage: Usage,
    /// Register in the input signature.
    pub row: u8,
    pub mask: u8,
    pub attr: u8,
    pub flat: bool,
    pub fp16: bool,
    /// Two 16-bit values per dword ([`VsOutput::pack2`]); `row2` is the
    /// second element's register.
    pub pack2: bool,
    pub row2: u8,
}

/// A vertex attribute the fetch shader loads: channel k into VGPR `vgpr + k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsInput {
    pub usage: Usage,
    pub row: u8,
    pub mask: u8,
    pub vgpr: u8,
}

/// What `exp param<param>` of a vertex shader writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsOutput {
    pub usage: Usage,
    /// Register in the output signature.
    pub row: u8,
    pub param: u8,
    /// 16-bit values, one per dword (low half) unless `pack2`: then two per
    /// dword, channel c of this row in dword c / 2 (odd channels in the
    /// high half), then a second 16-bit row from the next whole dword (the
    /// next 16-bit row of the signature no entry names).
    pub fp16: bool,
    pub pack2: bool,
}

/// The export code of one render target for its full 32-bit format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPatch {
    pub mrt: u8,
    /// Where it goes in the code, in dwords.
    pub offset: u32,
    pub code: Vec<u32>,
}

/// Inputs and outputs, for the stages whose stage data is read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum StageIo {
    #[default]
    None,
    Vs {
        inputs: Vec<VsInput>,
        outputs: Vec<VsOutput>,
    },
    Ps {
        inputs: Vec<PsInput>,
        /// `SPI_PS_INPUT_ADDR`: which system values arrive in VGPRs.
        input_addr: u32,
        /// `DB_SHADER_CONTROL`: depth export, kill.
        db_shader_control: u32,
        patches: Vec<ExportPatch>,
    },
    Cs(ComputeIo),
    Ms(MeshIo),
}

/// A mesh program's outputs and limits. It runs as one hardware NGG stage:
/// lane n of the group (`threads` lanes) exports vertex n (`exp pos`,
/// `exp param`) and primitive n (`exp prim`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshIo {
    /// `exp param<n>` targets; `param` bit 7 set: a per-primitive output,
    /// `row` then a row of the primitive signature (`PSG1`).
    pub outputs: Vec<VsOutput>,
    /// `PA_CL_VS_OUT_CNTL`: which clip and cull distances `pos1+` carry.
    pub clip_cntl: u32,
    /// Thread-group size in lanes (the HLSL group rounded up to waves).
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
    pub lds_bytes: u32,
}

/// A compute program's dispatch settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeIo {
    /// `COMPUTE_PGM_RSRC2`: user SGPRs, which system SGPRs and VGPRs
    /// follow them, LDS size.
    pub rsrc2: u32,
    /// Thread-group size (`numthreads`).
    pub threads: [u32; 3],
}

impl ComputeIo {
    /// User SGPRs before the system ones.
    pub fn user_sgprs(&self) -> u8 {
        (self.rsrc2 >> 1 & 0x1F) as u8
    }

    /// The SGPR of each enabled thread-group id component, in order after
    /// the user SGPRs, then the thread-group info SGPR if enabled.
    pub fn system_sgprs(&self) -> ([Option<u8>; 3], Option<u8>) {
        // Enabled fields occupy consecutive registers in increasing bit order.
        let enabled = (self.rsrc2 >> 7) & 0xf;
        let slot = |bit: u32| {
            (enabled & bit != 0)
                .then(|| self.user_sgprs() + (enabled & (bit - 1)).count_ones() as u8)
        };
        ([1, 2, 4].map(slot), slot(8))
    }

    /// SGPRs the hardware initializes: the user SGPRs, the enabled system
    /// ones, then the scratch wave offset when scratch is enabled (bit 0).
    /// The ones above hold whatever the previous wave left.
    pub fn initialized_sgprs(&self) -> u8 {
        self.user_sgprs() + (self.rsrc2 & ((0xf << 7) | 1)).count_ones() as u8
    }

    /// Thread id components in v0, v1, v2 (1 to 3).
    pub fn thread_id_vgprs(&self) -> u8 {
        (self.rsrc2 >> 11 & 3) as u8 + 1
    }

    /// LDS bytes per thread group (512-byte granules).
    pub fn lds_bytes(&self) -> u32 {
        (self.rsrc2 >> 15 & 0x1FF) * 512
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootType {
    Constants,
    /// A 64-bit buffer address.
    Descriptor,
    /// The 32-bit heap address of a descriptor table range.
    Table,
    /// A sampler the root signature fixes.
    ImmediateSampler,
    /// The 32-bit address of the CBV/SRV/UAV heap (SM 6.6 dynamic resources).
    ResourceHeap,
    /// The 32-bit address of the sampler heap.
    SamplerHeap,
    Other(u32),
}

impl RootType {
    fn from_raw(raw: u32) -> Self {
        match raw {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            3 => RootType::Table,
            4 => RootType::ImmediateSampler,
            5 => RootType::ResourceHeap,
            6 => RootType::SamplerHeap,
            n => RootType::Other(n),
        }
    }
}

/// One root parameter (or table range) and the user SGPRs holding it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootParam {
    pub root: RootType,
    /// Of the range within its table.
    pub table_offset_dwords: u32,
    /// User SGPRs from `user_data` on.
    pub sgprs: u32,
    /// Shader register of the first descriptor (`b`/`t`/`u`/`s` number).
    pub base_register: u32,
    /// First user-data dword ([`HwStage::user_sgpr`]).
    pub user_data: u8,
    /// Index of the parameter in the root signature.
    pub slot: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceType {
    Srv,
    Sampler,
    Cbv,
    Uav,
    Other(u8),
}

/// A descriptor range the program reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsedResource {
    pub kind: ResourceType,
    pub root: RootType,
    pub table_offset_dwords: u32,
    /// Shader register of the first descriptor read.
    pub lower_bound: u32,
    pub stride: u32,
    /// Size of the descriptor (4 or 8).
    pub dwords: u8,
    pub user_data: u8,
    pub slot: u8,
}

/// Extracts native GFX10 programs from a parsed DXBC container, supporting both
/// `DXIL` (`XDAT`/`FSSM`) parts and Xbox `ACCC` (`FSPX`) compute shader parts.
pub fn native_programs_from_container(
    dxbc: &crate::dxbc::Container,
) -> Result<Vec<NativeProgram>, ShaderError> {
    if let Some(dxil) = dxbc.part(crate::dxbc::FourCC::DXIL) {
        return native_programs(dxil.data);
    }
    if let Some(accc) = dxbc.part(crate::dxbc::FourCC::ACCC) {
        return fspx_programs(accc.data);
    }
    Err(Malformed("no DXIL or ACCC part"))
}

const FSPX_VERSION: u32 = 1;
const FSPX_HEADER: usize = 0x10;
const FSPX_DIR_ENTRY: usize = 0x10;
const FSPX_MAX_SECTIONS: usize = 64;
const FSPX_SEC_META: u32 = 0;
const FSPX_SEC_CODE: u32 = 6;
const FSPX_SEC_BINDINGS: u32 = 7;
const FSPX_META_MIN_BYTES: usize = 0x1c;
const FSPX_BIND_HEADER: usize = 0x18;
const FSPX_BIND_RECORD: usize = 0x20;
const FSPX_TAG_RESOURCE: u32 = 0x41;

/// Parses a precompiled Xbox `ACCC` (`FSPX`) compute shader payload into a
/// [`NativeProgram`].
///
/// Layout observed in shipped Xbox Series FidelityFX binaries:
/// - Header (`0x10` B): `"FSPX"`, `version` (`1`), `section_count`, `total_size`
/// - Section directory (`section_count * 0x10` B): `(kind, offset, size, flags)`
/// - Section `0` (`>= 0x1C` B): `[3]` `(threads_y << 16) | threads_x`,
///   `[4]` `(wave32 << 20) | threads_z`, `[5]` `COMPUTE_PGM_RSRC1`, `[6]` `COMPUTE_PGM_RSRC2`
/// - Section `6`: uncompressed GFX10/RDNA2 machine code
/// - Section `7`: `0x18`-byte header followed by `0x20`-byte tagged records;
///   tag `0x41` carries `(root_type << 8) | resource_type`, `table_offset_dwords`,
///   `base_register`, `stride`, and `(slot << 16) | (user_data << 8) | dwords`.
pub fn fspx_programs(part: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    let _span = pegasus_tracy::zone!("pegasus::shader::fspx_decode");
    if part.len() < FSPX_HEADER || &part[..4] != b"FSPX" {
        return Err(Malformed("ACCC part lacks FSPX magic"));
    }
    if u32_at(part, 4)? != FSPX_VERSION {
        return Err(Malformed("unknown FSPX version"));
    }
    let section_count = match u32_at(part, 8)? as usize {
        n @ 1..=FSPX_MAX_SECTIONS => n,
        _ => return Err(Malformed("implausible FSPX section count")),
    };
    let declared_size = u32_at(part, 12)? as usize;
    if declared_size < FSPX_HEADER || declared_size > part.len() {
        return Err(Malformed("FSPX declared size disagrees with part"));
    }
    let dir_end = FSPX_HEADER
        .checked_add(section_count * FSPX_DIR_ENTRY)
        .filter(|&end| end <= declared_size)
        .ok_or(Malformed("FSPX section directory out of bounds"))?;
    let _ = dir_end;

    let mut meta: Option<&[u8]> = None;
    let mut code: Option<&[u8]> = None;
    let mut bindings: Option<&[u8]> = None;
    for idx in 0..section_count {
        let base = FSPX_HEADER + idx * FSPX_DIR_ENTRY;
        let kind = u32_at(part, base)?;
        let offset = u32_at(part, base + 4)?;
        let size = u32_at(part, base + 8)?;
        let slice = region(&part[..declared_size], u64::from(offset), u64::from(size))
            .ok_or(Malformed("FSPX section out of bounds"))?;
        match kind {
            FSPX_SEC_META => meta = Some(slice),
            FSPX_SEC_CODE => code = Some(slice),
            FSPX_SEC_BINDINGS => bindings = Some(slice),
            _ => {}
        }
    }

    let meta = meta.ok_or(Malformed("FSPX missing compute metadata section"))?;
    if meta.len() < FSPX_META_MIN_BYTES {
        return Err(Malformed("FSPX metadata section truncated"));
    }
    let code = code.ok_or(Malformed("FSPX missing machine code section"))?;
    if code.is_empty() || code.len() % 4 != 0 {
        return Err(Malformed("FSPX code section misaligned or empty"));
    }

    let dim_xy = u32_at(meta, 12)?;
    let dim_z_flags = u32_at(meta, 16)?;
    let rsrc1 = u32_at(meta, 20)?;
    let rsrc2 = u32_at(meta, 24)?;
    let threads = [
        (dim_xy & 0xFFFF).max(1),
        ((dim_xy >> 16) & 0xFFFF).max(1),
        (dim_z_flags & 0xFFFF).max(1),
    ];
    let wave32 = (dim_z_flags & (1 << 20)) != 0;
    let wave64 = !wave32;
    let vgpr_granule = if wave64 { 4u32 } else { 8u32 };
    let vgprs = (((rsrc1 & 0x3F) + 1) * vgpr_granule).min(256) as u16;

    let mut layout: Vec<RootParam> = Vec::new();
    let mut used: Vec<UsedResource> = Vec::new();
    if let Some(bind) = bindings {
        if bind.len() < FSPX_BIND_HEADER {
            return Err(Malformed("FSPX binding table truncated"));
        }
        let records = &bind[FSPX_BIND_HEADER..];
        if records.len() % FSPX_BIND_RECORD != 0 {
            return Err(Malformed("FSPX binding table misaligned"));
        }
        for row in records.chunks_exact(FSPX_BIND_RECORD) {
            let tag = u32_at(row, 0)?;
            if tag != FSPX_TAG_RESOURCE {
                continue;
            }
            let type_word = u32_at(row, 4)?;
            let table_offset_dwords = u32_at(row, 8)?;
            let base_register = u32_at(row, 12)?;
            let stride = u32_at(row, 16)?;
            let packed = u32_at(row, 20)?;

            let kind = match (type_word & 0xFF) as u8 {
                0 => ResourceType::Srv,
                1 => ResourceType::Sampler,
                2 => ResourceType::Cbv,
                3 => ResourceType::Uav,
                other => ResourceType::Other(other),
            };
            let root = RootType::from_raw((type_word >> 8) & 0xFF);
            let dwords = (packed & 0xFF) as u8;
            let user_data = ((packed >> 8) & 0xFF) as u8;
            let slot = ((packed >> 16) & 0xFF) as u8;

            used.push(UsedResource {
                kind,
                root,
                table_offset_dwords,
                lower_bound: base_register,
                stride,
                dwords,
                user_data,
                slot,
            });

            let already = layout
                .iter()
                .any(|p| p.root == root && p.slot == slot && p.user_data == user_data);
            if !already {
                let sgprs = match root {
                    RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap => 1,
                    RootType::Descriptor => 2,
                    RootType::ImmediateSampler => 4,
                    _ => u32::from(dwords).max(1),
                };
                layout.push(RootParam {
                    root,
                    table_offset_dwords: 0,
                    sgprs,
                    base_register,
                    user_data,
                    slot,
                });
            }
        }
    }

    Ok(vec![NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { rsrc2, threads }),
        code: code.to_vec(),
    }])
}

/// The native programs in a `DXIL` part's data; empty for the PC layout.
pub fn native_programs(part: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    let _span = pegasus_tracy::zone!("pegasus::shader::native_decode");
    let Some(index) = part
        .get(XDAT_OFFSET..)
        .and_then(|d| d.strip_prefix(b"XDAT"))
    else {
        return Ok(Vec::new());
    };
    let count = match u32_at(index, 0)? as usize {
        n @ 0..=MAX_XDAT_ENTRIES => n,
        _ => return Err(Malformed("implausible XDAT entry count")),
    };

    // After the count and a reserved word, entries are three dwords each.
    // Only the kind is needed for foreign entries, even at the end of the part.
    let mut entries = index.get(8..).unwrap_or_default().chunks(12);
    let mut programs = Vec::new();
    for _ in 0..count {
        let entry = entries.next().ok_or(Malformed("truncated"))?;
        if u32_at(entry, 0)? == KIND_NATIVE {
            let blob = region(part, u32_at(entry, 4)?.into(), u32_at(entry, 8)?.into())
                .ok_or(Malformed("XDAT entry out of bounds"))?;
            read_fssm(&unpack(blob)?, &mut programs)?;
        }
    }
    Ok(programs)
}

/// Bound the start and length separately so even a wrapping end is out of range.
fn region(data: &[u8], offset: u64, len: u64) -> Option<&[u8]> {
    data.get(usize::try_from(offset).ok()?..)?
        .get(..usize::try_from(len).ok()?)
}

fn unpack(blob: &[u8]) -> Result<Vec<u8>, ShaderError> {
    if !blob.starts_with(b"XBCH") {
        return Err(Malformed("native blob lacks XBCH magic"));
    }
    if u32_at(blob, 4)? != XBCH_VERSION {
        return Err(Malformed("unknown XBCH version"));
    }
    let packed = u64_at(blob, 8)?;
    let expected = match u64_at(blob, 16)? {
        size @ 0..=MAX_UNPACKED => size as usize,
        _ => return Err(Malformed("implausible XBCH unpacked size")),
    };
    let stream =
        region(blob, XBCH_HEADER as u64, packed).ok_or(Malformed("XBCH stream out of bounds"))?;
    inflate_zlib_exact(stream, expected)
        .ok_or(Malformed("XBCH stream does not inflate to its stated size"))
}

/// Grow only as the inflater fills the buffer. At the declared limit a
/// single spare byte lets it finish the trailer or prove an overrun.
fn inflate_zlib_exact(source: &[u8], expected: usize) -> Option<Vec<u8>> {
    use zlib_rs::{Inflate, InflateFlush, Status};

    let mut decoder = Inflate::new(true, 15);
    let initial = source.len().saturating_mul(4).max(4096);
    let mut output = vec![0; initial.min(expected)];
    let (mut consumed, mut written) = (0, 0);
    while written <= expected {
        let mut spare = [0];
        let dst = if written < expected {
            if output.len() == written {
                output.resize(expected.min(2 * written), 0);
            }
            &mut output[written..]
        } else {
            &mut spare[..]
        };
        let status = decoder.decompress(&source[consumed..], dst, InflateFlush::NoFlush);
        let next = (decoder.total_in() as usize, decoder.total_out() as usize);
        match status {
            Ok(Status::StreamEnd) if next.1 == expected => return Some(output),
            Ok(Status::Ok) if written < expected && (next.0 > consumed || next.1 > written) => {
                (consumed, written) = next;
            }
            _ => return None,
        }
    }
    None
}

fn read_fssm(blob: &[u8], programs: &mut Vec<NativeProgram>) -> Result<(), ShaderError> {
    if !blob.starts_with(b"FSSM") {
        return Err(Malformed("native blob lacks FSSM magic"));
    }
    if u32_at(blob, 4)? != FSSM_VERSION {
        return Err(Malformed("unknown FSSM version"));
    }
    let size = u64_at(blob, 8)?;
    let payload = &blob[FSSM_HEADER..];
    if size != payload.len() as u64 {
        return Err(Malformed("FSSM payload size disagrees"));
    }
    if u64_at(payload, 0)? != GRAPHICS_SLOT_COUNT {
        return Err(Malformed("unexpected FSSM slot count"));
    }
    // Keep directory and hardware slot order. The caller selects the first
    // usable stage, and an earlier record error takes priority over later slots.
    for (stage, slot) in SLOTS {
        let offset = u64_at(payload, slot)?;
        if offset != ABSENT {
            programs.push(read_stage(payload, stage, offset)?);
        }
    }
    Ok(())
}

fn read_stage(payload: &[u8], stage: HwStage, offset: u64) -> Result<NativeProgram, ShaderError> {
    let (record, data) = usize::try_from(offset)
        .ok()
        .and_then(|start| payload.get(start..))
        .and_then(|rest| rest.split_at_checked(RECORD_SIZE as usize))
        .ok_or(Malformed("FSSM record out of bounds"))?;
    let code = region(payload, u64_at(record, 0)?, u64_at(record, 8)?)
        .ok_or(Malformed("native code out of bounds"))?;
    let vgprs = (u32_at(record, RECORD_REGS)? & 0x3ff) as u16;
    if vgprs > 256 {
        return Err(Malformed("implausible VGPR count"));
    }

    // Both tables have a four-dword prefix and four individual bytes.
    // Empty tables may leave a sentinel in their pointer field.
    let table = |pointer, count| -> Result<_, ShaderError> {
        let n = u32_at(record, count)?;
        let raw = if n == 0 {
            &[][..]
        } else {
            region(payload, u64_at(record, pointer)?, ENTRY_SIZE * u64::from(n))
                .ok_or(Malformed("FSSM root table out of bounds"))?
        };
        Ok(raw.as_chunks::<{ ENTRY_SIZE as usize }>().0)
    };
    let layout = table(RECORD_LAYOUT, RECORD_COUNTS)?;
    let used = table(RECORD_USED, RECORD_COUNTS + 4)?;
    let io = match stage {
        HwStage::Cs => {
            let rsrc2 = u32_at(data, CS_RSRC2)?;
            let mut threads = [0; 3];
            for (axis, length) in threads.iter_mut().enumerate() {
                *length = u32_at(data, CS_THREADS + 4 * axis)?;
            }
            StageIo::Cs(ComputeIo { rsrc2, threads })
        }
        HwStage::Vs => vertex_io(data, None)?,
        HwStage::Ms => vertex_io(data, Some(u32_at(record, RECORD_LDS)?))?,
        HwStage::Ps => pixel_io(data, code.len())?,
        _ => StageIo::None,
    };
    Ok(NativeProgram {
        stage,
        wave64: u32_at(record, RECORD_FLAGS)? & FLAG_WAVE32 == 0,
        vgprs,
        layout: layout.iter().map(root_param).collect(),
        used: used.iter().map(resource).collect(),
        io,
        code: code.to_vec(),
    })
}

fn prefix(row: &[u8; ENTRY_SIZE as usize]) -> [u32; 4] {
    let (words, _) = row.as_chunks::<4>();
    std::array::from_fn(|i| u32::from_le_bytes(words[i]))
}

fn root_param(row: &[u8; ENTRY_SIZE as usize]) -> RootParam {
    let [ty, table_offset_dwords, sgprs, base_register] = prefix(row);
    RootParam {
        root: RootType::from_raw(ty),
        table_offset_dwords,
        sgprs,
        base_register,
        user_data: row[16],
        slot: row[17],
    }
}

fn resource(row: &[u8; ENTRY_SIZE as usize]) -> UsedResource {
    let [_, table_offset_dwords, lower_bound, stride] = prefix(row);
    let kind = match row[0] {
        0 => ResourceType::Srv,
        1 => ResourceType::Sampler,
        2 => ResourceType::Cbv,
        3 => ResourceType::Uav,
        other => ResourceType::Other(other),
    };
    UsedResource {
        kind,
        root: RootType::from_raw(row[1].into()),
        table_offset_dwords,
        lower_bound,
        stride,
        dwords: row[16],
        user_data: row[17],
        slot: row[18],
    }
}

/// Each signature array ends at its count word. Borrow only the populated rows.
fn semantics<const N: usize>(
    data: &[u8],
    start: usize,
    end: usize,
) -> Result<&[[u8; N]], ShaderError> {
    let count = u32_at(data, end)?;
    if count > MAX_SEMANTICS {
        return Err(Malformed("implausible semantic count"));
    }
    let (rows, _) = data[start..end].as_chunks::<N>();
    match rows.split_at_checked(count as usize) {
        Some((used, _)) => Ok(used),
        None => Err(Malformed("stage data out of bounds")),
    }
}

fn vertex_io(data: &[u8], mesh_lds: Option<u32>) -> Result<StageIo, ShaderError> {
    // Mesh records share the two arrays. Check the input count for both,
    // but only materialize vertex fetch bindings for an actual VS.
    let fetch = semantics::<5>(data, VS_INPUTS, VS_INPUT_COUNT)?;
    let outputs = semantics::<6>(data, VS_OUTPUTS, VS_OUTPUT_COUNT)?
        .iter()
        .map(|&[usage, row, param, _, _, flags]| VsOutput {
            usage: Usage::from_raw(usage),
            row,
            param,
            fp16: flags & 1 != 0,
            pack2: flags & 2 != 0,
        })
        .collect();
    let Some(lds_bytes) = mesh_lds else {
        let inputs = fetch
            .iter()
            .map(|&[usage, row, mask, vgpr, _]| VsInput {
                usage: Usage::from_raw(usage),
                row,
                mask: mask & 15,
                vgpr,
            })
            .collect();
        return Ok(StageIo::Vs { inputs, outputs });
    };
    let info = data
        .get(MS_INFO..MS_INFO + 8)
        .ok_or(Malformed("stage data out of bounds"))?;
    let (halves, _) = info.as_chunks::<2>();
    Ok(StageIo::Ms(MeshIo {
        outputs,
        clip_cntl: u32_at(data, MS_CLIP_CNTL)?,
        threads: u16::from_le_bytes(halves[0]).into(),
        max_vertices: u16::from_le_bytes(halves[1]).into(),
        max_primitives: u16::from_le_bytes(halves[2]).into(),
        topology: info[7],
        lds_bytes,
    }))
}

fn pixel_io(data: &[u8], code_len: usize) -> Result<StageIo, ShaderError> {
    let rows = semantics::<8>(data, PS_INPUTS, PS_INPUT_COUNT)?;
    let size = u32_at(data, PS_PATCH_SIZE)? as usize;
    // A patch may exceed the program length if every MRT is absent.
    // Zero words fit immediately after the last complete dword.
    let last_start = match size {
        0..=PATCH_SLOT_DWORDS => (code_len / 4).checked_sub(size),
        _ => return Err(Malformed("implausible export patch size")),
    };
    let mut patches = Vec::new();
    for mrt in 0..MRTS {
        let base = PS_PATCHES + PATCH_BYTES * mrt;
        let offset = u32_at(data, base)?;
        match (offset, last_start) {
            (u32::MAX, _) => continue,
            (_, Some(last)) if offset as usize <= last => {}
            _ => return Err(Malformed("export patch outside the code")),
        }
        // An absent or zero-length last patch need not carry any slot data.
        let mut code = Vec::new();
        if size != 0 {
            let start = base + 4 * (1 + PATCH_FULL * PATCH_SLOT_DWORDS);
            let raw = data
                .get(start..start + 4 * size)
                .ok_or(Malformed("truncated"))?;
            code = raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
        }
        patches.push(ExportPatch {
            mrt: mrt as u8,
            offset,
            code,
        });
    }
    let inputs = rows
        .iter()
        .map(|&[usage, row, mask, attr, _, row2, _, flags]| PsInput {
            usage: Usage::from_raw(usage),
            row,
            mask: mask & 15,
            attr,
            row2,
            flat: flags & 1 != 0,
            fp16: flags & 8 != 0,
            pack2: flags & 16 != 0,
        })
        .collect();
    Ok(StageIo::Ps {
        inputs,
        input_addr: u32_at(data, PS_INPUT_ADDR)?,
        db_shader_control: u32_at(data, PS_DB_SHADER_CONTROL)?,
        patches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflate_requires_exact_length_and_complete_trailer() {
        // Zlib stream of 8192 zeroes, large enough to grow the initial buffer.
        let stream = [
            0x78, 0x9c, 0xed, 0xc1, 1, 13, 0, 0, 0, 0xc2, 0xa0, 0xf7, 0x4f, 0x6d, 14, 0x37, 0xa0,
            0, 0, 0, 0, 0, 0, 0, 0x80, 0x77, 3, 0x20, 0, 0, 1,
        ];
        for end in 0..stream.len() {
            assert!(inflate_zlib_exact(&stream[..end], 8192).is_none());
        }
        for size in [0, 4096, 8191, 8193] {
            assert!(inflate_zlib_exact(&stream, size).is_none());
        }
        assert_eq!(inflate_zlib_exact(&stream, 8192).unwrap(), [0; 8192]);
        let empty = [0x78, 0x9c, 3, 0, 0, 0, 0, 1];
        assert_eq!(inflate_zlib_exact(&empty, 0), Some(Vec::new()));
    }

    #[test]
    fn absent_exports_need_no_code_but_still_obey_the_slot_limit() {
        let mut data = vec![0; PS_PATCHES + (MRTS - 1) * PATCH_BYTES + 4];
        data[PS_PATCHES..].fill(0xff);
        data[PS_PATCH_SIZE] = PATCH_SLOT_DWORDS as u8;
        assert!(pixel_io(&data, 0).is_ok());
        data[PS_PATCHES..PS_PATCHES + 4].fill(0);
        assert_eq!(
            pixel_io(&data, 0),
            Err(Malformed("export patch outside the code"))
        );
        data[PS_PATCH_SIZE] += 1;
        assert_eq!(
            pixel_io(&data[..PS_PATCHES], 0),
            Err(Malformed("implausible export patch size"))
        );
    }

    #[test]
    fn last_mrt_reads_only_its_selected_words() {
        let last = PS_PATCHES + (MRTS - 1) * PATCH_BYTES;
        let mut data = vec![0; last + 4];
        for at in (PS_PATCHES..last).step_by(PATCH_BYTES) {
            data[at..at + 4].fill(0xff);
        }
        data[last] = 1;
        assert!(pixel_io(&data, 4).is_ok());
        data[PS_PATCH_SIZE] = 1;
        assert_eq!(
            pixel_io(&data, 7),
            Err(Malformed("export patch outside the code"))
        );
        assert_eq!(pixel_io(&data, 8), Err(Malformed("truncated")));
        data.resize(last + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4, 0);
        data.extend(0x01020304u32.to_le_bytes());
        let StageIo::Ps { patches, .. } = pixel_io(&data, 8).unwrap() else {
            unreachable!()
        };
        assert_eq!(
            patches,
            [ExportPatch {
                mrt: 7,
                offset: 1,
                code: vec![0x01020304]
            }]
        );
    }

    #[test]
    fn only_native_entries_require_a_location() {
        let mut part = [0; XDAT_OFFSET + 16];
        part[XDAT_OFFSET..XDAT_OFFSET + 4].copy_from_slice(b"XDAT");
        part[XDAT_OFFSET + 4] = 1;
        assert_eq!(native_programs(&part), Ok(Vec::new()));
        part[XDAT_OFFSET + 12] = KIND_NATIVE as u8;
        assert_eq!(native_programs(&part), Err(Malformed("truncated")));
        assert!(region(&part, 1, u64::MAX).is_none());
    }

    #[test]
    fn fspx_parser_decodes_compute_metadata_bindings_and_rejects_malformed() {
        assert_eq!(
            fspx_programs(b"NOPE"),
            Err(Malformed("ACCC part lacks FSPX magic"))
        );

        let mut meta = [0u32; 7];
        meta[3] = (8 << 16) | 8; // 8x8x1 threads
        meta[4] = (1 << 20) | 1; // wave32, z=1
        meta[5] = 5; // (5 + 1) * 8 = 48 VGPRs
        meta[6] = 0x1819c; // user_sgprs = 14

        let code_words: [u32; 2] = [0xbf81_0000, 0xbf9f_0000]; // s_endpgm; s_code_end

        let mut bind = vec![0u8; FSPX_BIND_HEADER];
        // Tag 0x41 ImmediateSampler (root=4, res=1), dwords=4, ud=0, slot=0, reg=0
        let rec_samp: [u32; 8] = [0x41, 0x401, 0, 0, 0, 4, u32::MAX, 0];
        // Two Table SRV entries on the same slot=1, ud=5 -> deduplicated in layout
        let rec_srv0: [u32; 8] = [0x41, 0x300, 0, 0, 4, (1 << 16) | (5 << 8) | 8, u32::MAX, 0];
        let rec_srv1: [u32; 8] = [0x41, 0x300, 8, 1, 4, (1 << 16) | (5 << 8) | 8, u32::MAX, 0];
        // Root CBV (root=1, res=2), dwords=2, ud=6, slot=2
        let rec_cbv: [u32; 8] = [0x41, 0x102, 0, 0, 0, (2 << 16) | (6 << 8) | 2, u32::MAX, 0];
        for rec in [rec_samp, rec_srv0, rec_srv1, rec_cbv] {
            for w in rec {
                bind.extend_from_slice(&w.to_le_bytes());
            }
        }

        let meta_bytes: Vec<u8> = meta.iter().flat_map(|w| w.to_le_bytes()).collect();
        let code_bytes: Vec<u8> = code_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let dir_size = 3 * FSPX_DIR_ENTRY;
        let off_meta = FSPX_HEADER + dir_size;
        let off_code = off_meta + meta_bytes.len();
        let off_bind = off_code + code_bytes.len();
        let total = off_bind + bind.len();

        let mut blob = Vec::with_capacity(total);
        blob.extend_from_slice(b"FSPX");
        blob.extend_from_slice(&FSPX_VERSION.to_le_bytes());
        blob.extend_from_slice(&3u32.to_le_bytes());
        blob.extend_from_slice(&(total as u32).to_le_bytes());
        for (kind, off, len) in [
            (FSPX_SEC_META, off_meta, meta_bytes.len()),
            (FSPX_SEC_CODE, off_code, code_bytes.len()),
            (FSPX_SEC_BINDINGS, off_bind, bind.len()),
        ] {
            blob.extend_from_slice(&kind.to_le_bytes());
            blob.extend_from_slice(&(off as u32).to_le_bytes());
            blob.extend_from_slice(&(len as u32).to_le_bytes());
            blob.extend_from_slice(&0u32.to_le_bytes());
        }
        blob.extend_from_slice(&meta_bytes);
        blob.extend_from_slice(&code_bytes);
        blob.extend_from_slice(&bind);

        let progs = fspx_programs(&blob).expect("valid FSPX");
        assert_eq!(progs.len(), 1);
        let prog = &progs[0];
        assert_eq!(prog.stage, HwStage::Cs);
        assert!(!prog.wave64);
        assert_eq!(prog.vgprs, 48);
        assert_eq!(
            prog.io,
            StageIo::Cs(ComputeIo {
                rsrc2: 0x1819c,
                threads: [8, 8, 1]
            })
        );
        assert_eq!(prog.used.len(), 4);
        assert_eq!(prog.layout.len(), 3);
        assert_eq!(prog.layout[0].root, RootType::ImmediateSampler);
        assert_eq!(prog.layout[0].sgprs, 4);
        assert_eq!(prog.layout[1].root, RootType::Table);
        assert_eq!(prog.layout[1].sgprs, 1);
        assert_eq!(prog.layout[2].root, RootType::Descriptor);
        assert_eq!(prog.layout[2].sgprs, 2);
    }
}
