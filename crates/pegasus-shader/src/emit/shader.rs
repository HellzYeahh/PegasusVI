//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

#[cfg(test)]
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

#[cfg(test)]
thread_local! {
    /// Per-thread trace of `(is_sampler, is_nonuniform)` pairs passed to
    /// [`Shader::heap_handle`] during unit tests.
    pub(crate) static HEAP_HANDLES: RefCell<Vec<(bool, bool)>> = const { RefCell::new(Vec::new()) };
}

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;
/// Where Compiler 3.0 promoted Tier-1 CBVs and Tier-2 compact texture views are bound.
pub const PROMOTED_SPACE: u32 = super::promote::PROMOTED_SPACE;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be resident before dispatch. High bits carry typed-buffer format flags
/// ([`VIEW_INTEGER`], [`VIEW_SIGNED`]); mask with [`VIEW_STRIDE_BITS`] to read
/// the byte stride alone.
pub const SLOT_STRIDES: u8 = 255;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// Low 30-bit mask isolating the element byte stride in [`SLOT_STRIDES`].
pub const VIEW_STRIDE_BITS: u32 = 0x3FFF_FFFF;
/// Flag bit in [`SLOT_STRIDES`] marking an integer typed buffer view (`UINT`
/// or `SINT`) whose 16-bit `_d16` transfers move raw 16-bit lane payloads.
pub const VIEW_INTEGER: u32 = 0x8000_0000;
/// Secondary flag bit (paired with [`VIEW_INTEGER`]) denoting signed `SINT`.
pub const VIEW_SIGNED: u32 = 0x4000_0000;

/// Root SRV `t<SLOT_SHIFTS>` (`space 1`) holding per-heap-slot alignment bias
/// (0, 4, 8, or 12 bytes) between a 16-byte-aligned D3D12 raw view and a
/// dword-aligned console buffer view, or [`SHIFT_STRUCTURE`] for RTAS slots.
pub const SLOT_SHIFTS: u8 = 0xFD;

/// Sentinel stored in [`SLOT_SHIFTS`] for descriptor-heap slots bound to a
/// host ray-tracing acceleration structure so shader replacements only trace
/// validated TLAS slots.
pub const SHIFT_STRUCTURE: u32 = 0x0080;

/// Root SRV `t<SLOT_TABLES>` (`space 1`) holding stage descriptor-table slot
/// indirection lists. Each dword yields either a host view-heap slot index or,
/// when [`CONSTANTS_IN_HEAP`]/[`BYTES_IN_HEAP`] is set, a 16-byte-scaled
/// offset into the direct title-memory view at [`heap_view_slot`].
pub const SLOT_TABLES: u8 = 0xFC;

/// High bit in a [`SLOT_TABLES`] constant-view entry indicating direct offset
/// addressing inside the title graphics-heap raw view ([`heap_view_slot`]).
pub const CONSTANTS_IN_HEAP: u32 = 0x8000_0000;

/// Alias of [`CONSTANTS_IN_HEAP`] for raw buffer-view entries addressed inline
/// within title memory (excluded for entries listed in `HostShader::slot_views`).
pub const BYTES_IN_HEAP: u32 = 0x8000_0000;

/// Maximum byte span addressable via the 28-bit 16-byte offset encoding at
/// [`heap_view_slot`] while keeping raw byte offsets below `2 GiB - 64`.
pub const CONSTANTS_REACH: u64 = 0x7FFF_0000;

/// Descriptor-heap slot reserved for the single raw view over title memory,
/// placed immediately past [`view_title_limit`].
#[inline]
pub fn heap_view_slot() -> u32 {
    view_title_limit().wrapping_add(1)
}

/// Ring-table capacity (power of two; 4 dwords per entry) for loop-guard
/// trip reporting at [`loop_report_slot`].
pub const LOOP_REPORT_ENTRIES: u32 = 0x0001_0000;

/// Descriptor-heap UAV slot for diagnostics loop-limit trip reporting, placed
/// immediately past [`heap_view_slot`].
#[inline]
pub fn loop_report_slot() -> u32 {
    heap_view_slot().wrapping_add(1)
}

/// Magic XOR tag (`"LOOP"`) validating non-torn 4-dword loop report records.
const LOOP_REPORT_MAGIC: u32 = u32::from_be_bytes(*b"LOOP");

/// Computes the target table index and 4-dword payload written when a loop at
/// `loop_off` inside shader `shader_hash` hits the runtime iteration guard.
pub fn loop_report_entry(shader_hash: u64, loop_off: u32) -> (u32, [u32; 4]) {
    let upper = (shader_hash >> 32) as u32;
    let lower = shader_hash as u32;
    let bucket = (lower ^ loop_off.wrapping_mul(0x9E37_79B1)) & (LOOP_REPORT_ENTRIES - 1);
    let checksum = upper ^ lower ^ loop_off ^ LOOP_REPORT_MAGIC;
    (bucket, [upper, lower, loop_off, checksum])
}

/// Decodes a 4-dword loop report entry into `(shader_hash, loop_offset)` if
/// its checksum tag matches [`LOOP_REPORT_MAGIC`].
pub fn loop_report_read(words: [u32; 4]) -> Option<(u64, u32)> {
    let expected = words[0] ^ words[1] ^ words[2] ^ LOOP_REPORT_MAGIC;
    if words[3] != expected {
        return None;
    }
    let hash = (u64::from(words[0]) << 32) | u64::from(words[1]);
    Some((hash, words[2]))
}

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet) and the page's byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV, and for the root SRVs of programs with
/// a spilled user-data table.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host sets: the number of
/// the first thread group in x. The console dispatches any number of groups
/// in one dimension; the host at most 65,535, so a larger dispatch runs in
/// parts, each with the groups before it here. Asked for by compute programs
/// that are told the x number alone (the one-dimensional ones).
pub const USER_GROUP_BASE: u32 = 0x104;
/// `RootType::Other` tag for the 4-bit 2x2 quad pixel-enable mask supplied to
/// quad-masked pixel pipelines (`super::translate_quad_masked`, `super::quad_mask_ps`).
/// Reserves `0x105..=0x108` for `sites::USER_RTAS`.
pub const USER_QUAD_MASK: u32 = 0x0109;
/// `RootType::Other` tag for a runtime-zero user-data dword added to pixel-shader
/// root/promoted CBV row indices on NVIDIA (`row + USER_ZERO`) so the NVIDIA D3D12
/// compiler cannot constant-fold stale CBV state across mesh+pixel pipelines.
pub const USER_ZERO: u32 = 0x010A;

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    /// DXIL `ForceEarlyDepthStencil` entry flag (metadata-only, no `SFI0` bit).
    pub const EARLY_DEPTH: u64 = 0x0008;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TILED_RESOURCES: u64 = 1 << 12;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    pub const USE_64_UAVS: u64 = 1 << 15;
    pub const UAVS_AT_EVERY_STAGE: u64 = 1 << 16;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    /// Native 16-bit types (`half` / `i16`): sets both `LowPrecisionPresent` (bit 5) and `UseNativeLowPrecision` (bit 23).
    pub const NATIVE_16BIT: u64 = (1 << 23) | (1 << 5);
    pub const INT64: u64 = 1 << 20;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    /// DXR Tier 1.1 inline ray-query feature flag.
    pub const RAYTRACING_TIER_1_1: u64 = 0x0200_0000;
    /// Rasterizer-ordered UAV access flag.
    pub const ROVS: u64 = 1 << 18;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

// Each null slot is independent. Neither setter publishes any other heap state.
struct ViewBound(AtomicU32);

impl ViewBound {
    const fn unlimited() -> Self {
        Self(AtomicU32::new(0))
    }

    fn set(&self, slot: u32) {
        self.0.store(slot, Ordering::Relaxed);
    }

    fn slot(&self) -> u32 {
        self.0.load(Ordering::Relaxed)
    }
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: ViewBound = ViewBound::unlimited();

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.set(null_slot);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    VIEW_LIMIT.slot()
}

/// Null-slot sentinel capping dynamic `ResourceHeap` indices to the title's
/// descriptor partition (`0` disables clamping; host-reserved slots sit above).
static TITLE_VIEW_BOUND: ViewBound = ViewBound::unlimited();

/// Sets the dynamic title view-heap clamp sentinel ([`TITLE_VIEW_BOUND`]).
#[inline]
pub fn set_view_title_limit(limit_slot: u32) {
    TITLE_VIEW_BOUND.set(limit_slot);
}

/// Returns the active dynamic title view-heap clamp sentinel (`0` = unclamped).
#[inline]
pub fn view_title_limit() -> u32 {
    TITLE_VIEW_BOUND.slot()
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// Optional paired pixel-shader input mask for Compiler 4.1 mesh output trimming.
    pub(crate) mesh_trim_mask: Option<super::PixelInputMask>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    /// Promoted Tier-1 CBVs in [`PROMOTED_SPACE`]: `(register, size_bytes, handle)`.
    pub promoted_cbvs: Vec<(u32, u32, V)>,
    /// Promoted graphics Direct Iron raw-buffer CBV SRVs in [`PROMOTED_SPACE`]: `(register, handle)`.
    pub promoted_raw_srvs: Vec<(u32, V)>,
    /// Promoted Tier-2 texture SRVs in [`PROMOTED_SPACE`]: `(register, dxil_shape, comp_ty, handle)`.
    pub promoted_srvs: Vec<(u32, u32, u32, V)>,
    /// Promoted Tier-2 texture UAVs in [`PROMOTED_SPACE`]: `(register, dxil_shape, comp_ty, handle)`.
    pub promoted_uavs: Vec<(u32, u32, u32, V)>,
    pub flags: u64,
    /// When set, every UAV heap handle emitted gets the ROV annotation bit.
    pub(crate) ordered_views: bool,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    lds: Option<V>,
    /// Decoded static sampler descriptors populated by `lower.rs` for `C61_LEAST_TEXEL` / `DG_POINTS`.
    pub(crate) static_sampler_descs: Vec<super::StaticSampler>,
    /// Net-new static samplers synthesized by compiler passes (`C61_LEAST_TEXEL`), appended as `s<slot>`.
    pub(crate) added_samplers: Vec<(usize, super::StaticSampler)>,
    /// Retail shader hash (`by_hash::current_hash()`, `0` for synthetic unit tests).
    pub(crate) prog_hash: u64,
    main: V,
    pub entry: usize,
}

/// Buffer coordinate clamping descriptor `(arg_index, max_coord)` for DXIL
/// memory intrinsics that can wrap negative offsets near `2^32`.
fn buffer_coord_clamp(opcode: u32) -> Option<(usize, u32)> {
    match opcode {
        68 | 69 => Some((1, 0x07FF_FFFF)),
        78 => Some((2, 0x7FFF_FFC0)),
        79 | 139 | 140 => Some((1, 0x7FFF_FFC0)),
        _ => None,
    }
}

impl Shader {
    #[inline]
    fn add_flags(&mut self, bits: u64) {
        self.flags |= bits;
    }

    /// Returns `true` when a compute dispatch declares a `WaveSize` that does
    /// not divide `numthreads.x` (e.g., `8x4x1` with Wave32) while dividing the
    /// total thread count, requiring 1D linearization so host drivers guarantee
    /// full subgroups.
    #[inline]
    pub fn flat_group(&self) -> bool {
        if self.mesh.is_some() {
            return false;
        }
        let (Some(dims), Some(wave)) = (self.threads, self.wave_size) else {
            return false;
        };
        if wave == 0 || dims[0].is_multiple_of(wave) {
            return false;
        }
        dims.iter().product::<u32>().is_multiple_of(wave)
    }

    /// Returns the `[numthreads]` triple emitted into DXIL metadata, flattened
    /// to `[total, 1, 1]` whenever [`Shader::flat_group`] holds.
    #[inline]
    pub fn host_threads(&self) -> Option<[u32; 3]> {
        let dims = self.threads?;
        if self.flat_group() {
            Some([dims.iter().product(), 1, 1])
        } else {
            Some(dims)
        }
    }

    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        m.opt_vgpr_diet_off = !super::vgpr_diet();
        m.opt_p24_mask = super::p24_opt();
        m.opt_c4_mask = super::c4_opt();
        m.opt_c41_mask = super::c41_opt();
        m.opt_c5_mask = super::c5_opt();
        m.opt_c6_mask = super::c6_opt();
        m.opt_c61_mask = super::c61_opt();
        m.opt_driver_guards = super::driver_guards();
        m.opt_dg_numbers_full = super::dg_numbers_full();
        m.opt_tuning_mask = super::tuning_opt();
        m.opt_corrections_mask = super::corrections_opt();
        m.opt_min_filter_supported = super::host_min_filter();
        m.opt_native_16bit = super::host_native_16bit();
        m.opt_view_heap_limit = view_heap_limit();
        m.opt_wide_raw_loads = super::host_float_bits() != 0;
        m.opt_is_pixel = pixel;
        m.opt_is_mesh = false;
        m.opt_amd_rdna2_safe = super::amd_rdna2_safe();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            mesh_trim_mask: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            promoted_cbvs: Vec::new(),
            promoted_raw_srvs: Vec::new(),
            promoted_srvs: Vec::new(),
            promoted_uavs: Vec::new(),
            flags: 0,
            ordered_views: false, // enabled per shader via by_hash
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            lds: None,
            static_sampler_descs: Vec::new(),
            added_samplers: Vec::new(),
            prog_hash: 0,
            main,
            entry,
        }
    }

    /// Rewrites a Wave64 LDS-free compute module into Wave32 lane-paired form
    /// where each host lane executes console lanes `n` and `n + 32`.
    pub fn pair_lanes(&mut self, barrier_mode: u32) -> Result<(), &'static str> {
        let total_lanes = self.threads.map(|dims| dims.iter().product::<u32>());
        let eligible = self.mesh.is_none()
            && self.wave_size == Some(64)
            && self.lds_dwords == 0
            && self.lds.is_none();
        let group_lanes = match total_lanes {
            Some(total) if eligible && total.is_multiple_of(64) => total,
            _ => {
                return Err(
                    "lane pairs require an LDS-free Wave64 compute shader with whole 64-lane waves",
                );
            }
        };

        let wave_counter = if group_lanes > 64 {
            self.lds_dwords = 1u32;
            Some((self.lds(), 0, barrier_mode))
        } else {
            None
        };
        self.m.pair_lanes(wave_counter)?;
        self.threads = Some([group_lanes / 2, 1, 1]);
        self.wave_size = Some(32u32);
        self.add_flags(flags::WAVE_OPS);
        Ok(())
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        *self.lds.get_or_insert_with(|| {
            let words = self.m.array(self.lds_dwords, self.t.i32);
            self.m.global("lds", words, 3)
        })
    }

    /// Computes an `i32 addrspace(3)*` pointer to element `idx` of `lds`.
    pub(crate) fn lds_ptr(&mut self, block: usize, lds: V, idx: V) -> V {
        self.m.element(block, lds, idx)
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        operands: &[V],
    ) -> V {
        #[cfg(test)]
        trace_op(|| String::from(name));

        // Clamp buffer offsets/indices below 2 GiB so wrapped unsigned offsets
        // stay safely out of host bounds without triggering GPU MMU faults.
        let mut inline_args = [V::Const(0); 16];
        let spilled_args: Vec<V>;
        let call_args: &[V] = if let Some((coord_pos, upper_bound)) = buffer_coord_clamp(opcode)
            && operands.len() > coord_pos
            && self.m.type_of(operands[coord_pos]) == self.t.i32
        {
            let i32_ty = self.t.i32;
            let bound_const = self.m.i32(upper_bound);
            let clamped = self.op(
                block,
                "binary.i32",
                Attr::ReadNone,
                i32_ty,
                40,
                &[operands[coord_pos], bound_const],
            );
            if operands.len() <= inline_args.len() {
                inline_args[..operands.len()].copy_from_slice(operands);
                inline_args[coord_pos] = clamped;
                &inline_args[..operands.len()]
            } else {
                let mut owned = operands.to_vec();
                owned[coord_pos] = clamped;
                spilled_args = owned;
                &spilled_args
            }
        } else {
            operands
        };

        let callee = match self.m.existing_dx_op(name, ret, self.t.i32, call_args) {
            Some(existing) => existing,
            None => {
                let mut sig_params = Vec::with_capacity(call_args.len() + 1);
                sig_params.push(self.t.i32);
                sig_params.extend(call_args.iter().map(|&arg| self.m.type_of(arg)));
                let fty = self.m.func_ty(ret, sig_params);
                self.m.ptr(fty);
                let full_name = format!("dx.op.{name}");
                self.m.function(&full_name, fty, Some(attr), false)
            }
        };
        let mut full_args = Vec::with_capacity(call_args.len() + 1);
        full_args.push(self.m.i32(opcode));
        full_args.extend_from_slice(call_args);
        self.m.call(block, callee, full_args)
    }

    /// A single, uniformly indexed descriptor. Intern the register before the
    /// space and class so constant numbering stays stable across stages.
    fn bound_handle(&mut self, block: usize, class: u8, space: u32, register: u32) -> V {
        let index = self.m.i32(register);
        let fields = [index, index, self.m.i32(space), self.m.i8(class)];
        let binding = self.m.aggregate(self.t.bind, &fields);
        let uniform = self.m.bool(false);
        self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[binding, index, uniform],
        )
    }

    pub fn user_data_handle(&mut self) -> V {
        let handle = self.bound_handle(self.entry, 2, USER_DATA_SPACE, 0);
        // The final size replaces this sentinel once all reads are known.
        self.annotate(self.entry, handle, 13, u32::MAX)
    }

    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, handle)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return handle;
        }
        let raw = self.bound_handle(self.entry, 2, ROOT_CBV_SPACE, slot.into());
        let handle = self.annotate(self.entry, raw, 13, 65536);
        self.root_cbvs.push((slot, handle));
        handle
    }

    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        self.bind_root_srv(slot, 11, flags::RAW_BUFFERS)
    }

    /// Root TLAS for inline DXR 1.1 ray queries.
    pub fn rtas_handle(&mut self, slot_idx: u8) -> V {
        self.bind_root_srv(
            slot_idx,
            16,
            flags::RAW_BUFFERS | flags::RAYTRACING_TIER_1_1,
        )
    }

    /// Dynamic descriptor-heap TLAS (`ResourceDescriptorHeap[index]`, shape 16)
    /// for inline DXR 1.1 ray queries.
    pub fn heap_rtas_handle(&mut self, block: usize, index: V, nonuniform: bool) -> V {
        self.add_flags(flags::RESOURCE_HEAP | flags::RAYTRACING_TIER_1_1);
        self.heap_handle(block, index, false, nonuniform, (16, 0))
    }

    fn bind_root_srv(&mut self, slot: u8, shape: u32, features: u64) -> V {
        if let Some(&(_, handle)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return handle;
        }
        let raw = self.bound_handle(self.entry, 0, ROOT_CBV_SPACE, slot.into());
        let handle = self.annotate(self.entry, raw, shape, 0);
        self.add_flags(features);
        self.root_srvs.push((slot, handle));
        handle
    }

    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, handle)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return handle;
        }
        let raw = self.bound_handle(self.entry, 1, ROOT_CBV_SPACE, slot.into());
        let handle = self.annotate(self.entry, raw, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, handle));
        handle
    }

    /// Promoted Tier-1 CBV handle (`b<reg>`, [`PROMOTED_SPACE`]) in the entry block.
    pub fn promoted_cbv_handle(&mut self, reg: u32, size_bytes: u32) -> V {
        if let Some(&(_, _, h)) = self.promoted_cbvs.iter().find(|r| r.0 == reg) {
            return h;
        }
        let r = self.m.i32(reg);
        let bind = [r, r, self.m.i32(PROMOTED_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let sz = size_bytes.clamp(16, 65536).next_multiple_of(16);
        let h = self.annotate(block, h, 13, sz);
        self.promoted_cbvs.push((reg, sz, h));
        h
    }

    /// Promoted graphics Direct Iron raw-buffer CBV SRV handle (`t<reg>`, [`PROMOTED_SPACE`])
    /// in the entry block (`ByteAddressBuffer`, shape `11`, `PSVResType = 4`).
    pub fn promoted_raw_cbv_srv_handle(&mut self, reg: u32) -> V {
        if let Some(&(_, h)) = self.promoted_raw_srvs.iter().find(|r| r.0 == reg) {
            return h;
        }
        let r = self.m.i32(reg);
        let bind = [r, r, self.m.i32(PROMOTED_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.promoted_raw_srvs.push((reg, h));
        h
    }

    /// Promoted Tier-2 texture SRV handle (`t<reg>`, [`PROMOTED_SPACE`]) in the entry block.
    pub fn promoted_srv_handle(&mut self, reg: u32, dxil_shape: u32, comp_ty: u32) -> V {
        if let Some(&(_, _, _, h)) = self.promoted_srvs.iter().find(|r| r.0 == reg) {
            return h;
        }
        let r = self.m.i32(reg);
        let bind = [r, r, self.m.i32(PROMOTED_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, dxil_shape, comp_ty);
        self.promoted_srvs.push((reg, dxil_shape, comp_ty, h));
        h
    }

    /// Promoted Tier-2 texture UAV handle (`u<reg>`, [`PROMOTED_SPACE`]) in the entry block.
    pub fn promoted_uav_handle(&mut self, reg: u32, dxil_shape: u32, comp_ty: u32) -> V {
        if let Some(&(_, _, _, h)) = self.promoted_uavs.iter().find(|r| r.0 == reg) {
            return h;
        }
        let r = self.m.i32(reg);
        let bind = [r, r, self.m.i32(PROMOTED_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, dxil_shape | 0x1000, comp_ty);
        self.promoted_uavs.push((reg, dxil_shape, comp_ty, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let handle = self.bound_handle(block, 3, SAMPLER_SPACE, n);
        let comparison = ((self.cmp_samplers >> n) & 1) as u32;
        self.annotate(block, handle, 14 | (comparison << 15), 0)
    }

    fn resource_properties(&mut self, kind: u32, detail: u32) -> V {
        let fields = [kind, detail].map(|word| self.m.i32(word));
        self.m.aggregate(self.t.props, &fields)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        #[cfg(test)]
        trace_op(|| format!("handle {props0:#x} {props1:#x}"));
        let args = [h, self.resource_properties(props0, props1)];
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &args,
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        // Samplers use the hardware maximum, even for a smaller bound heap.
        // Views use the host's null slot, with zero disabling the clamp.
        let (feature, limit) = if sampler {
            (flags::SAMPLER_HEAP, 2047)
        } else {
            (flags::RESOURCE_HEAP, view_heap_limit())
        };
        let index = if limit == 0 {
            index
        } else {
            // DXIL UMin. A compare/select here produced invalid bitcode.
            let args = [index, self.m.i32(limit)];
            self.op(block, "binary.i32", Attr::ReadNone, self.t.i32, 40, &args)
        };
        self.add_flags(feature);
        #[cfg(test)]
        HEAP_HANDLES.with(|log| log.borrow_mut().push((sampler, nonuniform)));
        let args = [index, self.m.bool(sampler), self.m.bool(nonuniform)];
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &args,
        );
        // Promote UAV annotations (bit 12) to ROV (bit 13) when requested.
        let mut word0 = props.0;
        if self.ordered_views && (word0 & 0x1000) != 0 {
            self.flags |= flags::ROVS;
            word0 |= 0x2000;
        }
        self.annotate(block, h, word0, props.1)
    }

    /// Emits a 4-dword diagnostic record into the heap UAV at
    /// [`loop_report_slot`] when a shader loop hits the iteration cap.
    pub fn report_loop(&mut self, target_blk: usize, shader_hash: u64, loop_off: u32) {
        let (bucket, payload) = loop_report_entry(shader_hash, loop_off);
        let heap_idx = self.m.i32(loop_report_slot());
        let no = self.m.bool(false);
        let raw_h = self.op(
            target_blk,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[heap_idx, no, no],
        );
        let uav_h = self.annotate(target_blk, raw_h, 0x100B, 0);
        self.add_flags(flags::RESOURCE_HEAP | flags::RAW_BUFFERS);

        let byte_off = self.m.i32(bucket * 16);
        let undef_i32 = self.m.undef(self.t.i32);
        let [w0, w1, w2, w3] = payload.map(|word| self.m.i32(word));
        let full_mask = self.m.i8(0xF);
        let align4 = self.m.i32(4);
        let void_ty = self.t.void;
        self.op(
            target_blk,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[
                uav_h, byte_off, undef_i32, w0, w1, w2, w3, full_mask, align4,
            ],
        );
    }

    /// Discards the active pixel in `target_blk` when bit
    /// `(x & 1) | ((y & 1) << 1)` of `quad_mask` (`USER_QUAD_MASK`) is zero,
    /// sampling `SV_Position` from input signature slot `pos_sig_idx`.
    pub fn kill_by_quad_mask(&mut self, target_blk: usize, pos_sig_idx: usize, quad_mask: V) {
        use super::bitcode;

        self.inputs[pos_sig_idx].usage |= 0b11;
        let const_one = self.m.i32(1);
        let const_zero = self.m.i32(0);

        let load_axis_parity = |shader: &mut Self, axis: u8| -> V {
            let sig_row = shader.m.i32(pos_sig_idx as u32);
            let row_off = shader.m.i32(0);
            let col_idx = shader.m.i8(axis);
            let undef = shader.m.undef(shader.t.i32);
            let coord_f = shader.op(
                target_blk,
                "loadInput.f32",
                Attr::ReadNone,
                shader.t.f32,
                4,
                &[sig_row, row_off, col_idx, undef],
            );
            let coord_u = shader
                .m
                .cast(target_blk, bitcode::Cast::FpToUi, coord_f, shader.t.i32);
            shader
                .m
                .bin(target_blk, bitcode::Bin::And, coord_u, const_one)
        };

        let px_bit = load_axis_parity(self, 0);
        let py_bit = load_axis_parity(self, 1);
        let py_shifted = self.m.bin(target_blk, bitcode::Bin::Shl, py_bit, const_one);
        let bit_idx = self.m.bin(target_blk, bitcode::Bin::Or, px_bit, py_shifted);
        let shifted_mask = self
            .m
            .bin(target_blk, bitcode::Bin::LShr, quad_mask, bit_idx);
        let enabled = self
            .m
            .bin(target_blk, bitcode::Bin::And, shifted_mask, const_one);
        let should_kill = self
            .m
            .cmp(target_blk, bitcode::pred::EQ, enabled, const_zero);
        self.op(
            target_blk,
            "discard",
            Attr::NoUnwind,
            self.t.void,
            82,
            &[should_kill],
        );
    }

    /// The finished container.
    pub fn finish(self) -> Vec<u8> {
        self.finish_with_root_srvs().0
    }

    /// The finished DXIL container together with the exact post-optimization
    /// live `root_srvs` slot list (pruning dead `SLOT_SHIFTS`/`SLOT_TABLES`/
    /// `SLOT_STRIDES` entries eliminated during bitcode optimization).
    pub fn finish_with_root_srvs(self) -> (Vec<u8>, Vec<u8>) {
        let (dxil, srvs, _, _) = self.finish_with_lowering_state();
        (dxil, srvs)
    }

    /// Full finishing entry point returning `(dxil, live_root_srvs, added_samplers, lds_allocated_bytes)`.
    pub(crate) fn finish_with_lowering_state(
        mut self,
    ) -> (Vec<u8>, Vec<u8>, Vec<(usize, super::StaticSampler)>, u32) {
        let ud_size = self.fix_user_data_size();
        // Retail Rockstar shader bugfixes run before IR optimization so dead code,
        // expanded LDS globals, and fixed masks fold cleanly through all passes.
        if self.m.opt_corrections_mask != 0 {
            super::tunings::corrections::apply_pre_opt(&mut self);
        }
        // Compiler 4.1 joined mesh/pixel output signature trimming runs before IR optimization
        // so dead vertex/primitive attribute computation is eliminated by DCE.
        if self.mesh.is_some()
            && self.m.opt_c41_mask & super::C41_MESH_TRIM != 0
            && let Some(mask) = self.mesh_trim_mask.take()
        {
            super::bitcode::compiler41::trim_mesh_outputs(
                &mut self.m,
                &mut self.outputs,
                &mut self.prims,
                &mask,
            );
        }
        let mut usage = self.optimise_module();
        // Post-ALL-optimization NVIDIA / cross-vendor driver correctness guards:
        // run after every IR optimizer pass so fast-math, GVN, and DCE can never undo them.
        if self.m.opt_driver_guards != 0 && self.apply_driver_guards() {
            let u = self.m.usage();
            if u.wave_ops {
                self.flags |= flags::WAVE_OPS;
            }
            if u.int64 {
                self.flags |= flags::INT64;
            }
            if u.native_16bit {
                self.flags |= flags::NATIVE_16BIT;
            }
            usage = Some(u);
        }
        // Post-ALL-optimization AMD RDNA 2 / AMD safety passes: run after every IR optimizer
        // pass (and even when `PEGASUS_SHADER_OPT=0`) so DCE/GVN can never undo them!
        if self.m.opt_amd_rdna2_safe {
            let mut post_changed = self.m.c41_amd_plain_bool_branches();
            if self.pixel {
                post_changed |= self.m.c41_amd_rdna2_post_opt_heap_clamp();
            }
            if post_changed {
                let u = self.m.usage();
                if u.wave_ops {
                    self.flags |= flags::WAVE_OPS;
                }
                usage = Some(u);
            }
        }
        // Per-shader `t253` (`SLOT_SHIFTS`), `t252` (`SLOT_TABLES`), and `t255`
        // (`SLOT_STRIDES`) elision: only declare host-synthesized root SRVs that
        // still have at least one live `createHandleFromBinding` in reached blocks.
        if self
            .root_srvs
            .iter()
            .any(|&(slot, _)| slot == SLOT_SHIFTS || slot == SLOT_TABLES || slot == SLOT_STRIDES)
        {
            let live_srvs = self.m.live_root_srv_slots();
            self.root_srvs.retain(|&(slot, _)| {
                if slot == SLOT_SHIFTS || slot == SLOT_TABLES || slot == SLOT_STRIDES {
                    live_srvs[usize::from(slot)]
                } else {
                    true
                }
            });
            // Keep `RAW_BUFFERS` flag strictly aligned with remaining raw/structured usage
            // (`dxil.dll` rejects `Flags declared=16, actual=0` if the last raw SRV was pruned).
            if self.root_srvs.is_empty()
                && self.root_uavs.is_empty()
                && self.promoted_raw_srvs.is_empty()
                && !usage.unwrap_or_else(|| self.m.usage()).raw_buffers
            {
                self.flags &= !flags::RAW_BUFFERS;
            }
        }
        let final_root_srvs: Vec<u8> = self.root_srvs.iter().map(|r| r.0).collect();
        let lds_bytes = if self.lds.is_some() {
            self.lds_dwords.saturating_mul(4)
        } else {
            0
        };
        let added_samplers = std::mem::take(&mut self.added_samplers);
        #[cfg(test)]
        LAST_OP_STATS.with(|cell| {
            if let Some(entry) = cell.borrow_mut().as_mut() {
                *entry = (self.m.op_stats(), self.m.opportunity_stats());
            }
        });
        #[cfg(test)]
        LAST_P24_DIAG.with(|cell| {
            if let Some(entry) = cell.borrow_mut().as_mut() {
                *entry = self.m.p24_diag_stats();
            }
        });
        #[cfg(test)]
        LAST_C4_FORENSICS.with(|cell| {
            if let Some(entry) = cell.borrow_mut().as_mut() {
                *entry = self.m.c4_forensics();
            }
        });
        #[cfg(test)]
        LAST_THREADS.with(|cell| {
            if let Some(entry) = cell.borrow_mut().as_mut() {
                *entry = self.threads;
            }
        });
        let (resources, bindings) = self.declare_resources(ud_size);
        let signatures = self.declare_signatures();
        self.collect_stage_flags();
        let kind = self.declare_entry(signatures, resources);

        self.m.native_16bit = self.flags & flags::NATIVE_16BIT != 0;
        // Normalize multi-latch loops to single latches for downstream SPIR-V/DXIL backends.
        self.m.single_latches(); // required by dxil-spirv structurizer
        let dxil = program_part(kind, &self.m.write());
        (
            self.container(kind, &bindings, &dxil),
            final_root_srvs,
            added_samplers,
            lds_bytes,
        )
    }

    /// Only remove flags whose last use vanished. Root SRV pruning can reuse
    /// this scan because it trims the binding list without changing the code.
    fn optimise_module(&mut self) -> Option<super::bitcode::opt::Usage> {
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        if passes == 0 {
            return None;
        }
        self.m.optimise(passes);
        // Compiler 6.1 Pass 7 (`least_texel`): replace 4-texel min-only depth gathers with
        // a single minimum-reduction `sampleLevel(..., 0.0)` read when supported.
        if self.m.opt_c61_mask & super::C61_LEAST_TEXEL != 0
            && self.c61_least_texel()
            && passes & super::bitcode::opt::DEAD != 0
        {
            let reached = self.m.reached();
            self.m.drop_dead(&reached);
        }
        // Per-shader bit-exact algorithmic tunings (each occupancy-guarded `<= 144` VGPRs).
        if self.m.opt_tuning_mask != 0 {
            let tuning_rep = super::tunings::apply_tunings(self);
            if tuning_rep.any() && passes & super::bitcode::opt::DEAD != 0 {
                let reached = self.m.reached();
                self.m.drop_dead(&reached);
            }
        }
        // Compiler 4.1 Wave32 multi-wave mesh shader folding (`[32*N, 1, 1]` -> `[32, 1, 1]`):
        // strictly skipped on Wave64 hosts (e.g. AMD RDNA 2/3/4) and sub-32 wave hosts
        // (Intel Arc `WaveLaneCountMin < 32`) because SM 6.6 `ms_6_6` cannot pin `WaveSize(32)`.
        if self.mesh.is_some()
            && super::host_uses_wave32()
            && !super::host_needs_wave32_pin()
            && self.m.opt_c41_mask & super::C41_FOLD_MESH_W32 != 0
            && let Some([tx, 1, 1]) = self.threads
            && self.m.c41_fold_mesh_wave32(tx)
        {
            self.threads = Some([32, 1, 1]);
            // Hoist loop-invariant CBV & read-only loads out of the folded 32-lane loop.
            if self.m.c4_optimise_round(
                passes & (super::bitcode::opt::REUSE | super::bitcode::opt::FIXED),
            ) && passes & super::bitcode::opt::DEAD != 0
            {
                let reached = self.m.reached();
                self.m.drop_dead(&reached);
            }
        }
        // Deferred mesh-shader `C61_LATE_LINES` sinking runs strictly AFTER `c41_fold_mesh_wave32`
        // so loop-invariant setup math is never sunk into blocks before Wave32 mesh folding.
        if self.mesh.is_some()
            && self.m.opt_c61_mask & super::C61_LATE_LINES != 0
            && !self.m.opt_vgpr_diet_off
            && passes & super::bitcode::opt::DEAD != 0
            && self.m.c61_late_lines()
        {
            let reached = self.m.reached();
            self.m.drop_dead(&reached);
        }
        let usage = self.m.usage();
        let mut sync_flag = |bits: u64, live: bool, can_add: bool| {
            if live {
                if can_add {
                    self.flags |= bits;
                }
            } else {
                self.flags &= !bits;
            }
        };
        sync_flag(flags::WAVE_OPS, usage.wave_ops, true);
        sync_flag(flags::INT64, usage.int64, false);
        sync_flag(flags::NATIVE_16BIT, usage.native_16bit, true);
        sync_flag(flags::TYPED_UAV_LOADS, usage.typed_uav_loads, false);
        sync_flag(flags::RESOURCE_HEAP, usage.heap_views, false);
        sync_flag(flags::SAMPLER_HEAP, usage.heap_samplers, false);
        sync_flag(
            flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64,
            usage.atomic64,
            false,
        );
        Some(usage)
    }

    fn declare_signatures(&mut self) -> Option<Md> {
        if self.threads.is_some() && self.mesh.is_none() {
            return None;
        }
        // Conservatively mark every output as dependent on every input.
        // Sparse registers count through the last occupied component.
        let extent = |elements: &[SigElement]| {
            elements
                .iter()
                .filter_map(|e| Some(4 * e.row? + u32::from(e.col + e.cols)))
                .max()
                .unwrap_or(0)
        };
        let inputs = extent(&self.inputs);
        let outputs = extent(&self.outputs);
        let mut state = vec![inputs, outputs];
        if self.mesh.is_some() {
            state.push(extent(&self.prims));
        }
        let words = outputs.div_ceil(32) as usize;
        if words != 0 && inputs != 0 {
            let start = state.len();
            state.resize(start + inputs as usize * words, u32::MAX);
            if outputs % 32 != 0 {
                let tail = (1u32 << (outputs % 32)) - 1;
                for row in state[start..].chunks_exact_mut(words) {
                    row[words - 1] = tail;
                }
            }
        }
        if self.geometry.is_some() {
            state.extend([0; 3]); // unused streams
        }

        let m = &mut self.m;
        let ty = m.array(state.len() as u32, self.t.i32);
        let data: Vec<_> = state.into_iter().map(|n| m.i32(n)).collect();
        let array = m.aggregate(ty, &data);
        let value = m.md_value(array);
        let view = m.md_node(vec![Some(value)]);
        m.named_md("dx.viewIdState", vec![view]);

        let rows = vec![
            signature_md(m, &self.inputs),
            signature_md(m, &self.outputs),
            signature_md(m, &self.prims),
        ];
        Some(m.md_node(rows))
    }

    fn collect_stage_flags(&mut self) {
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // DXIL validator CollectShaderFlags UAV rules:
        // - >8 declared UAVs sets USE_64_UAVS (bit 15 -> SFI0 0x8).
        // - Any declared UAV in VS/GS (non-PS/CS/MS) sets UAVS_AT_EVERY_STAGE (bit 16 -> SFI0 0x4).
        let total_uavs = self.root_uavs.len() + self.promoted_uavs.len();
        if total_uavs > 8 {
            self.flags |= flags::USE_64_UAVS;
        }
        if total_uavs > 0 && !self.pixel && self.threads.is_none() && self.mesh.is_none() {
            self.flags |= flags::UAVS_AT_EVERY_STAGE;
        }
    }

    fn declare_entry(&mut self, signatures: Option<Md>, resources: Option<Md>) -> u32 {
        let threads = self.host_threads();
        let m = &mut self.m;
        // Each property contributes a tag and one value. Empty properties
        // must not intern a tag, type or constant.
        let flags = std::num::NonZeroU64::new(self.flags);
        let pairs = [
            flags.is_some(),
            self.geometry.is_some(),
            threads.is_some(),
            self.wave_size.is_some(),
        ]
        .into_iter()
        .filter(|present| *present)
        .count();
        let mut fields = Vec::with_capacity(2 * pairs);
        if let Some(flags) = flags {
            let tag = md32(m, 0);
            let ty = m.int(64);
            let bits = m.int_const(ty, flags.get() as i64);
            fields.extend([Some(tag), Some(m.md_value(bits))]);
        }
        if let Some(gs) = self.geometry {
            // Triangle input, vertex limit, stream mask, triangle strip, instances.
            fields.push(Some(md32(m, 1)));
            fields.push(Some(numbers(m, &[3, gs.max_vertices, 1, 5, 1])));
        }
        if let Some(dims) = threads {
            let group = numbers(m, &dims);
            if let Some(ms) = self.mesh {
                fields.push(Some(md32(m, 9)));
                let state = vec![
                    Some(group),
                    Some(md32(m, ms.max_vertices)),
                    Some(md32(m, ms.max_primitives)),
                    Some(md32(m, ms.topology.into())),
                    Some(md32(m, 0)), // payload bytes
                ];
                fields.push(Some(m.md_node(state)));
            } else {
                fields.extend([Some(md32(m, 4)), Some(group)]);
            }
        }
        if let Some(wave) = self.wave_size {
            fields.push(Some(md32(m, 11)));
            fields.push(Some(numbers(m, &[wave])));
        }
        let props = (!fields.is_empty()).then(|| m.md_node(fields));
        let function = m.md_value(self.main);
        let name = m.md_str("main");
        let entry = m.md_node(vec![
            Some(function),
            Some(name),
            signatures,
            resources,
            props,
        ]);

        let producer = m.md_str("pegasus");
        let ident = m.md_node(vec![Some(producer)]);
        m.named_md("llvm.ident", vec![ident]);
        let major = md32(m, 1);
        let minor = md32(m, 6);
        let version = m.md_node(vec![Some(major), Some(minor)]);
        m.named_md("dx.version", vec![version]);
        m.named_md("dx.valver", vec![version]);

        let (stage, kind) = match (self.mesh, self.geometry, threads, self.pixel) {
            (Some(_), ..) => ("ms", 13),
            (_, Some(_), ..) => ("gs", 2),
            (_, _, Some(_), _) => ("cs", 5),
            (_, _, _, true) => ("ps", 0),
            _ => ("vs", 1),
        };
        let stage = m.md_str(stage);
        let model = m.md_node(vec![Some(stage), Some(minor), Some(minor)]);
        m.named_md("dx.shaderModel", vec![model]);
        m.named_md("dx.entryPoints", vec![entry]);
        kind
    }

    fn container(&self, kind: u32, bindings: &[Binding], dxil: &[u8]) -> Vec<u8> {
        let sfi = feature_bits(self.flags).to_le_bytes();
        let inputs = container::signature(&self.inputs, true);
        let outputs = container::signature(&self.outputs, false);
        let flag = self.threads.is_none()
            && self.outputs.iter().any(|e| {
                if self.pixel {
                    matches!(e.kind, 17..=19)
                } else {
                    e.kind == 3
                }
            });
        let psv = container::psv(&Psv {
            stage: kind as u8,
            flag,
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings,
            threads: self.host_threads().unwrap_or([0; 3]),
            wave_size: self.wave_size,
        });
        let mut parts: Vec<(&[u8; 4], &[u8])> = Vec::with_capacity(7);
        parts.extend([(b"SFI0", &sfi[..]), (b"ISG1", &inputs), (b"OSG1", &outputs)]);
        let primitives;
        if self.mesh.is_some() {
            primitives = container::signature(&self.prims, false);
            parts.push((b"PSG1", &primitives));
        }
        parts.extend([(b"PSV0", &psv[..]), (b"HASH", &[0; 20]), (b"DXIL", dxil)]);
        container::build(&parts)
    }

    fn declare_resources(&mut self, user_bytes: u32) -> (Option<Md>, Vec<Binding>) {
        let cbvs =
            usize::from(self.user_data != 0) + self.root_cbvs.len() + self.promoted_cbvs.len();
        let srvs = self.root_srvs.len() + self.promoted_raw_srvs.len() + self.promoted_srvs.len();
        let uavs = self.root_uavs.len() + self.promoted_uavs.len();
        let count = cbvs + srvs + uavs + self.samplers as usize;
        if count == 0 {
            return (None, Vec::new());
        }

        // Metadata IDs follow construction order. Only the completed lists get
        // rearranged for dx.resources and PSV0.
        let mut table = ResourceTable {
            name: self.m.md_str(""),
            m: &mut self.m,
            word: self.t.i32,
            rows: Vec::with_capacity(cbvs),
            bindings: Vec::with_capacity(count),
        };
        if self.user_data != 0 {
            let data = table
                .m
                .array(self.user_data.next_multiple_of(4), table.word);
            let var = table.variable("UserData", data);
            table.declare(USER_DATA_SPACE, 0, var, Resource::Cbv(user_bytes));
        }
        if !self.root_cbvs.is_empty() || !self.promoted_cbvs.is_empty() {
            // Intern RootCbv even when all CBVs are promoted.
            let data = table.m.array(16384, table.word);
            let root = table.variable("RootCbv", data);
            for &(slot, _) in &self.root_cbvs {
                table.declare(ROOT_CBV_SPACE, slot.into(), root, Resource::Cbv(65536));
            }
            self.promoted_cbvs.sort_by_key(|v| v.0);
            for &(reg, size, _) in &self.promoted_cbvs {
                let data = table.m.array((size / 4).max(4), table.word);
                let var = table.variable(&format!("PromotedCbv{reg}"), data);
                table.declare(PROMOTED_SPACE, reg, var, Resource::Cbv(size));
            }
        }
        let constants = table.end_class();

        table.rows.reserve(srvs);
        if !self.root_srvs.is_empty() || !self.promoted_raw_srvs.is_empty() {
            let raw = table.variable("struct.ByteAddressBuffer", table.word);
            for &(slot, _) in &self.root_srvs {
                let (var, srv) = if super::sites::is_rtas_slot(slot) {
                    let ty = table
                        .m
                        .named_struct("struct.RaytracingAccelerationStructure", vec![table.word]);
                    let ptr = table.m.ptr(ty);
                    let tag = numbers(table.m, &[0, 4]); // i32 element type
                    (table.m.undef(ptr), Resource::Rtas(tag))
                } else {
                    (raw, Resource::RawSrv)
                };
                table.declare(ROOT_CBV_SPACE, slot.into(), var, srv);
            }
            self.promoted_raw_srvs.sort_by_key(|v| v.0);
            for &(reg, _) in &self.promoted_raw_srvs {
                table.declare(PROMOTED_SPACE, reg, raw, Resource::RawSrv);
            }
        }
        table.textures(&mut self.promoted_srvs, None);
        let reads = table.end_class();

        if uavs != 0 {
            table.rows.reserve(uavs);
            let zero = table.m.bool(false);
            let no = table.m.md_value(zero);
            if !self.root_uavs.is_empty() {
                let var = table.variable("struct.RWByteAddressBuffer", table.word);
                for &(slot, _) in &self.root_uavs {
                    let raw = Resource::Uav {
                        shape: 11,
                        tag: None,
                        no,
                    };
                    table.declare(ROOT_CBV_SPACE, slot.into(), var, raw);
                }
            }
            table.textures(&mut self.promoted_uavs, Some(no));
        }
        let writes = table.end_class();

        if self.samplers != 0 {
            table.rows.reserve(self.samplers as usize);
            let var = table.variable("struct.SamplerState", table.word);
            for slot in 0..self.samplers {
                let comparison = ((self.cmp_samplers >> slot) & 1) as u32;
                table.declare(SAMPLER_SPACE, slot, var, Resource::Sampler(comparison));
            }
            // PSV0 puts samplers just after constants. Preserve each class's
            // first-use order for roots and register order for promoted views.
            table.bindings[cbvs..].rotate_right(self.samplers as usize);
        }
        let samplers = table.end_class();
        let node = table.m.md_node(vec![reads, writes, constants, samplers]);
        table.m.named_md("dx.resources", vec![node]);
        (Some(node), table.bindings)
    }

    /// Resolve the placeholder before optimization. Intern both properties
    /// even without a user buffer so later constant IDs stay stable.
    fn fix_user_data_size(&mut self) -> u32 {
        let bytes = (self.user_data * 4).next_multiple_of(16);
        let placeholder = self.resource_properties(13, u32::MAX);
        let resolved = self.resource_properties(13, bytes);
        self.m.replace_const(placeholder, resolved);
        bytes
    }
}

/// SM 6.6 program header followed by the validator 1.6 bitcode payload.
fn program_part(kind: u32, bitcode: &[u8]) -> Vec<u8> {
    let size = 24 + bitcode.len();
    let header = [
        (kind << 16) | 0x66,
        (size / 4) as u32,
        u32::from_le_bytes(*b"DXIL"),
        0x106,
        16,
        bitcode.len() as u32,
    ];
    let mut part = Vec::with_capacity(size);
    for field in header {
        part.extend_from_slice(&field.to_le_bytes());
    }
    part.extend_from_slice(bitcode);
    part
}

/// Map shader metadata flags to the container's SFI0 bit positions.
/// Either bit of the native-16 pair requests the feature.
fn feature_bits(shader_flags: u64) -> u64 {
    use flags::*;
    let mut bits = 0;
    for (mask, bit) in [
        (DOUBLES, 0),
        (UAVS_AT_EVERY_STAGE, 2),
        (USE_64_UAVS, 3),
        (TILED_RESOURCES, 8),
        (STENCIL_REF, 9),
        (TYPED_UAV_LOADS, 11),
        (ROVS, 12),
        (WAVE_OPS, 14),
        (INT64, 15),
        (BARYCENTRICS, 17),
        (NATIVE_16BIT, 18),
        (RAYTRACING_TIER_1_1, 20),
        (ATOMIC_TYPED64, 22),
        (RESOURCE_HEAP, 25),
        (SAMPLER_HEAP, 26),
        (ATOMIC_HEAP64, 28),
    ] {
        bits |= u64::from(shader_flags & mask != 0) << bit;
    }
    bits
}

fn md32(m: &mut Module, value: u32) -> Md {
    let v = m.i32(value);
    m.md_value(v)
}

fn md8(m: &mut Module, value: u8) -> Md {
    let v = m.i8(value);
    m.md_value(v)
}

fn numbers(m: &mut Module, values: &[u32]) -> Md {
    let fields = values.iter().map(|&v| Some(md32(m, v))).collect();
    m.md_node(fields)
}

fn signature_md(m: &mut Module, elements: &[SigElement]) -> Option<Md> {
    if elements.is_empty() {
        return None;
    }
    let mut rows = Vec::with_capacity(elements.len());
    for (id, e) in elements.iter().enumerate() {
        let indices = numbers(m, &[e.index]);
        let usage = (e.usage != 0).then(|| numbers(m, &[3, e.usage.into()]));
        let (row, col) = e.row.map_or((u32::MAX, u8::MAX), |r| (r, e.col));
        let fields = vec![
            Some(md32(m, id as u32)),
            Some(m.md_str(&e.name)),
            Some(md8(m, e.comp)),
            Some(md8(m, e.kind)),
            Some(indices),
            Some(md8(m, e.interp)),
            Some(md32(m, 1)),
            Some(md8(m, e.cols)),
            Some(md32(m, row)),
            Some(md8(m, col)),
            usage,
        ];
        rows.push(Some(m.md_node(fields)));
    }
    Some(m.md_node(rows))
}

/// Each declaration supplies both its DXIL row and its PSV binding.
enum Resource {
    Cbv(u32),
    Sampler(u32),
    RawSrv,
    Rtas(Md),
    Texture(u32, Md),
    Uav { shape: u32, tag: Option<Md>, no: Md },
}

struct ResourceTable<'a> {
    m: &'a mut Module,
    word: Ty,
    name: Md,
    rows: Vec<Option<Md>>,
    bindings: Vec<Binding>,
}

impl ResourceTable<'_> {
    fn variable(&mut self, name: &str, field: Ty) -> V {
        let ty = self.m.named_struct(name, vec![field]);
        let ptr = self.m.ptr(ty);
        self.m.undef(ptr)
    }

    fn declare(&mut self, space: u32, register: u32, var: V, resource: Resource) {
        use Resource::*;
        let m = &mut *self.m;
        let mut row = Vec::with_capacity(match resource {
            Cbv(_) | Sampler(_) => 8,
            Uav { .. } => 11,
            _ => 9,
        });
        row.extend([
            Some(md32(m, self.rows.len() as u32)),
            Some(m.md_value(var)),
            Some(self.name),
            Some(md32(m, space)),
            Some(md32(m, register)),
            Some(md32(m, 1)), // one descriptor
        ]);
        let (kind, dxil_kind) = match resource {
            Cbv(size) => {
                row.extend([Some(md32(m, size)), None]);
                (2, 13)
            }
            Sampler(comparison) => {
                row.extend([Some(md32(m, comparison)), None]);
                (1, 14)
            }
            Uav { shape, tag, no } => {
                // Globally coherent, counter and rasterizer ordered are all false.
                row.extend([Some(md32(m, shape)), Some(no), Some(no), Some(no), tag]);
                (if tag.is_some() { 6 } else { 7 }, shape)
            }
            RawSrv => {
                row.extend([Some(md32(m, 11)), Some(md32(m, 0)), None]);
                (4, 11)
            }
            Rtas(tag) => {
                row.extend([Some(md32(m, 16)), Some(md32(m, 0)), Some(tag)]);
                (4, 16)
            }
            Texture(shape, tag) => {
                row.extend([Some(md32(m, shape)), Some(md32(m, 0)), Some(tag)]);
                (3, shape)
            }
        };
        self.rows.push(Some(m.md_node(row)));
        self.bindings.push(Binding {
            kind,
            space,
            register,
            dxil_kind,
        });
    }

    fn end_class(&mut self) -> Option<Md> {
        (!self.rows.is_empty()).then(|| self.m.md_node(std::mem::take(&mut self.rows)))
    }

    fn textures(&mut self, views: &mut [(u32, u32, u32, V)], uav_false: Option<Md>) {
        views.sort_by_key(|v| v.0);
        for &(reg, shape, component, _) in views.iter() {
            let code = component & 0xff;
            let ty = match code {
                4 | 5 => self.word,
                _ => self.m.float(),
            };
            let lanes = self.m.vector(4, ty);
            let dim = match shape {
                1 => "1D",
                4 => "3D",
                5 if uav_false.is_none() => "Cube",
                6 => "1DArray",
                7 => "2DArray",
                _ => "2D",
            };
            let prefix = if uav_false.is_some() { "RW" } else { "" };
            let var = self.variable(&format!("class.{prefix}Texture{dim}.{code}"), lanes);
            let tag = numbers(self.m, &[0, code]);
            let view = match uav_false {
                Some(no) => Resource::Uav {
                    shape,
                    tag: Some(tag),
                    no,
                },
                None => Resource::Texture(shape, tag),
            };
            self.declare(PROMOTED_SPACE, reg, var, view);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode;

    fn emit_op_unclamped(
        shader: &mut Shader,
        blk: usize,
        op_name: &str,
        attr: Attr,
        ret_ty: Ty,
        opcode: u32,
        operands: &[V],
    ) -> V {
        let mut sig_tys = vec![shader.t.i32];
        sig_tys.extend(operands.iter().map(|&val| shader.m.type_of(val)));
        let fn_ty = shader.m.func_ty(ret_ty, sig_tys);
        shader.m.ptr(fn_ty);
        let sym = format!("dx.op.{op_name}");
        let fn_val = shader.m.function(&sym, fn_ty, Some(attr), false);
        let mut full = Vec::with_capacity(operands.len() + 1);
        full.push(shader.m.i32(opcode));
        full.extend_from_slice(operands);
        shader.m.call(blk, fn_val, full)
    }

    fn synthesize_compute_dxil(fast_op: bool) -> Vec<u8> {
        let mut sh = Shader::new(false);
        sh.threads = Some([64, 1, 1]);
        let entry_blk = sh.entry;
        let srv_h = sh.root_srv_handle(0);
        let uav_h = sh.root_uav_handle(1);

        let c0 = sh.m.i32(0);
        let c1 = sh.m.i32(1);
        let c4 = sh.m.i32(4);
        let mask_xyzw = sh.m.i8(0xF);
        let undef_i = sh.m.undef(sh.t.i32);
        let ty_i32 = sh.t.i32;
        let ty_ret = sh.t.res_ret;
        let ty_void = sh.t.void;

        let mut running = c0;
        for iter_idx in 0..16u32 {
            let byte_off = sh.m.i32(iter_idx * 4);
            let res_struct = if fast_op {
                sh.op(
                    entry_blk,
                    "rawBufferLoad.i32",
                    Attr::ReadOnly,
                    ty_ret,
                    139,
                    &[srv_h, byte_off, undef_i, mask_xyzw, c4],
                )
            } else {
                let cap = sh.m.i32(0x7FFF_FFC0);
                let safe_off = emit_op_unclamped(
                    &mut sh,
                    entry_blk,
                    "binary.i32",
                    Attr::ReadNone,
                    ty_i32,
                    40,
                    &[byte_off, cap],
                );
                emit_op_unclamped(
                    &mut sh,
                    entry_blk,
                    "rawBufferLoad.i32",
                    Attr::ReadOnly,
                    ty_ret,
                    139,
                    &[srv_h, safe_off, undef_i, mask_xyzw, c4],
                )
            };
            let lane0 = sh.m.extract(entry_blk, res_struct, 0);
            let min_v = if fast_op {
                sh.op(
                    entry_blk,
                    "binary.i32",
                    Attr::ReadNone,
                    ty_i32,
                    40,
                    &[lane0, running],
                )
            } else {
                emit_op_unclamped(
                    &mut sh,
                    entry_blk,
                    "binary.i32",
                    Attr::ReadNone,
                    ty_i32,
                    40,
                    &[lane0, running],
                )
            };
            running = sh.m.bin(entry_blk, bitcode::Bin::Add, min_v, c1);
        }

        let dst_off = sh.m.i32(64);
        if fast_op {
            sh.op(
                entry_blk,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                ty_void,
                140,
                &[
                    uav_h, dst_off, undef_i, running, running, running, running, mask_xyzw, c4,
                ],
            );
        } else {
            let cap = sh.m.i32(0x7FFF_FFC0);
            let safe_off = emit_op_unclamped(
                &mut sh,
                entry_blk,
                "binary.i32",
                Attr::ReadNone,
                ty_i32,
                40,
                &[dst_off, cap],
            );
            emit_op_unclamped(
                &mut sh,
                entry_blk,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                ty_void,
                140,
                &[
                    uav_h, safe_off, undef_i, running, running, running, running, mask_xyzw, c4,
                ],
            );
        }
        sh.m.terminate(entry_blk, bitcode::Term::Ret);
        sh.finish()
    }

    #[test]
    fn psv_keeps_root_order_and_sorts_each_promoted_group() {
        let mut s = Shader::new(false);
        s.samplers = 2;
        s.root_cbv_handle(8);
        s.root_srv_handle(7);
        let tlas = super::super::sites::SLOT_RTAS;
        s.rtas_handle(tlas);
        s.root_srv_handle(3);
        s.root_uav_handle(6);
        for n in [5, 1] {
            s.promoted_raw_cbv_srv_handle(n);
            s.promoted_srv_handle(n + 2, 5, 9);
            s.promoted_uav_handle(n, 2, 5);
        }
        let (_, bindings) = s.declare_resources(0);
        let order: Vec<_> = bindings
            .iter()
            .map(|b| (b.kind, b.register, b.dxil_kind))
            .collect();
        assert_eq!(
            order,
            [
                (2, 8, 13),
                (1, 0, 14),
                (1, 1, 14),
                (4, 7, 11),
                (4, tlas.into(), 16),
                (4, 3, 11),
                (4, 1, 11),
                (4, 5, 11),
                (3, 3, 5),
                (3, 7, 5),
                (7, 6, 11),
                (6, 1, 2),
                (6, 5, 2),
            ]
        );
    }

    #[test]
    fn heap_bounds_are_independent_and_zero_disables_each_limit() {
        let heap = ViewBound::unlimited();
        let title = ViewBound::unlimited();
        assert_eq!(heap.slot(), 0);
        heap.set(u32::MAX);
        title.set(7);
        assert_eq!((heap.slot(), title.slot()), (u32::MAX, 7));
        heap.set(0);
        assert_eq!((heap.slot(), title.slot()), (0, 7));
    }

    #[test]
    fn op_cache_and_uncached_emission_write_the_same_bytes() {
        let _host_guard = crate::emit::EmitHostTestGuard::lock();
        let fast_bytes = synthesize_compute_dxil(true);
        let ref_bytes = synthesize_compute_dxil(false);
        assert_eq!(fast_bytes, ref_bytes);
    }
}

#[cfg(test)]
thread_local! {
    /// Per-thread DXIL intrinsic / handle annotation trace log used by unit tests.
    static OP_TRACE: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
    static LAST_OP_STATS: RefCell<
        Option<((usize, std::collections::HashMap<String, usize>), super::bitcode::OpportunityStats)>,
    > = const { RefCell::new(None) };
    static LAST_P24_DIAG: RefCell<Option<super::bitcode::P24DiagStats>> = const { RefCell::new(None) };
    static LAST_C4_FORENSICS: RefCell<Option<super::bitcode::C4Forensics>> = const { RefCell::new(None) };
    static LAST_THREADS: RefCell<Option<Option<[u32; 3]>>> = const { RefCell::new(None) };
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn capturing_threads<T>(f: impl FnOnce() -> T) -> (T, Option<[u32; 3]>) {
    LAST_THREADS.with(|c| *c.borrow_mut() = Some(None));
    let out = f();
    let threads = LAST_THREADS.with(|c| c.borrow_mut().take()).flatten();
    (out, threads)
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn capturing_c4_forensics<T>(f: impl FnOnce() -> T) -> (T, super::bitcode::C4Forensics) {
    LAST_C4_FORENSICS.with(|c| *c.borrow_mut() = Some(Default::default()));
    let out = f();
    let diag = LAST_C4_FORENSICS
        .with(|c| c.borrow_mut().take())
        .unwrap_or_default();
    (out, diag)
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn capturing_p24_diag<T>(f: impl FnOnce() -> T) -> (T, super::bitcode::P24DiagStats) {
    LAST_P24_DIAG.with(|c| *c.borrow_mut() = Some(Default::default()));
    let out = f();
    let diag = LAST_P24_DIAG
        .with(|c| c.borrow_mut().take())
        .unwrap_or_default();
    (out, diag)
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn capturing_op_stats<T>(
    f: impl FnOnce() -> T,
) -> (
    T,
    (usize, std::collections::HashMap<String, usize>),
    super::bitcode::OpportunityStats,
) {
    LAST_OP_STATS.with(|c| {
        *c.borrow_mut() = Some(((0, std::collections::HashMap::new()), Default::default()))
    });
    let out = f();
    let (stats, opp) = LAST_OP_STATS
        .with(|c| c.borrow_mut().take())
        .unwrap_or_default();
    (out, stats, opp)
}

#[cfg(test)]
fn trace_op(build_entry: impl FnOnce() -> String) {
    OP_TRACE.with(|cell| {
        if let Some(entries) = cell.borrow_mut().as_mut() {
            entries.push(build_entry());
        }
    });
}

/// Captures emitted DXIL intrinsic names and handle annotations while `run` executes.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn recording<T>(run: impl FnOnce() -> T) -> (T, Vec<String>) {
    OP_TRACE.with(|cell| *cell.borrow_mut() = Some(Vec::new()));
    let value = run();
    let trace = OP_TRACE
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();
    (value, trace)
}
