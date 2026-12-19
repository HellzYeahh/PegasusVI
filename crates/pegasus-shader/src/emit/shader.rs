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

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    /// DXIL `ForceEarlyDepthStencil` entry flag (metadata-only, no `SFI0` bit).
    pub const EARLY_DEPTH: u64 = 0x0008;
    pub const STENCIL_REF: u64 = 1 << 11;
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

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Null-slot sentinel capping dynamic `ResourceHeap` indices to the title's
/// descriptor partition (`0` disables clamping; host-reserved slots sit above).
static TITLE_VIEW_BOUND: AtomicU32 = AtomicU32::new(0);

/// Sets the dynamic title view-heap clamp sentinel ([`TITLE_VIEW_BOUND`]).
#[inline]
pub fn set_view_title_limit(limit_slot: u32) {
    TITLE_VIEW_BOUND.store(limit_slot, Ordering::Relaxed);
}

/// Returns the active dynamic title view-heap clamp sentinel (`0` = unclamped).
#[inline]
pub fn view_title_limit() -> u32 {
    TITLE_VIEW_BOUND.load(Ordering::Relaxed)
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
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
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

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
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
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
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
        self.root_srvs.push((slot, h));
        h
    }

    /// Allocates and annotates a root TLAS SRV handle (`t<slot>`, `space 1`)
    /// in the shader entry block for inline DXR 1.1 ray queries.
    pub fn rtas_handle(&mut self, slot_idx: u8) -> V {
        if let Some(&(_, existing)) = self.root_srvs.iter().find(|entry| entry.0 == slot_idx) {
            return existing;
        }
        let reg_v = self.m.i32(u32::from(slot_idx));
        let bind_desc = [reg_v, reg_v, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind_agg = self.m.aggregate(self.t.bind, &bind_desc);
        let non_uniform = self.m.bool(false);
        let entry_blk = self.entry;
        let raw_handle = self.op(
            entry_blk,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind_agg, reg_v, non_uniform],
        );
        // DXIL resource shape 16 = RaytracingAccelerationStructure.
        let annotated = self.annotate(entry_blk, raw_handle, 16, 0);
        self.add_flags(flags::RAW_BUFFERS | flags::RAYTRACING_TIER_1_1);
        self.root_srvs.push((slot_idx, annotated));
        annotated
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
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
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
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
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        self.annotate(block, h, 14 | cmp, 0)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        #[cfg(test)]
        trace_op(|| format!("handle {props0:#x} {props1:#x}"));
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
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
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        let limit = VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed);
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler && limit != 0 {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(
                block,
                "binary.i32",
                Attr::ReadNone,
                i32t,
                40,
                &[index, null],
            );
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(
                block,
                "binary.i32",
                Attr::ReadNone,
                i32t,
                40,
                &[index, last],
            );
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        #[cfg(test)]
        HEAP_HANDLES.with(|log| log.borrow_mut().push((sampler, nonuniform)));
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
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
    pub fn finish_with_root_srvs(mut self) -> (Vec<u8>, Vec<u8>) {
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses).
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        if passes != 0 {
            self.m.optimise(passes);
            let used = self.m.usage();
            for (flag, used) in [
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::NATIVE_16BIT, used.native_16bit),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
            ] {
                if !used {
                    self.flags &= !flag;
                }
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
                && !self.m.usage().raw_buffers
            {
                self.flags &= !flags::RAW_BUFFERS;
            }
        }
        let final_root_srvs: Vec<u8> = self.root_srvs.iter().map(|r| r.0).collect();
        #[cfg(test)]
        LAST_OP_STATS.with(|cell| {
            if let Some(entry) = cell.borrow_mut().as_mut() {
                *entry = (self.m.op_stats(), self.m.opportunity_stats());
            }
        });
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
            || !self.promoted_cbvs.is_empty()
            || !self.promoted_raw_srvs.is_empty()
            || !self.promoted_srvs.is_empty()
            || !self.promoted_uavs.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            if !self.root_cbvs.is_empty() || !self.promoted_cbvs.is_empty() {
                let blob = self.m.array(16384, self.t.i32);
                let ty = self.m.named_struct("RootCbv", vec![blob]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                for (slot, _) in self.root_cbvs.clone() {
                    let ops = vec![
                        Some(i32c(&mut self, cbv_list.len() as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 65536)),
                        None,
                    ];
                    cbv_list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 2,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 13,
                    });
                }
                let mut promoted_cbvs = self.promoted_cbvs.clone();
                promoted_cbvs.sort_by_key(|&(reg, _, _)| reg);
                for (reg, size_bytes, _) in promoted_cbvs {
                    let dwords = (size_bytes / 4).max(4);
                    let arr = self.m.array(dwords, self.t.i32);
                    let pty = self.m.named_struct(&format!("PromotedCbv{reg}"), vec![arr]);
                    let pp = self.m.ptr(pty);
                    let pu = self.m.undef(pp);
                    let ops = vec![
                        Some(i32c(&mut self, cbv_list.len() as u32)),
                        Some(self.m.md_value(pu)),
                        Some(empty),
                        Some(i32c(&mut self, PROMOTED_SPACE)),
                        Some(i32c(&mut self, reg)),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, size_bytes)),
                        None,
                    ];
                    cbv_list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 2,
                        space: PROMOTED_SPACE,
                        register: reg,
                        dxil_kind: 13,
                    });
                }
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            if !self.root_srvs.is_empty()
                || !self.promoted_raw_srvs.is_empty()
                || !self.promoted_srvs.is_empty()
            {
                let mut list = Vec::new();
                if !self.root_srvs.is_empty() || !self.promoted_raw_srvs.is_empty() {
                    let ty = self
                        .m
                        .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                    let p = self.m.ptr(ty);
                    let u = self.m.undef(p);
                    for (slot, _) in self.root_srvs.clone() {
                        // Emit RTAS shape (16) + element-type i32 tag for ray-query TLAS slots.
                        let (srv_var, srv_shape, srv_props) = if super::sites::is_rtas_slot(slot) {
                            let rtas_struct = self.m.named_struct(
                                "struct.RaytracingAccelerationStructure",
                                vec![self.t.i32],
                            );
                            let rtas_ptr = self.m.ptr(rtas_struct);
                            let tag_key = i32c(&mut self, 0);
                            let tag_val = i32c(&mut self, 4);
                            let elem_tag = self.m.md_node(vec![Some(tag_key), Some(tag_val)]);
                            (self.m.undef(rtas_ptr), 16u32, Some(elem_tag))
                        } else {
                            (u, 11u32, None)
                        };
                        let ops = vec![
                            Some(i32c(&mut self, list.len() as u32)),
                            Some(self.m.md_value(srv_var)),
                            Some(empty),
                            Some(i32c(&mut self, ROOT_CBV_SPACE)),
                            Some(i32c(&mut self, u32::from(slot))),
                            Some(i32c(&mut self, 1)),
                            Some(i32c(&mut self, srv_shape)),
                            Some(i32c(&mut self, 0)),
                            srv_props,
                        ];
                        list.push(Some(self.m.md_node(ops)));
                        bindings.push(Binding {
                            kind: 4,
                            space: ROOT_CBV_SPACE,
                            register: u32::from(slot),
                            dxil_kind: srv_shape,
                        });
                    }
                    let mut promoted_raw_srvs = self.promoted_raw_srvs.clone();
                    promoted_raw_srvs.sort_by_key(|&(reg, _)| reg);
                    for (reg, _) in promoted_raw_srvs {
                        let ops = vec![
                            Some(i32c(&mut self, list.len() as u32)),
                            Some(self.m.md_value(u)),
                            Some(empty),
                            Some(i32c(&mut self, PROMOTED_SPACE)),
                            Some(i32c(&mut self, reg)),
                            Some(i32c(&mut self, 1)),
                            Some(i32c(&mut self, 11)), // shape 11 = RawBuffer
                            Some(i32c(&mut self, 0)),
                            None,
                        ];
                        list.push(Some(self.m.md_node(ops)));
                        bindings.push(Binding {
                            kind: 4, // PSVResType::SRVRaw
                            space: PROMOTED_SPACE,
                            register: reg,
                            dxil_kind: 11,
                        });
                    }
                }
                let mut promoted_srvs = self.promoted_srvs.clone();
                promoted_srvs.sort_by_key(|&(reg, _, _, _)| reg);
                for (reg, shape, comp_ty, _) in promoted_srvs {
                    let elem_code = comp_ty & 0xFF;
                    let elem_ty = match elem_code {
                        4 | 5 => self.t.i32,
                        _ => self.t.f32,
                    };
                    let vec4 = self.m.vector(4, elem_ty);
                    let shape_name = match shape {
                        1 => "Texture1D",
                        2 => "Texture2D",
                        4 => "Texture3D",
                        5 => "TextureCube",
                        6 => "Texture1DArray",
                        7 => "Texture2DArray",
                        _ => "Texture2D",
                    };
                    let tex_struct = self
                        .m
                        .named_struct(&format!("class.{shape_name}.{elem_code}"), vec![vec4]);
                    let tex_ptr = self.m.ptr(tex_struct);
                    let tex_var = self.m.undef(tex_ptr);
                    let tag_key = i32c(&mut self, 0);
                    let tag_val = i32c(&mut self, elem_code);
                    let elem_tag = self.m.md_node(vec![Some(tag_key), Some(tag_val)]);
                    let ops = vec![
                        Some(i32c(&mut self, list.len() as u32)),
                        Some(self.m.md_value(tex_var)),
                        Some(empty),
                        Some(i32c(&mut self, PROMOTED_SPACE)),
                        Some(i32c(&mut self, reg)),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, shape)),
                        Some(i32c(&mut self, 0)),
                        Some(elem_tag),
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 3, // PSVResType::SRVTyped
                        space: PROMOTED_SPACE,
                        register: reg,
                        dxil_kind: shape,
                    });
                }
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() || !self.promoted_uavs.is_empty() {
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                if !self.root_uavs.is_empty() {
                    let ty = self
                        .m
                        .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                    let p = self.m.ptr(ty);
                    let u = self.m.undef(p);
                    for (slot, _) in self.root_uavs.clone() {
                        // Id, variable, name, space, lower bound, range size,
                        // shape (11: raw buffer), globally coherent, counter,
                        // rasterizer ordered, no extra properties.
                        let ops = vec![
                            Some(i32c(&mut self, list.len() as u32)),
                            Some(self.m.md_value(u)),
                            Some(empty),
                            Some(i32c(&mut self, ROOT_CBV_SPACE)),
                            Some(i32c(&mut self, u32::from(slot))),
                            Some(i32c(&mut self, 1)),
                            Some(i32c(&mut self, 11)),
                            Some(no),
                            Some(no),
                            Some(no),
                            None,
                        ];
                        list.push(Some(self.m.md_node(ops)));
                        bindings.push(Binding {
                            kind: 7,
                            space: ROOT_CBV_SPACE,
                            register: u32::from(slot),
                            dxil_kind: 11,
                        });
                    }
                }
                let mut promoted_uavs = self.promoted_uavs.clone();
                promoted_uavs.sort_by_key(|&(reg, _, _, _)| reg);
                for (reg, shape, comp_ty, _) in promoted_uavs {
                    let elem_code = comp_ty & 0xFF;
                    let elem_ty = match elem_code {
                        4 | 5 => self.t.i32,
                        _ => self.t.f32,
                    };
                    let vec4 = self.m.vector(4, elem_ty);
                    let shape_name = match shape {
                        1 => "RWTexture1D",
                        2 => "RWTexture2D",
                        4 => "RWTexture3D",
                        6 => "RWTexture1DArray",
                        7 => "RWTexture2DArray",
                        _ => "RWTexture2D",
                    };
                    let tex_struct = self
                        .m
                        .named_struct(&format!("class.{shape_name}.{elem_code}"), vec![vec4]);
                    let tex_ptr = self.m.ptr(tex_struct);
                    let tex_var = self.m.undef(tex_ptr);
                    let tag_key = i32c(&mut self, 0);
                    let tag_val = i32c(&mut self, elem_code);
                    let elem_tag = self.m.md_node(vec![Some(tag_key), Some(tag_val)]);
                    let ops = vec![
                        Some(i32c(&mut self, list.len() as u32)),
                        Some(self.m.md_value(tex_var)),
                        Some(empty),
                        Some(i32c(&mut self, PROMOTED_SPACE)),
                        Some(i32c(&mut self, reg)),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, shape)),
                        Some(no),
                        Some(no),
                        Some(no),
                        Some(elem_tag),
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 6, // PSVResType::UAVTyped
                        space: PROMOTED_SPACE,
                        register: reg,
                        dxil_kind: shape,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them in class order: CBVs (2), samplers (1), SRVs (3/4), UAVs (6/7/8/9).
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                6 | 7 | 8 | 9 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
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
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(group_dims) = self.host_threads() {
            let t = group_dims.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("pegasus");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        self.m.native_16bit = self.flags & flags::NATIVE_16BIT != 0;
        // Normalize multi-latch loops to single latches for downstream SPIR-V/DXIL backends.
        self.m.single_latches(); // required by dxil-spirv structurizer
        let bitcode = self.m.write();
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::UAVS_AT_EVERY_STAGE != 0 {
            features |= 0x4;
        }
        if self.flags & flags::USE_64_UAVS != 0 {
            features |= 0x8;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::ROVS != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::NATIVE_16BIT != 0 {
            features |= 0x4_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        if (self.flags & flags::RAYTRACING_TIER_1_1) != 0 {
            features |= 0x0010_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.host_threads().unwrap_or([0; 3]),
            wave_size: self.wave_size,
        });
        let hash = [0u8; 20];
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        (container::build(&parts), final_root_srvs)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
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
    fn op_cache_and_uncached_emission_write_the_same_bytes() {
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
