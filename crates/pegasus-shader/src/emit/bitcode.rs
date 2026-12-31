//! DXIL uses LLVM 3.7 unabbreviated records (codes from LLVM's
//! `LLVMBitCodes.h`). The builder keeps type handles in first-use order.
//! A [`V`] indexes one IR table, independent of its eventual bitcode ID.
//! [`Module::write`] resolves globals, functions, constants, then non-void
//! results in the serialized block order.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

mod compiler4;
pub(crate) mod compiler41;
mod compiler5;
pub(in crate::emit) mod compiler6;
pub(in crate::emit) mod compiler61;
pub(in crate::emit) mod driver_guards;
pub mod opt;
pub(super) mod pairs;
mod pegasus_opt;

#[cfg(test)]
pub(crate) use compiler4::C4Forensics;

/// Fast deterministic 64-bit mixer for internal lookup tables whose iteration
/// order never affects emitted bitcode.
#[derive(Default)]
pub(super) struct MixHasher(u64);

pub(super) type FxHasher = MixHasher;

impl MixHasher {
    const SALT_LO: u64 = 0xA076_1D64_78BD_642F;
    const SALT_HI: u64 = 0xE703_7ED1_A0B4_28DB;

    #[inline]
    pub(super) fn mix(&mut self, lane: u64) {
        let wide = u128::from(self.0 ^ lane ^ Self::SALT_LO) * u128::from(Self::SALT_HI);
        self.0 = (wide as u64) ^ ((wide >> 64) as u64);
    }
}

impl Hasher for MixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut iter = bytes.chunks_exact(8);
        for chunk in &mut iter {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(chunk);
            self.mix(u64::from_le_bytes(buf));
        }
        let tail = iter.remainder();
        if !tail.is_empty() {
            let mut padded = [0u8; 8];
            padded[..tail.len()].copy_from_slice(tail);
            self.mix(u64::from_le_bytes(padded) ^ ((tail.len() as u64) << 56));
        }
    }

    #[inline]
    fn write_u8(&mut self, val: u8) {
        self.mix(u64::from(val));
    }
    #[inline]
    fn write_u16(&mut self, val: u16) {
        self.mix(u64::from(val));
    }
    #[inline]
    fn write_u32(&mut self, val: u32) {
        self.mix(u64::from(val));
    }
    #[inline]
    fn write_u64(&mut self, val: u64) {
        self.mix(val);
    }
    #[inline]
    fn write_usize(&mut self, val: usize) {
        self.mix(val as u64);
    }
    #[inline]
    fn write_i64(&mut self, val: i64) {
        self.mix(val as u64);
    }
}

pub(in crate::emit) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(pub(in crate::emit) u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(in crate::emit) enum TypeDef {
    Void,
    Int(u32),
    Half,
    Float,
    Double,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Vector(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
pub(in crate::emit) struct Global {
    pub(in crate::emit) name: String,
    pub(in crate::emit) ty: Ty,
    /// Its pointer type.
    pub(in crate::emit) ptr: Ty,
    pub(in crate::emit) space: u32,
    /// An internal constant with this initialiser (a constant table).
    pub(in crate::emit) init: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(in crate::emit) enum Const {
    Int(i64),
    Float(u32),
    Half(u16),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    FpTrunc = 7,
    FpExt = 8,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    // Constant float predicates (FALSE / TRUE) are folded to boolean constants
    // directly because WARP rejects them and DXC never emits them.
    #[allow(dead_code)]
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub const ONE: u8 = 6;
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    #[allow(dead_code)]
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
pub(in crate::emit) enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
pub(in crate::emit) struct Inst {
    pub(in crate::emit) ty: Ty,
    pub(in crate::emit) op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
pub(in crate::emit) struct Block {
    pub(in crate::emit) phis: Vec<u32>,
    pub(in crate::emit) body: Vec<u32>,
    pub(in crate::emit) term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

pub(in crate::emit) struct Func {
    pub(in crate::emit) name: String,
    pub(in crate::emit) ty: Ty,
    pub(in crate::emit) attr: Option<Attr>,
    pub(in crate::emit) body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[cfg(test)]
#[derive(Default, Debug, Clone)]
pub(crate) struct P24DiagStats {
    pub total_insts: usize,
    pub blocks: usize,
    pub loops: usize,
    pub raw_total: usize,
    pub raw_t252: usize,
    pub raw_t253: usize,
    pub raw_t254: usize,
    pub raw_t255: usize,
    pub raw_space2: usize,
    pub raw_heap_inline: usize,
    pub raw_heap_other: usize,
    pub raw_root_other: usize,
    pub raw_masks: [usize; 4], // m=1, 3, 7, 15 (idx 0,1,2,3)
    pub raw_adj_same_blk: usize,
    pub raw_adj_same_blk_const: usize,
    pub raw_dup_same_key: usize,
    pub cbuf_total: usize,
    pub cbuf_userdata: usize,
    pub cbuf_root: usize,
    pub cbuf_space2: usize,
    pub cbuf_heap: usize,
    pub cbuf_dup_same_key: usize,
    pub heap_handles: usize,
    pub heap_handles_nonunif: usize,
    pub heap_handles_dup: usize,
    pub annotate_handles: usize,
    pub selects_total: usize,
    pub select_legmul2: usize,
    pub select_legmul1: usize,
    pub select_shift_wrap: usize,
    pub select_in_heap: usize,
    pub select_other_f32: usize,
    pub select_other_i32: usize,
    pub select_i1: usize,
    pub bitcasts_total: usize,
    pub bitcast_of_raw_extract: usize,
    pub bitcast_of_phi_sel: usize,
    pub phis_total: usize,
    pub umin_total: usize,
    pub umin_buf_limit: usize,
    pub umin_heap_limit: usize,
    pub umin_title_limit: usize,
    pub umin_other: usize,
    pub wave_ops: usize,
    pub peak_live_all: usize,
    pub peak_live_loop: usize,
    pub peak_live_mem: usize,
    pub peak_live_cats: std::collections::BTreeMap<String, usize>,
    pub umin_buf_feeders: std::collections::BTreeMap<String, usize>,
    pub wrap_iult_feeders: std::collections::BTreeMap<String, usize>,
    pub adj_raw_kinds: std::collections::BTreeMap<String, usize>,
    pub bitcast_consumers: std::collections::BTreeMap<String, usize>,
    pub wave_op_kinds: std::collections::BTreeMap<String, usize>,
}

#[cfg(test)]
#[derive(Default, Debug, Clone)]
pub(crate) struct OpportunityStats {
    pub select_legacy_mul: usize,
    pub select_legacy_mul_one_sided: usize,
    pub select_other_f32: usize,
    pub select_i32_bounds_or_ucmp: usize,
    pub select_i32_fcmp: usize,
    pub select_i32_eq_ne: usize,
    pub select_i32_scmp: usize,
    pub select_i32_logic: usize,
    pub select_i32_other: usize,
    pub rawload_shrinkable: usize,
    pub rawload_wasted_lanes: usize,
    pub adjacent_m1_rawloads: usize,
    pub dup_rawload_same_const_off: usize,
    pub heap_handles: usize,
    pub dup_heap_handles: usize,
    pub nonuniform_heap_handles: usize,
    pub annotate_handles: usize,
    pub dup_annotate_handles: usize,
    pub umin_buf_limit: usize,
    pub umin_heap_limit: usize,
    pub umin_title_limit: usize,
    pub umin_other_const: usize,
    pub umin_dynamic: usize,
    pub lshr_shl_same_k: usize,
    pub shl_lshr_same_k: usize,
    pub add_add_const: usize,
    pub and_and_const: usize,
    pub bitcast_of_phi_or_select: usize,
}

/// Lazily populated slots for frequent primitive types; preserves exact first-use
/// order in `Module::types` while bypassing map hashing on hot lookups.
#[derive(Default)]
struct ScalarTypeCache {
    slots: [Option<Ty>; 6],
}

impl ScalarTypeCache {
    const VOID: usize = 0;
    const I1: usize = 1;
    const I8: usize = 2;
    const I16: usize = 3;
    const I32: usize = 4;
    const F32: usize = 5;

    #[inline]
    fn slot_for(def: &TypeDef) -> Option<usize> {
        match *def {
            TypeDef::Void => Some(Self::VOID),
            TypeDef::Int(1) => Some(Self::I1),
            TypeDef::Int(8) => Some(Self::I8),
            TypeDef::Int(16) => Some(Self::I16),
            TypeDef::Int(32) => Some(Self::I32),
            TypeDef::Float => Some(Self::F32),
            _ => None,
        }
    }

    #[inline]
    fn get(&self, slot: usize) -> Option<Ty> {
        self.slots[slot]
    }

    #[inline]
    fn latch(&mut self, def: &TypeDef, ty: Ty) {
        if let Some(slot) = Self::slot_for(def) {
            self.slots[slot] = Some(ty);
        }
    }
}

#[derive(Default)]
pub(crate) struct Module {
    pub(in crate::emit) types: Vec<TypeDef>,
    type_ids: FastMap<TypeDef, u32>,
    scalars: ScalarTypeCache,
    pub(in crate::emit) consts: Vec<(Ty, Const)>,
    const_ids: FastMap<(Ty, Const), u32>,
    pub(in crate::emit) globals: Vec<Global>,
    pub(in crate::emit) funcs: Vec<Func>,
    func_ids: FastMap<String, u32>,
    pub(in crate::emit) insts: Vec<Inst>,
    pub(in crate::emit) blocks: Vec<Block>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    /// Attach `"fp32-denorm-mode"="ftz"` attribute group to the entry point.
    pub(crate) fp32_ftz: bool,
    /// LLVM 3.7 `FastMathFlags` emitted on `TypeDef::Float` binary ops (`0` = strict IEEE, `0x1F` = `fast`).
    pub(crate) fast_math: u64,
    /// Use the native 16-bit data layout (`i8:8-i16:16-f16:16`) required with `SHADER_FLAG_USE_NATIVE_LOW_PRECISION`.
    pub(crate) native_16bit: bool,
    /// Enable `dx.op.binary.i32` `UMin` constant folding and upper-bound elision.
    pub(crate) opt_umin_bounds: bool,
    /// Disable Compiler 3.0 VGPR occupancy diet (`PEGASUS_OPT_VGPR_DIET=0` kill-switch).
    pub(crate) opt_vgpr_diet_off: bool,
    /// Pass 24B Compiler 3.x optimization bitmask (`PEGASUS_P24_OPT`).
    pub(crate) opt_p24_mask: u32,
    /// Compiler 4.0 optimization bitmask (`PEGASUS_C4_OPT`).
    pub(crate) opt_c4_mask: u32,
    /// Compiler 4.1 optimization bitmask (`PEGASUS_C41_OPT`).
    pub(crate) opt_c41_mask: u32,
    /// Compiler 5.0 optimization bitmask (`PEGASUS_C5_OPT`).
    pub(crate) opt_c5_mask: u32,
    /// Compiler 6.0 optimization bitmask (`PEGASUS_C6_OPT`).
    pub(crate) opt_c6_mask: u32,
    /// Compiler 6.1 optimization bitmask (`PEGASUS_C61_MASK`).
    pub(crate) opt_c61_mask: u32,
    /// Active post-opt NVIDIA / cross-vendor driver correctness guard bitmask (`PEGASUS_DRIVER_GUARDS`).
    pub(crate) opt_driver_guards: u32,
    /// Opt-in full aggressive `DG_NUMBERS` compare & store wrapping (`PEGASUS_DG_NUMBERS_FULL=1`).
    pub(crate) opt_dg_numbers_full: bool,
    /// Per-shader algorithmic tuning bitmask (`PEGASUS_TUNING_MASK`).
    pub(crate) opt_tuning_mask: u32,
    /// Retail Rockstar shader bugfix bitmask (`PEGASUS_CORRECTIONS_MASK`).
    pub(crate) opt_corrections_mask: u32,
    /// Host adapter supports `D3D12_FILTER_MINIMUM_*` reduction samplers (`C61_LEAST_TEXEL`).
    pub(crate) opt_min_filter_supported: bool,
    /// Host supports SM 6.2 native 16-bit shader ops (`half` / `i16`).
    pub(crate) opt_native_16bit: bool,
    /// Host view-heap null slot limit (`view_heap_limit()`, `0` = unknown/unclamped).
    pub(crate) opt_view_heap_limit: u32,
    /// Whether wide multi-lane `rawBufferLoad` coalescing is preferred (`host_float_bits() != 0`).
    pub(crate) opt_wide_raw_loads: bool,
    /// True for pixel shaders (guards helper-lane-sensitive wave reductions).
    pub(crate) opt_is_pixel: bool,
    /// True for mesh shaders (keeps mesh blocks structured for `fold_mesh_wave32`).
    pub(crate) opt_is_mesh: bool,
    /// Enables AMD RDNA 2 / AMD safety passes (post-opt `WaveReadLaneFirst` heap clamp
    /// and plain boolean branch lowering).
    pub(crate) opt_amd_rdna2_safe: bool,
}

/// IDs are offsets in append-only tables during construction. A lookup hit
/// must never append, and map iteration must never determine emission order.
#[inline]
fn append_indexed<T>(table: &mut Vec<T>, item: T) -> u32 {
    let id = u32::try_from(table.len()).expect("bitcode table exceeds 32-bit index range");
    table.push(item);
    id
}

impl V {
    fn constant_id(self) -> Option<u32> {
        match self {
            Self::Const(id) => Some(id),
            _ => None,
        }
    }
}

impl Module {
    fn ty(&mut self, def: TypeDef) -> Ty {
        let id = self.type_ids.entry(def).or_insert_with_key(|key| {
            let index = append_indexed(&mut self.types, key.clone());
            self.scalars.latch(key, Ty(index));
            index
        });
        Ty(*id)
    }

    pub fn void(&mut self) -> Ty {
        self.scalars
            .get(ScalarTypeCache::VOID)
            .unwrap_or_else(|| self.ty(TypeDef::Void))
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        let cached = match bits {
            1 => self.scalars.get(ScalarTypeCache::I1),
            8 => self.scalars.get(ScalarTypeCache::I8),
            16 => self.scalars.get(ScalarTypeCache::I16),
            32 => self.scalars.get(ScalarTypeCache::I32),
            _ => None,
        };
        cached.unwrap_or_else(|| self.ty(TypeDef::Int(bits)))
    }
    pub fn half(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }
    pub fn float(&mut self) -> Ty {
        self.scalars
            .get(ScalarTypeCache::F32)
            .unwrap_or_else(|| self.ty(TypeDef::Float))
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ptr_in(to, 0)
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn vector(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Vector(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.scalars.get(ScalarTypeCache::VOID) == Some(t)
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        let id = self
            .const_ids
            .entry((ty, c))
            .or_insert_with_key(|key| append_indexed(&mut self.consts, key.clone()));
        V::Const(*id)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }

    // Sign-extend the source bit pattern before interning. The same rule
    // makes true an i1 with payload -1 and keeps differently sized -1s apart.
    #[inline]
    fn integer_bits<const WIDTH: u32>(&mut self, raw: u32) -> V {
        let shift = u32::BITS - WIDTH;
        let extended = ((raw << shift) as i32) >> shift;
        let ty = self.int(WIDTH);
        self.int_const(ty, i64::from(extended))
    }

    pub fn i32(&mut self, v: u32) -> V {
        self.integer_bits::<32>(v)
    }
    pub fn i16(&mut self, v: u16) -> V {
        self.integer_bits::<16>(u32::from(v))
    }
    pub fn i8(&mut self, v: u8) -> V {
        self.integer_bits::<8>(u32::from(v))
    }
    pub fn bool(&mut self, v: bool) -> V {
        self.integer_bits::<1>(u32::from(v))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn f16(&mut self, bits: u16) -> V {
        let t = self.half();
        self.constant(t, Const::Half(bits))
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// Aggregate operands are local constant indices until serialization.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|value| value.constant_id().expect("aggregate of a non-constant"));
        self.constant(ty, Const::Aggregate(ids.collect()))
    }

    pub fn int_value(&self, v: V) -> Option<i64> {
        let (_, value) = &self.consts[v.constant_id()? as usize];
        if let Const::Int(n) = value {
            return Some(*n);
        }
        None
    }

    /// Resolves an `f32` constant, peeling through any `bitcast` chain from `i32`.
    pub fn float_k(&self, val: V) -> Option<f32> {
        let mut cursor = val;
        loop {
            match cursor {
                V::Const(cid) => {
                    let (cty, ref cdata) = self.consts[cid as usize];
                    return match *cdata {
                        Const::Float(raw) => Some(f32::from_bits(raw)),
                        Const::Int(raw) if self.types[cty.0 as usize] == TypeDef::Int(32) => {
                            Some(f32::from_bits(raw as u32))
                        }
                        _ => None,
                    };
                }
                V::Inst(iid) => {
                    let Op::Cast(Cast::Bitcast, src) = self.insts[iid as usize].op else {
                        return None;
                    };
                    cursor = src;
                }
                _ => return None,
            }
        }
    }

    #[cfg(all(test, windows))]
    fn decode_typed_buffer_call(&self, inst: &Inst) -> Option<(&str, [i64; 2], Option<i64>)> {
        let Op::Call(callee, call_args) = &inst.op else {
            return None;
        };
        let fn_name = self.funcs[*callee as usize].name.as_str();
        let is_store = fn_name.starts_with("dx.op.bufferStore.");
        if !is_store && !fn_name.starts_with("dx.op.bufferLoad.") {
            return None;
        }
        let V::Inst(handle_id) = *call_args.get(1)? else {
            return None;
        };
        let Op::Call(ann_callee, ann_args) = &self.insts[handle_id as usize].op else {
            return None;
        };
        if self.funcs[*ann_callee as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(prop_cid) = *ann_args.get(2)? else {
            return None;
        };
        let Const::Aggregate(elems) = &self.consts[prop_cid as usize].1 else {
            return None;
        };
        let &[kind_cid, fmt_cid] = elems.as_slice() else {
            return None;
        };
        let kind_val = self.int_value(V::Const(kind_cid))?;
        let fmt_val = self.int_value(V::Const(fmt_cid))?;
        let write_mask = is_store
            .then(|| call_args.last().and_then(|&last| self.int_value(last)))
            .flatten();
        Some((fn_name, [kind_val, fmt_val], write_mask))
    }

    #[cfg(all(test, windows))]
    pub(super) fn typed_buffer_accesses(
        &self,
    ) -> impl Iterator<Item = (&str, [i64; 2], Option<i64>)> {
        self.insts
            .iter()
            .filter_map(move |inst| self.decode_typed_buffer_call(inst))
    }

    #[cfg(test)]
    pub(super) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    #[cfg(test)]
    pub(super) fn block_term(&self, blk: usize) -> Option<Term> {
        self.blocks.get(blk).and_then(|b| b.term)
    }

    #[cfg(test)]
    pub(super) fn block_dx_ops(&self, blk: usize) -> Vec<(V, i64)> {
        let Some(block) = self.blocks.get(blk) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for &inst_id in &block.body {
            if let Op::Call(fn_id, ref args) = self.insts[inst_id as usize].op
                && self.funcs[fn_id as usize].name.starts_with("dx.op.")
                && let Some(&first_arg) = args.first()
                && let Some(opcode) = self.int_value(first_arg)
            {
                out.push((V::Inst(inst_id), opcode));
            }
        }
        out
    }

    #[cfg(test)]
    pub(super) fn cmp_eq_const_lhs(&self, cond: V, rhs_val: i64) -> Option<V> {
        let V::Inst(id) = cond else {
            return None;
        };
        let Op::Cmp(pred::EQ, lhs, rhs) = self.insts[id as usize].op else {
            return None;
        };
        if self.int_value(rhs) == Some(rhs_val) {
            Some(lhs)
        } else if self.int_value(lhs) == Some(rhs_val) {
            Some(rhs)
        } else {
            None
        }
    }

    /// Late annotation fixups replace a payload in place. Keep both original
    /// lookup keys bound to their own slots, including the placeholder key.
    pub fn replace_const(&mut self, old: V, new: V) {
        if let Some((dest, src)) = old.constant_id().zip(new.constant_id()) {
            self.consts[dest as usize] = self.consts[src as usize].clone();
        }
    }

    /// Allocation-free lookup for a previously declared `dx.op.<name>` matching
    /// exact return type and `[opcode_ty, type_of(args)...]` signature.
    pub(crate) fn existing_dx_op(&self, name: &str, ret: Ty, op_ty: Ty, args: &[V]) -> Option<V> {
        const PREFIX: &[u8] = b"dx.op.";
        let total_len = PREFIX.len() + name.len();
        let mut stack_name = [0u8; 96];
        let fn_idx = if total_len <= stack_name.len() {
            stack_name[..PREFIX.len()].copy_from_slice(PREFIX);
            stack_name[PREFIX.len()..total_len].copy_from_slice(name.as_bytes());
            let sym = std::str::from_utf8(&stack_name[..total_len]).ok()?;
            *self.func_ids.get(sym)?
        } else {
            let mut heap_name = String::with_capacity(total_len);
            heap_name.push_str("dx.op.");
            heap_name.push_str(name);
            *self.func_ids.get(heap_name.as_str())?
        };
        let decl_ty = self.funcs[fn_idx as usize].ty;
        let TypeDef::Func(decl_ret, ref decl_params) = self.types[decl_ty.0 as usize] else {
            return None;
        };
        let sig_ok = decl_ret == ret
            && decl_params.len() == args.len() + 1
            && decl_params[0] == op_ty
            && decl_params[1..]
                .iter()
                .zip(args)
                .all(|(&param_ty, &arg_val)| param_ty == self.type_of(arg_val));
        sig_ok.then_some(V::Func(fn_idx))
    }

    /// Function identity is the symbol. On a repeat request the original
    /// type, attributes and definition status all continue to apply.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        // Borrow the name on the common hit path to avoid allocating a key.
        let id = self.func_ids.get(name).copied().unwrap_or_else(|| {
            let decl = Func {
                name: name.into(),
                ty,
                attr,
                body,
            };
            let id = append_indexed(&mut self.funcs, decl);
            self.func_ids.insert(name.into(), id);
            id
        });
        V::Func(id)
    }

    fn declare_global(&mut self, name: &str, ty: Ty, space: u32, init: Option<u32>) -> V {
        let ptr = self.ptr_in(ty, space);
        let global = Global {
            name: name.into(),
            ty,
            space,
            ptr,
            init,
        };
        V::Global(append_indexed(&mut self.globals, global))
    }

    /// External storage, including thread-group shared memory.
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        self.declare_global(name, ty, space, None)
    }

    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let id = init
            .constant_id()
            .expect("a global initialised with a non-constant");
        self.declare_global(name, self.consts[id as usize].0, 0, Some(id))
    }

    pub fn new_block(&mut self) -> usize {
        let id = self.blocks.len();
        self.blocks.push(Block::default());
        id
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Func(id) => {
                // A declaration carries the function type. As a value it has
                // pointer type, which the builder must already have interned.
                let signature = self.funcs[id as usize].ty;
                let pointer = TypeDef::Ptr(signature, 0);
                Ty(*self.type_ids.get(&pointer).expect("function pointer type"))
            }
            V::Const(i) => self.consts[i as usize].0,
            V::Global(i) => self.globals[i as usize].ptr,
            V::Inst(i) => self.insts[i as usize].ty,
        }
    }

    fn value_def(&self, value: V) -> &TypeDef {
        &self.types[self.type_of(value).0 as usize]
    }

    /// Keep insertion order within each part of a block. The terminator
    /// remains separate so callers can still append instructions after it.
    #[inline]
    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let block = &mut self.blocks[block];
        let order = if matches!(op, Op::Phi(_)) {
            &mut block.phis
        } else {
            &mut block.body
        };
        let id = append_indexed(&mut self.insts, Inst { ty, op });
        order.push(id);
        V::Inst(id)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        self.push(block, self.type_of(a), Op::Bin(op, a, b))
    }

    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }

    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let boolean = self.int(1);
        self.push(block, boolean, Op::Cmp(pred, a, b))
    }

    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        self.push(block, self.type_of(t), Op::Select(c, t, f))
    }

    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let field = match self.value_def(agg) {
            TypeDef::Array(_, element) => *element,
            TypeDef::Struct(_, fields) => fields[index as usize],
            other => panic!("extractvalue from {other:?}"),
        };
        self.push(block, field, Op::Extract(agg, index))
    }

    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let id = match f {
            V::Func(id) => id,
            _ => panic!("call of a non-function"),
        };
        let declaration = &self.funcs[id as usize];
        let result = match &self.types[declaration.ty.0 as usize] {
            TypeDef::Func(ret, _) => *ret,
            actual => panic!("call of a non-function: function {id} has type {actual:?}"),
        };
        self.push(block, result, Op::Call(id, args))
    }

    /// Reserve the result before any incoming back-edge values exist.
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        self.push(block, ty, Op::Phi(Vec::new()))
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }

    fn pointee(&self, ptr: V, operation: &str) -> (Ty, u32) {
        match *self.value_def(ptr) {
            TypeDef::Ptr(target, space) => (target, space),
            _ => panic!("{operation} a non-pointer"),
        }
    }

    /// Index the array through its original address space. The leading GEP
    /// index always selects the array itself.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let (array, space) = self.pointee(ptr, "element of");
        let result = match self.types[array.0 as usize] {
            TypeDef::Array(_, element) => self.ptr_in(element, space),
            _ => panic!("element of a non-array"),
        };
        let indices = vec![self.i32(0), index];
        self.push(block, result, Op::Gep(array, ptr, indices))
    }

    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let (value, _) = self.pointee(ptr, "load from");
        self.push(block, value, Op::Load(ptr))
    }

    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let no_result = self.void();
        self.push(block, no_result, Op::Store(ptr, value));
    }

    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        self.push(block, self.type_of(value), Op::AtomicRmw(op, ptr, value))
    }

    /// LLVM returns {old value, success}. The shader only consumes field 0.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let fields = vec![self.type_of(new), self.int(1)];
        let result = self.ty(TypeDef::Struct(None, fields));
        let pair = self.push(block, result, Op::CmpXchg(ptr, expected, new));
        self.extract(block, pair, 0)
    }

    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// Returns the terminator assigned to `blk`, if finalized.
    pub fn term(&self, blk: usize) -> Option<Term> {
        self.blocks.get(blk).and_then(|entry| entry.term)
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        Md(append_indexed(&mut self.mds, MdDef::Str(s.into())))
    }

    pub fn md_value(&mut self, v: V) -> Md {
        let node = MdDef::Value(self.type_of(v), v);
        Md(append_indexed(&mut self.mds, node))
    }

    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        Md(append_indexed(&mut self.mds, MdDef::Node(ops)))
    }

    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// Only phi lists consult this mask. Visit the dependencies of each
    /// body instruction and branch condition, including roots outside the
    /// final layout. Drain each root immediately so straight-line code does
    /// not need a worklist as long as the entire function.
    fn live_phis(&self) -> Vec<bool> {
        if self.blocks.iter().all(|b| b.phis.is_empty()) {
            return Vec::new();
        }
        let mut seen = vec![false; self.insts.len()];
        let mut pending = Vec::new();
        let mut enqueue = |value: V, pending: &mut Vec<u32>| {
            if let V::Inst(id) = value
                && !std::mem::replace(&mut seen[id as usize], true)
            {
                pending.push(id);
            }
        };
        for block in &self.blocks {
            let condition = match block.term {
                Some(Term::CondBr(v, ..)) => Some(v),
                _ => None,
            };
            for root in block.body.iter().copied().map(V::Inst).chain(condition) {
                enqueue(root, &mut pending);
                while let Some(id) = pending.pop() {
                    for_each_operand(&self.insts[id as usize].op, |v| enqueue(v, &mut pending));
                }
            }
        }
        seen
    }

    /// Ensures every natural loop header owns a single dedicated back-edge latch
    /// block without altering computed values. Required by downstream DXIL-to-SPIR-V
    /// structurizers (vkd3d-proton) which can diverge on multi-latch loop headers.
    pub(crate) fn single_latches(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        let mut cfg = self.forward_cfg();
        if self.detach_dual_latches(&cfg) {
            cfg = self.forward_cfg();
        }
        self.merge_header_backedges(&cfg);
    }

    /// Splits any block whose conditional terminator simultaneously closes both an
    /// inner and outer loop header by introducing a trampoline latch for the outer header.
    fn detach_dual_latches(&mut self, cfg: &CfgGraph) -> bool {
        let mut any_split = false;
        for &blk_id in &cfg.rpo {
            let Some(Term::CondBr(cond, br_true, br_false)) = self.blocks[blk_id].term else {
                continue;
            };
            if br_true == br_false
                || !cfg.dominates(br_true, blk_id)
                || !cfg.dominates(br_false, blk_id)
            {
                continue;
            }
            let outer_on_true = cfg.dominates(br_true, br_false);
            let outer_hdr = if outer_on_true { br_true } else { br_false };
            let bridge = self.new_block();
            self.terminate(bridge, Term::Br(outer_hdr));
            let hdr_phis = self.blocks[outer_hdr].phis.clone();
            for phi_id in hdr_phis {
                if let Op::Phi(entries) = &mut self.insts[phi_id as usize].op {
                    for edge in entries.iter_mut() {
                        if edge.1 == blk_id {
                            edge.1 = bridge;
                        }
                    }
                }
            }
            let updated_term = if outer_on_true {
                Term::CondBr(cond, bridge, br_false)
            } else {
                Term::CondBr(cond, br_true, bridge)
            };
            self.blocks[blk_id].term = Some(updated_term);
            any_split = true;
        }
        any_split
    }

    /// Funnels multiple back-edges targeting the same loop header through one
    /// unified latch block, hoisting back-edge phi operands when they differ.
    fn merge_header_backedges(&mut self, cfg: &CfgGraph) {
        for &hdr in &cfg.rpo {
            let mut sources: Vec<usize> = cfg.preds[hdr]
                .iter()
                .copied()
                .filter(|&pred_blk| cfg.dominates(hdr, pred_blk))
                .collect();
            sources.sort_unstable();
            sources.dedup();
            if sources.len() < 2 {
                continue;
            }
            let unified = self.new_block();
            self.terminate(unified, Term::Br(hdr));
            let hdr_phis = self.blocks[hdr].phis.clone();
            for phi_id in hdr_phis {
                let phi_ty = self.insts[phi_id as usize].ty;
                let Op::Phi(edges) = self.insts[phi_id as usize].op.clone() else {
                    continue;
                };
                let (loop_edges, mut outside_edges): (Vec<_>, Vec<_>) = edges
                    .into_iter()
                    .partition(|&(_, src_blk)| sources.binary_search(&src_blk).is_ok());
                let Some(&(head_val, _)) = loop_edges.first() else {
                    continue;
                };
                let merged_val = if loop_edges.iter().all(|&(val, _)| val == head_val) {
                    head_val
                } else {
                    let latch_phi = self.phi(unified, phi_ty);
                    self.set_phi(latch_phi, loop_edges);
                    latch_phi
                };
                outside_edges.push((merged_val, unified));
                self.set_phi(V::Inst(phi_id), outside_edges);
            }
            let remap_target = |dst: usize| if dst == hdr { unified } else { dst };
            for &src_blk in &sources {
                self.blocks[src_blk].term = match self.blocks[src_blk].term {
                    Some(Term::Br(dst)) => Some(Term::Br(remap_target(dst))),
                    Some(Term::CondBr(cond, dst_t, dst_f)) => {
                        Some(Term::CondBr(cond, remap_target(dst_t), remap_target(dst_f)))
                    }
                    other => other,
                };
            }
        }
    }

    /// Computes forward CFG reverse-postorder, predecessor lists, and immediate dominators.
    pub(super) fn forward_cfg(&self) -> CfgGraph {
        CfgGraph::build(self.blocks.len(), 0, |blk| {
            successors(self.blocks[blk].term)
        })
    }

    #[cfg(test)]
    pub(crate) fn op_stats(&self) -> (usize, std::collections::HashMap<String, usize>) {
        let mut inst_total: usize = 0;
        let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for blk in &self.blocks {
            inst_total += blk.phis.len() + blk.body.len();
            for &id in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[id as usize];
                let ty_tag = match self.types[inst.ty.0 as usize] {
                    TypeDef::Half => ".f16",
                    TypeDef::Float => ".f32",
                    TypeDef::Int(1) => ".i1",
                    TypeDef::Int(16) => ".i16",
                    TypeDef::Int(32) => ".i32",
                    TypeDef::Int(64) => ".i64",
                    _ => "",
                };
                let label = match &inst.op {
                    Op::Bin(b, _, _) => format!("bin:{b:?}{ty_tag}"),
                    Op::Cast(c, _) => format!("cast:{c:?}{ty_tag}"),
                    Op::Cmp(p, _, _) => {
                        if *p < 16 {
                            format!("fcmp({p})")
                        } else {
                            format!("icmp({p})")
                        }
                    }
                    Op::Select(_, _, _) => format!("select{ty_tag}"),
                    Op::Extract(_, lane) => format!("extract.{lane}"),
                    Op::Call(f, args) => {
                        let fname = &self.funcs[*f as usize].name;
                        let code = args.first().and_then(|&v| match v {
                            V::Const(ci) => match self.consts[ci as usize].1 {
                                Const::Int(k) => Some(k as u32),
                                _ => None,
                            },
                            _ => None,
                        });
                        match code {
                            Some(c) => {
                                if (c == 139 || c == 140) && args.len() >= 5 {
                                    let mask_idx = if c == 139 { 4 } else { 8 };
                                    let mask = args.get(mask_idx).and_then(|&v| match v {
                                        V::Const(ci) => match self.consts[ci as usize].1 {
                                            Const::Int(k) => Some(k as u32),
                                            _ => None,
                                        },
                                        _ => None,
                                    });
                                    if let Some(m) = mask {
                                        format!("call:{fname}#{c}[m={m}]")
                                    } else {
                                        format!("call:{fname}#{c}")
                                    }
                                } else {
                                    format!("call:{fname}#{c}")
                                }
                            }
                            None => format!("call:{fname}"),
                        }
                    }
                    Op::Phi(_) => format!("phi{ty_tag}"),
                    Op::Gep(_, _, _) => "gep".to_owned(),
                    Op::Load(_) => format!("load{ty_tag}"),
                    Op::Store(_, _) => "store".to_owned(),
                    Op::AtomicRmw(r, _, _) => format!("atomic:{r:?}"),
                    Op::CmpXchg(_, _, _) => "cmpxchg".to_owned(),
                };
                *counts.entry(label).or_insert(0) += 1;
            }
        }
        (inst_total, counts)
    }

    #[cfg(test)]
    pub(crate) fn opportunity_stats(&self) -> OpportunityStats {
        let mut s = OpportunityStats::default();
        // Count how many times each instruction is used and which extract lanes are read.
        let mut max_extract_lane: Vec<i8> = vec![-1; self.insts.len()];
        let mut extract_mask: Vec<u8> = vec![0; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op
                    && lane < 4
                {
                    max_extract_lane[src as usize] = max_extract_lane[src as usize].max(lane as i8);
                    extract_mask[src as usize] |= 1u8 << lane;
                }
            }
        }

        let mut seen_t252: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
        let mut seen_heap_handle: std::collections::HashSet<(u32, u32)> =
            std::collections::HashSet::new();
        let mut seen_annotate: std::collections::HashSet<(u32, u32)> =
            std::collections::HashSet::new();
        let mut raw_loads_per_block_handle: std::collections::HashMap<
            (usize, u32),
            Vec<(u32, u32)>,
        > = std::collections::HashMap::new();

        for (bi, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[id as usize];
                match &inst.op {
                    Op::Select(cond, t, f) => {
                        let ty = &self.types[inst.ty.0 as usize];
                        if *ty == TypeDef::Float {
                            // Check legacy_mul patterns:
                            // 2-sided: select(or(fcmp(OEQ, a, 0), fcmp(OEQ, b, 0)), 0.0, mul(a, b))
                            // 1-sided: select(fcmp(OEQ, x, 0), 0.0, mul(a, b))
                            let is_mul_f = matches!(f, V::Inst(fi) if matches!(self.insts[*fi as usize].op, Op::Bin(Bin::Mul, _, _)));
                            let is_zero_t = self.float_k(*t) == Some(0.0);
                            let is_leg_mul_2 = is_mul_f
                                && is_zero_t
                                && matches!(cond, V::Inst(ci) if matches!(self.insts[*ci as usize].op, Op::Bin(Bin::Or, _, _)));
                            let is_leg_mul_1 = is_mul_f
                                && is_zero_t
                                && matches!(cond, V::Inst(ci) if matches!(self.insts[*ci as usize].op, Op::Cmp(pred::OEQ, _, _)));
                            if is_leg_mul_2 {
                                s.select_legacy_mul += 1;
                            } else if is_leg_mul_1 {
                                s.select_legacy_mul_one_sided += 1;
                            } else {
                                s.select_other_f32 += 1;
                            }
                        } else if *ty == TypeDef::Int(32) {
                            // Check if cond is icmp(36=IULT) (bounds check!) or fcmp or other
                            if let V::Inst(ci) = cond {
                                match self.insts[*ci as usize].op {
                                    Op::Cmp(36, _, _)
                                    | Op::Cmp(34, _, _)
                                    | Op::Cmp(35, _, _)
                                    | Op::Cmp(37, _, _) => {
                                        s.select_i32_bounds_or_ucmp += 1;
                                    }
                                    Op::Cmp(p, _, _) if p < 16 => s.select_i32_fcmp += 1,
                                    Op::Cmp(32 | 33, _, _) => s.select_i32_eq_ne += 1,
                                    Op::Cmp(_, _, _) => s.select_i32_scmp += 1,
                                    Op::Bin(Bin::And | Bin::Or, _, _) => s.select_i32_logic += 1,
                                    _ => s.select_i32_other += 1,
                                }
                            } else {
                                s.select_i32_other += 1;
                            }
                            let _ = t;
                        }
                    }
                    Op::Call(f, args) => {
                        let fname = &self.funcs[*f as usize].name;
                        let code = args.first().and_then(|&v| self.const_u32(v));
                        if code == Some(139) && fname.starts_with("dx.op.rawBufferLoad") {
                            let mask = args.get(4).and_then(|&v| self.const_u32(v)).unwrap_or(0);
                            if mask > 1 {
                                let needed_max = max_extract_lane[id as usize];
                                let needed_mask = if needed_max >= 0 {
                                    (1u32 << (needed_max + 1)) - 1
                                } else {
                                    0
                                };
                                if needed_mask < mask {
                                    s.rawload_shrinkable += 1;
                                    s.rawload_wasted_lanes +=
                                        (mask.count_ones() - needed_mask.count_ones()) as usize;
                                }
                            }
                            if mask == 1
                                && let (Some(V::Inst(h)), Some(off)) =
                                    (args.get(1), args.get(2).copied())
                            {
                                let off_key = match off {
                                    V::Const(c) => (0u32, self.const_u32(V::Const(c)).unwrap_or(0)),
                                    V::Inst(oi) => match self.insts[oi as usize].op {
                                        Op::Bin(Bin::Add, V::Inst(base), k) => {
                                            (base + 1, self.const_u32(k).unwrap_or(u32::MAX))
                                        }
                                        _ => (oi + 1, 0),
                                    },
                                    _ => (u32::MAX, 0),
                                };
                                raw_loads_per_block_handle
                                    .entry((bi, *h))
                                    .or_default()
                                    .push(off_key);
                                if let V::Const(ci) = off
                                    && !seen_t252.insert((*h, ci))
                                {
                                    s.dup_rawload_same_const_off += 1;
                                }
                            }
                        } else if code == Some(218) && fname == "dx.op.createHandleFromHeap" {
                            s.heap_handles += 1;
                            if args
                                .get(3)
                                .and_then(|&v| self.int_k(v))
                                .is_some_and(|(_, k)| k != 0)
                            {
                                s.nonuniform_heap_handles += 1;
                            }
                            if let (Some(idx), Some(is_samp)) = (args.get(1), args.get(2)) {
                                let k1 = match idx {
                                    V::Inst(i) => *i,
                                    V::Const(c) => 0x8000_0000 | *c,
                                    _ => u32::MAX,
                                };
                                let k2 = match is_samp {
                                    V::Inst(i) => *i,
                                    V::Const(c) => 0x8000_0000 | *c,
                                    _ => u32::MAX,
                                };
                                if !seen_heap_handle.insert((k1, k2)) {
                                    s.dup_heap_handles += 1;
                                }
                            }
                        } else if code == Some(216) && fname == "dx.op.annotateHandle" {
                            s.annotate_handles += 1;
                            if let (Some(h), Some(p)) = (args.get(1), args.get(2)) {
                                let k1 = match h {
                                    V::Inst(i) => *i,
                                    V::Const(c) => 0x8000_0000 | *c,
                                    _ => u32::MAX,
                                };
                                let k2 = match p {
                                    V::Inst(i) => *i,
                                    V::Const(c) => 0x8000_0000 | *c,
                                    _ => u32::MAX,
                                };
                                if !seen_annotate.insert((k1, k2)) {
                                    s.dup_annotate_handles += 1;
                                }
                            }
                        } else if code == Some(40) && fname == "dx.op.binary.i32" {
                            // Categorize UMin clamp target
                            let b = args.get(2).and_then(|&v| self.const_u32(v));
                            match b {
                                Some(0x7fff_ffc0) => s.umin_buf_limit += 1,
                                Some(999_999) | Some(2_097_151) => s.umin_heap_limit += 1,
                                Some(606_782) => s.umin_title_limit += 1,
                                Some(_) => s.umin_other_const += 1,
                                None => s.umin_dynamic += 1,
                            }
                        }
                    }
                    Op::Bin(Bin::LShr, V::Inst(shl_id), k1) => {
                        if let Op::Bin(Bin::Shl, _, k2) = self.insts[*shl_id as usize].op
                            && self.const_u32(*k1).is_some()
                            && self.const_u32(*k1) == self.const_u32(k2)
                        {
                            s.lshr_shl_same_k += 1;
                        }
                    }
                    Op::Bin(Bin::Shl, V::Inst(lshr_id), k1) => {
                        if let Op::Bin(Bin::LShr, _, k2) = self.insts[*lshr_id as usize].op
                            && self.const_u32(*k1).is_some()
                            && self.const_u32(*k1) == self.const_u32(k2)
                        {
                            s.shl_lshr_same_k += 1;
                        }
                    }
                    Op::Bin(Bin::Add, V::Inst(add_id), k1) => {
                        if self.const_u32(*k1).is_some()
                            && let Op::Bin(Bin::Add, _, k2) = self.insts[*add_id as usize].op
                            && self.const_u32(k2).is_some()
                        {
                            s.add_add_const += 1;
                        }
                    }
                    Op::Bin(Bin::And, V::Inst(and_id), k1) => {
                        if self.const_u32(*k1).is_some()
                            && let Op::Bin(Bin::And, _, k2) = self.insts[*and_id as usize].op
                            && self.const_u32(k2).is_some()
                        {
                            s.and_and_const += 1;
                        }
                    }
                    Op::Cast(Cast::Bitcast, V::Inst(src)) => {
                        if matches!(self.insts[*src as usize].op, Op::Phi(_) | Op::Select(..)) {
                            s.bitcast_of_phi_or_select += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
        // Count adjacent mask=1 rawBufferLoads in same block & same handle (off, off+4)
        for (_, mut offs) in raw_loads_per_block_handle {
            offs.sort();
            offs.dedup();
            for w in offs.windows(2) {
                if w[0].0 == w[1].0 && w[1].1 == w[0].1.wrapping_add(4) {
                    s.adjacent_m1_rawloads += 1;
                }
            }
        }
        s
    }

    #[cfg(test)]
    fn const_u32(&self, v: V) -> Option<u32> {
        let V::Const(ci) = v else { return None };
        match self.consts[ci as usize].1 {
            Const::Int(k) => Some(k as u32),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn p24_diag_stats(&self) -> P24DiagStats {
        use std::collections::{HashMap, HashSet};

        let mut d = P24DiagStats::default();
        let cfg = self.forward_cfg();
        let nb = self.blocks.len();
        let n = self.insts.len();
        d.blocks = cfg.rpo.len();

        // Compute natural loops and loop depth per block.
        let mut loop_depth = vec![0u32; nb];
        let mut loop_hdrs: HashSet<usize> = HashSet::new();
        for &latch in &cfg.rpo {
            for &hdr in successors(self.blocks[latch].term).iter() {
                if cfg.dominates(hdr, latch) {
                    loop_hdrs.insert(hdr);
                    let mut members = vec![false; nb];
                    members[hdr] = true;
                    let mut work = Vec::new();
                    if !members[latch] {
                        members[latch] = true;
                        work.push(latch);
                    }
                    while let Some(u) = work.pop() {
                        for &p in &cfg.preds[u] {
                            if !members[p] {
                                members[p] = true;
                                work.push(p);
                            }
                        }
                    }
                    for (bi, &in_l) in members.iter().enumerate() {
                        if in_l {
                            loop_depth[bi] += 1;
                        }
                    }
                }
            }
        }
        d.loops = loop_hdrs.len();

        // Classify handles: binding (space, reg, class) or heap (inline vs dynamic).
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum HandleKind {
            UserData,
            RootCbv,
            Space2Cbv,
            T252,
            T253,
            T254,
            T255,
            Space2RawSrv,
            RootSrvOther,
            HeapInline,
            HeapOther,
            Unknown,
        }

        let classify_handle = |h: V| -> HandleKind {
            let V::Inst(mut cur) = h else {
                return HandleKind::Unknown;
            };
            if let Op::Call(f, args) = &self.insts[cur as usize].op
                && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                && let Some(&V::Inst(inner)) = args.get(1)
            {
                cur = inner;
            }
            let Op::Call(f, args) = &self.insts[cur as usize].op else {
                return HandleKind::Unknown;
            };
            let fname = self.funcs[*f as usize].name.as_str();
            if fname == "dx.op.createHandleFromBinding" {
                let Some(&V::Const(cid)) = args.get(1) else {
                    return HandleKind::Unknown;
                };
                let Const::Aggregate(fields) = &self.consts[cid as usize].1 else {
                    return HandleKind::Unknown;
                };
                let read = |i: usize| -> Option<u32> {
                    let &c = fields.get(i)?;
                    self.const_u32(V::Const(c))
                };
                let (Some(reg), Some(space), Some(class)) = (read(0), read(2), read(3)) else {
                    return HandleKind::Unknown;
                };
                match (class, space, reg) {
                    (2, 0, 0) => HandleKind::UserData,
                    (2, 1, _) => HandleKind::RootCbv,
                    (2, 2, _) => HandleKind::Space2Cbv,
                    (0, 1, 252) => HandleKind::T252,
                    (0, 1, 253) => HandleKind::T253,
                    (0, 1, 254) => HandleKind::T254,
                    (0, 1, 255) => HandleKind::T255,
                    (0, 2, _) => HandleKind::Space2RawSrv,
                    (0, 1, _) => HandleKind::RootSrvOther,
                    _ => HandleKind::Unknown,
                }
            } else if fname == "dx.op.createHandleFromHeap" {
                // Check if index came from `in_heap` select with `heap_view_slot()`.
                let mut idx_v = args.get(1).copied();
                if let Some(V::Inst(ii)) = idx_v
                    && let Op::Call(uf, uargs) = &self.insts[ii as usize].op
                    && self.funcs[*uf as usize].name == "dx.op.binary.i32"
                    && self.const_u32(uargs[0]) == Some(40)
                {
                    idx_v = Some(uargs[1]);
                }
                if let Some(V::Inst(si)) = idx_v
                    && let Op::Select(_, t, _) = self.insts[si as usize].op
                    && self.const_u32(t) == Some(super::shader::heap_view_slot())
                {
                    return HandleKind::HeapInline;
                }
                HandleKind::HeapOther
            } else {
                HandleKind::Unknown
            }
        };

        // Helper: peel UMin(x, 0x7FFF_FFC0) and decompose `x` into `(base_id, const_offset)`.
        // `base_id == 0` means pure constant offset.
        let peel_raw_off = |mut off: V| -> (u32, u32) {
            if let V::Inst(ii) = off
                && let Op::Call(f, args) = &self.insts[ii as usize].op
                && self.funcs[*f as usize].name == "dx.op.binary.i32"
                && self.const_u32(args[0]) == Some(40)
                && self.const_u32(args[2]) == Some(0x7FFF_FFC0)
            {
                off = args[1];
            }
            // Also peel `shifted` select(iult(add(x, bias), bias), x, add(x, bias))? Keep raw add too.
            let mut base = 0u32;
            let mut k = 0u32;
            if let Some(c) = self.const_u32(off) {
                return (0, c);
            }
            if let V::Inst(oi) = off {
                match self.insts[oi as usize].op {
                    Op::Bin(Bin::Add, a, b) => {
                        if let Some(kb) = self.const_u32(b) {
                            if let V::Inst(ai) = a {
                                base = ai + 1;
                                k = kb;
                            }
                        } else if let Some(ka) = self.const_u32(a) {
                            if let V::Inst(bi) = b {
                                base = bi + 1;
                                k = ka;
                            }
                        } else {
                            base = oi + 1;
                        }
                    }
                    _ => base = oi + 1,
                }
            }
            (base, k)
        };

        let describe_op_short = |id: u32| -> String {
            let inst = &self.insts[id as usize];
            match &inst.op {
                Op::Bin(b, _, _) => format!("Bin::{b:?}"),
                Op::Cast(c, _) => format!("Cast::{c:?}"),
                Op::Cmp(p, _, _) => format!("Cmp({p})"),
                Op::Select(_, _, _) => "Select".to_owned(),
                Op::Extract(V::Inst(src), lane) => {
                    let sname = match &self.insts[*src as usize].op {
                        Op::Call(f, _) => self.funcs[*f as usize]
                            .name
                            .strip_prefix("dx.op.")
                            .unwrap_or(&self.funcs[*f as usize].name),
                        _ => "other",
                    };
                    format!("Ext({sname}.{lane})")
                }
                Op::Extract(_, lane) => format!("Ext(.{lane})"),
                Op::Phi(_) => "Phi".to_owned(),
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize]
                        .name
                        .strip_prefix("dx.op.")
                        .unwrap_or(&self.funcs[*f as usize].name);
                    if let Some(code) = args.first().and_then(|&v| self.const_u32(v)) {
                        format!("{name}#{code}")
                    } else {
                        name.to_owned()
                    }
                }
                Op::Gep(..) => "Gep".to_owned(),
                Op::Load(_) => "Load".to_owned(),
                Op::Store(..) => "Store".to_owned(),
                Op::AtomicRmw(..) => "AtomicRmw".to_owned(),
                Op::CmpXchg(..) => "CmpXchg".to_owned(),
            }
        };

        // Track users of each instruction for bitcast consumer forensics.
        let mut first_consumer: Vec<Option<u32>> = vec![None; n];
        for &bi in &cfg.rpo {
            for &id in self.blocks[bi].phis.iter().chain(&self.blocks[bi].body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && first_consumer[src as usize].is_none()
                    {
                        first_consumer[src as usize] = Some(id);
                    }
                });
            }
        }

        let mut seen_raw_keys: HashSet<(u32, u32, u32)> = HashSet::new();
        let mut seen_cbuf_keys: HashSet<(u32, V)> = HashSet::new();
        let mut seen_heap_keys: HashSet<(V, V, V)> = HashSet::new();
        // Per `(block, handle_id, base_id)` list of `(const_off, mask_lanes, handle_kind_str)`
        let mut raw_per_blk_h: HashMap<(usize, u32, u32), Vec<(u32, u32, &'static str)>> =
            HashMap::new();

        for &bi in &cfg.rpo {
            let blk = &self.blocks[bi];
            d.total_insts += blk.phis.len() + blk.body.len();
            d.phis_total += blk.phis.len();

            for &id in &blk.body {
                let inst = &self.insts[id as usize];
                match &inst.op {
                    Op::Select(cond, t, f) => {
                        d.selects_total += 1;
                        let ty = &self.types[inst.ty.0 as usize];
                        if *ty == TypeDef::Int(1) {
                            d.select_i1 += 1;
                        } else if *ty == TypeDef::Float {
                            let is_mul_f = matches!(f, V::Inst(fi) if matches!(self.insts[*fi as usize].op, Op::Bin(Bin::Mul, _, _)));
                            let is_zero_t = self.float_k(*t) == Some(0.0);
                            if is_mul_f
                                && is_zero_t
                                && matches!(cond, V::Inst(ci) if matches!(self.insts[*ci as usize].op, Op::Bin(Bin::Or, _, _)))
                            {
                                d.select_legmul2 += 1;
                            } else if is_mul_f
                                && is_zero_t
                                && matches!(cond, V::Inst(ci) if matches!(self.insts[*ci as usize].op, Op::Cmp(pred::OEQ, _, _)))
                            {
                                d.select_legmul1 += 1;
                            } else {
                                d.select_other_f32 += 1;
                            }
                        } else if *ty == TypeDef::Int(32) {
                            let mut classified = false;
                            if let V::Inst(ci) = *cond {
                                match self.insts[ci as usize].op {
                                    Op::Cmp(pred::IULT, V::Inst(sum_id), rhs) => {
                                        if let Op::Bin(Bin::Add, a, b) =
                                            self.insts[sum_id as usize].op
                                            && (rhs == a || rhs == b)
                                            && *f == V::Inst(sum_id)
                                        {
                                            d.select_shift_wrap += 1;
                                            let other = if rhs == a { b } else { a };
                                            let desc = match other {
                                                V::Inst(oid) => describe_op_short(oid),
                                                V::Const(_) => "Const".to_owned(),
                                                _ => "Other".to_owned(),
                                            };
                                            let rdesc = match rhs {
                                                V::Inst(rid) => describe_op_short(rid),
                                                V::Const(_) => "Const".to_owned(),
                                                _ => "Other".to_owned(),
                                            };
                                            *d.wrap_iult_feeders
                                                .entry(format!("{desc} + {rdesc}"))
                                                .or_insert(0) += 1;
                                            classified = true;
                                        }
                                    }
                                    Op::Cmp(pred::NE, V::Inst(sh_id), z)
                                        if self.const_u32(z) == Some(0) =>
                                    {
                                        if let Op::Bin(Bin::LShr, _, sh) =
                                            self.insts[sh_id as usize].op
                                            && self.const_u32(sh) == Some(31)
                                        {
                                            d.select_in_heap += 1;
                                            classified = true;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if !classified {
                                d.select_other_i32 += 1;
                            }
                        }
                    }
                    Op::Cast(Cast::Bitcast, V::Inst(src)) => {
                        d.bitcasts_total += 1;
                        match &self.insts[*src as usize].op {
                            Op::Extract(V::Inst(load_id), _) if matches!(&self.insts[*load_id as usize].op, Op::Call(f, _) if self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")) =>
                            {
                                d.bitcast_of_raw_extract += 1;
                            }
                            Op::Phi(_) | Op::Select(..) => {
                                d.bitcast_of_phi_sel += 1;
                            }
                            _ => {}
                        }
                        if let Some(cid) = first_consumer[id as usize] {
                            let key = format!(
                                "{} -> {}",
                                describe_op_short(*src),
                                describe_op_short(cid)
                            );
                            *d.bitcast_consumers.entry(key).or_insert(0) += 1;
                        }
                    }
                    Op::Call(f, args) => {
                        let fname = self.funcs[*f as usize].name.as_str();
                        let code = args.first().and_then(|&v| self.const_u32(v));
                        if fname.starts_with("dx.op.wave") || fname.starts_with("dx.op.quad") {
                            d.wave_ops += 1;
                            *d.wave_op_kinds
                                .entry(fname.strip_prefix("dx.op.").unwrap_or(fname).to_owned())
                                .or_insert(0) += 1;
                        }
                        if code == Some(139) && fname.starts_with("dx.op.rawBufferLoad") {
                            d.raw_total += 1;
                            let hk = args
                                .get(1)
                                .map_or(HandleKind::Unknown, |&h| classify_handle(h));
                            let hk_label = match hk {
                                HandleKind::T252 => {
                                    d.raw_t252 += 1;
                                    "t252"
                                }
                                HandleKind::T253 => {
                                    d.raw_t253 += 1;
                                    "t253"
                                }
                                HandleKind::T254 => {
                                    d.raw_t254 += 1;
                                    "t254"
                                }
                                HandleKind::T255 => {
                                    d.raw_t255 += 1;
                                    "t255"
                                }
                                HandleKind::Space2RawSrv => {
                                    d.raw_space2 += 1;
                                    "space2"
                                }
                                HandleKind::HeapInline => {
                                    d.raw_heap_inline += 1;
                                    "heap_cbv"
                                }
                                HandleKind::HeapOther => {
                                    d.raw_heap_other += 1;
                                    "heap_srv"
                                }
                                HandleKind::RootSrvOther => {
                                    d.raw_root_other += 1;
                                    "root_srv"
                                }
                                _ => "other",
                            };
                            let mask = args.get(4).and_then(|&v| self.const_u32(v)).unwrap_or(0);
                            let lanes = match mask {
                                1 => {
                                    d.raw_masks[0] += 1;
                                    1u32
                                }
                                3 => {
                                    d.raw_masks[1] += 1;
                                    2u32
                                }
                                7 => {
                                    d.raw_masks[2] += 1;
                                    3u32
                                }
                                15 => {
                                    d.raw_masks[3] += 1;
                                    4u32
                                }
                                _ => 1u32,
                            };
                            if let (Some(&V::Inst(hid)), Some(&off_v)) = (args.get(1), args.get(2))
                            {
                                let (base_id, k_off) = peel_raw_off(off_v);
                                if !seen_raw_keys.insert((hid, base_id, k_off)) {
                                    d.raw_dup_same_key += 1;
                                }
                                raw_per_blk_h
                                    .entry((bi, hid, base_id))
                                    .or_default()
                                    .push((k_off, lanes, hk_label));
                            }
                        } else if code == Some(59) && fname.starts_with("dx.op.cbufferLoadLegacy") {
                            d.cbuf_total += 1;
                            let hk = args
                                .get(1)
                                .map_or(HandleKind::Unknown, |&h| classify_handle(h));
                            match hk {
                                HandleKind::UserData => d.cbuf_userdata += 1,
                                HandleKind::RootCbv => d.cbuf_root += 1,
                                HandleKind::Space2Cbv => d.cbuf_space2 += 1,
                                HandleKind::HeapOther | HandleKind::HeapInline => d.cbuf_heap += 1,
                                _ => {}
                            }
                            if let (Some(&V::Inst(hid)), Some(&row_v)) = (args.get(1), args.get(2))
                                && !seen_cbuf_keys.insert((hid, row_v))
                            {
                                d.cbuf_dup_same_key += 1;
                            }
                        } else if code == Some(218) && fname == "dx.op.createHandleFromHeap" {
                            d.heap_handles += 1;
                            if args
                                .get(3)
                                .and_then(|&v| self.const_u32(v))
                                .is_some_and(|k| k != 0)
                            {
                                d.heap_handles_nonunif += 1;
                            }
                            if args.len() >= 4
                                && !seen_heap_keys.insert((args[1], args[2], args[3]))
                            {
                                d.heap_handles_dup += 1;
                            }
                        } else if code == Some(216) && fname == "dx.op.annotateHandle" {
                            d.annotate_handles += 1;
                        } else if code == Some(40) && fname == "dx.op.binary.i32" {
                            d.umin_total += 1;
                            match args.get(2).and_then(|&v| self.const_u32(v)) {
                                Some(0x7FFF_FFC0) => {
                                    d.umin_buf_limit += 1;
                                    let fdesc = match args[1] {
                                        V::Inst(fi) => describe_op_short(fi),
                                        V::Const(_) => "Const".to_owned(),
                                        _ => "Other".to_owned(),
                                    };
                                    *d.umin_buf_feeders.entry(fdesc).or_insert(0) += 1;
                                }
                                Some(999_999) | Some(2_097_151) => d.umin_heap_limit += 1,
                                Some(606_782) => d.umin_title_limit += 1,
                                _ => d.umin_other += 1,
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Count adjacent coalescable rawBufferLoads in same block + same handle + same base.
        for ((_, _, base_id), mut list) in raw_per_blk_h {
            list.sort_by_key(|&(off, _, _)| off);
            let mut i = 0usize;
            while i + 1 < list.len() {
                let (off0, lanes0, lbl) = list[i];
                let (off1, lanes1, _) = list[i + 1];
                if off1 >= off0 && off1 <= off0.saturating_add(lanes0 * 4) && lanes0 + lanes1 <= 4 {
                    d.raw_adj_same_blk += 1;
                    if base_id == 0 {
                        d.raw_adj_same_blk_const += 1;
                    }
                    *d.adj_raw_kinds.entry(lbl.to_owned()).or_insert(0) += 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
        }

        // Exact CFG backward dataflow liveness (word-bitset over `n` instructions).
        let words = n.div_ceil(64).max(1);
        let mut live_in = vec![vec![0u64; words]; nb];
        let mut live_out = vec![vec![0u64; words]; nb];
        // Precompute per-block (use_before_def, def_set, phi_defs).
        let mut blk_use = vec![vec![0u64; words]; nb];
        let mut blk_def = vec![vec![0u64; words]; nb];
        let mut blk_phi_def = vec![vec![0u64; words]; nb];
        // Edge-specific phi uses from predecessor `p -> b`: stored per `p`.
        let mut phi_out_uses: Vec<Vec<u32>> = vec![Vec::new(); nb];

        let set_bit = |bits: &mut [u64], id: u32| {
            bits[(id as usize) >> 6] |= 1u64 << (id & 63);
        };
        let get_bit = |bits: &[u64], id: u32| -> bool {
            (bits[(id as usize) >> 6] & (1u64 << (id & 63))) != 0
        };

        let is_void_inst = |id: u32| -> bool {
            matches!(
                self.types[self.insts[id as usize].ty.0 as usize],
                TypeDef::Void
            )
        };

        for &bi in &cfg.rpo {
            let blk = &self.blocks[bi];
            for &pid in &blk.phis {
                set_bit(&mut blk_phi_def[bi], pid);
                if let Op::Phi(edges) = &self.insts[pid as usize].op {
                    for &(val, from_blk) in edges {
                        if let V::Inst(src) = val
                            && from_blk < nb
                        {
                            phi_out_uses[from_blk].push(src);
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && !get_bit(&blk_def[bi], src)
                        && !get_bit(&blk_phi_def[bi], src)
                    {
                        set_bit(&mut blk_use[bi], src);
                    }
                });
                if !is_void_inst(id) {
                    set_bit(&mut blk_def[bi], id);
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term
                && !get_bit(&blk_def[bi], c)
                && !get_bit(&blk_phi_def[bi], c)
            {
                set_bit(&mut blk_use[bi], c);
            }
        }

        // Fixed-point backward liveness over reverse RPO.
        for _ in 0..64 {
            let mut changed = false;
            for &bi in cfg.rpo.iter().rev() {
                for w in 0..words {
                    let mut out_w = 0u64;
                    for &s in successors(self.blocks[bi].term).iter() {
                        out_w |= live_in[s][w];
                    }
                    if out_w != live_out[bi][w] {
                        live_out[bi][w] = out_w;
                    }
                }
                for &src in &phi_out_uses[bi] {
                    set_bit(&mut live_out[bi], src);
                }
                for w in 0..words {
                    let in_w = (blk_use[bi][w] | (live_out[bi][w] & !blk_def[bi][w]))
                        & !blk_phi_def[bi][w];
                    if in_w != live_in[bi][w] {
                        live_in[bi][w] = in_w;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Scan each block backwards to measure exact peak live values (and peak inside loops / across mem ops).
        let is_mem_op = |id: u32| -> bool {
            if let Op::Call(f, _) = &self.insts[id as usize].op {
                let s = self.funcs[*f as usize].name.as_str();
                s.starts_with("dx.op.sample")
                    || s.starts_with("dx.op.textureLoad")
                    || s.starts_with("dx.op.rawBufferLoad")
                    || s.starts_with("dx.op.bufferLoad")
            } else {
                false
            }
        };
        let mut peak_live_snapshot: Vec<u64> = Vec::new();
        let mut cur_live = vec![0u64; words];
        for &bi in &cfg.rpo {
            cur_live.copy_from_slice(&live_out[bi]);
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                set_bit(&mut cur_live, c);
            }
            let in_loop = loop_depth[bi] > 0;
            let count_live =
                |bits: &[u64]| -> usize { bits.iter().map(|w| w.count_ones() as usize).sum() };
            let c0 = count_live(&cur_live);
            if c0 > d.peak_live_all {
                d.peak_live_all = c0;
                peak_live_snapshot = cur_live.clone();
            }
            if in_loop && c0 > d.peak_live_loop {
                d.peak_live_loop = c0;
            }
            for &id in self.blocks[bi].body.iter().rev() {
                if is_mem_op(id) {
                    // Live across the memory call (excluding the call's own output).
                    let had = get_bit(&cur_live, id);
                    let cnt = count_live(&cur_live) - usize::from(had);
                    if cnt > d.peak_live_mem {
                        d.peak_live_mem = cnt;
                    }
                }
                // Clear def, set uses.
                cur_live[(id as usize) >> 6] &= !(1u64 << (id & 63));
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        set_bit(&mut cur_live, src);
                    }
                });
                let cnt = count_live(&cur_live);
                if cnt > d.peak_live_all {
                    d.peak_live_all = cnt;
                    peak_live_snapshot = cur_live.clone();
                }
                if in_loop && cnt > d.peak_live_loop {
                    d.peak_live_loop = cnt;
                }
            }
        }

        // Categorize every value alive at `peak_live_all`.
        for (wi, &word) in peak_live_snapshot.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let id = (wi * 64 + tz) as u32;
                w &= w - 1;
                if (id as usize) < n {
                    let cat = describe_op_short(id);
                    *d.peak_live_cats.entry(cat).or_insert(0) += 1;
                }
            }
        }
        d
    }

    /// Emit the LLVM 3.7 module without renumbering or mutating the IR.
    pub fn write(&self) -> Vec<u8> {
        let plan = Bitcode::plan(self);
        let inst_words = self.insts.len().saturating_mul(4);
        let const_words = self.consts.len().saturating_mul(2);
        let md_words = self.mds.len().saturating_mul(4);
        let word_budget = 256usize
            .saturating_add(inst_words)
            .saturating_add(const_words)
            .saturating_add(md_words);
        let mut w = Writer::preallocated(word_budget);
        w.bytes.extend_from_slice(b"BC\xC0\xDE");
        w.block(MODULE_BLOCK, 3, |w| {
            w.record(1, &[1]); // VERSION 1 uses relative instruction operands.
            plan.attributes(w);
            w.block(TYPE_BLOCK, 4, |w| {
                w.record(1, &[self.types.len() as u64]);
                for def in &self.types {
                    def.encode(w);
                }
            });
            w.emit_byte_record(2, &[], b"dxil-ms-dx");
            let datalayout: &[u8] = if self.native_16bit {
                b"e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64"
            } else {
                b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64"
            };
            w.emit_byte_record(3, &[], datalayout);
            plan.declarations(w);
            w.block(CONSTANTS_BLOCK, 4, |w| plan.constants(w));
            w.block(METADATA_BLOCK, 3, |w| plan.metadata(w));
            w.block(METADATA_BLOCK, 3, Bitcode::metadata_kinds);
            w.block(VALUE_SYMTAB_BLOCK, 4, |w| plan.symbols(w));
            w.block(FUNCTION_BLOCK, 4, |w| plan.function_body(w));
        });
        w.finish()
    }
}

impl Ty {
    #[inline]
    fn number(self) -> u64 {
        u64::from(self.0)
    }
}

impl TypeDef {
    fn encode(&self, w: &mut Writer) {
        match self {
            Self::Struct(name, fields) => {
                let code = if let Some(name) = name {
                    w.emit_byte_record(19, &[], name.as_bytes());
                    20 // STRUCT_NAMED
                } else {
                    18 // STRUCT_ANON
                };
                w.sequence(code, &[0], fields, |ty| ty.number()); // unpacked
            }
            Self::Func(result, params) => {
                w.sequence(21, &[0, result.number()], params, |ty| ty.number()); // fixed arity
            }
            Self::Ptr(to, space) => w.record(8, &[to.number(), u64::from(*space)]),
            Self::Array(len, elem) | Self::Vector(len, elem) => {
                let code = if matches!(self, Self::Array(..)) {
                    11
                } else {
                    12
                };
                w.record(code, &[u64::from(*len), elem.number()]);
            }
            Self::Int(width) => w.record(7, &[u64::from(*width)]),
            Self::Void => w.record(2, &[]),
            Self::Float => w.record(3, &[]),
            Self::Double => w.record(4, &[]),
            Self::Half => w.record(10, &[]),
        }
    }
}

impl Block {
    /// The numbering pass and the encoder must agree even for a phi added
    /// after the body, or a block which contains only void instructions.
    fn instructions<'a>(&'a self, live: &'a [bool]) -> impl Iterator<Item = u32> + 'a {
        self.phis
            .iter()
            .filter(|&&id| live[id as usize])
            .chain(&self.body)
            .copied()
    }
}

/// Edges can refer to a folded latch from either side. A branch goes to
/// the header while a phi must name the predecessor which now branches.
#[derive(Clone, Copy)]
struct Labels {
    target: u64,
    source: u64,
}

struct Layout {
    order: Vec<usize>,
    labels: Vec<Labels>,
}

impl Layout {
    fn build(blocks: &[Block]) -> Self {
        let edges = |id: usize| successors(blocks[id].term);
        let mut order = CfgGraph::reverse_postorder(blocks.len(), 0, edges);

        // A full predecessor list is unnecessary. Two identical branch
        // arms still count as two incoming edges and prevent folding.
        #[derive(Clone, Copy)]
        enum Incoming {
            None,
            One(usize),
            Multiple,
        }
        let mut incoming = vec![Incoming::None; blocks.len()];
        let mut rank = vec![usize::MAX; blocks.len()];
        for (i, &src) in order.iter().enumerate() {
            rank[src] = i;
            for &dst in edges(src).iter() {
                incoming[dst] = match incoming[dst] {
                    Incoming::None => Incoming::One(src),
                    _ => Incoming::Multiple,
                };
            }
        }

        // Determine eligibility in the original graph. DXC folds empty
        // latches for divergent loops, but a predecessor which also closes
        // an enclosing loop must retain a dedicated latch.
        let mut redirects = Vec::new();
        order.retain(|&id| {
            let block = &blocks[id];
            let (Some(Term::Br(header)), Incoming::One(pred)) = (block.term, incoming[id]) else {
                return true;
            };
            if rank[header] >= rank[id] || !block.body.is_empty() || !block.phis.is_empty() {
                return true;
            }
            if edges(pred)
                .iter()
                .any(|&dst| dst == header || (dst != id && rank[dst] <= rank[pred]))
            {
                return true;
            }
            redirects.push((id, pred, header));
            false
        });

        let mut labels = vec![
            Labels {
                target: u64::MAX,
                source: u64::MAX
            };
            blocks.len()
        ];
        for (i, &id) in order.iter().enumerate() {
            labels[id] = Labels {
                target: i as u64,
                source: i as u64,
            };
        }
        for (id, pred, header) in redirects {
            labels[id] = Labels {
                target: labels[header].target,
                source: labels[pred].source,
            };
        }
        Self { order, labels }
    }
}

/// An immutable emission plan. Module records use absolute IDs, instruction
/// records use distances from the next result, and only phis may look ahead.
struct Bitcode<'a> {
    module: &'a Module,
    layout: Layout,
    live: Vec<bool>,
    first_function: u32,
    first_constant: u32,
    first_result: u32,
    results: Vec<u32>,
}

impl<'a> Bitcode<'a> {
    const NO_RESULT: u32 = u32::MAX;

    fn plan(module: &'a Module) -> Self {
        let layout = Layout::build(&module.blocks);
        let live = module.live_phis();
        let first_function = module.globals.len() as u32;
        let first_constant = first_function + module.funcs.len() as u32;
        let first_result = first_constant + module.consts.len() as u32;
        let mut results = vec![Self::NO_RESULT; module.insts.len()];
        let mut next = first_result;
        for &block in &layout.order {
            for id in module.blocks[block].instructions(&live) {
                let i = id as usize;
                if !module.is_void(module.insts[i].ty) {
                    results[i] = next;
                    next += 1;
                }
            }
        }
        Self {
            module,
            layout,
            live,
            first_function,
            first_constant,
            first_result,
            results,
        }
    }

    #[inline]
    fn absolute(&self, value: V) -> u32 {
        match value {
            V::Global(n) => n,
            V::Func(n) => self.first_function + n,
            V::Const(n) => self.first_constant + n,
            V::Inst(n) => {
                let id = self.results[n as usize];
                assert_ne!(id, Self::NO_RESULT, "use of a void value");
                id
            }
        }
    }

    const FTZ_GROUP: u64 = 5;

    fn attributes(&self, w: &mut Writer) {
        // One group per attribute list. Index -1 denotes function scope,
        // tag 0 is an enum attribute, tag 4 a NUL-terminated key/value pair.
        const FUNCTION: u64 = u32::MAX as u64;
        const GROUPS: &[(Attr, &[u64])] = &[
            (Attr::ReadNone, &[0, 18, 0, 20]),
            (Attr::NoUnwind, &[0, 18]),
            (Attr::ReadOnly, &[0, 18, 0, 21]),
            (Attr::NoDuplicate, &[0, 12, 0, 18]),
        ];
        w.block(PARAMATTR_GROUP_BLOCK, 3, |w| {
            for &(attr, fields) in GROUPS {
                w.sequence(3, &[attr as u64, FUNCTION], fields, |&kind| kind);
            }
            if self.module.fp32_ftz {
                w.emit_byte_record(
                    3,
                    &[Self::FTZ_GROUP, FUNCTION, 4],
                    b"fp32-denorm-mode\0ftz\0",
                );
            }
        });
        w.block(PARAMATTR_BLOCK, 3, |w| {
            let count = GROUPS.len() as u64 + u64::from(self.module.fp32_ftz);
            for id in 1..=count {
                w.record(2, &[id]);
            }
        });
    }

    fn declarations(&self, w: &mut Writer) {
        for global in &self.module.globals {
            // Explicit type, optional constant bit, then address space.
            let flags = (u64::from(global.space) << 2) | 2 | u64::from(global.init.is_some());
            // Zero means no initializer. Constant tables have internal linkage.
            let init = global
                .init
                .map_or(0, |i| u64::from(self.absolute(V::Const(i))) + 1);
            let linkage = if global.init.is_some() { 3 } else { 0 };
            w.record(7, &[global.ty.number(), flags, init, linkage, 3, 0]);
        }
        for func in &self.module.funcs {
            // LLVM 3.7 FUNCTION has fourteen fields. Keep the default calling
            // convention, linkage and all optional fields explicitly zero.
            let mut fields = [0; 14];
            fields[0] = func.ty.number();
            fields[2] = u64::from(!func.body);
            fields[4] = match (func.body && self.module.fp32_ftz, func.attr) {
                (true, _) => Self::FTZ_GROUP,
                (_, Some(attr)) => attr as u64,
                _ => 0,
            };
            w.record(8, &fields);
        }
    }

    fn constants(&self, w: &mut Writer) {
        // SETTYPE applies until the next run. Regrouping by type would
        // invalidate references to constants already made by global records.
        for run in self.module.consts.chunk_by(|a, b| a.0 == b.0) {
            w.record(1, &[run[0].0.number()]);
            for (_, value) in run {
                match value {
                    Const::Aggregate(items) => {
                        w.sequence(7, &[], items, |&i| u64::from(self.absolute(V::Const(i))));
                    }
                    Const::Undef => w.record(3, &[]),
                    Const::Int(n) => w.record(4, &[signed(*n)]),
                    Const::Half(raw) => w.record(6, &[u64::from(*raw)]),
                    Const::Float(raw) => w.record(6, &[u64::from(*raw)]),
                }
            }
        }
    }

    fn metadata(&self, w: &mut Writer) {
        // Only nullable operands of NODE are one-based. NAMED_NODE and
        // VALUE each refer to a different, zero-based numbering space.
        for node in &self.module.mds {
            match node {
                MdDef::Node(items) => w.sequence(3, &[], items, |item| {
                    item.map_or(0, |Md(id)| u64::from(id) + 1)
                }),
                MdDef::Value(ty, value) => {
                    w.record(2, &[ty.number(), u64::from(self.absolute(*value))])
                }
                MdDef::Str(text) => w.emit_byte_record(1, &[], text.as_bytes()),
            }
        }
        for (name, items) in &self.module.named {
            w.emit_byte_record(4, &[], name.as_bytes());
            w.sequence(10, &[], items, |&Md(id)| u64::from(id));
        }
    }

    fn metadata_kinds(w: &mut Writer) {
        // LLVM 3.7 kind IDs in DXC registration order.
        const KINDS: &[&str] = &[
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ];
        for (id, kind) in KINDS.iter().enumerate() {
            w.emit_byte_record(6, &[id as u64], kind.as_bytes());
        }
    }

    fn symbols(&self, w: &mut Writer) {
        for (id, global) in self.module.globals.iter().enumerate() {
            w.emit_byte_record(1, &[id as u64], global.name.as_bytes());
        }
        for (id, func) in self.module.funcs.iter().enumerate() {
            let number = self.absolute(V::Func(id as u32));
            w.emit_byte_record(1, &[u64::from(number)], func.name.as_bytes());
        }
    }

    fn function_body(&self, w: &mut Writer) {
        w.record(1, &[self.layout.order.len() as u64]);
        let mut cursor = self.first_result;
        for &id in &self.layout.order {
            let block = &self.module.blocks[id];
            for slot in block.instructions(&self.live) {
                let i = slot as usize;
                self.instruction(w, cursor, &self.module.insts[i]);
                if self.results[i] != Self::NO_RESULT {
                    debug_assert_eq!(self.results[i], cursor);
                    cursor += 1;
                }
            }

            let label = |block: usize| self.layout.labels[block].target;
            match block.term.expect("unterminated block") {
                Term::Br(dst) => w.record(11, &[label(dst)]),
                Term::CondBr(condition, yes, no) => {
                    let id = self.absolute(condition);
                    assert!(id < cursor);
                    w.record(11, &[label(yes), label(no), u64::from(cursor - id)]);
                }
                Term::Ret => w.record(10, &[]),
            }
        }
    }

    fn instruction(&self, w: &mut Writer, cursor: u32, inst: &Inst) {
        let distance = |&value: &V| {
            let id = self.absolute(value);
            assert!(id < cursor, "forward reference outside a phi");
            u64::from(cursor - id)
        };
        let ty = inst.ty.number();
        match &inst.op {
            Op::Phi(edges) => {
                w.header(16, 1 + 2 * edges.len());
                w.vbr::<6>(ty);
                for &(value, src) in edges {
                    let delta = i64::from(cursor) - i64::from(self.absolute(value));
                    w.vbr::<6>(signed(delta));
                    w.vbr::<6>(self.layout.labels[src].source);
                }
            }
            Op::Call(callee, args) => {
                // Explicit function type flag. The callee itself is relative.
                let signature = self.module.funcs[*callee as usize].ty;
                let head = [0, 1 << 15, signature.number(), distance(&V::Func(*callee))];
                w.sequence(34, &head, args, distance);
            }
            Op::Gep(array, base, indices) => {
                w.sequence(43, &[0, array.number(), distance(base)], indices, distance);
            }
            Op::Bin(op, lhs, rhs) => {
                let flags = self.module.fast_math;
                let fields = [distance(lhs), distance(rhs), *op as u64, flags];
                let flagged = flags != 0
                    && matches!(
                        self.module.types[inst.ty.0 as usize],
                        TypeDef::Float | TypeDef::Half
                    );
                w.record(2, &fields[..3 + usize::from(flagged)]);
            }
            Op::Cast(kind, src) => w.record(3, &[distance(src), ty, *kind as u64]),
            Op::Extract(agg, field) => w.record(26, &[distance(agg), u64::from(*field)]),
            Op::Cmp(pred, lhs, rhs) => {
                w.record(28, &[distance(lhs), distance(rhs), u64::from(*pred)])
            }
            Op::Select(cond, yes, no) => {
                w.record(29, &[distance(yes), distance(no), distance(cond)])
            }
            // Non-volatile, four-byte alignment (log2 + 1).
            Op::Load(ptr) => w.record(20, &[distance(ptr), ty, 3, 0]),
            Op::Store(ptr, value) => w.record(44, &[distance(ptr), distance(value), 3, 0]),
            // Both atomic forms use sequential consistency and cross-thread scope.
            Op::AtomicRmw(kind, ptr, value) => {
                w.record(38, &[distance(ptr), distance(value), *kind as u64, 0, 6, 1]);
            }
            Op::CmpXchg(ptr, old, new) => {
                w.record(
                    46,
                    &[distance(ptr), distance(old), distance(new), 0, 6, 1, 6, 0],
                );
            }
        }
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

// Match ergonomics bind each operand as either &V or &mut V depending
// on the input borrow. Keep a single exhaustive walk so optimizer rewrites
// and liveness cannot disagree about which slots are values or their order.
// Call targets, phi labels and GEP types belong to separate index spaces.
macro_rules! visit_operand_slots {
    ($op:expr, $visit:expr) => {{
        let mut visit = $visit;
        match $op {
            Op::Phi(edges) => {
                for (value, _) in edges {
                    visit(value);
                }
            }
            Op::Gep(_, pointer, indices) => {
                visit(pointer);
                for index in indices {
                    visit(index);
                }
            }
            Op::Call(_, args) => {
                for arg in args {
                    visit(arg);
                }
            }
            Op::Select(x, y, z) | Op::CmpXchg(x, y, z) => {
                visit(x);
                visit(y);
                visit(z);
            }
            Op::Store(x, y) | Op::AtomicRmw(_, x, y) | Op::Bin(_, x, y) | Op::Cmp(_, x, y) => {
                visit(x);
                visit(y);
            }
            Op::Load(x) | Op::Extract(x, _) | Op::Cast(_, x) => visit(x),
        }
    }};
}

pub(in crate::emit) fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    visit_operand_slots!(op, |slot: &V| f(*slot));
}

pub(in crate::emit) fn rewrite_operands(op: &mut Op, mut transform: impl FnMut(V) -> V) {
    visit_operand_slots!(op, |slot: &mut V| *slot = transform(*slot));
}

/// Shared control-flow & Cooper-Harvey-Kennedy immediate-dominator analysis
/// usable on both forward CFGs and reversed post-dominator graphs.
pub(super) struct CfgGraph {
    pub(super) rpo: Vec<usize>,
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) idom: Vec<usize>,
}

impl CfgGraph {
    // The writer needs the same traversal order as dominator analysis, but
    // neither immediate dominators nor a vector per predecessor list.
    fn reverse_postorder<S: AsRef<[usize]>>(
        node_count: usize,
        root: usize,
        succ_fn: impl Fn(usize) -> S,
    ) -> Vec<usize> {
        let mut visited = vec![false; node_count];
        let mut rpo = Vec::with_capacity(node_count);
        let mut dfs: Vec<(usize, usize)> = vec![(root, 0)];
        visited[root] = true;
        while let Some((node, cursor)) = dfs.last_mut() {
            let cur_node = *node;
            let edges = succ_fn(cur_node);
            let slice = edges.as_ref();
            let edge_pos = *cursor;
            if edge_pos < slice.len() {
                let target = slice[edge_pos];
                *cursor = edge_pos + 1;
                if !visited[target] {
                    visited[target] = true;
                    dfs.push((target, 0));
                }
            } else {
                rpo.push(cur_node);
                dfs.pop();
            }
        }
        rpo.reverse();
        rpo
    }

    pub(super) fn build<S: AsRef<[usize]>>(
        node_count: usize,
        root: usize,
        succ_fn: impl Fn(usize) -> S,
    ) -> CfgGraph {
        if node_count == 0 {
            return CfgGraph {
                rpo: Vec::new(),
                preds: Vec::new(),
                idom: Vec::new(),
            };
        }
        let rpo = Self::reverse_postorder(node_count, root, &succ_fn);

        let mut rank = vec![usize::MAX; node_count];
        for (pos, &node) in rpo.iter().enumerate() {
            rank[node] = pos;
        }
        let mut preds = vec![Vec::new(); node_count];
        for &node in &rpo {
            let edges = succ_fn(node);
            for &dst in edges.as_ref() {
                preds[dst].push(node);
            }
        }

        let mut idom = vec![usize::MAX; node_count];
        if let Some(root_slot) = idom.get_mut(root) {
            *root_slot = root;
        }
        loop {
            let mut refined = false;
            for &node in &rpo[1..] {
                let mut merged = usize::MAX;
                for &src in &preds[node] {
                    if idom[src] == usize::MAX {
                        continue;
                    }
                    merged = if merged == usize::MAX {
                        src
                    } else {
                        let (mut lhs, mut rhs) = (src, merged);
                        while lhs != rhs {
                            while rank[lhs] > rank[rhs] {
                                lhs = idom[lhs];
                            }
                            while rank[rhs] > rank[lhs] {
                                rhs = idom[rhs];
                            }
                        }
                        lhs
                    };
                }
                if idom[node] != merged {
                    idom[node] = merged;
                    refined = true;
                }
            }
            if !refined {
                break;
            }
        }
        Self { rpo, preds, idom }
    }

    /// Returns true iff `ancestor` dominates `node` in this graph.
    #[inline]
    pub(super) fn dominates(&self, ancestor: usize, mut node: usize) -> bool {
        if self.idom[node] == usize::MAX {
            return false;
        }
        loop {
            if node == ancestor {
                return true;
            }
            let parent = self.idom[node];
            if parent == node || parent == usize::MAX {
                return false;
            }
            node = parent;
        }
    }
}

/// An owned, allocation-free successor slice. Its shape encodes the arity
/// so an absent edge can never appear as a spurious branch to block zero.
pub(super) enum Succs {
    Exit,
    Jump(usize),
    Branch([usize; 2]),
}

impl std::ops::Deref for Succs {
    type Target = [usize];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Exit => &[],
            Self::Jump(dst) => std::slice::from_ref(dst),
            Self::Branch(pair) => pair,
        }
    }
}

impl AsRef<[usize]> for Succs {
    fn as_ref(&self) -> &[usize] {
        self
    }
}

pub(in crate::emit) fn successors(term: Option<Term>) -> Succs {
    match term {
        None | Some(Term::Ret) => Succs::Exit,
        Some(Term::CondBr(_, yes, no)) => Succs::Branch([yes, no]),
        Some(Term::Br(dst)) => Succs::Jump(dst),
    }
}

/// LLVM rotates the sign into bit zero after taking the magnitude. The
/// magnitude of i64::MIN loses its high bit, giving the reserved code 1.
fn signed(value: i64) -> u64 {
    (value.unsigned_abs() << 1) | u64::from(value.is_negative())
}

/// The output buffer is also the destination for block-length fixups. Only
/// the uncommitted suffix (0..63 bits) lives outside the final allocation.
struct Writer {
    bytes: Vec<u8>,
    lane: u64,
    used: u32,
    code_width: u32,
}

impl Default for Writer {
    fn default() -> Self {
        Self::preallocated(0)
    }
}

impl Writer {
    fn preallocated(word_hint: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(word_hint.saturating_mul(4)),
            lane: 0,
            used: 0,
            code_width: 2,
        }
    }

    #[inline]
    fn bits(&mut self, field: u64, count: u32) {
        debug_assert!((1..64).contains(&count) && field >> count == 0);
        let filled = self.used + count;
        let low = self.lane | (field << self.used);
        self.used = filled % 64;
        self.lane = if filled < 64 {
            low
        } else {
            self.bytes.extend_from_slice(&low.to_le_bytes());
            // Only the new field can straddle the boundary. Shifting it by
            // its full width on an exact fit produces an empty next lane.
            field >> (count - self.used)
        };
    }

    /// Pack two groups per iteration for multi-group operands. In particular
    /// every byte in a string takes a single append, even above 0x1f.
    #[inline]
    fn vbr<const WIDTH: u32>(&mut self, mut value: u64) {
        let payload = WIDTH - 1;
        let more = 1 << payload;
        let mask = more - 1;
        while value >= more {
            let lo = (value & mask) | more;
            let hi = (value >> payload) & mask;
            value >>= 2 * payload;
            let pair = lo | (hi << WIDTH);
            if value == 0 {
                self.bits(pair, 2 * WIDTH);
                return;
            }
            self.bits(pair | (more << WIDTH), 2 * WIDTH);
        }
        self.bits(value, WIDTH);
    }

    fn align(&mut self) {
        let n = self.used.div_ceil(32) as usize * 4;
        if n != 0 {
            self.bytes.extend_from_slice(&self.lane.to_le_bytes()[..n]);
            self.lane = 0;
            self.used = 0;
        }
    }

    /// ENTER_SUBBLOCK uses the parent's code width. The length counts only
    /// the child's word-aligned body, including its END_BLOCK marker.
    fn block(&mut self, id: u64, width: u32, body: impl FnOnce(&mut Self)) {
        self.bits(1, self.code_width);
        self.vbr::<8>(id);
        self.vbr::<4>(u64::from(width));
        self.align();
        let offset = self.bytes.len();
        self.bytes.extend_from_slice(&[0; 4]);
        let parent = std::mem::replace(&mut self.code_width, width);
        body(self);
        self.bits(0, width);
        self.code_width = parent;
        self.align();
        let words = (self.bytes.len() - offset - 4) / 4;
        self.bytes[offset..offset + 4].copy_from_slice(&(words as u32).to_le_bytes());
    }

    #[inline]
    fn header(&mut self, code: u64, count: usize) {
        const UNABBREV_RECORD: u64 = 3;
        // Both header fields normally fit one VBR6 group.
        if code < 32 && count < 32 {
            let fields = code | ((count as u64) << 6);
            self.bits(
                UNABBREV_RECORD | (fields << self.code_width),
                self.code_width + 12,
            );
        } else {
            self.bits(UNABBREV_RECORD, self.code_width);
            self.vbr::<6>(code);
            self.vbr::<6>(count as u64);
        }
    }

    #[inline]
    fn record(&mut self, code: u64, fields: &[u64]) {
        self.header(code, fields.len());
        for &value in fields {
            self.vbr::<6>(value);
        }
    }

    /// Encode a fixed prefix followed by a mapped slice, without building a
    /// separate list of u64 operands for calls, aggregates or long strings.
    fn sequence<T>(&mut self, code: u64, prefix: &[u64], tail: &[T], map: impl Fn(&T) -> u64) {
        self.header(code, prefix.len() + tail.len());
        for &value in prefix {
            self.vbr::<6>(value);
        }
        for item in tail {
            self.vbr::<6>(map(item));
        }
    }

    fn emit_byte_record(&mut self, code: u64, head: &[u64], payload: &[u8]) {
        self.sequence(code, head, payload, |&b| u64::from(b));
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_uses_first_declaration_and_preserves_argument_order() {
        let mut m = Module::default();
        let b = m.new_block();
        let i = m.int(32);
        let sig = m.func_ty(i, vec![i, i]);
        let f = m.function("sum", sig, None, false);
        assert_eq!(m.function("sum", i, None, false), f);
        let args = vec![m.i32(2), m.i32(1)];
        let result = m.call(b, f, args.clone());
        assert_eq!(m.type_of(result), i);
        assert!(matches!(&m.insts[0].op, Op::Call(0, values) if values == &args));
    }

    #[test]
    #[should_panic(expected = "call of a non-function")]
    fn call_rejects_non_function_values() {
        let mut m = Module::default();
        let value = m.i32(0);
        m.call(0, value, vec![]);
    }

    #[test]
    #[should_panic(expected = "call of a non-function: function 0 has type Int(32)")]
    fn reports_invalid_callee_declaration() {
        let mut m = Module::default();
        let i = m.int(32);
        let f = m.function("bad", i, None, false);
        m.call(0, f, vec![]);
    }

    #[test]
    #[should_panic(expected = "element of a non-array")]
    fn element_rejects_scalar_pointee() {
        let mut m = Module::default();
        let i = m.int(32);
        let scalar = m.global("scalar", i, 3);
        let index = m.i32(0);
        m.element(0, scalar, index);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    #[should_panic(expected = "bitcode table exceeds 32-bit index range")]
    fn append_rejects_index_past_u32() {
        // Zero-sized entries exercise the actual limit without allocating storage.
        let mut table = vec![(); u32::MAX as usize];
        assert_eq!(append_indexed(&mut table, ()), u32::MAX);
        append_indexed(&mut table, ());
    }

    // One module exercises all instruction forms. Deliberately build blocks
    // out of layout order, with both an unused phi and a folded loop latch.
    fn writer_fixture(native: bool) -> Module {
        let mut m = Module {
            fp32_ftz: native,
            native_16bit: native,
            fast_math: if native { 0x1f } else { 0 },
            ..Module::default()
        };
        let entry = m.new_block();
        let exit = m.new_block();
        let header = m.new_block();
        let latch = m.new_block();
        let step = m.new_block();
        let _unreachable = m.new_block();

        let i = m.int(32);
        let void = m.void();
        let main_sig = m.func_ty(void, vec![]);
        m.ptr(main_sig);
        let main = m.function("main", main_sig, None, true);
        let f = m.float();
        let pair = m.named_struct("pair", vec![i, f]);
        let sig = m.func_ty(pair, vec![i, f]);
        let read = m.function("read", sig, Some(Attr::ReadOnly), false);
        let sink_sig = m.func_ty(void, vec![i]);
        let sink = m.function("sink", sink_sig, Some(Attr::NoDuplicate), false);

        let arr = m.array(2, i);
        let shared = m.global("shared", arr, 3);
        let neg = m.i32(u32::MAX);
        let one = m.i32(1);
        let table = m.aggregate(arr, &[neg, one]);
        let data = m.constant_global("data", table);
        let wide = m.int(64);
        m.int_const(wide, i64::MIN);
        m.int_const(wide, i64::MAX);
        m.i16(0x8000);
        m.i8(0x80);
        m.bool(true);
        let double = m.double();
        let vector = m.vector(2, double);
        m.undef(vector);
        let half = m.f16(0x8000);
        let payload = m.f32(0x7fc0_1234);
        let begin = m.element(entry, data, one);
        let initial = m.load(entry, begin);
        m.terminate(entry, Term::Br(header));

        let phi = m.phi(header, i);
        let unused = m.phi(header, i);
        m.set_phi(unused, vec![(initial, entry), (unused, latch)]);
        let cond = m.cmp(header, pred::SLT, phi, one);
        m.terminate(header, Term::CondBr(cond, step, exit));
        let addr = m.element(step, shared, phi);
        m.store(step, addr, phi);
        let old = m.atomic(step, Rmw::Xor, addr, one);
        let seen = m.cmpxchg(step, addr, old, neg);
        let pick = m.select(step, cond, seen, phi);
        let h = m.bin(step, Bin::Mul, half, half);
        let promoted = m.cast(step, Cast::FpExt, h, f);
        let sum = m.bin(step, Bin::Add, promoted, payload);
        let result = m.call(step, read, vec![pick, sum]);
        let part = m.extract(step, result, 0);
        m.call(step, sink, vec![part]);
        let next = m.bin(step, Bin::Add, part, one);
        m.terminate(step, Term::Br(latch));
        m.terminate(latch, Term::Br(header));
        m.set_phi(phi, vec![(initial, entry), (next, latch)]);
        m.terminate(exit, Term::Ret);

        let label = m.md_str("test\0\u{03b1}");
        let function = m.md_value(main);
        let constant = m.md_value(table);
        let global = m.md_value(shared);
        let node = m.md_node(vec![
            Some(label),
            None,
            Some(function),
            Some(constant),
            Some(global),
        ]);
        m.named_md("dx.test", vec![node]);
        m
    }

    #[test]
    fn complete_module_matches_golden_bitcode() {
        let streams = [false, true].map(|native| {
            let module = writer_fixture(native);
            let bytes = module.write();
            assert_eq!(bytes, module.write());
            (bytes.len(), blake3::hash(&bytes).to_hex().to_string())
        });
        // Complete byte-stream lengths and BLAKE3 digests from faa740e.
        assert_eq!(
            streams,
            [
                (
                    960,
                    "ba34e64eff0a20deb25fd0d547b06a92703a12f23cc4b92b9ff050a6041c0424".into()
                ),
                (
                    1008,
                    "e2482ce68a0c0af3114e95f6cc18ad3f3a17640dce42055c43eca5d2baed25b7".into()
                ),
            ]
        );
    }

    #[test]
    fn nested_length_words_and_vbr_boundaries() {
        // Packed independently as a sequence of low-bit-first fields. The
        // child header straddles two words and the END markers pad separately.
        let expected: [u32; 11] = [
            0x0000_0c21,
            0x0000_0009,
            0x0830_02fb,
            0x0001_0060,
            0x0000_0005,
            0xf006_0603,
            0x81ff_c181,
            0xffff_f060,
            0xffff_ffff,
            0x00ff_ffff,
            0x0000_000b,
        ];
        let mut w = Writer::default();
        w.block(MODULE_BLOCK, 3, |w| {
            w.record(31, &[32]);
            w.block(128, 4, |w| w.record(32, &[0, 31, 32, 1023, 1024, u64::MAX]));
            w.record(1, &[]);
        });
        assert_eq!(w.finish(), expected.map(u32::to_le_bytes).concat());
    }

    #[test]
    fn signed_encoding_includes_the_minimum_integer_escape() {
        assert_eq!(
            [i64::MIN, -2, -1, 0, 1, 2, i64::MAX].map(signed),
            [1, 5, 3, 0, 2, 4, u64::MAX - 1]
        );
    }

    #[test]
    fn unused_phi_cycles_do_not_change_the_stream() {
        let mut module = writer_fixture(false);
        let stream = module.write();
        let i = module.int(32);
        let first = module.phi(2, i);
        let second = module.phi(2, i);
        module.set_phi(first, vec![(second, 3)]);
        module.set_phi(second, vec![(first, 3)]);
        assert_eq!(module.write(), stream);
    }

    #[test]
    fn vbr_round_trips_at_every_bit_offset_with_minimal_groups() {
        // Decode individual bits independently of the writer's lane size.
        fn check<const W: u32>(value: u64) {
            let payload = W - 1;
            let groups = (64 - value.leading_zeros()).max(1).div_ceil(payload);
            for prefix in 0..64 {
                let mut writer = Writer::default();
                if prefix != 0 {
                    writer.bits((1u64 << prefix) - 1, prefix);
                }
                writer.vbr::<W>(value);
                let bytes = writer.finish();
                let bit = |i: u32| (bytes[(i / 8) as usize] >> (i % 8)) & 1;
                assert!((0..prefix).all(|i| bit(i) == 1));
                let mut decoded = 0u128;
                for group in 0..groups {
                    let base = prefix + group * W;
                    for j in 0..payload {
                        decoded |= u128::from(bit(base + j)) << (group * payload + j);
                    }
                    assert_eq!(bit(base + payload), u8::from(group + 1 < groups));
                }
                assert_eq!(decoded, u128::from(value));
                let end = prefix + groups * W;
                let padded = end.next_multiple_of(32);
                assert_eq!(bytes.len(), (padded / 8) as usize);
                assert!((end..padded).all(|i| bit(i) == 0));
            }
        }
        for value in [0, 1, 7, 8, 31, 32, 127, 128, 1023, 1024, 1 << 63, u64::MAX] {
            check::<4>(value);
            check::<6>(value);
            check::<8>(value);
        }
    }

    #[test]
    fn interning_respects_width_sign_and_late_payload_fixups() {
        let mut m = Module::default();
        let values = [
            m.bool(true),
            m.i8(0xff),
            m.i16(0xffff),
            m.i32(u32::MAX),
            m.i8(0x80),
            m.i16(0x8000),
            m.i32(0x8000_0000),
        ];
        for (i, value) in values.into_iter().enumerate() {
            let expected = [-1, -1, -1, -1, -128, -32768, -2147483648][i];
            assert_eq!(value, V::Const(i as u32));
            assert_eq!(m.int_value(value), Some(expected));
            assert_eq!(m.int_const(m.type_of(value), expected), value);
        }
        let i32_ty = m.int(32);
        let array = m.array(1, i32_ty);
        let placeholder = m.aggregate(array, &values[3..4]);
        let actual = m.aggregate(array, &values[6..]);
        let table = m.constant_global("table", placeholder);
        m.replace_const(placeholder, actual);
        assert_ne!(placeholder, actual);
        assert_eq!(placeholder, m.aggregate(array, &values[3..4]));
        assert_eq!(actual, m.aggregate(array, &values[6..]));
        assert_eq!(m.consts[7], m.consts[8]);
        assert_eq!(m.globals[0].init, placeholder.constant_id());
        assert_eq!(m.type_of(table), m.ptr(array));
    }

    #[test]
    fn branch_only_phi_survives_and_folded_edges_use_opposite_labels() {
        let mut m = Module::default();
        let entry = m.new_block();
        let header = m.new_block();
        let step = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let yes = m.bool(true);
        let no = m.bool(false);
        let flag = m.phi(header, m.type_of(yes));
        m.set_phi(flag, vec![(yes, entry), (no, latch)]);
        m.terminate(entry, Term::Br(header));
        m.terminate(header, Term::CondBr(flag, step, exit));
        m.terminate(step, Term::Br(latch));
        m.terminate(latch, Term::Br(header));
        m.terminate(exit, Term::Ret);

        let plan = Bitcode::plan(&m);
        assert_eq!(plan.absolute(flag), plan.first_result);
        assert_eq!(plan.layout.order, [entry, header, exit, step]);
        assert_eq!(plan.layout.labels[latch].target, 1);
        assert_eq!(plan.layout.labels[latch].source, 3);

        // Identical branch arms are still two edges, not a unique predecessor.
        m.terminate(step, Term::CondBr(yes, latch, latch));
        assert_eq!(
            Layout::build(&m.blocks).order,
            [entry, header, exit, step, latch]
        );
    }

    #[test]
    #[should_panic(expected = "forward reference outside a phi")]
    fn result_cannot_be_used_before_its_block() {
        let mut m = Module::default();
        let entry = m.new_block();
        let later = m.new_block();
        let one = m.i32(1);
        let future = m.bin(later, Bin::Add, one, one);
        m.bin(entry, Bin::Mul, future, one);
        m.terminate(entry, Term::Br(later));
        m.terminate(later, Term::Ret);
        m.write();
    }

    #[test]
    #[should_panic(expected = "use of a void value")]
    fn void_call_has_no_serialized_result() {
        let mut m = Module::default();
        let block = m.new_block();
        let void = m.void();
        let signature = m.func_ty(void, Vec::new());
        let callee = m.function("barrier", signature, Some(Attr::NoDuplicate), false);
        let value = m.call(block, callee, Vec::new());
        let i = m.int(32);
        m.cast(block, Cast::Bitcast, value, i);
        m.terminate(block, Term::Ret);
        m.write();
    }

    struct ByteRecordCase {
        head: &'static [u64],
        payload: &'static [u8],
    }

    #[test]
    fn byte_records_and_the_final_flush_write_known_bits() {
        let cases = [
            ByteRecordCase { head: &[], payload: b"" },
            ByteRecordCase { head: &[], payload: b"dxil-ms-dx" },
            ByteRecordCase { head: &[0], payload: b"dbg" },
            ByteRecordCase { head: &[7, 1024], payload: b"dx.op.rawBufferLoad.f32" },
            ByteRecordCase {
                head: &[],
                payload: b"e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64",
            },
        ];
        for case in &cases {
            let mut fast_writer = Writer::preallocated(32);
            fast_writer.block(MODULE_BLOCK, 3, |w| {
                w.emit_byte_record(6, case.head, case.payload)
            });
            let actual = fast_writer.finish();

            let mut baseline = Writer::default();
            let mut flat = Vec::with_capacity(case.head.len() + case.payload.len());
            flat.extend_from_slice(case.head);
            flat.extend(case.payload.iter().map(|&byte| u64::from(byte)));
            baseline.block(MODULE_BLOCK, 3, |w| w.record(6, &flat));
            baseline.align();
            let reference = baseline.bytes;
            assert_eq!(actual, reference);
        }
    }

    #[test]
    fn primitive_types_are_made_once_in_first_use_order() {
        let mut module = Module::default();
        let ty_f32 = module.float();
        let ty_i32 = module.int(32);
        let ty_i1 = module.int(1);
        let ty_i8 = module.int(8);
        let ty_void = module.void();
        let expected_order = [
            TypeDef::Float,
            TypeDef::Int(32),
            TypeDef::Int(1),
            TypeDef::Int(8),
            TypeDef::Void,
        ];
        assert_eq!(module.types.as_slice(), &expected_order);
        assert_eq!(module.float(), ty_f32);
        assert_eq!(module.int(32), ty_i32);
        assert_eq!(module.int(1), ty_i1);
        assert_eq!(module.int(8), ty_i8);
        assert_eq!(module.void(), ty_void);

        // Build nested loops sharing one conditional latch block to exercise
        // both dual-latch detachment and back-edge unification.
        let main_sig = module.func_ty(ty_void, vec![]);
        module.ptr(main_sig);
        let _entry_fn = module.function("main", main_sig, None, true);
        let blk_entry = module.new_block();
        let blk_outer = module.new_block();
        let blk_inner = module.new_block();
        let blk_latch = module.new_block();
        let blk_done = module.new_block();
        let k_zero = module.i32(0);
        let k_one = module.i32(1);
        let phi_outer = module.phi(blk_outer, ty_i32);
        let phi_inner = module.phi(blk_inner, ty_i32);
        let step_val = module.bin(blk_latch, Bin::Add, phi_inner, k_one);
        let stay_inner = module.cmp(blk_latch, pred::IULT, step_val, k_one);
        let enter_inner = module.cmp(blk_outer, pred::EQ, phi_outer, k_zero);
        module.terminate(blk_entry, Term::Br(blk_outer));
        module.terminate(blk_outer, Term::CondBr(enter_inner, blk_inner, blk_done));
        module.terminate(blk_inner, Term::Br(blk_latch));
        module.terminate(blk_latch, Term::CondBr(stay_inner, blk_inner, blk_outer));
        module.terminate(blk_done, Term::Ret);
        module.set_phi(phi_outer, vec![(k_zero, blk_entry), (step_val, blk_latch)]);
        module.set_phi(
            phi_inner,
            vec![(phi_outer, blk_outer), (step_val, blk_latch)],
        );

        module.single_latches();
        let stream = module.write();
        assert_eq!(&stream[..4], b"BC\xC0\xDE");
    }
}
