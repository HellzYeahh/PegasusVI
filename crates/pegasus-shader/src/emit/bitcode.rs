//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub mod opt;
pub(super) mod pairs;
mod pegasus_opt;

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

pub(super) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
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
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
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
enum Op {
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
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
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

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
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
    types: Vec<TypeDef>,
    type_ids: FastMap<TypeDef, u32>,
    scalars: ScalarTypeCache,
    consts: Vec<(Ty, Const)>,
    const_ids: FastMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: FastMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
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
}

impl Module {
    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let id = self.types.len() as u32;
        let ty = Ty(id);
        self.scalars.latch(&def, ty);
        self.types.push(def.clone());
        self.type_ids.insert(def, id);
        ty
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
        self.ty(TypeDef::Ptr(to, 0))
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
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        let entry = (ty, c);
        if let Some(&cid) = self.const_ids.get(&entry) {
            return V::Const(cid);
        }
        let cid = self.consts.len() as u32;
        self.consts.push(entry.clone());
        self.const_ids.insert(entry, cid);
        V::Const(cid)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i16(&mut self, v: u16) -> V {
        let t = self.int(16);
        self.int_const(t, i64::from(v as i16))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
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
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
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

    /// Gives constant `old` the content of `new` (both stay valid).
    pub fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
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

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// Returns the terminator assigned to `blk`, if finalized.
    pub fn term(&self, blk: usize) -> Option<Term> {
        self.blocks.get(blk).and_then(|entry| entry.term)
    }

    pub fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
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
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op {
                    if lane < 4 {
                        max_extract_lane[src as usize] =
                            max_extract_lane[src as usize].max(lane as i8);
                        extract_mask[src as usize] |= 1u8 << lane;
                    }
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
                            if mask == 1 {
                                if let (Some(V::Inst(h)), Some(off)) =
                                    (args.get(1), args.get(2).copied())
                                {
                                    let off_key = match off {
                                        V::Const(c) => {
                                            (0u32, self.const_u32(V::Const(c)).unwrap_or(0))
                                        }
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
                                    if let V::Const(ci) = off {
                                        if !seen_t252.insert((*h, ci)) {
                                            s.dup_rawload_same_const_off += 1;
                                        }
                                    }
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
                        if let Op::Bin(Bin::Shl, _, k2) = self.insts[*shl_id as usize].op {
                            if self.const_u32(*k1).is_some()
                                && self.const_u32(*k1) == self.const_u32(k2)
                            {
                                s.lshr_shl_same_k += 1;
                            }
                        }
                    }
                    Op::Bin(Bin::Shl, V::Inst(lshr_id), k1) => {
                        if let Op::Bin(Bin::LShr, _, k2) = self.insts[*lshr_id as usize].op {
                            if self.const_u32(*k1).is_some()
                                && self.const_u32(*k1) == self.const_u32(k2)
                            {
                                s.shl_lshr_same_k += 1;
                            }
                        }
                    }
                    Op::Bin(Bin::Add, V::Inst(add_id), k1) => {
                        if self.const_u32(*k1).is_some() {
                            if let Op::Bin(Bin::Add, _, k2) = self.insts[*add_id as usize].op {
                                if self.const_u32(k2).is_some() {
                                    s.add_add_const += 1;
                                }
                            }
                        }
                    }
                    Op::Bin(Bin::And, V::Inst(and_id), k1) => {
                        if self.const_u32(*k1).is_some() {
                            if let Op::Bin(Bin::And, _, k2) = self.insts[*and_id as usize].op {
                                if self.const_u32(k2).is_some() {
                                    s.and_and_const += 1;
                                }
                            }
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

    pub fn write(&self) -> Vec<u8> {
        let inst_words = self.insts.len().saturating_mul(4);
        let const_words = self.consts.len().saturating_mul(2);
        let md_words = self.mds.len().saturating_mul(4);
        let word_budget = 256usize
            .saturating_add(inst_words)
            .saturating_add(const_words)
            .saturating_add(md_words);
        let mut w = Writer::preallocated(word_budget);
        let mut rec_buf: Vec<u64> = Vec::with_capacity(24);
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 (and 5 for entry-point `"fp32-denorm-mode"="ftz"` when enabled).
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            rec_buf.clear();
            rec_buf.push(id);
            rec_buf.push(0xFFFF_FFFF);
            for &k in kinds {
                rec_buf.extend([0, k]);
            }
            w.record(3, &rec_buf);
        }
        if self.fp32_ftz {
            rec_buf.clear();
            rec_buf.extend([5, 0xFFFF_FFFF, 4]);
            rec_buf.extend(b"fp32-denorm-mode\0ftz\0".iter().map(|&b| u64::from(b)));
            w.record(3, &rec_buf);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        let group_count = if self.fp32_ftz { 5 } else { 4 };
        for id in 1..=group_count {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Half => w.record(10, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Vector(n, e) => w.record(12, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    rec_buf.clear();
                    rec_buf.push(0u64);
                    rec_buf.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.emit_byte_record(19, &[], n.as_bytes());
                            w.record(20, &rec_buf);
                        }
                        None => w.record(18, &rec_buf),
                    }
                }
                TypeDef::Func(ret, params) => {
                    rec_buf.clear();
                    rec_buf.push(0u64);
                    rec_buf.push(u64::from(ret.0));
                    rec_buf.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &rec_buf);
                }
            }
        }
        w.exit();

        w.emit_byte_record(2, &[], b"dxil-ms-dx");
        let datalayout: &[u8] = if self.native_16bit {
            b"e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64"
        } else {
            b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64"
        };
        w.emit_byte_record(3, &[], datalayout);
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (1, first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = if f.body && self.fp32_ftz {
                5
            } else {
                f.attr.map_or(0, |a| a as u64)
            };
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Half(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    rec_buf.clear();
                    for &cid in ids {
                        rec_buf.push(const_id(cid));
                    }
                    w.record(7, &rec_buf);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.is_empty() && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
            {
                // Preserve dedicated latches: never merge into a predecessor
                // that already carries a back-edge to an enclosing loop.
                let pred_already_latches = succs(*p)
                    .iter()
                    .any(|&other| other != b && pos[other] <= pos[*p]);
                if !pred_already_latches {
                    fold[b] = Some((*p, h));
                }
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.emit_byte_record(1, &[], s.as_bytes()),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    rec_buf.clear();
                    for opt_md in ops {
                        rec_buf.push(opt_md.map_or(0, |md| u64::from(md.0) + 1));
                    }
                    w.record(3, &rec_buf);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.emit_byte_record(4, &[], name.as_bytes());
            rec_buf.clear();
            for md in nodes {
                rec_buf.push(u64::from(md.0));
            }
            w.record(10, &rec_buf);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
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
        ]
        .into_iter()
        .enumerate()
        {
            w.emit_byte_record(6, &[id as u64], kind.as_bytes());
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            w.emit_byte_record(1, &[i as u64], name.as_bytes());
        }
        w.exit();

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => {
                        if self.fast_math != 0
                            && matches!(
                                self.types[inst.ty.0 as usize],
                                TypeDef::Float | TypeDef::Half
                            )
                        {
                            w.record(2, &[rel(*a), rel(*b), *op as u64, self.fast_math]);
                        } else {
                            w.record(2, &[rel(*a), rel(*b), *op as u64]);
                        }
                    }
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        rec_buf.clear();
                        rec_buf.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        rec_buf.push(rel(V::Func(*f)));
                        rec_buf.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &rec_buf);
                    }
                    Op::Phi(incoming) => {
                        rec_buf.clear();
                        rec_buf.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            rec_buf.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            rec_buf.push(from(b));
                        }
                        w.record(16, &rec_buf);
                    }
                    Op::Gep(ty, p, idx) => {
                        rec_buf.clear();
                        rec_buf.extend([0, u64::from(ty.0), rel(*p)]);
                        rec_buf.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &rec_buf);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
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

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

/// Shared control-flow & Cooper-Harvey-Kennedy immediate-dominator analysis
/// usable on both forward CFGs and reversed post-dominator graphs.
pub(super) struct CfgGraph {
    pub(super) rpo: Vec<usize>,
    pub(super) preds: Vec<Vec<usize>>,
    pub(super) idom: Vec<usize>,
}

impl CfgGraph {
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

/// Rewrites every value operand read by `op` in place using `transform`.
fn rewrite_operands(op: &mut Op, mut transform: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, lhs, rhs)
        | Op::Cmp(_, lhs, rhs)
        | Op::Store(lhs, rhs)
        | Op::AtomicRmw(_, lhs, rhs) => {
            *lhs = transform(*lhs);
            *rhs = transform(*rhs);
        }
        Op::Cast(_, src) | Op::Extract(src, _) | Op::Load(src) => *src = transform(*src),
        Op::Select(x, y, z) | Op::CmpXchg(x, y, z) => {
            *x = transform(*x);
            *y = transform(*y);
            *z = transform(*z);
        }
        Op::Call(_, call_args) => {
            for slot in call_args {
                *slot = transform(*slot);
            }
        }
        Op::Phi(edges) => {
            for (val, _) in edges {
                *val = transform(*val);
            }
        }
        Op::Gep(_, base, indices) => {
            *base = transform(*base);
            for slot in indices {
                *slot = transform(*slot);
            }
        }
    }
}

/// A block's successors (at most two), without allocating.
pub(super) struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

impl AsRef<[usize]> for Succs {
    fn as_ref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn preallocated(word_hint: usize) -> Self {
        Self {
            words: Vec::with_capacity(word_hint),
            cur: 0,
            bits: 0,
            stack: Vec::with_capacity(8),
        }
    }

    #[inline]
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    #[inline]
    fn emit(&mut self, val: u64, width: u32) {
        debug_assert!(width > 0 && width <= 32 && (val >> width) == 0);
        self.cur |= val << self.bits;
        self.bits += width;
        if self.bits > 31 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    fn vbr(&mut self, mut val: u64, width: u32) {
        let cont_bit = 1u64 << (width - 1);
        let chunk_mask = cont_bit - 1;
        loop {
            if val < cont_bit {
                self.emit(val, width);
                break;
            }
            self.emit((val & chunk_mask) | cont_bit, width);
            val >>= width - 1;
        }
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    /// Streams an unabbreviated record whose operands are `head` followed by each
    /// raw byte of `payload` encoded as VBR6 without allocating an intermediate buffer.
    fn emit_byte_record(&mut self, code: u64, head: &[u64], payload: &[u8]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr((head.len() + payload.len()) as u64, 6);
        for &word in head {
            self.vbr(word, 6);
        }
        for &byte in payload {
            self.vbr(u64::from(byte), 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for word in self.words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            fast_writer.enter(MODULE_BLOCK, 3);
            fast_writer.emit_byte_record(6, case.head, case.payload);
            fast_writer.exit();
            let actual = fast_writer.finish();

            let mut baseline = Writer::default();
            baseline.enter(MODULE_BLOCK, 3);
            let mut flat = Vec::with_capacity(case.head.len() + case.payload.len());
            flat.extend_from_slice(case.head);
            flat.extend(case.payload.iter().map(|&byte| u64::from(byte)));
            baseline.record(6, &flat);
            baseline.exit();
            baseline.align();
            let reference: Vec<u8> = baseline
                .words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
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
