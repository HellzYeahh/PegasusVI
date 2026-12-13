//! Clean-room PegasusVI 2.0 DXIL IR Optimizer (`pegasus_opt`).
//!
//! All passes here are 100% vendor-neutral and mathematically exact (except
//! finite-proven `legacy_mul` collapse, which requires `nsz` fast-math and
//! strict finiteness proof, and `UMin` clamp elision, which honors the
//! module's `opt_umin_bounds` flag):
//!
//! 1. **Dead-Lane `rawBufferLoad` Mask Shrinking (`shrink_raw_buffer_loads`)**:
//!    Tightens `dx.op.rawBufferLoad.*` masks (`15 -> 7/3/1`, `7 -> 3/1`, `3 -> 1`)
//!    strictly to the contiguous prefix `[0..=max_extracted_lane]` when all
//!    uses are data-lane extracts (`0..4`).
//! 2. **Bitcast-Through-`Select` / `Phi` Canonicalization (`elim_bitcast_churn`)**:
//!    Rewrites `i32` `Select` and `Phi` nodes directly to `f32` (and `i16` to
//!    `half`) whenever all incoming operands and all uses are bitcast-compatible,
//!    eliminating redundant `bitcast` churn and unlocking downstream CSE/folding.
//! 3. **Integer Bit-Mask / Shift / Address Peepholes & Deep Bounds
//!    (`peephole_int_and_bounds`)**:
//!    - `lshr(shl(x, k), k) -> and(x, mask >> k)`
//!    - `shl(lshr(x, k), k) -> and(x, mask << k)`
//!    - `and(and(x, m1), m2) -> and(x, m1 & m2)`, `or(or)`, `xor(xor)`, `xor(x,x) -> 0`, `sub(x,x) -> 0`
//!    - `add(add(x, k1), k2) -> add(x, k1 + k2)`, `lshr(lshr)`, `shl(shl)`
//!    - `and(x, m) -> x` when `deep_u32_bound(x) <= m` and `m` is `(1<<k)-1`
//!    - `trunc(and(x, m)) -> trunc(x)` when `m` covers all target bits
//!    - Packed 16-bit lane unpack cancellation: `trunc_i16(or(zext_i16(lo), shl(hi, 16))) -> lo`,
//!      `trunc_i16(lshr(or(zext_i16(lo), shl(zext_i16(hi), 16)), 16)) -> hi`
//!    - Deep sound unsigned upper-bound analysis (`Ubfe`, `Countbits`, `UMin`, `UMax`,
//!      `SLOT_SHIFTS` `t253` bounded by `SHIFT_STRUCTURE = 0x80`, bounded `Phi`s)
//!    - Overflow-proof wrap-check elimination: `icmp iult (add a, b), b` -> `false`
//!      when `bound(a) + bound(b) <= u32::MAX` (elides redundant `shifted()` guards).
//! 4. **Provably-Finite `legacy_mul` Elision (`elim_provably_finite_legacy_mul`)**:
//!    When `nsz` (`fast_math & 0x08`) is active, simplifies `legacy_mul(a, b)`
//!    patterns to plain `FMul(a, b)` whenever both `a` and `b` are mathematically
//!    proven finite (never `±Inf` or `NaN`), with zero risk of `0 * Inf -> NaN`.
//! 5. **Exact Guarded-Select Dead-Lane Propagation (`elim_guarded_selects`)**:
//!    100% vendor-neutral backward lane-demand analysis eliminating redundant
//!    `EXEC`-guard `select(g, new, old)` instructions on intermediate VGPR
//!    temporaries whose results are only observed in lanes where `g` holds
//!    (inside matching/nested `select(g, ...)` arms or single-predecessor
//!    `CondBr(g, then, _)` guarded stores), preserving all live-out selects,
//!    `Phi` loop values, memory-indexing operands, and cross-lane wave/quad/
//!    derivative ops identically.

use super::{
    Bin, Cast, Const, Module, Op, Term, Ty, TypeDef, V, for_each_operand, opt, pred,
    rewrite_operands,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SHIFT_STRUCTURE, SLOT_SHIFTS};

impl Module {
    /// Runs PegasusVI 2.0/2.1 clean-room IR passes integrated with `Module::optimise`.
    pub(crate) fn pegasus_optimise_round(&mut self, passes: u32) -> bool {
        let mut changed = false;
        if passes & opt::FOLD != 0 {
            changed |= self.elim_guarded_selects();
            changed |= self.elim_bitcast_churn();
            changed |= self.peephole_int_and_bounds();
            if self.fast_math & 0x08 != 0 {
                changed |= self.elim_provably_finite_legacy_mul();
            }
        }
        changed
    }

    /// Post-DCE clean-room passes that inspect final live uses.
    pub(crate) fn pegasus_optimise_post_dce(&mut self, passes: u32) {
        if passes & opt::DEAD != 0 {
            self.shrink_raw_buffer_loads();
        }
    }

    // ---- 1. Dead-lane rawBufferLoad mask shrinking ----

    /// Tightens `dx.op.rawBufferLoad.*` masks to the smallest contiguous prefix
    /// `{1, 3, 7, 15}` covering all extracted data lanes (`0..=3`).
    fn shrink_raw_buffer_loads(&mut self) {
        let n = self.insts.len();
        if n == 0 {
            return;
        }
        let is_raw_load: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.rawBufferLoad."))
            .collect();
        if !is_raw_load.iter().any(|&b| b) {
            return;
        }

        // Track maximum extracted data lane (0..=3) for each instruction;
        // `u8::MAX` marks an instruction with any non-data-extract user (e.g. lane 4 status).
        const UNSAFE: u8 = 0xFF;
        const UNUSED: u8 = 0xFE;
        let mut max_lane = vec![UNUSED; n];

        let reached = self.reached();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                match &self.insts[id as usize].op {
                    Op::Extract(V::Inst(src), lane) if *lane < 4 => {
                        let slot = &mut max_lane[*src as usize];
                        if *slot != UNSAFE {
                            let l = *lane as u8;
                            *slot = if *slot == UNUSED { l } else { (*slot).max(l) };
                        }
                    }
                    other => {
                        for_each_operand(other, |v| {
                            if let V::Inst(src) = v {
                                max_lane[src as usize] = UNSAFE;
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                max_lane[c as usize] = UNSAFE;
            }
        }

        // Apply contiguous mask tightening on live `rawBufferLoad` instructions.
        let mut patches: Vec<(usize, u8)> = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                let hi = max_lane[id as usize];
                if hi >= 3 {
                    // Already needs lane 3 (mask=15), unused, or unsafe.
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if !is_raw_load[*f as usize] || args.len() < 5 {
                    continue;
                }
                if self.int_k(args[0]).is_none_or(|(_, code)| code != 139) {
                    continue;
                }
                let Some((_, cur_mask)) = self.int_k(args[4]) else {
                    continue;
                };
                let needed_mask = (1u8 << (hi + 1)) - 1;
                if u64::from(needed_mask) < cur_mask {
                    patches.push((id as usize, needed_mask));
                }
            }
        }

        for (idx, needed_mask) in patches {
            let mask_val = self.i8(needed_mask);
            if let Op::Call(_, args) = &mut self.insts[idx].op {
                args[4] = mask_val;
            }
        }
    }

    // ---- 2. Bitcast-through-Select / Phi canonicalization ----

    /// Converts a constant or bitcast operand `v` from `src_ty` to `dst_ty`
    /// (`i32 <-> f32` or `i16 <-> half`) without emitting any new instructions.
    fn unwrap_bitcast_operand(&mut self, v: V, dst_ty: Ty) -> Option<V> {
        let dst_def = self.types[dst_ty.0 as usize].clone();
        match v {
            V::Inst(id) => {
                if let Op::Cast(Cast::Bitcast, inner) = self.insts[id as usize].op
                    && self.type_of(inner) == dst_ty
                {
                    return Some(inner);
                }
                None
            }
            V::Const(ci) => {
                let (cty, cval) = self.consts[ci as usize].clone();
                let src_def = self.types[cty.0 as usize].clone();
                match (src_def, cval, dst_def) {
                    (_, Const::Undef, _) => Some(self.undef(dst_ty)),
                    (TypeDef::Int(32), Const::Int(bits), TypeDef::Float) => {
                        Some(self.f32(bits as u32))
                    }
                    (TypeDef::Float, Const::Float(bits), TypeDef::Int(32)) => Some(self.i32(bits)),
                    (TypeDef::Int(16), Const::Int(bits), TypeDef::Half) => {
                        Some(self.f16(bits as u16))
                    }
                    (TypeDef::Half, Const::Half(bits), TypeDef::Int(16)) => Some(self.i16(bits)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Rewrites connected components of `Select` and `Phi` instructions whose
    /// boundary inputs and uses are all bitcast-compatible into their canonical
    /// scalar type (`i32 <-> f32`, `i16 <-> half`) without inserting any new bitcast.
    fn elim_bitcast_churn(&mut self) -> bool {
        let mut any = false;
        let pairs: [(TypeDef, TypeDef); 4] = [
            (TypeDef::Int(32), TypeDef::Float),
            (TypeDef::Float, TypeDef::Int(32)),
            (TypeDef::Int(16), TypeDef::Half),
            (TypeDef::Half, TypeDef::Int(16)),
        ];
        for (src_def, dst_def) in pairs {
            let (Some(&src_id), Some(&dst_id)) =
                (self.type_ids.get(&src_def), self.type_ids.get(&dst_def))
            else {
                continue;
            };
            if self.elim_bitcast_churn_pair(Ty(src_id), Ty(dst_id)) {
                any = true;
            }
        }
        any
    }

    fn can_unwrap_bitcast_imm(&self, v: V, dst_ty: Ty) -> bool {
        match v {
            V::Inst(id) => {
                matches!(self.insts[id as usize].op, Op::Cast(Cast::Bitcast, inner) if self.type_of(inner) == dst_ty)
            }
            V::Const(ci) => {
                let (cty, cval) = &self.consts[ci as usize];
                let src_def = &self.types[cty.0 as usize];
                let dst_def = &self.types[dst_ty.0 as usize];
                matches!(
                    (src_def, cval, dst_def),
                    (_, Const::Undef, _)
                        | (TypeDef::Int(32), Const::Int(_), TypeDef::Float)
                        | (TypeDef::Float, Const::Float(_), TypeDef::Int(32))
                        | (TypeDef::Int(16), Const::Int(_), TypeDef::Half)
                        | (TypeDef::Half, Const::Half(_), TypeDef::Int(16))
                )
            }
            _ => false,
        }
    }

    fn elim_bitcast_churn_pair(&mut self, src_ty: Ty, dst_ty: Ty) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum UseKind {
            BitcastToDst,
            SelectOrPhiVal,
            Other,
        }

        // Scan ALL blocks for uses so no block (even unreachable before DCE) can end up ill-typed.
        let mut users: Vec<Vec<(u32, UseKind)>> = vec![Vec::new(); n];
        let mut cand = vec![false; n];
        let mut cand_ids: Vec<u32> = Vec::new();

        for (bi, blk) in self.blocks.iter().enumerate() {
            let live = reached[bi];
            for &id in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[id as usize];
                if live && inst.ty == src_ty && matches!(inst.op, Op::Select(..) | Op::Phi(..)) {
                    cand[id as usize] = true;
                    cand_ids.push(id);
                }
                match &inst.op {
                    Op::Cast(Cast::Bitcast, V::Inst(src)) if inst.ty == dst_ty => {
                        users[*src as usize].push((id, UseKind::BitcastToDst));
                    }
                    Op::Select(cond, t, f) => {
                        if let V::Inst(s) = *cond {
                            users[s as usize].push((id, UseKind::Other));
                        }
                        let uk = if live && inst.ty == src_ty {
                            UseKind::SelectOrPhiVal
                        } else {
                            UseKind::Other
                        };
                        if let V::Inst(s) = *t {
                            users[s as usize].push((id, uk));
                        }
                        if let V::Inst(s) = *f {
                            users[s as usize].push((id, uk));
                        }
                    }
                    Op::Phi(incoming) => {
                        let uk = if live && inst.ty == src_ty {
                            UseKind::SelectOrPhiVal
                        } else {
                            UseKind::Other
                        };
                        for &(v, _) in incoming {
                            if let V::Inst(s) = v
                                && s != id
                            {
                                users[s as usize].push((id, uk));
                            }
                        }
                    }
                    other => {
                        for_each_operand(other, |v| {
                            if let V::Inst(s) = v {
                                users[s as usize].push((id, UseKind::Other));
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                users[c as usize].push((u32::MAX, UseKind::Other));
            }
        }

        if cand_ids.is_empty() {
            return false;
        }

        // Fixed-point pruning: a candidate survives iff every value operand is either
        // directly unwrappable to `dst_ty` or another surviving candidate, and every use
        // is either a `Bitcast -> dst_ty` or a value operand of another surviving candidate.
        loop {
            let mut pruned = false;
            for &id in &cand_ids {
                if !cand[id as usize] {
                    continue;
                }
                let ok_inputs = match &self.insts[id as usize].op {
                    Op::Select(_, t, f) => {
                        let ok_v = |v: V| {
                            self.can_unwrap_bitcast_imm(v, dst_ty)
                                || matches!(v, V::Inst(s) if cand[s as usize])
                        };
                        ok_v(*t) && ok_v(*f)
                    }
                    Op::Phi(incoming) => incoming.iter().all(|&(v, _)| {
                        v == V::Inst(id)
                            || self.can_unwrap_bitcast_imm(v, dst_ty)
                            || matches!(v, V::Inst(s) if cand[s as usize])
                    }),
                    _ => false,
                };
                let ok_uses = ok_inputs
                    && users[id as usize].iter().all(|&(u, kind)| match kind {
                        UseKind::BitcastToDst => true,
                        UseKind::SelectOrPhiVal => cand[u as usize],
                        UseKind::Other => false,
                    });
                if !ok_uses {
                    cand[id as usize] = false;
                    pruned = true;
                }
            }
            if !pruned {
                break;
            }
        }

        // Keep only connected components of `cand` that actually eliminate at least one `Bitcast`.
        let mut useful = vec![false; n];
        let mut queue: Vec<u32> = Vec::new();
        for &id in &cand_ids {
            if !cand[id as usize] {
                continue;
            }
            let has_bc_user = users[id as usize]
                .iter()
                .any(|&(_, k)| k == UseKind::BitcastToDst);
            let is_bc_input = |v: V| {
                matches!(
                    v,
                    V::Inst(s) if matches!(self.insts[s as usize].op, Op::Cast(Cast::Bitcast, _))
                )
            };
            let has_bc_in = match &self.insts[id as usize].op {
                Op::Select(_, t, f) => is_bc_input(*t) || is_bc_input(*f),
                Op::Phi(incoming) => incoming.iter().any(|&(v, _)| is_bc_input(v)),
                _ => false,
            };
            if has_bc_user || has_bc_in {
                useful[id as usize] = true;
                queue.push(id);
            }
        }

        while let Some(id) = queue.pop() {
            // Propagate to candidate operands and candidate users (undirected component closure).
            match &self.insts[id as usize].op {
                Op::Select(_, t, f) => {
                    for v in [*t, *f] {
                        if let V::Inst(src_id) = v
                            && cand[src_id as usize]
                            && !useful[src_id as usize]
                        {
                            useful[src_id as usize] = true;
                            queue.push(src_id);
                        }
                    }
                }
                Op::Phi(incoming) => {
                    for &(v, _) in incoming {
                        if let V::Inst(src_id) = v
                            && cand[src_id as usize]
                            && !useful[src_id as usize]
                        {
                            useful[src_id as usize] = true;
                            queue.push(src_id);
                        }
                    }
                }
                _ => {}
            }
            for &(u, kind) in &users[id as usize] {
                if kind == UseKind::SelectOrPhiVal && cand[u as usize] && !useful[u as usize] {
                    useful[u as usize] = true;
                    queue.push(u);
                }
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        for &id in &cand_ids {
            if !useful[id as usize] {
                continue;
            }
            match self.insts[id as usize].op.clone() {
                Op::Select(cond, t, f) => {
                    let nt = if matches!(t, V::Inst(s) if useful[s as usize]) {
                        t
                    } else {
                        self.unwrap_bitcast_operand(t, dst_ty)
                            .expect("validated bitcast operand")
                    };
                    let nf = if matches!(f, V::Inst(s) if useful[s as usize]) {
                        f
                    } else {
                        self.unwrap_bitcast_operand(f, dst_ty)
                            .expect("validated bitcast operand")
                    };
                    self.insts[id as usize].ty = dst_ty;
                    self.insts[id as usize].op = Op::Select(cond, nt, nf);
                }
                Op::Phi(incoming) => {
                    let mut new_in = Vec::with_capacity(incoming.len());
                    for (val, from) in incoming {
                        let nv = if val == V::Inst(id)
                            || matches!(val, V::Inst(s) if useful[s as usize])
                        {
                            val
                        } else {
                            self.unwrap_bitcast_operand(val, dst_ty)
                                .expect("validated bitcast operand")
                        };
                        new_in.push((nv, from));
                    }
                    self.insts[id as usize].ty = dst_ty;
                    self.insts[id as usize].op = Op::Phi(new_in);
                }
                _ => continue,
            }
            for &(u, kind) in &users[id as usize] {
                if kind == UseKind::BitcastToDst {
                    repl[u as usize] = Some(V::Inst(id));
                }
            }
            changed = true;
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    // ---- 3. Integer peepholes, packed-16 unpack cancellation & deep bounds ----

    /// Sound upper bound on an unsigned 32-bit integer value, extending `opt::u32_max_bound`
    /// with `Ubfe`, `Countbits`, `UMax`, `Mul`, `SLOT_SHIFTS` (`<= 0x80`), and bounded `Phi`s.
    fn deep_u32_bound(&self, v: V, depth: u32, shifts_fn: Option<(u32, u32, u32)>) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if bits <= 32 { k as u32 } else { u32::MAX };
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(i) = v else {
            return u32::MAX;
        };
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Bin(Bin::And, a, b) => self
                .deep_u32_bound(*a, depth - 1, shifts_fn)
                .min(self.deep_u32_bound(*b, depth - 1, shifts_fn)),
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((_, s)) if s < 32 => {
                    self.deep_u32_bound(*a, depth - 1, shifts_fn) >> (s as u32)
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::Shl, a, b) => match self.int_k(*b) {
                Some((_, 0)) => self.deep_u32_bound(*a, depth - 1, shifts_fn),
                Some((_, s)) if s < 32 => {
                    let s = s as u32;
                    let ba = self.deep_u32_bound(*a, depth - 1, shifts_fn);
                    if ba <= (u32::MAX >> s) {
                        ba << s
                    } else {
                        u32::MAX
                    }
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::Add, a, b) => self
                .deep_u32_bound(*a, depth - 1, shifts_fn)
                .checked_add(self.deep_u32_bound(*b, depth - 1, shifts_fn))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::Mul, a, b) => self
                .deep_u32_bound(*a, depth - 1, shifts_fn)
                .checked_mul(self.deep_u32_bound(*b, depth - 1, shifts_fn))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::Or, a, b) => {
                let u = self.deep_u32_bound(*a, depth - 1, shifts_fn)
                    | self.deep_u32_bound(*b, depth - 1, shifts_fn);
                if u == 0 {
                    0
                } else {
                    u32::MAX >> u.leading_zeros()
                }
            }
            Op::Select(_, t, f) => self
                .deep_u32_bound(*t, depth - 1, shifts_fn)
                .max(self.deep_u32_bound(*f, depth - 1, shifts_fn)),
            Op::Cast(Cast::ZExt, x) => match self.int_bits_of(self.type_of(*x)) {
                Some(bits) if bits < 32 => (1u32 << bits) - 1,
                _ => u32::MAX,
            },
            Op::Phi(incoming) if !incoming.is_empty() => {
                let mut hi = 0u32;
                for &(val, _) in incoming {
                    if val == V::Inst(i) {
                        continue;
                    }
                    let b = self.deep_u32_bound(val, depth - 1, shifts_fn);
                    if b == u32::MAX {
                        return u32::MAX;
                    }
                    hi = hi.max(b);
                }
                hi
            }
            Op::Extract(V::Inst(src), 0) => {
                // `t<SLOT_SHIFTS>` (`t253` space 1) entries are guaranteed by the host to be
                // `0, 4, 8, 12` or `SHIFT_STRUCTURE` (`0x80`).
                if let Some((raw_i32, annotate, binding)) = shifts_fn
                    && self.is_slot_shifts_load(*src, raw_i32, annotate, binding)
                {
                    return SHIFT_STRUCTURE;
                }
                u32::MAX
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                match (name, args.first().and_then(|&c| self.int_k(c)).map(|k| k.1)) {
                    // UMin(40)
                    ("dx.op.binary.i32", Some(40)) if args.len() == 3 => self
                        .deep_u32_bound(args[1], depth - 1, shifts_fn)
                        .min(self.deep_u32_bound(args[2], depth - 1, shifts_fn)),
                    // UMax(39)
                    ("dx.op.binary.i32", Some(39)) if args.len() == 3 => self
                        .deep_u32_bound(args[1], depth - 1, shifts_fn)
                        .max(self.deep_u32_bound(args[2], depth - 1, shifts_fn)),
                    // Ubfe(52): width is args[1], masked to 5 bits [0..31]
                    ("dx.op.tertiary.i32", Some(52)) if args.len() == 4 => {
                        match self.int_k(args[1]) {
                            Some((_, w)) => {
                                let w = (w as u32) & 31;
                                if w == 0 { 0 } else { (1u32 << w) - 1 }
                            }
                            None => u32::MAX,
                        }
                    }
                    // Countbits(31): always in 0..=32
                    ("dx.op.unaryBits.i32", Some(31)) => 32,
                    _ => u32::MAX,
                }
            }
            _ => u32::MAX,
        }
    }

    fn int_bits_of(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(b) => Some(b),
            _ => None,
        }
    }

    /// Finds `(dx.op.rawBufferLoad.i32, dx.op.annotateHandle, dx.op.createHandleFromBinding)` ids.
    fn shifts_func_ids(&self) -> Option<(u32, u32, u32)> {
        let (mut load_fn, mut ann_fn, mut bind_fn) = (None, None, None);
        for (fid, decl) in self.funcs.iter().enumerate() {
            match decl.name.as_str() {
                "dx.op.rawBufferLoad.i32" => load_fn = Some(fid as u32),
                "dx.op.annotateHandle" => ann_fn = Some(fid as u32),
                "dx.op.createHandleFromBinding" => bind_fn = Some(fid as u32),
                _ => {}
            }
        }
        Some((load_fn?, ann_fn?, bind_fn?))
    }

    /// Returns true iff `load_id` is a `dx.op.rawBufferLoad.i32` reading `t<SLOT_SHIFTS>` space `ROOT_CBV_SPACE`.
    fn is_slot_shifts_load(&self, load_id: u32, raw_i32: u32, annotate: u32, binding: u32) -> bool {
        let Op::Call(f, args) = &self.insts[load_id as usize].op else {
            return false;
        };
        if *f != raw_i32 || args.len() < 2 {
            return false;
        }
        let V::Inst(ann_id) = args[1] else {
            return false;
        };
        let Op::Call(af, aargs) = &self.insts[ann_id as usize].op else {
            return false;
        };
        if *af != annotate || aargs.len() < 2 {
            return false;
        }
        let V::Inst(bind_id) = aargs[1] else {
            return false;
        };
        let Op::Call(bf, bargs) = &self.insts[bind_id as usize].op else {
            return false;
        };
        if *bf != binding || bargs.len() < 2 {
            return false;
        }
        let V::Const(bind_c) = bargs[1] else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind_c as usize].1 else {
            return false;
        };
        let read_u32 = |slot: usize| -> Option<u32> {
            let &cid = fields.get(slot)?;
            match self.consts[cid as usize].1 {
                Const::Int(raw) => Some(raw as u32),
                _ => None,
            }
        };
        read_u32(0) == Some(u32::from(SLOT_SHIFTS))
            && read_u32(2) == Some(ROOT_CBV_SPACE)
            && read_u32(3) == Some(0)
    }

    /// Runs exact integer bit/shift/add/and peepholes, packed 16-bit lane unpack
    /// cancellation, overflow-proof wrap-check elimination, and deep `UMin` elision.
    fn peephole_int_and_bounds(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();
        let shifts_fn = self.shifts_func_ids();
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        for bi in 0..self.blocks.len() {
            if !reached[bi] {
                continue;
            }
            let body = self.blocks[bi].body.clone();
            for i in body {
                let ty = self.insts[i as usize].ty;
                let op = self.insts[i as usize].op.clone();
                match op {
                    Op::Bin(bop, a, b) => {
                        let Some(bits) = self.int_bits_of(ty) else {
                            continue;
                        };
                        let full = if bits == 64 {
                            u64::MAX
                        } else {
                            (1u64 << bits) - 1
                        };
                        let kb = self.int_k(b).map(|k| k.1);

                        // Self-cancelling identities: `x ^ x -> 0`, `x - x -> 0`.
                        if a == b && matches!(bop, Bin::Xor | Bin::Sub) {
                            let z = self.int_const(ty, 0);
                            repl[i as usize] = Some(z);
                            changed = true;
                            continue;
                        }

                        match bop {
                            // `lshr(shl(x, k), k) -> and(x, full >> k)`
                            // `lshr(lshr(x, k1), k2) -> lshr(x, k1 + k2)` (when k1 + k2 < bits)
                            Bin::LShr => {
                                if let (Some(k2), V::Inst(ai)) = (kb, a) {
                                    match self.insts[ai as usize].op {
                                        Op::Bin(Bin::Shl, x, k1v)
                                            if k2 > 0
                                                && k2 < u64::from(bits)
                                                && self
                                                    .int_k(k1v)
                                                    .is_some_and(|(_, k1)| k1 == k2) =>
                                        {
                                            let m = self.int_const(ty, sign_ext(bits, full >> k2));
                                            self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                                            changed = true;
                                            continue;
                                        }
                                        Op::Bin(Bin::LShr, x, k1v)
                                            if let Some((_, k1)) = self.int_k(k1v)
                                                && k1 + k2 < u64::from(bits) =>
                                        {
                                            let s = self.int_const(ty, sign_ext(bits, k1 + k2));
                                            self.insts[i as usize].op = Op::Bin(Bin::LShr, x, s);
                                            changed = true;
                                            continue;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            // `shl(lshr(x, k), k) -> and(x, full << k)`
                            // `shl(shl(x, k1), k2) -> shl(x, k1 + k2)` (when k1 + k2 < bits)
                            Bin::Shl => {
                                if let (Some(k2), V::Inst(ai)) = (kb, a) {
                                    match self.insts[ai as usize].op {
                                        Op::Bin(Bin::LShr, x, k1v)
                                            if k2 > 0
                                                && k2 < u64::from(bits)
                                                && self
                                                    .int_k(k1v)
                                                    .is_some_and(|(_, k1)| k1 == k2) =>
                                        {
                                            let m = self
                                                .int_const(ty, sign_ext(bits, (full << k2) & full));
                                            self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                                            changed = true;
                                            continue;
                                        }
                                        Op::Bin(Bin::Shl, x, k1v)
                                            if let Some((_, k1)) = self.int_k(k1v)
                                                && k1 + k2 < u64::from(bits) =>
                                        {
                                            let s = self.int_const(ty, sign_ext(bits, k1 + k2));
                                            self.insts[i as usize].op = Op::Bin(Bin::Shl, x, s);
                                            changed = true;
                                            continue;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            // `and(and(x, m1), m2) -> and(x, m1 & m2)`
                            // `and(x, (1<<k)-1) -> x` when `deep_u32_bound(x) <= (1<<k)-1`
                            Bin::And => {
                                if let Some(m2) = kb {
                                    if bits == 32 {
                                        let m32 = m2 as u32;
                                        if m32 != u32::MAX
                                            && (m32 & m32.wrapping_add(1)) == 0
                                            && self.deep_u32_bound(a, 6, shifts_fn) <= m32
                                        {
                                            repl[i as usize] = Some(a);
                                            changed = true;
                                            continue;
                                        }
                                    }
                                    if let V::Inst(ai) = a
                                        && let Op::Bin(Bin::And, x, m1v) =
                                            self.insts[ai as usize].op
                                        && let Some((_, m1)) = self.int_k(m1v)
                                    {
                                        let m = self.int_const(ty, sign_ext(bits, m1 & m2));
                                        self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                            // `or(or(x, m1), m2) -> or(x, m1 | m2)`
                            Bin::Or => {
                                if let (Some(m2), V::Inst(ai)) = (kb, a)
                                    && let Op::Bin(Bin::Or, x, m1v) = self.insts[ai as usize].op
                                    && let Some((_, m1)) = self.int_k(m1v)
                                {
                                    let m = self.int_const(ty, sign_ext(bits, m1 | m2));
                                    self.insts[i as usize].op = Op::Bin(Bin::Or, x, m);
                                    changed = true;
                                    continue;
                                }
                            }
                            // `xor(xor(x, m1), m2) -> xor(x, m1 ^ m2)`
                            Bin::Xor => {
                                if let (Some(m2), V::Inst(ai)) = (kb, a)
                                    && let Op::Bin(Bin::Xor, x, m1v) = self.insts[ai as usize].op
                                    && let Some((_, m1)) = self.int_k(m1v)
                                {
                                    let m = self.int_const(ty, sign_ext(bits, m1 ^ m2));
                                    self.insts[i as usize].op = Op::Bin(Bin::Xor, x, m);
                                    changed = true;
                                    continue;
                                }
                            }
                            // `add(add(x, k1), k2) -> add(x, k1 + k2)`
                            Bin::Add => {
                                if let (Some(k2), V::Inst(ai)) = (kb, a)
                                    && let Op::Bin(Bin::Add, x, k1v) = self.insts[ai as usize].op
                                    && let Some((_, k1)) = self.int_k(k1v)
                                {
                                    let sum = k1.wrapping_add(k2) & full;
                                    let kv = self.int_const(ty, sign_ext(bits, sum));
                                    self.insts[i as usize].op = Op::Bin(Bin::Add, x, kv);
                                    changed = true;
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }

                    // Trunc peepholes + packed 16-bit lane unpack cancellation.
                    Op::Cast(Cast::Trunc, V::Inst(src)) => {
                        let Some(dst_bits) = self.int_bits_of(ty) else {
                            continue;
                        };
                        let dst_mask = if dst_bits == 64 {
                            u64::MAX
                        } else {
                            (1u64 << dst_bits) - 1
                        };
                        match self.insts[src as usize].op.clone() {
                            // `trunc(and(x, m)) -> trunc(x)` when `m` preserves all target bits.
                            Op::Bin(Bin::And, x, mv)
                                if self
                                    .int_k(mv)
                                    .is_some_and(|(_, m)| (m & dst_mask) == dst_mask) =>
                            {
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, x);
                                changed = true;
                                continue;
                            }
                            // Packed low-half extraction:
                            // `trunc_i16(or(lo, shl(hi, 16))) -> trunc_i16(lo)`
                            // `trunc_i16(or(lo, and(old, 0xFFFF_0000))) -> trunc_i16(lo)`
                            Op::Bin(Bin::Or, x, y) if dst_bits == 16 => {
                                let low16_zero = |v: V| -> bool {
                                    matches!(
                                        v,
                                        V::Inst(si) if match self.insts[si as usize].op {
                                            Op::Bin(Bin::Shl, _, sh) => self.int_k(sh).is_some_and(|(_, k)| k >= 16),
                                            Op::Bin(Bin::And, _, mv) => self.int_k(mv).is_some_and(|(_, m)| (m & 0xFFFF) == 0),
                                            _ => false,
                                        }
                                    )
                                };
                                if low16_zero(y) {
                                    self.insts[i as usize].op = Op::Cast(Cast::Trunc, x);
                                    changed = true;
                                    continue;
                                } else if low16_zero(x) {
                                    self.insts[i as usize].op = Op::Cast(Cast::Trunc, y);
                                    changed = true;
                                    continue;
                                }
                            }
                            // Packed high-half extraction:
                            // `trunc_i16(lshr(or(lo_u16, shl(hi, 16)), 16)) -> trunc_i16(hi)`
                            Op::Bin(Bin::LShr, V::Inst(or_id), shv)
                                if dst_bits == 16
                                    && self.int_k(shv).is_some_and(|(_, k)| k == 16) =>
                            {
                                if let Op::Bin(Bin::Or, x, y) = self.insts[or_id as usize].op {
                                    let extract_hi = |lo_side: V, hi_side: V| -> Option<V> {
                                        if self.deep_u32_bound(lo_side, 4, shifts_fn) > 0xFFFF {
                                            return None;
                                        }
                                        let V::Inst(si) = hi_side else {
                                            return None;
                                        };
                                        if let Op::Bin(Bin::Shl, hi, sh2) =
                                            self.insts[si as usize].op
                                            && self.int_k(sh2).is_some_and(|(_, k)| k == 16)
                                        {
                                            return Some(hi);
                                        }
                                        None
                                    };
                                    if let Some(hi) = extract_hi(x, y).or_else(|| extract_hi(y, x))
                                    {
                                        self.insts[i as usize].op = Op::Cast(Cast::Trunc, hi);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    // Overflow-proof wrap check elimination:
                    // `icmp iult (add a, b), b` (or `a`) -> `false` when `bound(a) + bound(b) <= u32::MAX`.
                    Op::Cmp(pred::IULT, V::Inst(lhs), rhs) => {
                        if self.int_bits_of(self.insts[lhs as usize].ty) == Some(32)
                            && let Op::Bin(Bin::Add, a, b) = self.insts[lhs as usize].op
                            && (rhs == a || rhs == b)
                        {
                            let ba = self.deep_u32_bound(a, 6, shifts_fn);
                            let bb = self.deep_u32_bound(b, 6, shifts_fn);
                            if ba.checked_add(bb).is_some() {
                                let no = self.bool(false);
                                repl[i as usize] = Some(no);
                                changed = true;
                                continue;
                            }
                        }
                    }

                    // Deep `UMin(a, k)` clamp elision (honors `self.opt_umin_bounds`).
                    Op::Call(f, ref args)
                        if self.opt_umin_bounds
                            && args.len() == 3
                            && self.funcs[f as usize].name == "dx.op.binary.i32"
                            && self.int_k(args[0]).is_some_and(|(_, code)| code == 40) =>
                    {
                        let (a, b) = (args[1], args[2]);
                        if let Some((_, kb)) = self.int_k(b)
                            && self.deep_u32_bound(a, 6, shifts_fn) <= kb as u32
                        {
                            repl[i as usize] = Some(a);
                            changed = true;
                            continue;
                        }
                        if let Some((_, ka)) = self.int_k(a)
                            && self.deep_u32_bound(b, 6, shifts_fn) <= ka as u32
                        {
                            repl[i as usize] = Some(b);
                            changed = true;
                            continue;
                        }
                    }

                    _ => {}
                }
            }
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    // ---- 4. Provably-finite legacy_mul elision ----

    /// Collapses exact `legacy_mul(a, b)` select sequences (`select(or(a==0, b==0), 0, a*b)`)
    /// to plain `FMul(a, b)` whenever both `a` and `b` are mathematically proven finite.
    fn elim_provably_finite_legacy_mul(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();

        let mut is_unary_f32 = vec![false; self.funcs.len()];
        let mut is_binary_f32 = vec![false; self.funcs.len()];
        let mut is_tertiary_f32 = vec![false; self.funcs.len()];
        for (fid, decl) in self.funcs.iter().enumerate() {
            match decl.name.as_str() {
                "dx.op.unary.f32" => is_unary_f32[fid] = true,
                "dx.op.binary.f32" => is_binary_f32[fid] = true,
                "dx.op.tertiary.f32" => is_tertiary_f32[fid] = true,
                _ => {}
            }
        }

        // Fixed-point magnitude upper-bound analysis (`f32::INFINITY` = unknown/non-finite;
        // any finite `<= SAFE_CEIL` guarantees the value is strictly finite, never ±Inf or NaN).
        const SAFE_CEIL: f32 = 1e30;
        let mut bound = vec![f32::INFINITY; n];
        let bound_of = |m: &Module, bound: &[f32], v: V| -> f32 {
            match v {
                V::Const(ci) => match m.consts[ci as usize].1 {
                    Const::Float(bits) => {
                        let x = f32::from_bits(bits);
                        if x.is_finite() {
                            x.abs()
                        } else {
                            f32::INFINITY
                        }
                    }
                    _ => f32::INFINITY,
                },
                V::Inst(id) => bound[id as usize],
                _ => f32::INFINITY,
            }
        };

        for _ in 0..6 {
            let mut grew = false;
            for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    if bound[id as usize].is_finite() {
                        continue;
                    }
                    let inst = &self.insts[id as usize];
                    if self.types[inst.ty.0 as usize] != TypeDef::Float {
                        continue;
                    }
                    let nb = match &inst.op {
                        // Any <=32-bit int -> f32 is strictly bounded by 2^bits.
                        Op::Cast(Cast::UiToFp | Cast::SiToFp, x) => {
                            match self.int_bits_of(self.type_of(*x)) {
                                Some(b) if b <= 32 => (1u64 << b) as f32,
                                _ => f32::INFINITY,
                            }
                        }
                        Op::Call(f, args) if is_unary_f32[*f as usize] && args.len() >= 2 => {
                            match self.int_k(args[0]).map(|k| k.1) {
                                // Saturate (7) clamps all inputs (including Inf/NaN) into [0.0, 1.0].
                                Some(7) => 1.0,
                                // Cos(12), Sin(13), Frc(22) of a finite float stay in [-1, 1].
                                Some(12 | 13 | 22)
                                    if bound_of(self, &bound, args[1]).is_finite() =>
                                {
                                    1.0
                                }
                                // FAbs(6) preserves magnitude bound.
                                Some(6) => bound_of(self, &bound, args[1]),
                                // Rounding ops preserve finiteness with <= +1 magnitude slack.
                                Some(26 | 27 | 28 | 29) => bound_of(self, &bound, args[1]) + 1.0,
                                _ => f32::INFINITY,
                            }
                        }
                        Op::Call(f, args) if is_binary_f32[*f as usize] && args.len() >= 3 => {
                            if matches!(self.int_k(args[0]).map(|k| k.1), Some(35 | 36)) {
                                let ba = bound_of(self, &bound, args[1]);
                                let bb = bound_of(self, &bound, args[2]);
                                if ba.is_finite() && bb.is_finite() {
                                    ba.max(bb)
                                } else {
                                    f32::INFINITY
                                }
                            } else {
                                f32::INFINITY
                            }
                        }
                        // FMad(46) of bounded floats (covers `emit_unorm_fma`/`emit_snorm_fma`!).
                        Op::Call(f, args) if is_tertiary_f32[*f as usize] && args.len() >= 4 => {
                            if self.int_k(args[0]).is_some_and(|(_, c)| c == 46) {
                                let ba = bound_of(self, &bound, args[1]);
                                let bb = bound_of(self, &bound, args[2]);
                                let bc = bound_of(self, &bound, args[3]);
                                if ba.is_finite() && bb.is_finite() && bc.is_finite() {
                                    ba * bb + bc
                                } else {
                                    f32::INFINITY
                                }
                            } else {
                                f32::INFINITY
                            }
                        }
                        Op::Bin(Bin::Add | Bin::Sub, a, b) => {
                            let ba = bound_of(self, &bound, *a);
                            let bb = bound_of(self, &bound, *b);
                            if ba.is_finite() && bb.is_finite() {
                                ba + bb
                            } else {
                                f32::INFINITY
                            }
                        }
                        Op::Bin(Bin::Mul, a, b) => {
                            let ba = bound_of(self, &bound, *a);
                            let bb = bound_of(self, &bound, *b);
                            if ba.is_finite() && bb.is_finite() {
                                ba * bb
                            } else {
                                f32::INFINITY
                            }
                        }
                        Op::Select(_, t, f) => {
                            let bt = bound_of(self, &bound, *t);
                            let bf = bound_of(self, &bound, *f);
                            if bt.is_finite() && bf.is_finite() {
                                bt.max(bf)
                            } else {
                                f32::INFINITY
                            }
                        }
                        Op::Phi(incoming) if !incoming.is_empty() => {
                            let mut hi = 0.0f32;
                            let mut ok = false;
                            for &(v, _) in incoming {
                                if v == V::Inst(id) {
                                    continue;
                                }
                                let bv = bound_of(self, &bound, v);
                                if !bv.is_finite() {
                                    hi = f32::INFINITY;
                                    break;
                                }
                                hi = hi.max(bv);
                                ok = true;
                            }
                            if ok { hi } else { f32::INFINITY }
                        }
                        _ => f32::INFINITY,
                    };
                    if nb.is_finite() && nb <= SAFE_CEIL {
                        bound[id as usize] = nb;
                        grew = true;
                    }
                }
            }
            if !grew {
                break;
            }
        }

        // Match `select(or(fcmp(OEQ, a, 0.0), fcmp(OEQ, b, 0.0)), 0.0, fmul(a, b))`
        // (and 1-cmp form) when both `a` and `b` are provably finite.
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        let is_zero_cmp = |m: &Module, v: V, expected: V| -> bool {
            let V::Inst(ci) = v else { return false };
            match m.insts[ci as usize].op {
                Op::Cmp(pred::OEQ, x, y) => {
                    (x == expected && m.float_k(y) == Some(0.0))
                        || (y == expected && m.float_k(x) == Some(0.0))
                }
                _ => false,
            }
        };

        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                let Op::Select(cond, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if self.float_k(t) != Some(0.0) {
                    continue;
                }
                let V::Inst(mul_id) = f else {
                    continue;
                };
                let Op::Bin(Bin::Mul, a, b) = self.insts[mul_id as usize].op else {
                    continue;
                };
                if self.types[self.insts[mul_id as usize].ty.0 as usize] != TypeDef::Float {
                    continue;
                }
                if !bound_of(self, &bound, a).is_finite() || !bound_of(self, &bound, b).is_finite()
                {
                    continue;
                }
                let matched = match cond {
                    V::Inst(oi) => match self.insts[oi as usize].op {
                        Op::Bin(Bin::Or, c1, c2) => {
                            (is_zero_cmp(self, c1, a) && is_zero_cmp(self, c2, b))
                                || (is_zero_cmp(self, c1, b) && is_zero_cmp(self, c2, a))
                        }
                        _ => a == b && is_zero_cmp(self, cond, a),
                    },
                    _ => false,
                };
                if matched {
                    repl[id as usize] = Some(f);
                    changed = true;
                }
            }
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    // ---- 5. Exact guarded-select dead-lane propagation & elision ----

    /// Exact, 100% vendor-neutral backward lane-demand pass eliminating redundant
    /// `select(g, new, old)` chains on temporary VGPRs whose values are only
    /// observed in lanes where `g` holds (or `!g` holds).
    ///
    /// Soundness invariants:
    /// - Never eliminates a `Select` read by a `Phi` (loop-safe), memory address/
    ///   handle/index (`Gep`, `Load`, `createHandleFromHeap`, `annotateHandle`,
    ///   load/store addresses), or cross-lane instruction (`Wave*`, `Quad*`,
    ///   `Deriv*`, implicit-LOD `sample`).
    /// - Only bypasses `select(sc, sx, sy)` -> `sx` when the lane-demand guard
    ///   `g` mathematically implies `sc == true` (`g == sc` or `g = and(..., sc)`),
    ///   or -> `sy` when `g` implies `sc == false`.
    fn elim_guarded_selects(&mut self) -> bool {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Need {
            Unused,
            OnlyTrue(u32),
            OnlyFalse(u32),
            All,
        }

        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let reached = self.reached();
        let nb = self.blocks.len();

        // 1. Identify single-predecessor guarded blocks (`CondBr(V::Inst(c), t, f)`),
        //    collecting up to 4 enclosing edge guards (handles nested `if (exec) { if (typed) { ... } }`).
        let mut pred_count = vec![0u32; nb];
        let mut single_pred: Vec<Option<(usize, Option<Need>)>> = vec![None; nb];
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            match blk.term {
                Some(Term::Br(t)) => {
                    pred_count[t] += 1;
                    single_pred[t] = Some((bi, None));
                }
                Some(Term::CondBr(c, t, f)) => {
                    pred_count[t] += 1;
                    pred_count[f] += 1;
                    if t != f {
                        let g_t = match c {
                            V::Inst(cid) => Some(Need::OnlyTrue(cid)),
                            _ => None,
                        };
                        let g_f = match c {
                            V::Inst(cid) => Some(Need::OnlyFalse(cid)),
                            _ => None,
                        };
                        single_pred[t] = Some((bi, g_t));
                        single_pred[f] = Some((bi, g_f));
                    } else {
                        single_pred[t] = Some((bi, None));
                    }
                }
                _ => {}
            }
        }
        let mut block_guard: Vec<Option<Need>> = vec![None; nb];
        let mut block_guards: Vec<[Option<Need>; 4]> = vec![[None; 4]; nb];
        for bi in 0..nb {
            if bi == 0 || !reached[bi] || pred_count[bi] != 1 {
                continue;
            }
            let mut cur = bi;
            let mut hops = 0u32;
            let mut g_len = 0usize;
            while cur != 0 && pred_count[cur] == 1 && hops < 24 && g_len < 4 {
                let Some((p, edge_g)) = single_pred[cur] else {
                    break;
                };
                if let Some(g) = edge_g {
                    if block_guard[bi].is_none() {
                        block_guard[bi] = Some(g);
                    }
                    block_guards[bi][g_len] = Some(g);
                    g_len += 1;
                }
                cur = p;
                hops += 1;
            }
        }

        // Exact edge guard for a CFG edge `from_blk -> to_blk` (used for `Phi` incoming arms).
        let phi_edge_guard = |m: &Module, from_blk: usize, to_blk: usize| -> Option<Need> {
            if let Some(Term::CondBr(V::Inst(c), t, f)) = m.blocks[from_blk].term
                && t != f
            {
                if t == to_blk {
                    return Some(Need::OnlyTrue(c));
                }
                if f == to_blk {
                    return Some(Need::OnlyFalse(c));
                }
            }
            block_guard[from_blk]
        };

        // 2. Helper predicates on i1 SSA conditions (strictly pure, bounded depth).
        let is_not_of = |m: &Module, a: u32, b: u32| -> bool {
            match m.insts[a as usize].op {
                Op::Bin(Bin::Xor, V::Inst(x), k) | Op::Bin(Bin::Xor, k, V::Inst(x)) => {
                    x == b && m.int_k(k).is_some_and(|(bits, val)| bits == 1 && val == 1)
                }
                _ => false,
            }
        };
        fn implies_true(m: &Module, a: u32, target: u32, depth: u8) -> bool {
            if a == target {
                return true;
            }
            if depth == 0 {
                return false;
            }
            match m.insts[a as usize].op {
                Op::Bin(Bin::And, x, y) => {
                    (matches!(x, V::Inst(xi) if implies_true(m, xi, target, depth - 1)))
                        || (matches!(y, V::Inst(yi) if implies_true(m, yi, target, depth - 1)))
                }
                // `select(c, t, false)` is equivalent to `and(c, t)`.
                Op::Select(c, t, f) if m.int_k(f).is_some_and(|(_, val)| val == 0) => {
                    (matches!(c, V::Inst(ci) if implies_true(m, ci, target, depth - 1)))
                        || (matches!(t, V::Inst(ti) if implies_true(m, ti, target, depth - 1)))
                }
                _ => false,
            }
        }
        let sat_true = |m: &Module, demand: Need, sel_cond: u32| -> bool {
            match demand {
                Need::OnlyTrue(g) => implies_true(m, g, sel_cond, 4),
                Need::OnlyFalse(g) => is_not_of(m, sel_cond, g) || is_not_of(m, g, sel_cond),
                _ => false,
            }
        };
        let sat_false = |m: &Module, demand: Need, sel_cond: u32| -> bool {
            match demand {
                Need::OnlyFalse(g) => g == sel_cond,
                Need::OnlyTrue(g) => is_not_of(m, g, sel_cond) || is_not_of(m, sel_cond, g),
                _ => false,
            }
        };
        let join_need = |m: &Module, a: Need, b: Need| -> Need {
            match (a, b) {
                (Need::Unused, x) | (x, Need::Unused) => x,
                (Need::All, _) | (_, Need::All) => Need::All,
                (Need::OnlyTrue(x), Need::OnlyTrue(y)) => {
                    if x == y {
                        Need::OnlyTrue(x)
                    } else if implies_true(m, x, y, 4) {
                        Need::OnlyTrue(y)
                    } else if implies_true(m, y, x, 4) {
                        Need::OnlyTrue(x)
                    } else {
                        Need::All
                    }
                }
                (Need::OnlyFalse(x), Need::OnlyFalse(y)) if x == y => Need::OnlyFalse(x),
                _ => Need::All,
            }
        };

        // 3. Classify DXIL helper calls.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum CallClass {
            LanePure,
            LaneLocalMem,
            GuardedStore,
            Other,
        }
        let effects = self.effects();
        let call_class: Vec<CallClass> = self
            .funcs
            .iter()
            .map(|f| {
                let s = f.name.as_str();
                if s.starts_with("dx.op.unary.")
                    || s.starts_with("dx.op.binary.")
                    || s.starts_with("dx.op.tertiary.")
                    || s.starts_with("dx.op.dot")
                    || s == "dx.op.legacyF16ToF32"
                    || s == "dx.op.legacyF32ToF16"
                    || s.starts_with("dx.op.isSpecialFloat.")
                    || s == "dx.op.makeDouble"
                    || s == "dx.op.splitDouble"
                {
                    CallClass::LanePure
                } else if s.starts_with("dx.op.rawBufferStore.")
                    || s.starts_with("dx.op.bufferStore.")
                    || s.starts_with("dx.op.textureStore.")
                    || s.starts_with("dx.op.storeOutput.")
                {
                    CallClass::GuardedStore
                } else if s.starts_with("dx.op.rawBufferLoad.")
                    || s.starts_with("dx.op.bufferLoad.")
                    || s.starts_with("dx.op.textureLoad.")
                    || s.starts_with("dx.op.sampleLevel.")
                    || s.starts_with("dx.op.sampleGrad.")
                    || s.starts_with("dx.op.sampleCmpLevelZero.")
                    || s == "dx.op.createHandleFromHeap"
                    || s == "dx.op.annotateHandle"
                    || s == "dx.op.createHandleFromBinding"
                    || s.starts_with("dx.op.getDimensions")
                {
                    CallClass::LaneLocalMem
                } else {
                    CallClass::Other
                }
            })
            .collect();

        // Map each instruction id to its owning block (for Phi edge & block-guard lookups).
        let mut inst_block = vec![usize::MAX; n];
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                inst_block[id as usize] = bi;
            }
        }

        // Helper: strengthen a demand using the enclosing block's guard stack.
        let bypass_with_guards =
            |m: &Module, v: V, demand: Need, guards: &[Option<Need>; 4]| -> V {
                let mut cur_v = v;
                let mut hops = 0u8;
                while let V::Inst(sid) = cur_v
                    && hops < 8
                {
                    let Op::Select(V::Inst(sc), sx, sy) = m.insts[sid as usize].op else {
                        break;
                    };
                    if sat_true(m, demand, sc)
                        || guards.iter().flatten().any(|&g| sat_true(m, g, sc))
                    {
                        cur_v = sx;
                        hops += 1;
                    } else if sat_false(m, demand, sc)
                        || guards.iter().flatten().any(|&g| sat_false(m, g, sc))
                    {
                        cur_v = sy;
                        hops += 1;
                    } else {
                        break;
                    }
                }
                cur_v
            };

        // 4. Worklist-based backward demand propagation (fixed point).
        let mut need = vec![Need::Unused; n];
        let mut work: Vec<u32> = Vec::with_capacity(n / 4);
        let mut in_work = vec![false; n];
        let raise = |v: V,
                     delta: Need,
                     m: &Module,
                     need: &mut [Need],
                     work: &mut Vec<u32>,
                     in_work: &mut [bool]| {
            if delta == Need::Unused {
                return;
            }
            let V::Inst(id) = v else { return };
            let idx = id as usize;
            let joined = join_need(m, need[idx], delta);
            if joined != need[idx] {
                need[idx] = joined;
                if !in_work[idx] {
                    in_work[idx] = true;
                    work.push(id);
                }
            }
        };

        // Seed roots (side-effecting instructions & conditional branches).
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            let bg = block_guard[bi];
            if let Some(Term::CondBr(c, _, _)) = blk.term {
                raise(
                    c,
                    bg.unwrap_or(Need::All),
                    self,
                    &mut need,
                    &mut work,
                    &mut in_work,
                );
            }
            for &id in &blk.body {
                match &self.insts[id as usize].op {
                    Op::Store(val, ptr) => {
                        let d = bg.unwrap_or(Need::All);
                        raise(*ptr, d, self, &mut need, &mut work, &mut in_work);
                        raise(*val, d, self, &mut need, &mut work, &mut in_work);
                    }
                    Op::AtomicRmw(_, ptr, val) => {
                        let d = bg.unwrap_or(Need::All);
                        raise(*ptr, d, self, &mut need, &mut work, &mut in_work);
                        raise(*val, d, self, &mut need, &mut work, &mut in_work);
                    }
                    Op::CmpXchg(ptr, cmp, val) => {
                        let d = bg.unwrap_or(Need::All);
                        raise(*ptr, d, self, &mut need, &mut work, &mut in_work);
                        raise(*cmp, d, self, &mut need, &mut work, &mut in_work);
                        raise(*val, d, self, &mut need, &mut work, &mut in_work);
                    }
                    Op::Call(f, args) if effects[*f as usize] == opt::Effect::Writes => {
                        let d = if call_class[*f as usize] == CallClass::GuardedStore {
                            bg.unwrap_or(Need::All)
                        } else {
                            Need::All
                        };
                        for &a in args {
                            raise(a, d, self, &mut need, &mut work, &mut in_work);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Propagate demands backward until convergence.
        while let Some(id) = work.pop() {
            let idx = id as usize;
            in_work[idx] = false;
            let cur = need[idx];
            if cur == Need::Unused {
                continue;
            }
            let bi = inst_block[idx];
            let bg = if bi < nb { block_guard[bi] } else { None };
            match &self.insts[idx].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                    raise(*a, cur, self, &mut need, &mut work, &mut in_work);
                    raise(*b, cur, self, &mut need, &mut work, &mut in_work);
                }
                Op::Cast(_, a) | Op::Extract(a, _) => {
                    raise(*a, cur, self, &mut need, &mut work, &mut in_work);
                }
                Op::Select(cond, t, f) => {
                    if let V::Inst(cid) = *cond {
                        if sat_true(self, cur, cid) {
                            raise(*t, cur, self, &mut need, &mut work, &mut in_work);
                        } else if sat_false(self, cur, cid) {
                            raise(*f, cur, self, &mut need, &mut work, &mut in_work);
                        } else {
                            let t_need = match cur {
                                Need::OnlyTrue(g) if implies_true(self, g, cid, 4) => {
                                    Need::OnlyTrue(g)
                                }
                                _ => Need::OnlyTrue(cid),
                            };
                            raise(*cond, cur, self, &mut need, &mut work, &mut in_work);
                            raise(*t, t_need, self, &mut need, &mut work, &mut in_work);
                            raise(
                                *f,
                                Need::OnlyFalse(cid),
                                self,
                                &mut need,
                                &mut work,
                                &mut in_work,
                            );
                        }
                    } else {
                        raise(*cond, cur, self, &mut need, &mut work, &mut in_work);
                        raise(*t, cur, self, &mut need, &mut work, &mut in_work);
                        raise(*f, cur, self, &mut need, &mut work, &mut in_work);
                    }
                }
                Op::Phi(incoming) if bi < nb => {
                    // Loop-safe: only use each incoming CFG edge's own local guard, never `cur`.
                    for &(val, from_blk) in incoming {
                        if reached[from_blk] {
                            let d = phi_edge_guard(self, from_blk, bi).unwrap_or(Need::All);
                            raise(val, d, self, &mut need, &mut work, &mut in_work);
                        }
                    }
                }
                Op::Gep(_, base, indices) => {
                    let d = bg.unwrap_or(Need::All);
                    raise(*base, d, self, &mut need, &mut work, &mut in_work);
                    for &index in indices {
                        raise(index, d, self, &mut need, &mut work, &mut in_work);
                    }
                }
                Op::Load(ptr) => {
                    raise(
                        *ptr,
                        bg.unwrap_or(Need::All),
                        self,
                        &mut need,
                        &mut work,
                        &mut in_work,
                    );
                }
                Op::Call(f, args) if call_class[*f as usize] == CallClass::LanePure => {
                    for &a in args {
                        raise(a, cur, self, &mut need, &mut work, &mut in_work);
                    }
                }
                Op::Call(f, args) if call_class[*f as usize] == CallClass::LaneLocalMem => {
                    let d = bg.unwrap_or(Need::All);
                    for &a in args {
                        raise(a, d, self, &mut need, &mut work, &mut in_work);
                    }
                }
                other => {
                    // Conservative barrier for cross-lane wave/quad/deriv/implicit-sample/rayQuery ops.
                    for_each_operand(other, |a| {
                        raise(a, Need::All, self, &mut need, &mut work, &mut in_work);
                    });
                }
            }
        }

        // 5. Rewrite eliminated selects and per-operand select bypasses.
        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut changed = false;

        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                let idx = id as usize;
                let cur = need[idx];
                if cur == Need::Unused {
                    continue;
                }
                if let Op::Select(V::Inst(cid), t, f) = self.insts[idx].op {
                    if sat_true(self, cur, cid) {
                        repl[idx] = Some(t);
                        changed = true;
                    } else if sat_false(self, cur, cid) {
                        repl[idx] = Some(f);
                        changed = true;
                    }
                }
            }
        }

        // Collect operand patches without borrowing `self.insts` mutably while reading it.
        enum Patch {
            SelectArms(usize, V, V),
            Operand(usize, Need, [Option<Need>; 4]),
            PhiIncoming(usize, Vec<(V, usize)>),
            CondBrTerm(usize, V),
        }
        let mut patches: Vec<Patch> = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            let bg = block_guard[bi];
            let bgs = block_guards[bi];

            // Bypass selects on Phi incoming edges using each edge's own exact guard.
            for &id in &blk.phis {
                let idx = id as usize;
                if let Op::Phi(ref incoming) = self.insts[idx].op {
                    let mut any = false;
                    let mut new_in = Vec::with_capacity(incoming.len());
                    for &(val, from_blk) in incoming {
                        let nv = if reached[from_blk] {
                            if let Some(eg) = phi_edge_guard(self, from_blk, bi) {
                                bypass_with_guards(self, val, eg, &block_guards[from_blk])
                            } else {
                                val
                            }
                        } else {
                            val
                        };
                        if nv != val {
                            any = true;
                        }
                        new_in.push((nv, from_blk));
                    }
                    if any {
                        patches.push(Patch::PhiIncoming(idx, new_in));
                    }
                }
            }

            // Bypass selects on guarded block terminators (`CondBr`).
            if let Some(Term::CondBr(c, _, _)) = blk.term
                && let Some(g) = bg
            {
                let nc = bypass_with_guards(self, c, g, &bgs);
                if nc != c {
                    patches.push(Patch::CondBrTerm(bi, nc));
                }
            }

            for &id in &blk.body {
                let idx = id as usize;
                if repl[idx].is_some() {
                    continue;
                }
                let cur = need[idx];
                match &self.insts[idx].op {
                    Op::Select(V::Inst(cid), t, f) => {
                        let t_need = match cur {
                            Need::OnlyTrue(g) if implies_true(self, g, *cid, 4) => {
                                Need::OnlyTrue(g)
                            }
                            _ => Need::OnlyTrue(*cid),
                        };
                        let nt = bypass_with_guards(self, *t, t_need, &bgs);
                        let nf = bypass_with_guards(self, *f, Need::OnlyFalse(*cid), &bgs);
                        if nt != *t || nf != *f {
                            patches.push(Patch::SelectArms(idx, nt, nf));
                        }
                    }
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) => {
                        if matches!(cur, Need::OnlyTrue(_) | Need::OnlyFalse(_)) || bg.is_some() {
                            let d = if matches!(cur, Need::OnlyTrue(_) | Need::OnlyFalse(_)) {
                                cur
                            } else {
                                Need::Unused
                            };
                            let mut any = false;
                            for_each_operand(&self.insts[idx].op, |v| {
                                if bypass_with_guards(self, v, d, &bgs) != v {
                                    any = true;
                                }
                            });
                            if any {
                                patches.push(Patch::Operand(idx, d, bgs));
                            }
                        }
                    }
                    Op::Call(f, args) if call_class[*f as usize] == CallClass::LanePure => {
                        if matches!(cur, Need::OnlyTrue(_) | Need::OnlyFalse(_)) || bg.is_some() {
                            let d = if matches!(cur, Need::OnlyTrue(_) | Need::OnlyFalse(_)) {
                                cur
                            } else {
                                Need::Unused
                            };
                            if args
                                .iter()
                                .any(|&v| bypass_with_guards(self, v, d, &bgs) != v)
                            {
                                patches.push(Patch::Operand(idx, d, bgs));
                            }
                        }
                    }
                    Op::Call(f, args)
                        if matches!(
                            call_class[*f as usize],
                            CallClass::GuardedStore | CallClass::LaneLocalMem
                        ) =>
                    {
                        if let Some(g) = bg
                            && args
                                .iter()
                                .any(|&v| bypass_with_guards(self, v, g, &bgs) != v)
                        {
                            patches.push(Patch::Operand(idx, g, bgs));
                        }
                    }
                    Op::Store(..)
                    | Op::AtomicRmw(..)
                    | Op::CmpXchg(..)
                    | Op::Gep(..)
                    | Op::Load(..) => {
                        if let Some(g) = bg {
                            let mut any = false;
                            for_each_operand(&self.insts[idx].op, |v| {
                                if bypass_with_guards(self, v, g, &bgs) != v {
                                    any = true;
                                }
                            });
                            if any {
                                patches.push(Patch::Operand(idx, g, bgs));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if !patches.is_empty() {
            let mut resolved_ops: Vec<(usize, Op)> = Vec::new();
            let mut resolved_terms: Vec<(usize, V)> = Vec::new();
            for p in patches {
                match p {
                    Patch::SelectArms(idx, nt, nf) => {
                        if let Op::Select(c, _, _) = self.insts[idx].op {
                            resolved_ops.push((idx, Op::Select(c, nt, nf)));
                        }
                    }
                    Patch::Operand(idx, d, bgs) => {
                        let mut op = self.insts[idx].op.clone();
                        rewrite_operands(&mut op, |v| bypass_with_guards(self, v, d, &bgs));
                        resolved_ops.push((idx, op));
                    }
                    Patch::PhiIncoming(idx, new_in) => {
                        resolved_ops.push((idx, Op::Phi(new_in)));
                    }
                    Patch::CondBrTerm(bi, nc) => {
                        resolved_terms.push((bi, nc));
                    }
                }
            }
            for (idx, op) in resolved_ops {
                self.insts[idx].op = op;
            }
            for (bi, nc) in resolved_terms {
                if let Some(Term::CondBr(_, t, f)) = self.blocks[bi].term {
                    self.blocks[bi].term = Some(Term::CondBr(nc, t, f));
                }
            }
            changed = true;
        }

        if changed {
            self.apply_replacements(&repl);
        }
        changed
    }

    /// Rewrites all operand uses according to `repl` and strips replaced instructions from blocks.
    fn apply_replacements(&mut self, repl: &[Option<V>]) {
        let resolve = |mut v: V| -> V {
            let mut hops = 0;
            while let V::Inst(id) = v
                && let Some(next) = repl[id as usize]
                && hops < 64
            {
                v = next;
                hops += 1;
            }
            v
        };

        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            blk.body.retain(|&i| repl[i as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                rewrite_operands(&mut insts[i as usize].op, resolve);
            }
        }
    }
}

#[inline]
fn sign_ext(bits: u32, x: u64) -> i64 {
    if bits >= 64 {
        x as i64
    } else {
        let sh = 64 - bits;
        ((x << sh) as i64) >> sh
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Attr;

    #[test]
    fn shrink_raw_buffer_load_mask_to_used_prefix_only() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let ty_i8 = m.int(8);
        let f32t = m.float();
        let p_i8 = m.ptr(ty_i8);
        let h_ty = m.named_struct("dx.types.Handle", vec![p_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let entry_sig = m.func_ty(void, vec![]);
        m.ptr(entry_sig);
        let _entry_fn = m.function("main", entry_sig, None, true);
        let load_ty = m.func_ty(res_ret, vec![i32t, h_ty, i32t, i32t, ty_i8, i32t]);
        m.ptr(load_ty);
        let f_load = m.function(
            "dx.op.rawBufferLoad.f32",
            load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let store_ty = m.func_ty(
            void,
            vec![i32t, h_ty, i32t, i32t, f32t, f32t, f32t, f32t, ty_i8, i32t],
        );
        m.ptr(store_ty);
        let f_store = m.function(
            "dx.op.rawBufferStore.f32",
            store_ty,
            Some(Attr::NoUnwind),
            false,
        );

        let b = m.new_block();
        let h = m.undef(h_ty);
        let op_l = m.i32(139);
        let op_s = m.i32(140);
        let off0 = m.i32(0);
        let off16 = m.i32(16);
        let off32 = m.i32(32);
        let undef_i32 = m.undef(i32t);
        let m15 = m.i8(15);
        let al = m.i32(4);

        // Load A: only lane 0 extracted -> must shrink to mask 1.
        let r0 = m.call(b, f_load, vec![op_l, h, off0, undef_i32, m15, al]);
        let x0 = m.extract(b, r0, 0);
        // Load B: lanes 0 and 2 extracted -> must shrink to mask 7 (contiguous prefix).
        let r1 = m.call(b, f_load, vec![op_l, h, off16, undef_i32, m15, al]);
        let x1 = m.extract(b, r1, 2);
        // Load C: lane 4 (residency status) extracted and used -> must stay mask 15.
        let r2 = m.call(b, f_load, vec![op_l, h, off32, undef_i32, m15, al]);
        let st = m.extract(b, r2, 4);
        let st_f = m.cast(b, Cast::Bitcast, st, f32t);
        let x2 = m.extract(b, r2, 0);
        m.call(
            b,
            f_store,
            vec![op_s, h, off0, undef_i32, x0, x1, x2, st_f, m15, al],
        );
        m.terminate(b, Term::Ret);

        m.optimise(opt::ALL);

        let mask_of = |v: V| -> u64 {
            let V::Inst(id) = v else {
                panic!("expected inst")
            };
            let Op::Call(_, args) = &m.insts[id as usize].op else {
                panic!("expected call")
            };
            m.int_k(args[4]).unwrap().1
        };
        assert_eq!(mask_of(r0), 1);
        assert_eq!(mask_of(r1), 7);
        assert_eq!(mask_of(r2), 15);
    }

    #[test]
    fn bitcast_through_select_and_shift_mask_simplify() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let f32t = m.float();
        let entry_sig = m.func_ty(void, vec![]);
        m.ptr(entry_sig);
        let _entry_fn = m.function("main", entry_sig, None, true);
        let sink_ty = m.func_ty(void, vec![f32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src_fn = m.function("src", src_ty, Some(Attr::ReadOnly), false);

        let b = m.new_block();
        let x = m.call(b, src_fn, vec![]);
        let k8 = m.i32(8);
        let shl = m.bin(b, Bin::Shl, x, k8);
        let lshr = m.bin(b, Bin::LShr, shl, k8); // -> and(x, 0x00FFFFFF)
        let mask24 = m.i32(0x00FF_FFFF);
        let red_and = m.bin(b, Bin::And, lshr, mask24); // -> elided!

        let f_in = m.cast(b, Cast::UiToFp, x, f32t);
        let f_as_i = m.cast(b, Cast::Bitcast, f_in, i32t);
        let one_bits = m.i32(1.0f32.to_bits());
        let zero_i32 = m.i32(0);
        let cond = m.cmp(b, pred::NE, x, zero_i32);
        let sel_i = m.select(b, cond, f_as_i, one_bits);
        let sel_f = m.cast(b, Cast::Bitcast, sel_i, f32t);

        m.call(b, sink, vec![sel_f, red_and]);
        m.terminate(b, Term::Ret);

        m.optimise(opt::ALL);

        let ops: Vec<&Op> = m.blocks[b]
            .body
            .iter()
            .map(|&id| &m.insts[id as usize].op)
            .collect();
        assert!(
            !ops.iter()
                .any(|op| matches!(op, Op::Cast(Cast::Bitcast, _))),
            "bitcasts should be gone: {ops:?}"
        );
        assert!(
            !ops.iter()
                .any(|op| matches!(op, Op::Bin(Bin::Shl | Bin::LShr, _, _))),
            "shl+lshr should become single and: {ops:?}"
        );
        let ands = ops
            .iter()
            .filter(|op| matches!(op, Op::Bin(Bin::And, _, _)))
            .count();
        assert_eq!(ands, 1, "redundant second mask should fold: {ops:?}");
    }

    #[test]
    fn elim_guarded_selects_strips_temp_chain_and_preserves_live_out_and_phi() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::ReadOnly), false);
        let cond_ty = m.func_ty(i1t, vec![]);
        m.ptr(cond_ty);
        let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let g = m.call(b, cond_fn, vec![]);
        let c2 = m.call(b, cond_fn, vec![]);
        let g2 = m.bin(b, Bin::And, g, c2); // nested guard: g2 -> g
        let a = m.call(b, src, vec![]);
        let old0 = m.i32(11);
        let old1 = m.i32(22);
        let old2 = m.i32(33);
        let k1 = m.i32(1);
        let k2 = m.i32(2);

        // Temp chain under guard `g`, ending in live-out select under `g2` (which implies `g`).
        let t0 = m.bin(b, Bin::Add, a, k1);
        let v0 = m.select(b, g, t0, old0); // dead select! only used under g/g2
        let t1 = m.bin(b, Bin::Mul, v0, k2);
        let v1 = m.select(b, g, t1, old1); // dead select! only used under g2
        let v2 = m.select(b, g2, v1, old2); // live-out: MUST survive!

        m.call(b, sink, vec![v2]);
        m.terminate(b, Term::Ret);

        m.optimise(opt::ALL);

        let selects: usize = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            selects, 1,
            "only live-out select v2 should remain; temps v0/v1 must vanish"
        );
    }

    #[test]
    fn elim_guarded_selects_keeps_select_feeding_cross_lane_wave_op() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        let _main = m.function("main", fty, None, true);
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::ReadOnly), false);
        let cond_ty = m.func_ty(i1t, vec![]);
        m.ptr(cond_ty);
        let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
        let wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(wave_ty);
        let wave_fn = m.function(
            "dx.op.waveReadLaneFirst.i32",
            wave_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let sink_ty = m.func_ty(void, vec![i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let g = m.call(b, cond_fn, vec![]);
        let a = m.call(b, src, vec![]);
        let old = m.i32(7);
        let op_w = m.i32(118);
        let v0 = m.select(b, g, a, old);
        let w = m.call(b, wave_fn, vec![op_w, v0]); // cross-lane! must keep v0 select!
        let v1 = m.select(b, g, w, old);
        m.call(b, sink, vec![v1]);
        m.terminate(b, Term::Ret);

        m.optimise(opt::ALL);

        let selects: usize = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            selects, 2,
            "cross-lane wave op must demand All and keep v0 select"
        );
    }
}
