//! Clean-room PegasusVI 6 NVIDIA / Cross-Vendor Driver Correctness Guards (`driver_guards`).
//!
//! Runs strictly **after** all IR optimization rounds (inside `Shader::finish_with_root_srvs`)
//! so fast-math, GVN, and DCE passes can never undo NaN guards, helper-lane escapes,
//! negated GSM CAS loops, `+1/512` point-sampler offsets, or 1-ULP reciprocal refinements.
//!
//! Independently toggleable via `PEGASUS_DRIVER_GUARDS` (`DG_*`):
//! - **NVIDIA default**: all 6 guards enabled (`DG_ALL = 0x3F`).
//! - **AMD / Intel default**: cross-vendor guards (`DG_MEETS | DG_RECIPROCALS = 0x28`),
//!   leaving NVIDIA-only overhead (`DG_NUMBERS`, `DG_ADDS`, `DG_HELPERS`, `DG_POINTS`)
//!   off unless explicitly requested.
//!
//! Guards:
//! 1. [`DG_NUMBERS`] (`0x01`): Integer-bit NaN-safe float compares on non-provably-finite
//!    operands (skipping finite engine constants & vertex inputs) + NaN store sanitization
//!    on persistent float UAV/RT writes (eliminates NVIDIA fast-math `!(a < b)` black-block bloom).
//! 2. [`DG_ADDS`] (`0x02`): Lowers negated GroupShared (`addrspace 3`) `AtomicRmw(Add/Sub)`
//!    into a short CAS retry loop on NVIDIA (fixes `nvgpucomp64.dll` `E_OUTOFMEMORY` rejection).
//! 3. [`DG_HELPERS`] (`0x04`): Pixel-shader `WaveReadLaneFirst` waterfall helper-lane escape
//!    via `dx.op.isHelperLane.i1` when loop outputs are not quad-read (prevents 1s NVIDIA hangs).
//! 4. [`DG_MEETS`] (`0x08`): Uniformizes `GroupMemoryBarrierWithGroupSync` (`dx.op.barrier`
//!    with sync bit 1) out of divergent diamond arms and early-return paths.
//! 5. [`DG_POINTS`] (`0x10`): `+1/512` (`0.001953125`) texel UV offset on exact integer-step
//!    point-sampler reads on truncating adapters (fixes 1-texel shadow/depth pyramid drift).
//! 6. [`DG_RECIPROCALS`] (`0x20`): 1-ULP FMA Newton-Raphson reciprocal/quotient refinement
//!    before `ceil`/`floor`/`trunc`/`round_ne`/integer casts (fixes 4x4 pixel blockiness).

use super::compiler6::is_barrier_call;
use super::compiler61::{C61Dom, resolve_static_sampler_slot};
use super::{
    Attr, Bin, Cast, Const, FastMap, Inst, Module, Op, Rmw, Term, TypeDef, V, for_each_operand,
    opt, pred, rewrite_operands, successors,
};
use crate::emit::shader::Shader;
use crate::emit::{DG_ADDS, DG_HELPERS, DG_MEETS, DG_NUMBERS, DG_POINTS, DG_RECIPROCALS};

/// `+1/512` texel offset (`0.001953125f`) eliminating truncation drift on point samplers.
const POINT_TEXEL_OFFSET: f32 = 1.0 / 512.0;

/// Checks if a pointer `ptr` resides in DXIL GroupShared / LDS address space (`space == 3`).
fn ptr_is_groupshared(m: &Module, ptr: V) -> bool {
    matches!(m.types[m.type_of(ptr).0 as usize], TypeDef::Ptr(_, 3))
}

/// Checks if an `i32` value `delta` is syntactically negated (`0 - x`, `~x + 1`,
/// negative constant, or `Select` with a negated arm) which causes `nvgpucomp64.dll`
/// to reject `atomicrmw add` on groupshared memory.
fn is_negated_i32(m: &Module, v: V, depth: u8) -> bool {
    if let Some((32, k)) = m.int_k(v) {
        return (k as i32) < 0;
    }
    if depth == 0 {
        return false;
    }
    let V::Inst(id) = v else { return false };
    match m.insts[id as usize].op {
        // `0 - x`
        Op::Bin(Bin::Sub, a, _) => m.int_k(a).is_some_and(|(_, k)| k == 0),
        // `(~x) + 1` or `1 + (~x)`
        Op::Bin(Bin::Add, a, b) => {
            let is_not = |x: V| -> bool {
                let V::Inst(nid) = x else { return false };
                match m.insts[nid as usize].op {
                    Op::Bin(Bin::Xor, u, w) => {
                        m.int_k(w)
                            .is_some_and(|(bits, k)| bits == 32 && k as u32 == u32::MAX)
                            || m.int_k(u)
                                .is_some_and(|(bits, k)| bits == 32 && k as u32 == u32::MAX)
                    }
                    _ => false,
                }
            };
            (is_not(a) && m.int_k(b).is_some_and(|(_, k)| k == 1))
                || (is_not(b) && m.int_k(a).is_some_and(|(_, k)| k == 1))
        }
        // `Select(c, t, f)` where either arm is negated.
        Op::Select(_, t, f) => is_negated_i32(m, t, depth - 1) || is_negated_i32(m, f, depth - 1),
        _ => false,
    }
}

/// Checks whether a float `Op::Call` is a quad-derivative or quad-exchange consumer.
fn is_quad_or_implicit_deriv_call(name: &str) -> bool {
    name.starts_with("dx.op.quadReadLaneAt.")
        || name.starts_with("dx.op.quadOp.")
        || name.starts_with("dx.op.deriv")
        || name == "dx.op.sample.f32"
        || name == "dx.op.sample.i32"
        || name.starts_with("dx.op.sampleBias.")
        || name == "dx.op.sampleCmp.f32"
        || name.starts_with("dx.op.calculateLOD")
}

/// Checks if a `dx.op.barrier` call synchronizes the threadgroup (`mode & 1 != 0`).
fn is_group_sync_barrier(m: &Module, id: u32) -> Option<u32> {
    let Op::Call(fid, args) = &m.insts[id as usize].op else {
        return None;
    };
    if m.funcs[*fid as usize].name != "dx.op.barrier" || args.len() != 2 {
        return None;
    }
    if !m.int_k(args[0]).is_some_and(|(_, c)| c == 80) {
        return None;
    }
    let (_, mode) = m.int_k(args[1])?;
    let mode32 = mode as u32;
    ((mode32 & 1) != 0).then_some(mode32)
}

/// Checks whether instruction `id` reads or writes memory/LDS/barriers.
fn inst_touches_mem_or_sync(m: &Module, id: u32, effects: &[opt::Effect]) -> (bool, bool) {
    match &m.insts[id as usize].op {
        Op::Load(_) => (true, false),
        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => (true, true),
        Op::Call(fid, _) => {
            if is_barrier_call(m, *fid) {
                (true, true)
            } else {
                match effects[*fid as usize] {
                    opt::Effect::Writes => (true, true),
                    opt::Effect::Reads => (true, false),
                    opt::Effect::Pure | opt::Effect::Lanes => (false, false),
                }
            }
        }
        _ => (false, false),
    }
}

/// Monotone IEEE-754 non-NaN / bounded-magnitude lattice for `f32` SSA values.
///
/// Ordered strictly from least knowledge (`Unknown`) to tightest guarantee (`Bounded`):
/// - `Unknown`: may be `NaN`.
/// - `NonNaN`: mathematically guaranteed never `NaN` (may be `±Inf`).
/// - `Finite`: mathematically guaranteed finite (never `NaN` or `±Inf`).
/// - `Safe`: finite with `|x| <= 1e15` (so `Safe (+|-|*|fma) Safe` cannot overflow `FLT_MAX`).
/// - `Unit`: finite with `|x| <= 256.0` (so `Unit * Bounded` stays `Unit`, `Unit (+|-|*) Unit` stays `Safe`).
/// - `Bounded`: finite with `|x| <= 1.0` (closed under multiplication forever: `[-1, 1] * [-1, 1] <= [-1, 1]`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum FpClean {
    Unknown = 0,
    NonNaN = 1,
    Finite = 2,
    Safe = 3,
    Unit = 4,
    Bounded = 5,
}

/// Computes monotone-upward IEEE-754 `FpClean` facts for `f32` instructions.
fn compute_fp_clean(m: &Module, order: &[usize]) -> Vec<FpClean> {
    let n = m.insts.len();
    let mut clean = vec![FpClean::Unknown; n];
    if n == 0 || order.is_empty() {
        return clean;
    }
    let clean_of = |v: V, clean: &[FpClean]| -> FpClean {
        if let Some(f) = m.float_k(v) {
            if f.is_nan() {
                return FpClean::Unknown;
            }
            if !f.is_finite() {
                return FpClean::NonNaN;
            }
            let a = f.abs();
            if a <= 1.0 {
                return FpClean::Bounded;
            }
            if a <= 256.0 {
                return FpClean::Unit;
            }
            if a <= 1e15 {
                return FpClean::Safe;
            }
            return FpClean::Finite;
        }
        match v {
            V::Inst(id) if (id as usize) < clean.len() => clean[id as usize],
            _ => FpClean::Unknown,
        }
    };

    // Track `cbufferLoadLegacy.{f32,i32}` aggregates (and bitcasts from CBV extracts)
    // so finite engine constants loaded via `cbufferLoadLegacy.i32` + `bitcast` are
    // recognized accurately without false-positive NaN checks.
    let mut cbuf_agg = vec![false; n];
    let mut cbuf_i32 = vec![false; n];
    for &bi in order {
        for &id in &m.blocks[bi].body {
            match &m.insts[id as usize].op {
                Op::Call(fid, _) => {
                    let name = m.funcs[*fid as usize].name.as_str();
                    if name == "dx.op.cbufferLoadLegacy.f32"
                        || name == "dx.op.cbufferLoadLegacy.i32"
                    {
                        cbuf_agg[id as usize] = true;
                    }
                }
                Op::Extract(V::Inst(src), lane)
                    if *lane < 4
                        && cbuf_agg[*src as usize]
                        && m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Int(32) =>
                {
                    cbuf_i32[id as usize] = true;
                }
                _ => {}
            }
        }
    }

    // Track tight `[lo, hi]` constant bounds on `FMin`/`FMax` clamps so `clamp(x, 0, 1)`
    // promotes straight to `Unit` and `clamp(x, 0, 65504)` promotes straight to `Safe`!
    let mut lower_bound: Vec<Option<f32>> = vec![None; n];
    let mut upper_bound: Vec<Option<f32>> = vec![None; n];

    for _ in 0..6 {
        let mut grew = false;
        for &bi in order {
            for &id in m.blocks[bi].phis.iter().chain(&m.blocks[bi].body) {
                if m.types[m.insts[id as usize].ty.0 as usize] != TypeDef::Float {
                    continue;
                }
                let next = match &m.insts[id as usize].op {
                    Op::Cast(Cast::UiToFp | Cast::SiToFp, src) => {
                        if m.int_bits_of(m.type_of(*src)).is_some_and(|b| b <= 32) {
                            FpClean::Safe
                        } else {
                            FpClean::Finite
                        }
                    }
                    Op::Cast(Cast::Bitcast, V::Inst(src)) if cbuf_i32[*src as usize] => {
                        FpClean::Finite
                    }
                    Op::Extract(V::Inst(src), lane) if *lane < 4 && cbuf_agg[*src as usize] => {
                        FpClean::Finite
                    }
                    Op::Select(_, t, f) => clean_of(*t, &clean).min(clean_of(*f, &clean)),
                    Op::Phi(edges) => {
                        let mut acc: Option<FpClean> = None;
                        let mut ok = !edges.is_empty();
                        for &(v, _) in edges {
                            if v == V::Inst(id) {
                                continue;
                            }
                            let c = clean_of(v, &clean);
                            acc = Some(acc.map_or(c, |prev| prev.min(c)));
                        }
                        if ok {
                            acc.unwrap_or(FpClean::Unknown)
                        } else {
                            ok = false;
                            let _ = ok;
                            FpClean::Unknown
                        }
                    }
                    // Exact negation `0.0 - x` preserves exact cleanliness level.
                    Op::Bin(Bin::Sub, lhs, rhs) if m.float_k(*lhs) == Some(0.0) => {
                        clean_of(*rhs, &clean)
                    }
                    Op::Bin(Bin::Mul, a, b) => {
                        let ca = clean_of(*a, &clean);
                        let cb = clean_of(*b, &clean);
                        match (ca.min(cb), ca.max(cb)) {
                            (FpClean::Bounded, _) => FpClean::Bounded,
                            (FpClean::Unit, FpClean::Bounded) => FpClean::Unit,
                            (FpClean::Safe, FpClean::Bounded) => FpClean::Safe,
                            (FpClean::Unit, _) => FpClean::Safe,
                            (FpClean::Safe, _) => FpClean::Finite,
                            (FpClean::Finite, _) => FpClean::NonNaN,
                            (FpClean::NonNaN | FpClean::Unknown, _) => FpClean::Unknown,
                        }
                    }
                    Op::Bin(Bin::Add | Bin::Sub, a, b) => {
                        let ca = clean_of(*a, &clean);
                        let cb = clean_of(*b, &clean);
                        match ca.min(cb) {
                            FpClean::Bounded => FpClean::Unit,
                            FpClean::Unit => FpClean::Safe,
                            FpClean::Safe => FpClean::Finite,
                            FpClean::Finite => FpClean::NonNaN,
                            FpClean::NonNaN | FpClean::Unknown => FpClean::Unknown,
                        }
                    }
                    Op::Call(fid, args) => {
                        let name = m.funcs[*fid as usize].name.as_str();
                        let code = args.first().and_then(|&v| m.int_k(v)).map(|(_, c)| c);
                        match (name, code) {
                            // Vertex/pixel stage inputs (`loadInput.f32` opcode 4).
                            ("dx.op.loadInput.f32", Some(4)) => FpClean::Finite,
                            // `Saturate` (7): clamps NaN -> 0.0 and bounds to [0.0, 1.0].
                            ("dx.op.unary.f32", Some(7)) => FpClean::Bounded,
                            // `FAbs` (6), `Round_*` (26..=29) preserve level.
                            ("dx.op.unary.f32", Some(6 | 26 | 27 | 28 | 29)) => args
                                .get(1)
                                .map_or(FpClean::Unknown, |&a| clean_of(a, &clean)),
                            // `Cos` (12), `Sin` (13), `Frc` (22) of finite -> [-1, 1] (`Bounded`).
                            ("dx.op.unary.f32", Some(12 | 13 | 22)) => {
                                if args
                                    .get(1)
                                    .is_some_and(|&a| clean_of(a, &clean) >= FpClean::Finite)
                                {
                                    FpClean::Bounded
                                } else {
                                    FpClean::Unknown
                                }
                            }
                            // `Exp` (21) of finite -> >= 0 or +Inf (`NonNaN`).
                            ("dx.op.unary.f32", Some(21)) => {
                                if args
                                    .get(1)
                                    .is_some_and(|&a| clean_of(a, &clean) >= FpClean::Finite)
                                {
                                    FpClean::NonNaN
                                } else {
                                    FpClean::Unknown
                                }
                            }
                            // `Sqrt` (24) of provably non-negative (`lower_bound >= 0.0`).
                            ("dx.op.unary.f32", Some(24)) => {
                                if let Some(&V::Inst(src)) = args.get(1)
                                    && lower_bound[src as usize].is_some_and(|lb| lb >= 0.0)
                                {
                                    let c = clean_of(V::Inst(src), &clean);
                                    if c >= FpClean::Bounded {
                                        FpClean::Bounded
                                    } else if c >= FpClean::Safe {
                                        FpClean::Safe
                                    } else if c >= FpClean::Finite {
                                        FpClean::Finite
                                    } else if c >= FpClean::NonNaN {
                                        FpClean::NonNaN
                                    } else {
                                        FpClean::Unknown
                                    }
                                } else {
                                    FpClean::Unknown
                                }
                            }
                            // `FMax` (35) / `FMin` (36): IEEE minNum/maxNum absorbs NaN if either is NonNaN!
                            ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                let ca = clean_of(args[1], &clean);
                                let cb = clean_of(args[2], &clean);
                                if let Some(k) = m.float_k(args[2]).filter(|f| f.is_finite()) {
                                    lower_bound[id as usize] = Some(
                                        lower_bound[id as usize].map_or(k, |prev| prev.max(k)),
                                    );
                                    if let V::Inst(sid) = args[1]
                                        && let Some(ub) = upper_bound[sid as usize]
                                    {
                                        upper_bound[id as usize] = Some(ub.max(k));
                                    }
                                } else if let Some(k) = m.float_k(args[1]).filter(|f| f.is_finite())
                                {
                                    lower_bound[id as usize] = Some(
                                        lower_bound[id as usize].map_or(k, |prev| prev.max(k)),
                                    );
                                    if let V::Inst(sid) = args[2]
                                        && let Some(ub) = upper_bound[sid as usize]
                                    {
                                        upper_bound[id as usize] = Some(ub.max(k));
                                    }
                                }
                                if let (Some(lb), Some(ub)) =
                                    (lower_bound[id as usize], upper_bound[id as usize])
                                {
                                    let mag = lb.abs().max(ub.abs());
                                    if mag <= 1.0 {
                                        FpClean::Bounded
                                    } else if mag <= 256.0 {
                                        FpClean::Unit
                                    } else if mag <= 1e15 {
                                        FpClean::Safe
                                    } else {
                                        FpClean::Finite
                                    }
                                } else if ca >= FpClean::Finite && cb >= FpClean::Finite {
                                    ca.min(cb)
                                } else if ca >= FpClean::NonNaN || cb >= FpClean::NonNaN {
                                    FpClean::NonNaN
                                } else {
                                    FpClean::Unknown
                                }
                            }
                            ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                let ca = clean_of(args[1], &clean);
                                let cb = clean_of(args[2], &clean);
                                if let Some(k) = m.float_k(args[2]).filter(|f| f.is_finite()) {
                                    upper_bound[id as usize] = Some(
                                        upper_bound[id as usize].map_or(k, |prev| prev.min(k)),
                                    );
                                    if let V::Inst(sid) = args[1]
                                        && let Some(lb) = lower_bound[sid as usize]
                                    {
                                        lower_bound[id as usize] = Some(lb.min(k));
                                    }
                                } else if let Some(k) = m.float_k(args[1]).filter(|f| f.is_finite())
                                {
                                    upper_bound[id as usize] = Some(
                                        upper_bound[id as usize].map_or(k, |prev| prev.min(k)),
                                    );
                                    if let V::Inst(sid) = args[2]
                                        && let Some(lb) = lower_bound[sid as usize]
                                    {
                                        lower_bound[id as usize] = Some(lb.min(k));
                                    }
                                }
                                if let (Some(lb), Some(ub)) =
                                    (lower_bound[id as usize], upper_bound[id as usize])
                                {
                                    let mag = lb.abs().max(ub.abs());
                                    if mag <= 1.0 {
                                        FpClean::Bounded
                                    } else if mag <= 256.0 {
                                        FpClean::Unit
                                    } else if mag <= 1e15 {
                                        FpClean::Safe
                                    } else {
                                        FpClean::Finite
                                    }
                                } else if ca >= FpClean::Finite && cb >= FpClean::Finite {
                                    ca.min(cb)
                                } else if ca >= FpClean::NonNaN || cb >= FpClean::NonNaN {
                                    FpClean::NonNaN
                                } else {
                                    FpClean::Unknown
                                }
                            }
                            // `FMad` (46): bounded/finite closed without producing NaN.
                            ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                let ca = clean_of(args[1], &clean);
                                let cb = clean_of(args[2], &clean);
                                let cc = clean_of(args[3], &clean);
                                let prod = match (ca.min(cb), ca.max(cb)) {
                                    (FpClean::Bounded, _) => FpClean::Bounded,
                                    (FpClean::Unit, FpClean::Bounded) => FpClean::Unit,
                                    (FpClean::Safe, FpClean::Bounded) => FpClean::Safe,
                                    (FpClean::Unit, _) => FpClean::Safe,
                                    (FpClean::Safe, _) => FpClean::Finite,
                                    (FpClean::Finite, _) => FpClean::NonNaN,
                                    (FpClean::NonNaN | FpClean::Unknown, _) => FpClean::Unknown,
                                };
                                match prod.min(cc) {
                                    FpClean::Bounded => FpClean::Unit,
                                    FpClean::Unit => FpClean::Safe,
                                    FpClean::Safe => FpClean::Finite,
                                    FpClean::Finite => FpClean::NonNaN,
                                    FpClean::NonNaN | FpClean::Unknown => FpClean::Unknown,
                                }
                            }
                            // `dot2`/`dot3`/`dot4` (54/55/56): bounded/finite closed.
                            (
                                "dx.op.dot2.f32" | "dx.op.dot3.f32" | "dx.op.dot4.f32",
                                Some(54..=56),
                            ) if args.len() >= 5 => {
                                let lo = args[1..]
                                    .iter()
                                    .fold(FpClean::Bounded, |acc, &a| acc.min(clean_of(a, &clean)));
                                match lo {
                                    FpClean::Bounded => FpClean::Unit,
                                    FpClean::Unit => FpClean::Safe,
                                    FpClean::Safe => FpClean::Finite,
                                    FpClean::Finite => FpClean::NonNaN,
                                    FpClean::NonNaN | FpClean::Unknown => FpClean::Unknown,
                                }
                            }
                            _ => FpClean::Unknown,
                        }
                    }
                    _ => FpClean::Unknown,
                };
                if next > clean[id as usize] {
                    clean[id as usize] = next;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    clean
}

/// Computes monotone-upward provable non-negativity (`x >= 0.0 || x.is_nan()`) for `f32`
/// instructions. For any provably non-negative float `x`, IEEE-754 `FMax(x, 0.0)`
/// (`dx.op.binary.f32` opcode 35, hardware 1-cycle `FMNMX`) is mathematically identical to
/// `isnan(x) ? 0.0 : x` at 1/4 the instruction cost!
fn compute_fp_nonneg(m: &Module, order: &[usize], clean: &[FpClean]) -> Vec<bool> {
    let n = m.insts.len();
    let mut nonneg = vec![false; n];
    if n == 0 || order.is_empty() {
        return nonneg;
    }
    let nsz = (m.fast_math & 0x08) != 0;
    let is_non_nan = |v: V| -> bool {
        if let Some(f) = m.float_k(v) {
            return !f.is_nan();
        }
        match v {
            V::Inst(id) if (id as usize) < clean.len() => clean[id as usize] >= FpClean::NonNaN,
            _ => false,
        }
    };
    let nn_of = |v: V, nn: &[bool]| -> bool {
        if let Some(f) = m.float_k(v) {
            return f.is_nan() || f >= 0.0;
        }
        match v {
            V::Inst(id) if (id as usize) < nn.len() => nn[id as usize],
            _ => false,
        }
    };
    for _ in 0..8 {
        let mut grew = false;
        for &bi in order {
            for &id in m.blocks[bi].phis.iter().chain(&m.blocks[bi].body) {
                if nonneg[id as usize]
                    || m.types[m.insts[id as usize].ty.0 as usize] != TypeDef::Float
                {
                    continue;
                }
                let is_nn = match &m.insts[id as usize].op {
                    Op::Cast(Cast::UiToFp, _) => true,
                    Op::Select(_, t, f) => nn_of(*t, &nonneg) && nn_of(*f, &nonneg),
                    Op::Phi(edges) => {
                        let mut any_edge = false;
                        let mut all_ok = true;
                        for &(v, _) in edges {
                            if v == V::Inst(id) {
                                continue;
                            }
                            any_edge = true;
                            if !nn_of(v, &nonneg) {
                                all_ok = false;
                                break;
                            }
                        }
                        any_edge && all_ok
                    }
                    Op::Bin(Bin::Add, a, b) => nn_of(*a, &nonneg) && nn_of(*b, &nonneg),
                    Op::Bin(Bin::Mul, a, b) => {
                        (*a == *b) || (nn_of(*a, &nonneg) && nn_of(*b, &nonneg))
                    }
                    // Without `nsz`, `1.0 / -0.0 = -Inf < 0.0` violates non-negativity!
                    Op::Bin(Bin::SDiv, a, b) => nsz && nn_of(*a, &nonneg) && nn_of(*b, &nonneg),
                    Op::Call(fid, args) => {
                        let name = m.funcs[*fid as usize].name.as_str();
                        let code = args.first().and_then(|&v| m.int_k(v)).map(|(_, c)| c);
                        match (name, code) {
                            // `FAbs` (6), `Saturate` (7), `Exp` (21), `Frc` (22), `Sqrt` (24), `Rsqrt` (25).
                            ("dx.op.unary.f32", Some(6 | 7 | 21 | 22 | 24 | 25)) => true,
                            // `Round_*` (26..=29) preserve non-negativity.
                            ("dx.op.unary.f32", Some(26..=29)) => {
                                args.get(1).is_some_and(|&a| nn_of(a, &nonneg))
                            }
                            // `FMax` (35): IEEE maxNum(NaN, -5.0) = -5.0! Only guaranteed non-negative
                            // when BOTH are non-negative, OR one operand is provably non-negative AND NonNaN.
                            ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                let na = nn_of(args[1], &nonneg);
                                let nb = nn_of(args[2], &nonneg);
                                (na && nb)
                                    || (na && is_non_nan(args[1]))
                                    || (nb && is_non_nan(args[2]))
                            }
                            // `FMin` (36): non-negative if BOTH operands are non-negative.
                            ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                nn_of(args[1], &nonneg) && nn_of(args[2], &nonneg)
                            }
                            // `FMad` (46): `a*b + c >= 0` when `(a==b || (a>=0 && b>=0)) && c>=0`.
                            ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                ((args[1] == args[2])
                                    || (nn_of(args[1], &nonneg) && nn_of(args[2], &nonneg)))
                                    && nn_of(args[3], &nonneg)
                            }
                            // `dot(v, v)` is a sum of squares -> always >= 0.
                            ("dx.op.dot2.f32", Some(54)) if args.len() == 5 => {
                                args[1] == args[3] && args[2] == args[4]
                            }
                            ("dx.op.dot3.f32", Some(55)) if args.len() == 7 => {
                                args[1] == args[4] && args[2] == args[5] && args[3] == args[6]
                            }
                            ("dx.op.dot4.f32", Some(56)) if args.len() == 9 => {
                                args[1] == args[5]
                                    && args[2] == args[6]
                                    && args[3] == args[7]
                                    && args[4] == args[8]
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                };
                if is_nn {
                    nonneg[id as usize] = true;
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    nonneg
}

/// Emits integer-bit NaN check `icmp iugt (and (bitcast i32 x), 0x7FFF_FFFF), 0x7F80_0000`
/// spliced before `anchor_id` in block `bi`.
fn emit_int_is_nan(
    m: &mut Module,
    bi: usize,
    anchor_id: u32,
    x: V,
    inserts: &mut Vec<(usize, u32, u32)>,
) -> V {
    let i32_ty = m.int(32);
    let i1_ty = m.int(1);
    let abs_mask = m.i32(0x7FFF_FFFF);
    let inf_bits = m.i32(0x7F80_0000);

    let bc_id = m.insts.len() as u32;
    m.insts.push(Inst {
        ty: i32_ty,
        op: Op::Cast(Cast::Bitcast, x),
    });
    inserts.push((bi, anchor_id, bc_id));

    let abs_id = m.insts.len() as u32;
    m.insts.push(Inst {
        ty: i32_ty,
        op: Op::Bin(Bin::And, V::Inst(bc_id), abs_mask),
    });
    inserts.push((bi, anchor_id, abs_id));

    let nan_id = m.insts.len() as u32;
    m.insts.push(Inst {
        ty: i1_ty,
        op: Op::Cmp(pred::IUGT, V::Inst(abs_id), inf_bits),
    });
    inserts.push((bi, anchor_id, nan_id));
    V::Inst(nan_id)
}

/// Emits integer-bit finiteness check `icmp iult (and (bitcast i32 x), 0x7FFF_FFFF), 0x7F80_0000`.
fn emit_int_is_finite(
    m: &mut Module,
    bi: usize,
    anchor_id: u32,
    x: V,
    inserts: &mut Vec<(usize, u32, u32)>,
) -> V {
    let i32_ty = m.int(32);
    let i1_ty = m.int(1);
    let abs_mask = m.i32(0x7FFF_FFFF);
    let inf_bits = m.i32(0x7F80_0000);

    let bc_id = m.insts.len() as u32;
    m.insts.push(Inst {
        ty: i32_ty,
        op: Op::Cast(Cast::Bitcast, x),
    });
    inserts.push((bi, anchor_id, bc_id));

    let abs_id = m.insts.len() as u32;
    m.insts.push(Inst {
        ty: i32_ty,
        op: Op::Bin(Bin::And, V::Inst(bc_id), abs_mask),
    });
    inserts.push((bi, anchor_id, abs_id));

    let fin_id = m.insts.len() as u32;
    m.insts.push(Inst {
        ty: i1_ty,
        op: Op::Cmp(pred::IULT, V::Inst(abs_id), inf_bits),
    });
    inserts.push((bi, anchor_id, fin_id));
    V::Inst(fin_id)
}

impl Module {
    // =========================================================================
    // GUARD 1 (`numbers`): NaN-Safe Float Compares & Store Sanitization
    // =========================================================================

    /// Guards NaN-sensitive float comparisons and sanitizes NaN payloads before
    /// persistent float UAV writes.
    ///
    /// - **Default surgical mode** (`!opt_dg_numbers_full`): guards strictly unordered
    ///   `UNO`/`ORD` NaN probes on non-provably-clean sources and sanitizes non-clean
    ///   compute `textureStore.f32` UAV payloads (persistent temporal/bloom textures)
    ///   without bloating ordinary lighting/geometry compares or G-buffer pixel stores.
    /// - **Opt-in full mode** (`PEGASUS_DG_NUMBERS_FULL=1`): also wraps unordered
    ///   `UEQ..=UNE` / negated ordered compares and `bufferStore`/`rawBufferStore`/`storeOutput`.
    pub(crate) fn dg_numbers(&mut self, skip_output_elems: &[u32]) -> bool {
        let n = self.insts.len();
        if n == 0 {
            return false;
        }
        let dl = C61Dom::build(self);
        if dl.order.is_empty() {
            return false;
        }
        let full_mode = self.opt_dg_numbers_full;
        let clean = compute_fp_clean(self, &dl.order);
        let nonneg = compute_fp_nonneg(self, &dl.order, &clean);
        let is_non_nan = |m: &Module, v: V| -> bool {
            if let Some(f) = m.float_k(v) {
                return !f.is_nan();
            }
            match v {
                V::Inst(id) if (id as usize) < clean.len() => clean[id as usize] >= FpClean::NonNaN,
                _ => false,
            }
        };
        let is_nonneg = |m: &Module, v: V| -> bool {
            if let Some(f) = m.float_k(v) {
                return f.is_nan() || f >= 0.0;
            }
            match v {
                V::Inst(id) if (id as usize) < nonneg.len() => nonneg[id as usize],
                _ => false,
            }
        };

        // Map every original instruction to its block, position (`usize::MAX` for Phis),
        // and track which float instructions are ONLY consumed by `textureStore.f32` payloads.
        let mut inst_block = vec![usize::MAX; n];
        let mut inst_pos = vec![usize::MAX; n];
        let mut only_tex_store_use = vec![true; n];
        let mut has_any_use = vec![false; n];
        for &bi in &dl.order {
            for &pid in &self.blocks[bi].phis {
                inst_block[pid as usize] = bi;
                for_each_operand(&self.insts[pid as usize].op, |v| {
                    if let V::Inst(src) = v {
                        has_any_use[src as usize] = true;
                        only_tex_store_use[src as usize] = false;
                    }
                });
            }
            for (pos, &id) in self.blocks[bi].body.iter().enumerate() {
                inst_block[id as usize] = bi;
                inst_pos[id as usize] = pos;
                let is_tex_store = matches!(
                    &self.insts[id as usize].op,
                    Op::Call(fid, args)
                        if self.funcs[*fid as usize].name == "dx.op.textureStore.f32"
                            && args.first().and_then(|&v| self.int_k(v)).is_some_and(|(_, c)| c == 67)
                );
                if is_tex_store {
                    if let Op::Call(_, args) = &self.insts[id as usize].op {
                        for (ai, &v) in args.iter().enumerate() {
                            if let V::Inst(src) = v {
                                has_any_use[src as usize] = true;
                                if !(5..=8).contains(&ai) {
                                    only_tex_store_use[src as usize] = false;
                                }
                            }
                        }
                    }
                } else {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            has_any_use[src as usize] = true;
                            only_tex_store_use[src as usize] = false;
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[bi].term {
                has_any_use[c as usize] = true;
                only_tex_store_use[c as usize] = false;
            }
        }

        // Pre-scan negated ordered compares ONLY when full aggressive compare wrapping is active.
        let is_negated_cmp = if full_mode {
            let mut flags = vec![false; n];
            for &bi in &dl.order {
                for &id in &self.blocks[bi].body {
                    if let Op::Bin(Bin::Xor, x, y) = self.insts[id as usize].op {
                        if self.int_k(y).is_some_and(|(bits, k)| bits == 1 && k == 1)
                            && let V::Inst(cid) = x
                            && (cid as usize) < n
                        {
                            flags[cid as usize] = true;
                        } else if self.int_k(x).is_some_and(|(bits, k)| bits == 1 && k == 1)
                            && let V::Inst(cid) = y
                            && (cid as usize) < n
                        {
                            flags[cid as usize] = true;
                        }
                    }
                }
            }
            flags
        } else {
            Vec::new()
        };

        let i1_ty = self.int(1);
        let f32_ty = self.float();
        let k_true = self.bool(true);
        let zero_f = self.f32(0.0f32.to_bits());
        let mut fmax_fn: Option<u32> = None;
        let mut op35_val: Option<V> = None;
        let mut inserts: Vec<(usize, u32, u32)> = Vec::new();
        let mut tail_appends: Vec<(usize, u32)> = Vec::new();
        let mut repl: Vec<Option<V>> = vec![None; n];
        // Cross-block cache of sanitized values: `orig_val -> (placed_block, clean_val)`.
        let mut global_sanitized: FastMap<V, (usize, V)> = FastMap::default();
        let mut any_changed = false;

        for &bi in &dl.order {
            // Deduplicate integer-bit NaN checks per block so repeated compares/stores of
            // the same value reuse one `bitcast + and + icmp`.
            let mut nan_cache: FastMap<V, V> = FastMap::default();
            let body = self.blocks[bi].body.clone();
            for id in body {
                let op_clone = self.insts[id as usize].op.clone();
                match op_clone {
                    Op::Cmp(p, a, b) if (1..=14).contains(&p) => {
                        if self.types[self.type_of(a).0 as usize] != TypeDef::Float {
                            continue;
                        }
                        if !full_mode {
                            // Surgical default: ONLY guard explicit NaN-probe predicates
                            // (`UNO` / `ORD`) so ordinary lighting/geometry compares are
                            // never inflated by 6-10 integer ops each!
                            if !matches!(p, pred::UNO | pred::ORD) {
                                continue;
                            }
                        } else {
                            let is_ordered_simple = matches!(
                                p,
                                pred::OEQ | pred::OGT | pred::OGE | pred::OLT | pred::OLE
                            );
                            if is_ordered_simple
                                && !is_negated_cmp[id as usize]
                                && !(p == pred::OEQ && a == b)
                            {
                                continue;
                            }
                        }
                        let a_fin = is_non_nan(self, a);
                        let b_fin = is_non_nan(self, b);
                        if a_fin && b_fin {
                            continue;
                        }
                        let any_nan = match (a_fin, b_fin) {
                            (false, true) => *nan_cache
                                .entry(a)
                                .or_insert_with(|| emit_int_is_nan(self, bi, id, a, &mut inserts)),
                            (true, false) => *nan_cache
                                .entry(b)
                                .or_insert_with(|| emit_int_is_nan(self, bi, id, b, &mut inserts)),
                            (false, false) => {
                                let na = *nan_cache.entry(a).or_insert_with(|| {
                                    emit_int_is_nan(self, bi, id, a, &mut inserts)
                                });
                                if a == b {
                                    na
                                } else {
                                    let nb = *nan_cache.entry(b).or_insert_with(|| {
                                        emit_int_is_nan(self, bi, id, b, &mut inserts)
                                    });
                                    let or_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: i1_ty,
                                        op: Op::Bin(Bin::Or, na, nb),
                                    });
                                    inserts.push((bi, id, or_id));
                                    V::Inst(or_id)
                                }
                            }
                            (true, true) => unreachable!(),
                        };

                        let replacement = match p {
                            pred::UNO => any_nan,
                            pred::ORD => {
                                let not_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::Xor, any_nan, k_true),
                                });
                                inserts.push((bi, id, not_id));
                                V::Inst(not_id)
                            }
                            pred::UEQ | pred::UGT | pred::UGE | pred::ULT | pred::ULE => {
                                let ord_p = p & !8;
                                let cmp_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Cmp(ord_p, a, b),
                                });
                                inserts.push((bi, id, cmp_id));
                                let or_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::Or, V::Inst(cmp_id), any_nan),
                                });
                                inserts.push((bi, id, or_id));
                                V::Inst(or_id)
                            }
                            pred::UNE => {
                                let lt_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Cmp(pred::OLT, a, b),
                                });
                                inserts.push((bi, id, lt_id));
                                let gt_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Cmp(pred::OGT, a, b),
                                });
                                inserts.push((bi, id, gt_id));
                                let ne_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::Or, V::Inst(lt_id), V::Inst(gt_id)),
                                });
                                inserts.push((bi, id, ne_id));
                                let or_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::Or, V::Inst(ne_id), any_nan),
                                });
                                inserts.push((bi, id, or_id));
                                V::Inst(or_id)
                            }
                            pred::OEQ | pred::OGT | pred::OGE | pred::OLT | pred::OLE => {
                                let cmp_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Cmp(p, a, b),
                                });
                                inserts.push((bi, id, cmp_id));
                                let not_nan_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::Xor, any_nan, k_true),
                                });
                                inserts.push((bi, id, not_nan_id));
                                let and_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: i1_ty,
                                    op: Op::Bin(Bin::And, V::Inst(cmp_id), V::Inst(not_nan_id)),
                                });
                                inserts.push((bi, id, and_id));
                                V::Inst(and_id)
                            }
                            _ => continue,
                        };
                        repl[id as usize] = Some(replacement);
                        any_changed = true;
                    }
                    Op::Call(fid, mut args) => {
                        let name = self.funcs[fid as usize].name.as_str();
                        let code = args.first().and_then(|&v| self.int_k(v)).map(|(_, c)| c);
                        // Surgical default: sanitize persistent compute float UAV texture writes
                        // (`textureStore.f32`, opcode 67) respecting their write mask.
                        // Full mode (`PEGASUS_DG_NUMBERS_FULL=1`) also sanitizes raw/typed
                        // buffer stores and pixel render-target outputs.
                        let payload_spec = match (name, code) {
                            ("dx.op.textureStore.f32", Some(67))
                                if !self.opt_is_pixel && args.len() >= 10 =>
                            {
                                let mask =
                                    self.int_k(args[9]).map_or(0xFu8, |(_, m)| (m as u8) & 0xF);
                                Some((5usize..=8, mask, true))
                            }
                            ("dx.op.bufferStore.f32", Some(69)) if full_mode && args.len() >= 9 => {
                                let mask =
                                    self.int_k(args[8]).map_or(0xFu8, |(_, m)| (m as u8) & 0xF);
                                Some((4usize..=7, mask, false))
                            }
                            ("dx.op.rawBufferStore.f32", Some(140))
                                if full_mode && args.len() >= 9 =>
                            {
                                let mask =
                                    self.int_k(args[8]).map_or(0xFu8, |(_, m)| (m as u8) & 0xF);
                                Some((4usize..=7, mask, false))
                            }
                            ("dx.op.storeOutput.f32", Some(5))
                                if full_mode && self.opt_is_pixel && args.len() >= 5 =>
                            {
                                let elem_id = args[1].constant_id().and_then(|ci| {
                                    match self.consts[ci as usize].1 {
                                        Const::Int(k) => Some(k as u32),
                                        _ => None,
                                    }
                                });
                                if elem_id.is_some_and(|e| skip_output_elems.contains(&e)) {
                                    None
                                } else {
                                    Some((4usize..=4, 1u8, false))
                                }
                            }
                            _ => None,
                        };
                        let Some((range, write_mask, is_tex_store)) = payload_spec else {
                            continue;
                        };
                        let base_idx = *range.start();
                        let mut mutated = false;
                        for idx in range {
                            let lane = idx - base_idx;
                            if (write_mask & (1u8 << lane)) == 0 {
                                continue;
                            }
                            let val = args[idx];
                            if matches!(
                                val,
                                V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef)
                            ) {
                                continue;
                            }
                            if self.types[self.type_of(val).0 as usize] != TypeDef::Float {
                                continue;
                            }
                            if is_non_nan(self, val) {
                                continue;
                            }
                            // Never float-sanitize an integer-bitpacked payload (`bitcast i32 -> float`,
                            // e.g., RGB565/R11G11B10 written through typeless `textureStore.f32`):
                            // treating bitpacked integer bits as float NaN corrupts valid pixels!
                            if is_tex_store
                                && let V::Inst(vid) = val
                                && (vid as usize) < n
                                && let Op::Cast(Cast::Bitcast, src) = self.insts[vid as usize].op
                                && matches!(
                                    self.types[self.type_of(src).0 as usize],
                                    TypeDef::Int(_)
                                )
                            {
                                continue;
                            }
                            // Reuse an already-emitted dominating sanitizer (same block or dominating block).
                            if let Some(&(placed_bi, clean_v)) = global_sanitized.get(&val)
                                && dl.dominates(placed_bi, bi)
                            {
                                args[idx] = clean_v;
                                mutated = true;
                                continue;
                            }
                            // Zero-cost `Phi` cleanup: if `val` is a `Phi` used exclusively by
                            // `textureStore.f32` payloads and every non-self incoming value is
                            // already clean or sanitized in a block dominating that predecessor,
                            // rewrite the `Phi`'s incoming edges directly (`0` extra ops)!
                            if is_tex_store
                                && let V::Inst(pid) = val
                                && (pid as usize) < n
                                && has_any_use[pid as usize]
                                && only_tex_store_use[pid as usize]
                                && let Op::Phi(edges) = &self.insts[pid as usize].op
                            {
                                let mut rewritten_edges: Vec<(V, usize)> =
                                    Vec::with_capacity(edges.len());
                                let mut all_clean = !edges.is_empty();
                                for &(ev, from_bi) in edges {
                                    if ev == val || is_non_nan(self, ev) {
                                        rewritten_edges.push((ev, from_bi));
                                    } else if let Some(&(p_bi, clean_ev)) =
                                        global_sanitized.get(&ev)
                                        && dl.dominates(p_bi, from_bi)
                                    {
                                        rewritten_edges.push((clean_ev, from_bi));
                                    } else {
                                        all_clean = false;
                                        break;
                                    }
                                }
                                if all_clean {
                                    self.insts[pid as usize].op = Op::Phi(rewritten_edges);
                                    let phi_blk = inst_block[pid as usize];
                                    global_sanitized.insert(val, (phi_blk, val));
                                    any_changed = true;
                                    continue;
                                }
                            }

                            // Determine sanitizer placement: hoist out of loops to the defining
                            // block right after `def_id` when `val` is loop-invariant!
                            let hoist_target: Option<(usize, Option<u32>)> = if let V::Inst(def_id) =
                                val
                                && (def_id as usize) < n
                                && inst_block[def_id as usize] != usize::MAX
                                && dl.loop_depth[inst_block[def_id as usize]] < dl.loop_depth[bi]
                            {
                                let dbi = inst_block[def_id as usize];
                                let dpos = inst_pos[def_id as usize];
                                let next_anchor = if dpos == usize::MAX {
                                    self.blocks[dbi].body.first().copied()
                                } else {
                                    self.blocks[dbi].body.get(dpos + 1).copied()
                                };
                                Some((dbi, next_anchor))
                            } else {
                                None
                            };

                            let (place_bi, place_anchor) = match hoist_target {
                                Some((dbi, anchor)) => (dbi, anchor),
                                None => (bi, Some(id)),
                            };

                            let sanitized = if !full_mode && is_nonneg(self, val) {
                                // 1-op hardware `FMNMX` (`FMax(val, 0.0)`): for provably non-negative
                                // floats, IEEE maxNum(NaN, 0.0) = 0.0 and maxNum(x >= 0, 0.0) = x!
                                let fn_id = *fmax_fn.get_or_insert_with(|| {
                                    self.declare_dx_op(
                                        "binary.f32",
                                        Attr::ReadNone,
                                        f32_ty,
                                        &[f32_ty, f32_ty],
                                    )
                                });
                                let op35 = *op35_val.get_or_insert_with(|| self.i32(35));
                                let max_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: f32_ty,
                                    op: Op::Call(fn_id, vec![op35, val, zero_f]),
                                });
                                if let Some(anchor) = place_anchor {
                                    inserts.push((place_bi, anchor, max_id));
                                } else {
                                    tail_appends.push((place_bi, max_id));
                                }
                                V::Inst(max_id)
                            } else {
                                // General signed / unknown-sign float: bulletproof 4-op integer-bit
                                // NaN check + `select(is_nan, 0.0, val)`.
                                let is_nan = if place_bi == bi && place_anchor == Some(id) {
                                    *nan_cache.entry(val).or_insert_with(|| {
                                        emit_int_is_nan(self, bi, id, val, &mut inserts)
                                    })
                                } else {
                                    let i32_ty = self.int(32);
                                    let abs_mask = self.i32(0x7FFF_FFFF);
                                    let inf_bits = self.i32(0x7F80_0000);
                                    let bc_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: i32_ty,
                                        op: Op::Cast(Cast::Bitcast, val),
                                    });
                                    let abs_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: i32_ty,
                                        op: Op::Bin(Bin::And, V::Inst(bc_id), abs_mask),
                                    });
                                    let nan_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty: i1_ty,
                                        op: Op::Cmp(pred::IUGT, V::Inst(abs_id), inf_bits),
                                    });
                                    if let Some(anchor) = place_anchor {
                                        inserts.push((place_bi, anchor, bc_id));
                                        inserts.push((place_bi, anchor, abs_id));
                                        inserts.push((place_bi, anchor, nan_id));
                                    } else {
                                        tail_appends.push((place_bi, bc_id));
                                        tail_appends.push((place_bi, abs_id));
                                        tail_appends.push((place_bi, nan_id));
                                    }
                                    V::Inst(nan_id)
                                };
                                let sel_id = self.insts.len() as u32;
                                self.insts.push(Inst {
                                    ty: f32_ty,
                                    op: Op::Select(is_nan, zero_f, val),
                                });
                                if let Some(anchor) = place_anchor {
                                    inserts.push((place_bi, anchor, sel_id));
                                } else {
                                    tail_appends.push((place_bi, sel_id));
                                }
                                V::Inst(sel_id)
                            };
                            global_sanitized.insert(val, (place_bi, sanitized));
                            args[idx] = sanitized;
                            mutated = true;
                        }
                        if mutated {
                            self.insts[id as usize].op = Op::Call(fid, args);
                            any_changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        if !any_changed {
            return false;
        }
        if !inserts.is_empty() {
            self.c6_splice_before(inserts);
        }
        for (tb, nid) in tail_appends {
            self.blocks[tb].body.push(nid);
        }
        repl.resize(self.insts.len(), None);
        self.apply_replacements(&repl);
        true
    }

    // =========================================================================
    // GUARD 2 (`adds`): Negated GroupShared AtomicAdd -> CAS Retry Loop
    // =========================================================================

    /// Lowers negated GroupShared (`addrspace 3`) `AtomicRmw(Add/Sub)` into a
    /// compare-exchange retry loop to prevent `nvgpucomp64.dll` `E_OUTOFMEMORY` rejections.
    pub(crate) fn dg_adds(&mut self) -> bool {
        let mut any_changed = false;
        // Process one atomic per split iteration so CFG indices stay strictly consistent.
        for _ in 0..64 {
            let reached = self.reached();
            let mut found: Option<(usize, usize, u32, Rmw, V, V)> = None;
            'scan: for (bi, blk) in self.blocks.iter().enumerate() {
                if !reached[bi] {
                    continue;
                }
                for (pos, &id) in blk.body.iter().enumerate() {
                    match self.insts[id as usize].op {
                        Op::AtomicRmw(Rmw::Add, ptr, delta)
                            if ptr_is_groupshared(self, ptr) && is_negated_i32(self, delta, 4) =>
                        {
                            found = Some((bi, pos, id, Rmw::Add, ptr, delta));
                            break 'scan;
                        }
                        Op::AtomicRmw(Rmw::Sub, ptr, delta) if ptr_is_groupshared(self, ptr) => {
                            found = Some((bi, pos, id, Rmw::Sub, ptr, delta));
                            break 'scan;
                        }
                        _ => {}
                    }
                }
            }
            let Some((pre_blk, pos, atomic_id, rmw_op, ptr, delta)) = found else {
                break;
            };

            let val_ty = self.insts[atomic_id as usize].ty;
            let orig_term = self.blocks[pre_blk].term;
            let tail_body = self.blocks[pre_blk].body.split_off(pos + 1);
            // Remove the atomic itself from `pre_blk`.
            self.blocks[pre_blk].body.pop();

            let loop_blk = self.new_block();
            let post_blk = self.new_block();

            // `pre_blk`: initial load + branch into CAS loop.
            let initial = self.load(pre_blk, ptr);
            self.terminate(pre_blk, Term::Br(loop_blk));

            // `loop_blk`: CAS retry loop (`cur = phi; next = cur +/- delta; cmpxchg`).
            let cur_phi = self.phi(loop_blk, val_ty);
            let bin_op = if rmw_op == Rmw::Sub {
                Bin::Sub
            } else {
                Bin::Add
            };
            let next_val = self.bin(loop_blk, bin_op, cur_phi, delta);
            let observed = self.cmpxchg(loop_blk, ptr, cur_phi, next_val);
            let ok = self.cmp(loop_blk, pred::EQ, observed, cur_phi);
            self.set_phi(cur_phi, vec![(initial, pre_blk), (observed, loop_blk)]);
            self.terminate(loop_blk, Term::CondBr(ok, post_blk, loop_blk));

            // `post_blk`: original tail + original terminator; remap successor Phis `pre_blk -> post_blk`.
            self.blocks[post_blk].body = tail_body;
            self.blocks[post_blk].term = orig_term;
            let mut remapped = [usize::MAX; 2];
            let mut n_rem = 0usize;
            for &succ in successors(orig_term).iter() {
                if remapped[..n_rem].contains(&succ) {
                    continue;
                }
                remapped[n_rem] = succ;
                n_rem += 1;
                let sphis = self.blocks[succ].phis.clone();
                for pid in sphis {
                    if let Op::Phi(edges) = &mut self.insts[pid as usize].op {
                        for (_, from) in edges.iter_mut() {
                            if *from == pre_blk {
                                *from = post_blk;
                            }
                        }
                    }
                }
            }

            let mut repl = vec![None; self.insts.len()];
            repl[atomic_id as usize] = Some(cur_phi);
            self.apply_replacements(&repl);
            any_changed = true;
        }
        any_changed
    }

    // =========================================================================
    // GUARD 3 (`helpers`): Pixel-Shader WaveReadLaneFirst Helper-Lane Escape
    // =========================================================================

    /// Guards pixel-shader `waveReadLaneFirst` waterfall loops with `isHelperLane.i1`
    /// (`select(isHelperLane(), lane_key, first_key)`) whenever loop outputs do not feed
    /// any quad-read or implicit-LOD derivative consumer.
    pub(crate) fn dg_helpers(&mut self) -> bool {
        if !self.opt_is_pixel || self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let cfg = self.forward_cfg();
        if cfg.rpo.is_empty() {
            return false;
        }
        let nb = self.blocks.len();
        let n = self.insts.len();

        // Find all natural loops (header -> member blocks).
        let mut loop_sets: Vec<(usize, Vec<bool>)> = Vec::new();
        for &latch in &cfg.rpo {
            for &hdr in successors(self.blocks[latch].term).iter() {
                if cfg.dominates(hdr, latch) {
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
                    if let Some((_, existing)) = loop_sets.iter_mut().find(|(h, _)| *h == hdr) {
                        for (e, m) in existing.iter_mut().zip(members) {
                            *e |= m;
                        }
                    } else {
                        loop_sets.push((hdr, members));
                    }
                }
            }
        }
        if loop_sets.is_empty() {
            return false;
        }

        // Build forward def -> users adjacency to detect quad-read/derivative consumers.
        let mut users: Vec<Vec<u32>> = vec![Vec::new(); n];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        users[src as usize].push(id);
                    }
                });
            }
        }

        let reaches_quad_read = |seeds: &[u32]| -> bool {
            let mut visited = vec![false; n];
            let mut work: Vec<u32> = Vec::new();
            for &s in seeds {
                if !visited[s as usize] {
                    visited[s as usize] = true;
                    work.push(s);
                }
            }
            while let Some(cur) = work.pop() {
                if let Op::Call(fid, _) = self.insts[cur as usize].op
                    && is_quad_or_implicit_deriv_call(&self.funcs[fid as usize].name)
                {
                    return true;
                }
                for &u in &users[cur as usize] {
                    if !visited[u as usize] {
                        visited[u as usize] = true;
                        work.push(u);
                    }
                }
            }
            false
        };

        // Check if `id` is already directly guarded by `Select(isHelperLane, key, id)`.
        let already_helper_guarded = |m: &Module, first_id: u32, key: V| -> bool {
            users[first_id as usize].iter().any(|&uid| {
                if let Op::Select(V::Inst(cid), t, f) = m.insts[uid as usize].op
                    && t == key
                    && f == V::Inst(first_id)
                    && let Op::Call(cf, cargs) = &m.insts[cid as usize].op
                {
                    m.funcs[*cf as usize].name == "dx.op.isHelperLane.i1"
                        && cargs
                            .first()
                            .and_then(|&a| m.int_k(a))
                            .is_some_and(|(_, code)| code == 221)
                } else {
                    false
                }
            })
        };

        let mut targets: Vec<(usize, u32, V)> = Vec::new();
        for (_, members) in &loop_sets {
            let mut loop_insts: Vec<u32> = Vec::new();
            let mut loop_rfls: Vec<(usize, u32, V)> = Vec::new();
            for (bi, &in_l) in members.iter().enumerate() {
                if !in_l {
                    continue;
                }
                loop_insts.extend(&self.blocks[bi].phis);
                loop_insts.extend(&self.blocks[bi].body);
                for &id in &self.blocks[bi].body {
                    if let Op::Call(fid, args) = &self.insts[id as usize].op
                        && self.funcs[*fid as usize]
                            .name
                            .starts_with("dx.op.waveReadLaneFirst.")
                        && args.len() == 2
                        && self.int_k(args[0]).is_some_and(|(_, c)| c == 118)
                    {
                        loop_rfls.push((bi, id, args[1]));
                    }
                }
            }
            if loop_rfls.is_empty() {
                continue;
            }
            // Check whether loop compares `key` against `first` (waterfall pattern).
            let mut has_waterfall_cmp = false;
            for &(bi, rfl_id, key) in &loop_rfls {
                let cmp_matches = loop_insts.iter().any(|&cid| {
                    matches!(
                        self.insts[cid as usize].op,
                        Op::Cmp(pred::EQ | pred::NE | pred::OEQ | pred::UNE, a, b)
                            if (a == V::Inst(rfl_id) && b == key)
                                || (b == V::Inst(rfl_id) && a == key)
                    )
                });
                if cmp_matches && !already_helper_guarded(self, rfl_id, key) {
                    has_waterfall_cmp = true;
                    // Verify loop output is NOT quad-read / used by implicit derivatives!
                    if !reaches_quad_read(&loop_insts)
                        && !targets.iter().any(|&(_, tid, _)| tid == rfl_id)
                    {
                        targets.push((bi, rfl_id, key));
                    }
                }
            }
            let _ = has_waterfall_cmp;
        }

        if targets.is_empty() {
            return false;
        }

        let i1_ty = self.int(1);
        let helper_fn = self.declare_dx_op("isHelperLane.i1", Attr::ReadOnly, i1_ty, &[]);
        let op221 = self.i32(221);
        let mut insert_after: Vec<(usize, u32, [u32; 2])> = Vec::new();
        let mut rewrites: FastMap<u32, V> = FastMap::default();

        for (bi, rfl_id, key) in targets {
            let rfl_ty = self.insts[rfl_id as usize].ty;
            let helper_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: i1_ty,
                op: Op::Call(helper_fn, vec![op221]),
            });
            let sel_id = self.insts.len() as u32;
            self.insts.push(Inst {
                ty: rfl_ty,
                op: Op::Select(V::Inst(helper_id), key, V::Inst(rfl_id)),
            });
            insert_after.push((bi, rfl_id, [helper_id, sel_id]));
            rewrites.insert(rfl_id, V::Inst(sel_id));
        }

        // Rewrite all uses of `rfl_id` (EXCEPT inside its own newly created `sel_id`)!
        let new_sel_ids: Vec<u32> = insert_after.iter().map(|&(_, _, [_, s])| s).collect();
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term
                && let V::Inst(cid) = c
                && let Some(&nv) = rewrites.get(&cid)
            {
                blk.term = Some(Term::CondBr(nv, t, f));
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                if new_sel_ids.contains(&id) {
                    continue;
                }
                rewrite_operands(&mut self.insts[id as usize].op, |v| match v {
                    V::Inst(src) => rewrites.get(&src).copied().unwrap_or(v),
                    _ => v,
                });
            }
        }

        // Splice `[helper_id, sel_id]` immediately AFTER `rfl_id`.
        let mut by_blk: FastMap<usize, Vec<(u32, [u32; 2])>> = FastMap::default();
        for (bi, anchor, pair) in insert_after {
            by_blk.entry(bi).or_default().push((anchor, pair));
        }
        for (bi, items) in by_blk {
            let old = std::mem::take(&mut self.blocks[bi].body);
            let mut next = Vec::with_capacity(old.len() + items.len() * 2);
            for inst_id in old {
                next.push(inst_id);
                for &(anchor, [h_id, s_id]) in &items {
                    if anchor == inst_id {
                        next.push(h_id);
                        next.push(s_id);
                    }
                }
            }
            self.blocks[bi].body = next;
        }
        true
    }

    // =========================================================================
    // GUARD 4 (`meets`): Uniform Group Barrier Hoisting & Early-Return Sinking
    // =========================================================================

    /// Moves `dx.op.barrier` (`mode & 1 != 0`) out of divergent diamond arms and
    /// eliminates divergent early-returns preceding threadgroup barriers so every
    /// active lane reaches group sync barriers cleanly.
    pub(crate) fn dg_meets(&mut self) -> bool {
        if self.opt_is_pixel || self.blocks.len() < 2 {
            return false;
        }
        let mut changed = false;
        changed |= self.dg_meets_diamond_barriers();
        changed |= self.dg_meets_early_returns();
        changed
    }

    fn dg_meets_diamond_barriers(&mut self) -> bool {
        let cfg = self.forward_cfg();
        if cfg.rpo.is_empty() {
            return false;
        }
        let effects = self.effects();
        let mut any_changed = false;

        for &head in &cfg.rpo {
            let Some(Term::CondBr(_, raw_t, raw_f)) = self.blocks[head].term else {
                continue;
            };
            if raw_t == raw_f || raw_t == head || raw_f == head {
                continue;
            }
            // Identify 2-sided `(t, f) -> merge` or 1-sided `(t, merge)` / `(merge, f)`.
            let (t_opt, f_opt, merge) = match (self.blocks[raw_t].term, self.blocks[raw_f].term) {
                (Some(Term::Br(mt)), Some(Term::Br(mf)))
                    if mt == mf && cfg.preds[raw_t] == [head] && cfg.preds[raw_f] == [head] =>
                {
                    (Some(raw_t), Some(raw_f), mt)
                }
                (Some(Term::Br(mt)), _) if mt == raw_f && cfg.preds[raw_t] == [head] => {
                    (Some(raw_t), None, raw_f)
                }
                (_, Some(Term::Br(mf))) if mf == raw_t && cfg.preds[raw_f] == [head] => {
                    (None, Some(raw_f), raw_t)
                }
                _ => continue,
            };
            // Sinking into `merge` is ONLY sound if `merge` has strictly the 2 incoming
            // diamond edges (never an extra predecessor or a loop backedge!).
            let expected_a = t_opt.unwrap_or(head);
            let expected_b = f_opt.unwrap_or(head);
            let can_sink_to_merge = merge != head
                && cfg.preds[merge].len() == 2
                && cfg.preds[merge].contains(&expected_a)
                && cfg.preds[merge].contains(&expected_b);

            let find_bar =
                |m: &Module, b: usize| -> Option<(usize, u32, u32)> {
                    m.blocks[b].body.iter().enumerate().find_map(|(pos, &id)| {
                        is_group_sync_barrier(m, id).map(|mode| (pos, id, mode))
                    })
                };

            let bt = t_opt.and_then(|b| find_bar(self, b).map(|x| (b, x)));
            let bf = f_opt.and_then(|b| find_bar(self, b).map(|x| (b, x)));

            match (bt, bf) {
                // Both arms have an identical-mode barrier: hoist to `head` or sink to `merge`.
                (Some((tb, (tpos, tid, tmode))), Some((fb, (fpos, fid, fmode))))
                    if tmode == fmode =>
                {
                    // Check `.0` (BOTH reads AND writes) so hoisting never violates WAR
                    // (`load LDS; barrier; store LDS`) and sinking never moves loads across barrier.
                    let no_mem_before = !self.blocks[tb].body[..tpos]
                        .iter()
                        .any(|&x| inst_touches_mem_or_sync(self, x, &effects).0)
                        && !self.blocks[fb].body[..fpos]
                            .iter()
                            .any(|&x| inst_touches_mem_or_sync(self, x, &effects).0);
                    let no_mem_after = can_sink_to_merge
                        && !self.blocks[tb].body[tpos + 1..]
                            .iter()
                            .any(|&x| inst_touches_mem_or_sync(self, x, &effects).0)
                        && !self.blocks[fb].body[fpos + 1..]
                            .iter()
                            .any(|&x| inst_touches_mem_or_sync(self, x, &effects).0);
                    if no_mem_before {
                        self.blocks[tb].body.remove(tpos);
                        self.blocks[fb].body.remove(fpos);
                        self.blocks[head].body.push(tid);
                        let _ = fid;
                        any_changed = true;
                    } else if no_mem_after {
                        self.blocks[tb].body.remove(tpos);
                        self.blocks[fb].body.remove(fpos);
                        self.blocks[merge].body.insert(0, tid);
                        let _ = fid;
                        any_changed = true;
                    }
                }
                // Divergent single-arm barrier: sink to `merge` if safe, else hoist to `head`!
                (Some((ab, (apos, aid, _))), None) | (None, Some((ab, (apos, aid, _)))) => {
                    let no_mem_after = can_sink_to_merge
                        && !self.blocks[ab].body[apos + 1..]
                            .iter()
                            .any(|&x| inst_touches_mem_or_sync(self, x, &effects).0);
                    let no_mem_before = !self.blocks[ab].body[..apos]
                        .iter()
                        .any(|&x| inst_touches_mem_or_sync(self, x, &effects).0);
                    if no_mem_after {
                        self.blocks[ab].body.remove(apos);
                        self.blocks[merge].body.insert(0, aid);
                        any_changed = true;
                    } else if no_mem_before {
                        self.blocks[ab].body.remove(apos);
                        self.blocks[head].body.push(aid);
                        any_changed = true;
                    }
                }
                _ => {}
            }
        }
        any_changed
    }

    /// Eliminates early-return divergence before a group barrier (`head: CondBr(cond, ret_blk, main_blk)`
    /// where `ret_blk` is an empty `Ret` block and `main_blk` executes a group barrier):
    /// routes ALL lanes into `main_blk` while guarding side effects in `main_blk` with `!cond`
    /// so every thread reaches the group barrier cleanly.
    fn dg_meets_early_returns(&mut self) -> bool {
        let cfg = self.forward_cfg();
        if cfg.rpo.is_empty() {
            return false;
        }
        let effects = self.effects();
        let mut any_changed = false;

        for &head in &cfg.rpo {
            let Some(Term::CondBr(cond, bt, bf)) = self.blocks[head].term else {
                continue;
            };
            if bt == bf {
                continue;
            }
            let is_empty_ret = |m: &Module, b: usize| -> bool {
                matches!(m.blocks[b].term, Some(Term::Ret))
                    && m.blocks[b].phis.is_empty()
                    && m.blocks[b].body.is_empty()
                    && cfg.preds[b] == [head]
            };
            let (ret_blk, main_blk, alive_cond) =
                if is_empty_ret(self, bt) && cfg.preds[bf] == [head] {
                    let k_true = self.bool(true);
                    let not_c = self.bin(head, Bin::Xor, cond, k_true);
                    (bt, bf, not_c)
                } else if is_empty_ret(self, bf) && cfg.preds[bt] == [head] {
                    (bf, bt, cond)
                } else {
                    continue;
                };

            // Check whether `main_blk` (single linear block ending in `Ret`) contains a group barrier.
            if !matches!(self.blocks[main_blk].term, Some(Term::Ret))
                || !self.blocks[main_blk].phis.is_empty()
            {
                continue;
            }
            // Collect ALL group sync barriers in `main_blk` so multi-barrier early-return
            // paths uniformize EVERY barrier cleanly without leaving any barrier divergent!
            let orig_body = self.blocks[main_blk].body.clone();
            let bar_positions: Vec<usize> = orig_body
                .iter()
                .enumerate()
                .filter_map(|(idx, &id)| is_group_sync_barrier(self, id).map(|_| idx))
                .collect();
            if bar_positions.is_empty() {
                continue;
            }

            // Guard ANY segment containing memory reads OR writes OR trapping integer divisions
            // under `alive_cond` so out-of-bounds dead lanes never read/write/trap OOB!
            let needs_alive_guard = |m: &Module, id: u32| -> bool {
                let (touches_mem, writes_mem) = inst_touches_mem_or_sync(m, id, &effects);
                touches_mem
                    || writes_mem
                    || matches!(
                        m.insts[id as usize].op,
                        Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..)
                    )
            };

            // Partition `orig_body` into `k = bar_positions.len()` barriers and `k + 1` segments:
            //   seg[0], bar[0], seg[1], bar[1], ..., bar[k-1], seg[k]
            let mut segments: Vec<Vec<u32>> = Vec::with_capacity(bar_positions.len() + 1);
            let mut prev = 0usize;
            for &bpos in &bar_positions {
                segments.push(orig_body[prev..bpos].to_vec());
                prev = bpos + 1;
            }
            segments.push(orig_body[prev..].to_vec());

            let exit_blk = ret_blk; // reuse empty Ret block as shared exit!
            let mut cur_blk = head;
            let mut live_remap: FastMap<u32, V> = FastMap::default();

            for (seg_idx, mut seg) in segments.into_iter().enumerate() {
                // Rewrite any operands referencing values bridged from earlier guarded segments.
                if !live_remap.is_empty() {
                    for &pid in &seg {
                        rewrite_operands(&mut self.insts[pid as usize].op, |v| match v {
                            V::Inst(src) => live_remap.get(&src).copied().unwrap_or(v),
                            _ => v,
                        });
                    }
                }
                let is_last_seg = seg_idx == bar_positions.len();
                let next_join = if is_last_seg {
                    exit_blk
                } else {
                    self.new_block()
                };

                let seg_needs_guard = seg.iter().any(|&id| needs_alive_guard(self, id));
                if seg.is_empty() {
                    self.blocks[cur_blk].term = Some(Term::Br(next_join));
                } else if !seg_needs_guard {
                    self.blocks[cur_blk].body.append(&mut seg);
                    self.blocks[cur_blk].term = Some(Term::Br(next_join));
                } else {
                    let work_blk = self.new_block();
                    self.blocks[cur_blk].term = Some(Term::CondBr(alive_cond, work_blk, next_join));
                    let seg_defs = seg.clone();
                    self.blocks[work_blk].body = seg;
                    self.blocks[work_blk].term = Some(Term::Br(next_join));

                    // Bridge any values defined in `work_blk` and consumed in later segments via Phi.
                    if !is_last_seg {
                        let later_start = bar_positions[seg_idx] + 1;
                        let later_ops = &orig_body[later_start..];
                        let mut live_out: Vec<u32> = Vec::new();
                        for &lid in later_ops {
                            for_each_operand(&self.insts[lid as usize].op, |v| {
                                if let V::Inst(src) = v
                                    && seg_defs.contains(&src)
                                    && !live_out.contains(&src)
                                {
                                    live_out.push(src);
                                }
                            });
                        }
                        for src in live_out {
                            let ty = self.insts[src as usize].ty;
                            let u = self.undef(ty);
                            let phi = self.phi(next_join, ty);
                            self.set_phi(phi, vec![(V::Inst(src), work_blk), (u, cur_blk)]);
                            live_remap.insert(src, phi);
                        }
                    }
                }

                if !is_last_seg {
                    let bar_id = orig_body[bar_positions[seg_idx]];
                    self.blocks[next_join].body.push(bar_id);
                    cur_blk = next_join;
                }
            }

            // Retire old `main_blk`.
            self.blocks[main_blk].body.clear();
            self.blocks[main_blk].term = None;
            any_changed = true;
            break; // CFG mutated; one early-return uniformization per pass.
        }
        any_changed
    }

    // =========================================================================
    // GUARD 6 (`reciprocals`): 1-ULP FMA Reciprocal Refinement Before Round/Cast
    // =========================================================================

    /// Eliminates 1-ULP reciprocal drift in `num * (1.0 / d)` feeding `ceil` (28),
    /// `floor` (27), `trunc` (29), `round_ne` (26), or `FpToUi`/`FpToSi` integer casts,
    /// skipping bare `fdiv(1.0, d)` (already a division), exact power-of-2 denominators,
    /// and mesh vertex stages:
    /// - When `arcp` (`fast_math & 0x10`) is OFF or feeding an integer cast, replaces
    /// - When `arcp` is OFF (strict IEEE, e.g. AMD), replaces `num * (1.0 / d)`
    ///   directly with a single strict IEEE `fdiv(num, d)` (`<= 0` op delta!).
    /// - When `arcp` is ON (e.g. NVIDIA), emits a 1-ULP FMA Newton-Raphson quotient
    ///   refinement before BOTH `Round_*` (`ceil`/`floor`/`trunc`/`round_ne`) and
    ///   `FpToUi`/`FpToSi` casts (because `fdiv arcp` can still lower back to `MUFU.RCP`).
    pub(crate) fn dg_reciprocals(&mut self) -> bool {
        let n = self.insts.len();
        if n == 0 || self.opt_is_mesh {
            return false;
        }
        let reached = self.reached();
        let f32_ty = self.float();

        let is_exact_pow2 = |m: &Module, v: V| -> bool {
            m.float_k(v)
                .is_some_and(|f| f.is_finite() && f != 0.0 && (f.to_bits() & 0x007F_FFFF) == 0)
        };

        let match_rcp = |m: &Module, v: V| -> Option<V> {
            let V::Inst(rid) = v else { return None };
            match m.insts[rid as usize].op {
                Op::Bin(Bin::SDiv, num, denom)
                    if m.types[m.insts[rid as usize].ty.0 as usize] == TypeDef::Float
                        && m.float_k(num) == Some(1.0)
                        && !is_exact_pow2(m, denom) =>
                {
                    Some(denom)
                }
                _ => None,
            }
        };

        struct QuotientSite {
            blk: usize,
            consumer_id: u32,
            q: V,
            num: V,
            rcp: V,
            d: V,
        }

        let mut work: Vec<QuotientSite> = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                let src_v = match &self.insts[id as usize].op {
                    Op::Cast(Cast::FpToUi | Cast::FpToSi, src)
                        if self.types[self.type_of(*src).0 as usize] == TypeDef::Float =>
                    {
                        *src
                    }
                    Op::Call(fid, args)
                        if self.funcs[*fid as usize].name == "dx.op.unary.f32"
                            && args.len() == 2
                            && self
                                .int_k(args[0])
                                .is_some_and(|(_, c)| matches!(c, 26..=29)) =>
                    {
                        args[1]
                    }
                    _ => continue,
                };
                // Never re-refine a bare `fdiv(1.0, d)` directly feeding round/cast;
                // only refine multiplied quotients `num * (1.0 / d)` that lose 1 ULP!
                if let V::Inst(mid) = src_v
                    && let Op::Bin(Bin::Mul, a, b) = self.insts[mid as usize].op
                    && self.types[self.insts[mid as usize].ty.0 as usize] == TypeDef::Float
                {
                    if let Some(d) = match_rcp(self, b) {
                        work.push(QuotientSite {
                            blk: bi,
                            consumer_id: id,
                            q: src_v,
                            num: a,
                            rcp: b,
                            d,
                        });
                    } else if let Some(d) = match_rcp(self, a) {
                        work.push(QuotientSite {
                            blk: bi,
                            consumer_id: id,
                            q: src_v,
                            num: b,
                            rcp: a,
                            d,
                        });
                    }
                }
            }
        }

        if work.is_empty() {
            return false;
        }

        let arcp_active = (self.fast_math & 0x10) != 0;
        let fmad_fn = arcp_active.then(|| {
            self.declare_dx_op(
                "tertiary.f32",
                Attr::ReadNone,
                f32_ty,
                &[f32_ty, f32_ty, f32_ty],
            )
        });
        let op46 = self.i32(46);
        let zero_f = self.f32(0.0f32.to_bits());
        let mut inserts: Vec<(usize, u32, u32)> = Vec::new();
        let mut any_fdiv_replaced = false;

        for site in work {
            let refined = if !arcp_active {
                // Strict IEEE (`arcp` OFF, e.g. AMD): direct `fdiv(num, d)` carries `flags = 0`,
                // avoids the 7-op FMA sequence completely, and lets DCE reclaim `Mul`/`1.0 / d`!
                let div_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: f32_ty,
                    op: Op::Bin(Bin::SDiv, site.num, site.d),
                });
                inserts.push((site.blk, site.consumer_id, div_id));
                any_fdiv_replaced = true;
                V::Inst(div_id)
            } else {
                // `arcp` ON (NVIDIA): 1-ULP Newton-Raphson FMA refinement before both
                // `ceil`/`floor`/`trunc`/`round_ne` and `FpToUi`/`FpToSi` casts!
                let fmad = fmad_fn.expect("fmad declared when arcp_active");
                let neg_d_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: f32_ty,
                    op: Op::Bin(Bin::Sub, zero_f, site.d),
                });
                inserts.push((site.blk, site.consumer_id, neg_d_id));

                let rem_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: f32_ty,
                    op: Op::Call(fmad, vec![op46, V::Inst(neg_d_id), site.q, site.num]),
                });
                inserts.push((site.blk, site.consumer_id, rem_id));

                let qref_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: f32_ty,
                    op: Op::Call(fmad, vec![op46, V::Inst(rem_id), site.rcp, site.q]),
                });
                inserts.push((site.blk, site.consumer_id, qref_id));

                let is_fin = emit_int_is_finite(
                    self,
                    site.blk,
                    site.consumer_id,
                    V::Inst(qref_id),
                    &mut inserts,
                );
                let safe_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: f32_ty,
                    op: Op::Select(is_fin, V::Inst(qref_id), site.q),
                });
                inserts.push((site.blk, site.consumer_id, safe_id));
                V::Inst(safe_id)
            };

            match &mut self.insts[site.consumer_id as usize].op {
                Op::Cast(_, src_slot) => *src_slot = refined,
                Op::Call(_, args) if args.len() == 2 => args[1] = refined,
                _ => {}
            }
        }

        self.c6_splice_before(inserts);
        if any_fdiv_replaced {
            let reached_after = self.reached();
            self.drop_dead(&reached_after);
        }
        true
    }
}

// =============================================================================
// GUARD 5 (`points`): +1/512 Texel UV Offset on Exact Integer-Step Point Reads
// =============================================================================

/// Checks whether a float coordinate `uv` derives from an exact integer-step texel
/// computation `itof(i) * inv_dim`, `(itof(i) + 0.5) * inv_dim`, `fma(itof(i), inv_dim, off)`,
/// or `(itof(i) [+ 0.5]) / dim`, returning the `inv_dim` or `dim` scale factor.
enum PointStepUv {
    /// `uv` was scaled by `inv_dim` (`uv_out = fma(inv_dim, 1/512, uv)`).
    InvDim(V),
    /// `uv` was divided by `dim` (`uv_out = uv + (1/512) / dim`).
    DivDim(V),
}

fn is_itof_or_shifted_itof(m: &Module, v: V, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    let V::Inst(id) = v else { return false };
    match m.insts[id as usize].op {
        Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => true,
        Op::Bin(Bin::Add | Bin::Sub, a, b) => {
            (m.float_k(b).is_some() && is_itof_or_shifted_itof(m, a, depth - 1))
                || (m.float_k(a).is_some() && is_itof_or_shifted_itof(m, b, depth - 1))
        }
        Op::Call(fid, ref args)
            if m.funcs[fid as usize].name == "dx.op.unary.f32"
                && args.len() == 2
                && m.int_k(args[0]).is_some_and(|(_, c)| matches!(c, 26..=29)) =>
        {
            true
        }
        _ => false,
    }
}

fn match_point_step_uv(m: &Module, uv: V) -> Option<PointStepUv> {
    let V::Inst(id) = uv else { return None };
    match &m.insts[id as usize].op {
        Op::Bin(Bin::Mul, a, b) => {
            if is_itof_or_shifted_itof(m, *a, 3) {
                Some(PointStepUv::InvDim(*b))
            } else if is_itof_or_shifted_itof(m, *b, 3) {
                Some(PointStepUv::InvDim(*a))
            } else {
                None
            }
        }
        Op::Bin(Bin::SDiv, num, dim) if is_itof_or_shifted_itof(m, *num, 3) => {
            Some(PointStepUv::DivDim(*dim))
        }
        Op::Call(fid, args)
            if m.funcs[*fid as usize].name == "dx.op.tertiary.f32"
                && args.len() == 4
                && m.int_k(args[0]).is_some_and(|(_, c)| c == 46) =>
        {
            if is_itof_or_shifted_itof(m, args[1], 3) {
                Some(PointStepUv::InvDim(args[2]))
            } else if is_itof_or_shifted_itof(m, args[2], 3) {
                Some(PointStepUv::InvDim(args[1]))
            } else {
                None
            }
        }
        Op::Bin(Bin::Add, a, b) => {
            match_point_step_uv(m, *a).or_else(|| match_point_step_uv(m, *b))
        }
        _ => None,
    }
}

impl Shader {
    /// Applies `+1/512` texel UV offset to exact integer-step point-sampler reads
    /// (`DG_POINTS`) to eliminate 1-texel shadow/depth pyramid truncation drift on
    /// non-power-of-two resolutions.
    pub(crate) fn dg_points(&mut self) -> bool {
        if self.static_sampler_descs.is_empty() || self.m.insts.is_empty() {
            return false;
        }
        let reached = self.m.reached();
        let f32_ty = self.t.f32;
        let mut work: Vec<(usize, u32, usize, PointStepUv)> = Vec::new();

        for (bi, blk) in self.m.blocks.iter().enumerate() {
            if !reached[bi] {
                continue;
            }
            for &id in &blk.body {
                let Op::Call(fid, args) = &self.m.insts[id as usize].op else {
                    continue;
                };
                let name = self.m.funcs[*fid as usize].name.as_str();
                if !matches!(
                    name,
                    "dx.op.sampleLevel.f32"
                        | "dx.op.sample.f32"
                        | "dx.op.sampleBias.f32"
                        | "dx.op.sampleGrad.f32"
                ) || args.len() < 5
                {
                    continue;
                }
                let Some(slot) = resolve_static_sampler_slot(&self.m, args[2]) else {
                    continue;
                };
                let Some(&desc) = self.static_sampler_descs.get(slot as usize) else {
                    continue;
                };
                // Strictly non-comparison, non-reduction, point-filtered (`MIN_MAG_POINT`).
                // D3D12_FILTER linear bits: mag=0x04, min=0x10, aniso=0x40, cmp=0x80, red=0x100/0x180.
                let is_point = (desc.filter & 0x1D4) == 0;
                if !is_point {
                    continue;
                }
                for coord_idx in [3usize, 4usize] {
                    if let Some(step) = match_point_step_uv(&self.m, args[coord_idx]) {
                        work.push((bi, id, coord_idx, step));
                    }
                }
            }
        }

        if work.is_empty() {
            return false;
        }

        let fmad_fn = self.m.declare_dx_op(
            "tertiary.f32",
            Attr::ReadNone,
            f32_ty,
            &[f32_ty, f32_ty, f32_ty],
        );
        let op46 = self.m.i32(46);
        let eps = self.m.f32(POINT_TEXEL_OFFSET.to_bits());
        let mut inserts: Vec<(usize, u32, u32)> = Vec::new();

        for (bi, sample_id, coord_idx, step) in work {
            let cur_uv = match &self.m.insts[sample_id as usize].op {
                Op::Call(_, args) => args[coord_idx],
                _ => continue,
            };
            let biased = match step {
                PointStepUv::InvDim(inv_dim) => {
                    let fid = self.m.insts.len() as u32;
                    self.m.insts.push(Inst {
                        ty: f32_ty,
                        op: Op::Call(fmad_fn, vec![op46, inv_dim, eps, cur_uv]),
                    });
                    inserts.push((bi, sample_id, fid));
                    V::Inst(fid)
                }
                PointStepUv::DivDim(dim) => {
                    let div_id = self.m.insts.len() as u32;
                    self.m.insts.push(Inst {
                        ty: f32_ty,
                        op: Op::Bin(Bin::SDiv, eps, dim),
                    });
                    inserts.push((bi, sample_id, div_id));
                    let add_id = self.m.insts.len() as u32;
                    self.m.insts.push(Inst {
                        ty: f32_ty,
                        op: Op::Bin(Bin::Add, cur_uv, V::Inst(div_id)),
                    });
                    inserts.push((bi, sample_id, add_id));
                    V::Inst(add_id)
                }
            };
            if let Op::Call(_, args) = &mut self.m.insts[sample_id as usize].op {
                args[coord_idx] = biased;
            }
        }

        self.m.c6_splice_before(inserts);
        true
    }

    /// Runs all enabled post-optimization NVIDIA / cross-vendor driver correctness guards
    /// in safe canonical order: `meets` -> `adds` -> `helpers` -> `points` -> `reciprocals` -> `numbers`.
    pub(crate) fn apply_driver_guards(&mut self) -> bool {
        let mask = self.m.opt_driver_guards;
        if mask == 0 {
            return false;
        }
        let mut changed = false;
        if mask & DG_MEETS != 0 {
            changed |= self.m.dg_meets();
        }
        if mask & DG_ADDS != 0 {
            changed |= self.m.dg_adds();
        }
        if mask & DG_HELPERS != 0 {
            changed |= self.m.dg_helpers();
        }
        if mask & DG_POINTS != 0 {
            changed |= self.dg_points();
        }
        if mask & DG_RECIPROCALS != 0 {
            changed |= self.m.dg_reciprocals();
        }
        if mask & DG_NUMBERS != 0 {
            // Skip `SV_Depth` / `SV_DepthLessEqual` / `SV_DepthGreaterEqual` (kinds 17..=19).
            let depth_elems: Vec<u32> = self
                .outputs
                .iter()
                .enumerate()
                .filter(|(_, e)| matches!(e.kind, 17..=19))
                .map(|(idx, _)| idx as u32)
                .collect();
            changed |= self.m.dg_numbers(&depth_elems);
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Cast, pred};
    use crate::emit::container::SigElement;
    use crate::emit::sampler::StaticSampler;
    use crate::emit::shader::Shader;
    use crate::emit::validator::Validator;
    use crate::emit::{
        DG_ADDS, DG_ALL, DG_HELPERS, DG_MEETS, DG_NUMBERS, DG_POINTS, DG_RECIPROCALS,
        set_host_max_wave, set_host_nvidia, set_view_heap_limit, set_view_title_limit,
        with_c61_opt, with_driver_guards,
    };

    fn validate_dxil(mut dxil: Vec<u8>) {
        let path = Validator::default_path()
            .expect("DXIL validation requires the Windows SDK or PEGASUS_DXIL");
        let mut validator = Validator::load(Some(&path)).expect("cannot load DXIL validator");
        validator
            .validate(&mut dxil)
            .expect("dxil.dll validation failed");
    }

    fn validate_dual_host(build: impl Fn() -> Vec<u8>) {
        let _host_guard = crate::emit::EmitHostTestGuard::lock();
        for (is_nv, wave, null_slot, heap_size) in [
            (true, 32u32, 999_999u32, 1_000_000u32),
            (false, 64u32, 2_097_151u32, 2_097_152u32),
        ] {
            set_host_nvidia(is_nv);
            set_host_max_wave(wave);
            set_view_heap_limit(null_slot);
            set_view_title_limit(heap_size - (131_072 + 262_144 + 2));
            validate_dxil(build());
        }
    }

    fn isolated_dg_shader(pixel: bool, dg_mask: u32) -> Shader {
        let mut sh = Shader::new(pixel);
        if !pixel {
            sh.threads = Some([64, 1, 1]);
        }
        sh.m.opt_p24_mask = 0;
        sh.m.opt_c4_mask = 0;
        sh.m.opt_c41_mask = 0;
        sh.m.opt_c5_mask = 0;
        sh.m.opt_c6_mask = 0;
        sh.m.opt_c61_mask = 0;
        sh.m.opt_driver_guards = dg_mask;
        sh.m.opt_tuning_mask = 0;
        sh.m.opt_corrections_mask = 0;
        sh
    }

    fn store_uav_i32(sh: &mut Shader, blk: usize, uav: V, off: V, val: V) {
        let undef = sh.m.undef(sh.t.i32);
        let m1 = sh.m.i8(1);
        let a4 = sh.m.i32(4);
        let void_ty = sh.t.void;
        sh.op(
            blk,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void_ty,
            140,
            &[uav, off, undef, val, undef, undef, undef, m1, a4],
        );
    }

    #[test]
    fn dg_numbers_guards_non_finite_fcmp_and_sanitizes_uav_store_skipping_finite_cbv() {
        // 1. Surgical default mode (`opt_dg_numbers_full = false`): guards explicit `UNO`/`ORD`
        //    NaN probes and sanitizes compute `textureStore.f32`, while NEVER bloating ordinary
        //    `ULT`/`OLT` lighting/geometry compares or finite CBV values!
        let build_surgical = |dg_mask: u32| -> (usize, Vec<u8>) {
            let mut sh = isolated_dg_shader(false, dg_mask);
            sh.m.opt_dg_numbers_full = false;
            let b0 = sh.entry;
            let cbv = sh.root_cbv_handle(0);
            let srv = sh.root_srv_handle(1);
            let tex_uav = sh.promoted_uav_handle(0, 2, 0x1409);
            let k0 = sh.m.i32(0);
            let k4 = sh.m.i32(4);
            let undef_i = sh.m.undef(sh.t.i32);
            let m15 = sh.m.i8(15);

            let cbuf_f_ty = sh.m.named_struct("dx.types.CBufRet.f32", vec![sh.t.f32; 4]);
            let c_row = sh.op(
                b0,
                "cbufferLoadLegacy.f32",
                Attr::ReadOnly,
                cbuf_f_ty,
                59,
                &[cbv, k0],
            );
            let c0 = sh.m.extract(b0, c_row, 0);
            let c1 = sh.m.extract(b0, c_row, 1);
            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, k0, undef_i, m15, k4],
            );
            let dyn_f = sh.m.extract(b0, ld, 0);
            // Ordinary `ULT` compare -> MUST NOT be bloated in surgical default mode!
            let ord_ult = sh.m.cmp(b0, pred::ULT, dyn_f, c0);
            // Explicit `UNO(dyn_f, dyn_f)` NaN probe -> MUST be guarded with integer bits!
            let uno_probe = sh.m.cmp(b0, pred::UNO, dyn_f, dyn_f);
            // Finite CBV `UNO(c0, c1)` -> provably NonNaN, skipped!
            let fin_uno = sh.m.cmp(b0, pred::UNO, c0, c1);
            let any_c = sh.m.bin(b0, Bin::Or, ord_ult, uno_probe);
            let any_c2 = sh.m.bin(b0, Bin::Or, any_c, fin_uno);
            let out_f = sh.m.select(b0, any_c2, dyn_f, c1);
            let void_ty = sh.t.void;
            // Compute persistent UAV `textureStore.f32` (opcode 67, mask = 15):
            // lane 0 (`out_f`) is not provably non-NaN -> sanitized; lanes 1..3 (`c0, c1, c0`)
            // are finite CBV loads -> skipped!
            sh.op(
                b0,
                "textureStore.f32",
                Attr::NoUnwind,
                void_ty,
                67,
                &[tex_uav, k0, k0, undef_i, out_f, c0, c1, c0, m15],
            );
            sh.m.terminate(b0, Term::Ret);

            let mut nan_checks = 0usize;
            if dg_mask & DG_NUMBERS != 0 {
                assert!(sh.apply_driver_guards());
                nan_checks = sh.m.blocks[0]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(sh.m.insts[id as usize].op, Op::Cmp(pred::IUGT, _, rhs)
                            if sh.m.int_k(rhs).is_some_and(|(_, k)| k == 0x7F80_0000))
                    })
                    .count();
            }
            sh.m.opt_driver_guards = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (nan_checks, dxil)
        };

        assert_eq!(build_surgical(0).0, 0);
        // Exactly 2 NaN checks: 1 for `uno_probe` + 1 for `out_f` textureStore; 0 for `ord_ult` or `fin_uno`!
        assert_eq!(build_surgical(DG_NUMBERS).0, 2);
        validate_dual_host(|| build_surgical(DG_NUMBERS).1);

        // 2. Opt-in full mode (`PEGASUS_DG_NUMBERS_FULL=1`): also guards `ULT` and `rawBufferStore.f32`!
        let build_full = |dg_mask: u32| -> (usize, Vec<u8>) {
            let mut sh = isolated_dg_shader(false, dg_mask);
            sh.m.opt_dg_numbers_full = true;
            let b0 = sh.entry;
            let cbv = sh.root_cbv_handle(0);
            let srv = sh.root_srv_handle(1);
            let uav = sh.root_uav_handle(2);
            let k0 = sh.m.i32(0);
            let k4 = sh.m.i32(4);
            let undef_i = sh.m.undef(sh.t.i32);
            let undef_f = sh.m.undef(sh.t.f32);
            let m15 = sh.m.i8(15);
            let m1 = sh.m.i8(1);

            let cbuf_f_ty = sh.m.named_struct("dx.types.CBufRet.f32", vec![sh.t.f32; 4]);
            let c_row = sh.op(
                b0,
                "cbufferLoadLegacy.f32",
                Attr::ReadOnly,
                cbuf_f_ty,
                59,
                &[cbv, k0],
            );
            let c0 = sh.m.extract(b0, c_row, 0);
            let c1 = sh.m.extract(b0, c_row, 1);
            let fin_cmp = sh.m.cmp(b0, pred::OLT, c0, c1);
            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, k0, undef_i, m15, k4],
            );
            let dyn_f = sh.m.extract(b0, ld, 0);
            let dyn_cmp = sh.m.cmp(b0, pred::ULT, dyn_f, c0);
            let both = sh.m.bin(b0, Bin::Or, fin_cmp, dyn_cmp);
            let out_f = sh.m.select(b0, both, dyn_f, c1);
            let void_ty = sh.t.void;
            sh.op(
                b0,
                "rawBufferStore.f32",
                Attr::NoUnwind,
                void_ty,
                140,
                &[uav, k0, undef_i, out_f, undef_f, undef_f, undef_f, m1, k4],
            );
            sh.m.terminate(b0, Term::Ret);

            let mut nan_checks = 0usize;
            if dg_mask & DG_NUMBERS != 0 {
                assert!(sh.apply_driver_guards());
                nan_checks = sh.m.blocks[0]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(sh.m.insts[id as usize].op, Op::Cmp(pred::IUGT, _, rhs)
                            if sh.m.int_k(rhs).is_some_and(|(_, k)| k == 0x7F80_0000))
                    })
                    .count();
            }
            sh.m.opt_driver_guards = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (nan_checks, dxil)
        };

        assert_eq!(build_full(DG_NUMBERS).0, 2);
        validate_dual_host(|| build_full(DG_NUMBERS).1);
    }

    #[test]
    fn dg_numbers_guards_negated_olt_only_in_full_mode_and_never_bloats_legacy_mul() {
        let build = |dg_mask: u32, full: bool| -> (usize, Vec<u8>) {
            let mut sh = isolated_dg_shader(false, dg_mask);
            sh.m.opt_dg_numbers_full = full;
            let b0 = sh.entry;
            let srv = sh.root_srv_handle(0);
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let k4 = sh.m.i32(4);
            let undef_i = sh.m.undef(sh.t.i32);
            let m15 = sh.m.i8(15);
            let z0 = sh.m.f32(0.0f32.to_bits());
            let k_true = sh.m.bool(true);

            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, k0, undef_i, m15, k4],
            );
            let a = sh.m.extract(b0, ld, 0);
            let b = sh.m.extract(b0, ld, 1);
            // Un-negated legacy-mul `OEQ(a, 0.0)` -> NEVER bloated!
            let eq0 = sh.m.cmp(b0, pred::OEQ, a, z0);
            // Negated `!(a < b)` -> guarded ONLY in opt-in `PEGASUS_DG_NUMBERS_FULL=1` mode!
            let lt = sh.m.cmp(b0, pred::OLT, a, b);
            let not_lt = sh.m.bin(b0, Bin::Xor, lt, k_true);
            let comb = sh.m.bin(b0, Bin::Or, eq0, not_lt);
            let res = sh.m.cast(b0, Cast::ZExt, comb, sh.t.i32);
            store_uav_i32(&mut sh, b0, uav, k0, res);
            sh.m.terminate(b0, Term::Ret);

            let mut nan_checks = 0usize;
            if dg_mask & DG_NUMBERS != 0 {
                let changed = sh.apply_driver_guards();
                assert_eq!(changed, full);
                nan_checks = sh.m.blocks[0]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(sh.m.insts[id as usize].op, Op::Cmp(pred::IUGT, _, rhs)
                            if sh.m.int_k(rhs).is_some_and(|(_, k)| k == 0x7F80_0000))
                    })
                    .count();
            }
            sh.m.opt_driver_guards = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (nan_checks, dxil)
        };

        // Surgical default: 0 NaN checks added on ordinary `OEQ`/`!(OLT)` compares.
        assert_eq!(build(DG_NUMBERS, false).0, 0);
        // Opt-in full mode: `a` and `b` from `!(a < b)` are checked (2 checks, NOT 3!).
        assert_eq!(build(DG_NUMBERS, true).0, 2);
        validate_dual_host(|| build(DG_NUMBERS, true).1);
    }

    #[test]
    fn dg_adds_lowers_negated_gsm_atomic_add_to_cas_loop_and_validates() {
        let build = |dg_mask: u32| -> (usize, usize, Vec<u8>) {
            let mut sh = isolated_dg_shader(false, dg_mask);
            sh.lds_dwords = 16;
            let b0 = sh.entry;
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
            let neg = sh.m.bin(b0, Bin::Sub, k0, tid);
            let lds = sh.lds();
            let ptr = sh.m.element(b0, lds, k0);
            let old = sh.m.atomic(b0, Rmw::Add, ptr, neg);
            store_uav_i32(&mut sh, b0, uav, k0, old);
            sh.m.terminate(b0, Term::Ret);

            if dg_mask & DG_ADDS != 0 {
                assert!(sh.apply_driver_guards());
            }
            let rmws =
                sh.m.blocks
                    .iter()
                    .flat_map(|b| &b.body)
                    .filter(|&&id| matches!(sh.m.insts[id as usize].op, Op::AtomicRmw(..)))
                    .count();
            let cas =
                sh.m.blocks
                    .iter()
                    .flat_map(|b| &b.body)
                    .filter(|&&id| matches!(sh.m.insts[id as usize].op, Op::CmpXchg(..)))
                    .count();
            sh.m.opt_driver_guards = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (rmws, cas, dxil)
        };

        assert_eq!((build(0).0, build(0).1), (1, 0));
        let (rmw_on, cas_on, _) = build(DG_ADDS);
        assert_eq!(rmw_on, 0, "negated GSM AtomicRmw(Add) must be replaced");
        assert_eq!(cas_on, 1, "replaced with 1 CmpXchg CAS retry loop");
        validate_dual_host(|| build(DG_ADDS).2);
    }

    #[test]
    fn dg_helpers_escapes_pixel_waterfall_loop_and_skips_quad_read_loop() {
        let build = |with_quad_read: bool, dg_mask: u32| -> (usize, Vec<u8>) {
            let mut sh = isolated_dg_shader(true, dg_mask);
            sh.outputs = vec![SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            }];
            let b0 = sh.entry;
            let b_loop = sh.m.new_block();
            let b_exit = sh.m.new_block();

            let srv = sh.root_srv_handle(0);
            let k0 = sh.m.i32(0);
            let k4 = sh.m.i32(4);
            let m1 = sh.m.i8(1);
            let undef = sh.m.undef(sh.t.i32);
            let res_i32 = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
            let ld = sh.op(
                b0,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_i32,
                139,
                &[srv, k0, undef, m1, k4],
            );
            let key = sh.m.extract(b0, ld, 0);
            sh.m.terminate(b0, Term::Br(b_loop));

            let acc = sh.m.phi(b_loop, sh.t.i32);
            let first = sh.op(
                b_loop,
                "waveReadLaneFirst.i32",
                Attr::NoUnwind,
                sh.t.i32,
                118,
                &[key],
            );
            let matched = sh.m.cmp(b_loop, pred::EQ, key, first);
            let next_acc = sh.m.bin(b_loop, Bin::Add, acc, first);
            sh.m.set_phi(acc, vec![(k0, b0), (next_acc, b_loop)]);
            sh.m.terminate(b_loop, Term::CondBr(matched, b_exit, b_loop));

            let final_v = if with_quad_read {
                sh.op(
                    b_exit,
                    "quadReadLaneAt.i32",
                    Attr::NoUnwind,
                    sh.t.i32,
                    122,
                    &[next_acc, k0],
                )
            } else {
                next_acc
            };
            let out_f = sh.m.cast(b_exit, Cast::UiToFp, final_v, sh.t.f32);
            let void_ty = sh.t.void;
            for col in 0..4u8 {
                let cv = sh.m.i8(col);
                sh.op(
                    b_exit,
                    "storeOutput.f32",
                    Attr::NoUnwind,
                    void_ty,
                    5,
                    &[k0, k0, cv, out_f],
                );
            }
            sh.m.terminate(b_exit, Term::Ret);
            sh.flags |= crate::emit::shader::flags::WAVE_OPS;

            let _ = sh.apply_driver_guards();
            let helpers =
                sh.m.blocks
                    .iter()
                    .flat_map(|b| &b.body)
                    .filter(|&&id| {
                        matches!(&sh.m.insts[id as usize].op, Op::Call(f, _)
                        if sh.m.funcs[*f as usize].name == "dx.op.isHelperLane.i1")
                    })
                    .count();
            sh.m.opt_driver_guards = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (helpers, dxil)
        };

        assert_eq!(build(false, 0).0, 0);
        assert_eq!(
            build(false, DG_HELPERS).0,
            1,
            "non-quad-read pixel waterfall loop must get isHelperLane escape"
        );
        assert_eq!(
            build(true, DG_HELPERS).0,
            0,
            "quad-read pixel waterfall loop MUST preserve helper-lane participation"
        );
        validate_dual_host(|| build(false, DG_HELPERS).1);
    }

    #[test]
    fn dg_meets_uniformizes_divergent_arm_and_early_return_group_barriers() {
        // Case 1: Divergent single-arm group barrier sinks into merge block.
        let mut sh = isolated_dg_shader(false, DG_MEETS);
        sh.lds_dwords = 64;
        let b0 = sh.entry;
        let b_t = sh.m.new_block();
        let b_m = sh.m.new_block();
        let uav = sh.root_uav_handle(1);
        let k0 = sh.m.i32(0);
        let k1 = sh.m.i32(1);
        let k9 = sh.m.i32(9);
        let tid = sh.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh.t.i32,
            96,
            &[],
        );
        let cond = sh.m.cmp(b0, pred::EQ, tid, k0);
        sh.m.terminate(b0, Term::CondBr(cond, b_t, b_m));

        let lds = sh.lds();
        let ptr = sh.m.element(b_t, lds, k0);
        sh.m.store(b_t, ptr, k1);
        let void_ty = sh.t.void;
        sh.op(b_t, "barrier", Attr::NoDuplicate, void_ty, 80, &[k9]);
        sh.m.terminate(b_t, Term::Br(b_m));

        let ptr_m = sh.m.element(b_m, lds, k0);
        let val = sh.m.load(b_m, ptr_m);
        store_uav_i32(&mut sh, b_m, uav, k0, val);
        sh.m.terminate(b_m, Term::Ret);

        assert!(sh.apply_driver_guards());
        let bar_in_t = sh.m.blocks[b_t]
            .body
            .iter()
            .any(|&id| is_group_sync_barrier(&sh.m, id).is_some());
        let bar_in_m = sh.m.blocks[b_m]
            .body
            .iter()
            .any(|&id| is_group_sync_barrier(&sh.m, id).is_some());
        assert!(!bar_in_t, "divergent arm barrier must be removed");
        assert!(bar_in_m, "barrier must sink to converged merge block");
        sh.m.opt_driver_guards = 0;
        validate_dxil(with_c61_opt(0, || with_driver_guards(0, || sh.finish())));

        // Case 2: Early-return before group barrier uniformized into shared post-barrier exit.
        let mut sh2 = isolated_dg_shader(false, DG_MEETS);
        sh2.lds_dwords = 64;
        let b0 = sh2.entry;
        let b_ret = sh2.m.new_block();
        let b_main = sh2.m.new_block();
        let uav = sh2.root_uav_handle(1);
        let k0 = sh2.m.i32(0);
        let k32 = sh2.m.i32(32);
        let k9 = sh2.m.i32(9);
        let tid = sh2.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh2.t.i32,
            96,
            &[],
        );
        let oob = sh2.m.cmp(b0, pred::IUGE, tid, k32);
        sh2.m.terminate(b0, Term::CondBr(oob, b_ret, b_main));
        sh2.m.terminate(b_ret, Term::Ret);

        let lds = sh2.lds();
        let ptr = sh2.m.element(b_main, lds, tid);
        sh2.m.store(b_main, ptr, tid);
        let void_ty = sh2.t.void;
        sh2.op(b_main, "barrier", Attr::NoDuplicate, void_ty, 80, &[k9]);
        let rptr = sh2.m.element(b_main, lds, k0);
        let rval = sh2.m.load(b_main, rptr);
        store_uav_i32(&mut sh2, b_main, uav, k0, rval);
        sh2.m.terminate(b_main, Term::Ret);

        assert!(sh2.apply_driver_guards());
        // `b0` must no longer branch directly to `b_ret` (Ret), so all lanes reach the barrier!
        assert!(
            !matches!(sh2.m.blocks[b0].term, Some(Term::CondBr(_, t, f)) if t == b_ret || f == b_ret),
            "early-return before barrier must be uniformized"
        );
        sh2.m.opt_driver_guards = 0;
        validate_dxil(with_c61_opt(0, || with_driver_guards(0, || sh2.finish())));
    }

    #[test]
    fn dg_meets_preserves_war_rejects_multi_pred_merge_and_guards_early_return_loads_and_multi_barriers()
     {
        // Case A: Multi-predecessor merge (3 preds) must NOT sink a divergent arm barrier into merge,
        // and LDS store before barrier blocks hoisting -> pass must leave CFG untouched (safe).
        let mut sh_mp = isolated_dg_shader(false, DG_MEETS);
        sh_mp.lds_dwords = 64;
        let b0 = sh_mp.entry;
        let b_mid = sh_mp.m.new_block();
        let b_t = sh_mp.m.new_block();
        let b_m = sh_mp.m.new_block();
        let k0 = sh_mp.m.i32(0);
        let k1 = sh_mp.m.i32(1);
        let k2 = sh_mp.m.i32(2);
        let k9 = sh_mp.m.i32(9);
        let tid = sh_mp.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh_mp.t.i32,
            96,
            &[],
        );
        let c_outer = sh_mp.m.cmp(b0, pred::EQ, tid, k2);
        sh_mp.m.terminate(b0, Term::CondBr(c_outer, b_m, b_mid));
        let c_inner = sh_mp.m.cmp(b_mid, pred::EQ, tid, k0);
        sh_mp.m.terminate(b_mid, Term::CondBr(c_inner, b_t, b_m));
        let lds = sh_mp.lds();
        let p = sh_mp.m.element(b_t, lds, k0);
        sh_mp.m.store(b_t, p, k1);
        let void_ty = sh_mp.t.void;
        sh_mp.op(b_t, "barrier", Attr::NoDuplicate, void_ty, 80, &[k9]);
        sh_mp.m.terminate(b_t, Term::Br(b_m));
        sh_mp.m.terminate(b_m, Term::Ret);
        assert!(
            !sh_mp.apply_driver_guards(),
            "must NOT sink divergent barrier into multi-pred merge when hoist is blocked"
        );

        // Case B: Symmetric diamond with LDS Load BEFORE barrier and LDS Store AFTER barrier
        // (WAR hazard `load; barrier; store`) -> MUST NOT hoist barrier above the load or sink below store!
        let mut sh_war = isolated_dg_shader(false, DG_MEETS);
        sh_war.lds_dwords = 64;
        let b0 = sh_war.entry;
        let b_t = sh_war.m.new_block();
        let b_f = sh_war.m.new_block();
        let b_m = sh_war.m.new_block();
        let k0 = sh_war.m.i32(0);
        let k1 = sh_war.m.i32(1);
        let k9 = sh_war.m.i32(9);
        let tid = sh_war.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh_war.t.i32,
            96,
            &[],
        );
        let cond = sh_war.m.cmp(b0, pred::EQ, tid, k0);
        sh_war.m.terminate(b0, Term::CondBr(cond, b_t, b_f));
        let lds = sh_war.lds();
        let void_ty = sh_war.t.void;
        for arm in [b_t, b_f] {
            let p = sh_war.m.element(arm, lds, k0);
            let old = sh_war.m.load(arm, p);
            sh_war.op(arm, "barrier", Attr::NoDuplicate, void_ty, 80, &[k9]);
            let next = sh_war.m.bin(arm, Bin::Add, old, k1);
            sh_war.m.store(arm, p, next);
            sh_war.m.terminate(arm, Term::Br(b_m));
        }
        sh_war.m.terminate(b_m, Term::Ret);
        assert!(
            !sh_war.apply_driver_guards(),
            "must NOT hoist barrier across LDS load (WAR hazard) or sink across LDS store"
        );

        // Case C: Early-return with an LDS Load BEFORE barrier 1 + LDS Store + barrier 2:
        // BOTH barriers must be uniformized AND the pre-barrier LDS load must be guarded under alive_cond!
        let mut sh_mb = isolated_dg_shader(false, DG_MEETS);
        sh_mb.lds_dwords = 64;
        let b0 = sh_mb.entry;
        let b_ret = sh_mb.m.new_block();
        let b_main = sh_mb.m.new_block();
        let uav = sh_mb.root_uav_handle(1);
        let k0 = sh_mb.m.i32(0);
        let k32 = sh_mb.m.i32(32);
        let k9 = sh_mb.m.i32(9);
        let tid = sh_mb.op(
            b0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            sh_mb.t.i32,
            96,
            &[],
        );
        let oob = sh_mb.m.cmp(b0, pred::IUGE, tid, k32);
        sh_mb.m.terminate(b0, Term::CondBr(oob, b_ret, b_main));
        sh_mb.m.terminate(b_ret, Term::Ret);

        let lds = sh_mb.lds();
        let void_ty = sh_mb.t.void;
        // Pre-barrier LDS load (must be guarded by alive_cond so OOB lanes never read out-of-range!).
        let p_rd0 = sh_mb.m.element(b_main, lds, tid);
        let v0 = sh_mb.m.load(b_main, p_rd0);
        sh_mb.op(b_main, "barrier", Attr::NoDuplicate, void_ty, 80, &[k9]);
        // Middle segment: LDS store using v0 bridged via Phi, followed by a SECOND barrier!
        let p_wr = sh_mb.m.element(b_main, lds, tid);
        sh_mb.m.store(b_main, p_wr, v0);
        sh_mb.op(b_main, "barrier", Attr::NoDuplicate, void_ty, 80, &[k9]);
        // Final segment: read and write UAV.
        let p_rd1 = sh_mb.m.element(b_main, lds, k0);
        let v1 = sh_mb.m.load(b_main, p_rd1);
        store_uav_i32(&mut sh_mb, b_main, uav, k0, v1);
        sh_mb.m.terminate(b_main, Term::Ret);

        assert!(sh_mb.apply_driver_guards());
        // Verify pre-barrier load is NOT in `b0` (it was placed inside an `alive_cond`-guarded block)
        // AND BOTH barriers live in converged join blocks!
        assert!(
            !sh_mb.m.blocks[b0]
                .body
                .iter()
                .any(|&id| matches!(sh_mb.m.insts[id as usize].op, Op::Load(_))),
            "early-return LDS load must be guarded under alive_cond, not hoisted unconditionally into entry"
        );
        let bar_blocks: Vec<usize> = sh_mb
            .m
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(bi, blk)| {
                blk.body
                    .iter()
                    .any(|&id| is_group_sync_barrier(&sh_mb.m, id).is_some())
                    .then_some(bi)
            })
            .collect();
        assert_eq!(
            bar_blocks.len(),
            2,
            "both barriers must remain in converged join blocks"
        );
        let cfg = sh_mb.m.forward_cfg();
        for &bb in &bar_blocks {
            assert_eq!(
                cfg.preds[bb].len(),
                2,
                "uniformized barrier block {bb} must be a converged 2-pred join"
            );
        }
        sh_mb.m.opt_driver_guards = 0;
        validate_dxil(with_c61_opt(0, || with_driver_guards(0, || sh_mb.finish())));
    }

    #[test]
    fn dg_points_offsets_point_sampler_integer_step_uv_and_skips_linear() {
        let build = |linear: bool, dg_mask: u32| -> (usize, Vec<u8>) {
            let mut sh = isolated_dg_shader(false, dg_mask);
            sh.samplers = 1;
            sh.static_sampler_descs.push(StaticSampler {
                filter: if linear { 0x15 } else { 0x00 },
                address: [3, 3, 3],
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison: 1,
                border: 0,
                min_lod: 0.0,
                max_lod: 0.0,
            });
            let b0 = sh.entry;
            let tex = sh.promoted_srv_handle(0, 2, 9);
            let samp = sh.sampler_handle(b0, 0);
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let tid = sh.op(b0, "threadId.i32", Attr::ReadNone, sh.t.i32, 93, &[k0]);
            let tid_f = sh.m.cast(b0, Cast::UiToFp, tid, sh.t.f32);
            let half = sh.m.f32(0.5f32.to_bits());
            let inv_w = sh.m.f32((1.0f32 / 1920.0).to_bits());
            let tc = sh.m.bin(b0, Bin::Add, tid_f, half);
            let u = sh.m.bin(b0, Bin::Mul, tc, inv_w);
            let fu = sh.m.undef(sh.t.f32);
            let iu = sh.m.undef(sh.t.i32);
            let lod0 = sh.m.f32(0.0f32.to_bits());
            let s = sh.op(
                b0,
                "sampleLevel.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                62,
                &[tex, samp, u, u, fu, fu, iu, iu, iu, lod0],
            );
            let r = sh.m.extract(b0, s, 0);
            let bits = sh.m.cast(b0, Cast::Bitcast, r, sh.t.i32);
            store_uav_i32(&mut sh, b0, uav, k0, bits);
            sh.m.terminate(b0, Term::Ret);

            let _ = sh.apply_driver_guards();
            let fma_1_512 = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(&sh.m.insts[id as usize].op, Op::Call(f, a)
                        if sh.m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                        && sh.m.float_k(a[2]) == Some(POINT_TEXEL_OFFSET))
                })
                .count();
            sh.m.opt_driver_guards = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (fma_1_512, dxil)
        };

        assert_eq!(build(false, 0).0, 0);
        assert_eq!(
            build(false, DG_POINTS).0,
            2,
            "both u and v integer-step point-sampler coords must receive +1/512 offset"
        );
        assert_eq!(
            build(true, DG_POINTS).0,
            0,
            "linear sampler MUST NOT receive point-sampler +1/512 offset"
        );
        validate_dual_host(|| build(false, DG_POINTS).1);
    }

    #[test]
    fn dg_reciprocals_refines_quotient_before_ceil_and_validates_dual_host() {
        let build = |dg_mask: u32, fast_math: u64| -> (usize, usize, Vec<u8>) {
            let mut sh = isolated_dg_shader(false, dg_mask);
            sh.m.fast_math = fast_math;
            let b0 = sh.entry;
            let srv = sh.root_srv_handle(0);
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let k4 = sh.m.i32(4);
            let undef = sh.m.undef(sh.t.i32);
            let m15 = sh.m.i8(15);
            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, k0, undef, m15, k4],
            );
            let w = sh.m.extract(b0, ld, 0);
            let d = sh.m.extract(b0, ld, 1);
            let one = sh.m.f32(1.0f32.to_bits());
            let rcp = sh.m.bin(b0, Bin::SDiv, one, d);
            let q = sh.m.bin(b0, Bin::Mul, w, rcp);
            // `ceil(w * rcp(d))` -> opcode 28 (`Round_pi`).
            let ceiled = sh.op(b0, "unary.f32", Attr::ReadNone, sh.t.f32, 28, &[q]);
            let as_u = sh.m.cast(b0, Cast::FpToUi, ceiled, sh.t.i32);
            store_uav_i32(&mut sh, b0, uav, k0, as_u);
            sh.m.terminate(b0, Term::Ret);

            let _ = sh.apply_driver_guards();
            let fmas = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(&sh.m.insts[id as usize].op, Op::Call(f, a)
                        if sh.m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                        && sh.m.int_k(a[0]).is_some_and(|(_, c)| c == 46))
                })
                .count();
            let direct_divs = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(sh.m.insts[id as usize].op, Op::Bin(Bin::SDiv, num, _) if num == w)
                })
                .count();
            sh.m.opt_driver_guards = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (fmas, direct_divs, dxil)
        };

        assert_eq!(build(0, 0x18).0, 0);
        // Under `arcp` (`0x18`, NVIDIA): 2 FMAs (residual + correction) before ceil!
        assert_eq!(
            build(DG_RECIPROCALS, 0x18).0,
            2,
            "arcp quotient refinement must emit 2 FMAs (residual + correction) before ceil"
        );
        // Under strict IEEE (`0x0`, AMD): replaces `w * (1.0 / d)` with single `fdiv(w, d)` (0 FMAs, net op savings!)
        assert_eq!(build(DG_RECIPROCALS, 0).0, 0);
        assert_eq!(build(DG_RECIPROCALS, 0).1, 1);
        validate_dual_host(|| build(DG_RECIPROCALS, 0x18).2);
        validate_dual_host(|| build(DG_RECIPROCALS, 0).2);
        assert_eq!(
            with_driver_guards(DG_ALL, crate::emit::driver_guards),
            DG_ALL
        );
    }

    #[test]
    fn dg_numbers_nonneg_fmax_bitpack_skip_and_loop_hoist_validate_dual_host() {
        let build = || -> (usize, usize, usize, Vec<u8>) {
            let mut sh = isolated_dg_shader(false, DG_NUMBERS);
            sh.m.opt_dg_numbers_full = false;
            let b0 = sh.entry;
            let b_loop = sh.m.new_block();
            let b_exit = sh.m.new_block();

            let srv = sh.root_srv_handle(0);
            let tex_uav = sh.promoted_uav_handle(0, 1, 0x1409);
            let k0 = sh.m.i32(0);
            let k1 = sh.m.i32(1);
            let k4 = sh.m.i32(4);
            let undef_i = sh.m.undef(sh.t.i32);
            let m15 = sh.m.i8(15);

            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, k0, undef_i, m15, k4],
            );
            let dyn_f = sh.m.extract(b0, ld, 0);
            // Channel 0: provably non-negative `dyn_f * dyn_f` (may be NaN, never < 0) -> 1-op FMax!
            let sq = sh.m.bin(b0, Bin::Mul, dyn_f, dyn_f);
            // Channel 1: signed/unknown `dyn_f` -> 4-op integer-bit NaN guard, hoisted out of loop!
            // Channel 2: integer-bitpacked payload `bitcast i32 -> float` -> MUST NOT be sanitized!
            let res_i_ty = sh.m.named_struct("dx.types.ResRet.i32", vec![sh.t.i32; 5]);
            let raw_i = sh.op(
                b0,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                res_i_ty,
                139,
                &[srv, k4, undef_i, m15, k4],
            );
            let packed_i = sh.m.extract(b0, raw_i, 0);
            let packed_f = sh.m.cast(b0, Cast::Bitcast, packed_i, sh.t.f32);
            // Channel 3: constant `1.0` -> skipped!
            let one_f = sh.m.f32(1.0f32.to_bits());
            sh.m.terminate(b0, Term::Br(b_loop));

            // Loop writing loop-invariant `(sq, dyn_f, packed_f, 1.0)` into `tex_uav`.
            let iv = sh.m.phi(b_loop, sh.t.i32);
            let void_ty = sh.t.void;
            sh.op(
                b_loop,
                "textureStore.f32",
                Attr::NoUnwind,
                void_ty,
                67,
                &[tex_uav, iv, k0, undef_i, sq, dyn_f, packed_f, one_f, m15],
            );
            let next_iv = sh.m.bin(b_loop, Bin::Add, iv, k1);
            let cont = sh.m.cmp(b_loop, pred::IULT, next_iv, k4);
            sh.m.set_phi(iv, vec![(k0, b0), (next_iv, b_loop)]);
            sh.m.terminate(b_loop, Term::CondBr(cont, b_loop, b_exit));

            sh.m.terminate(b_exit, Term::Ret);

            assert!(sh.apply_driver_guards());
            let fmax_in_b0 = sh.m.blocks[b0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(&sh.m.insts[id as usize].op, Op::Call(f, a)
                        if sh.m.funcs[*f as usize].name == "dx.op.binary.f32"
                            && sh.m.int_k(a[0]) == Some((32, 35)))
                })
                .count();
            let int_nan_in_b0 = sh.m.blocks[b0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(sh.m.insts[id as usize].op, Op::Cmp(pred::IUGT, _, rhs)
                        if sh.m.int_k(rhs) == Some((32, 0x7F80_0000)))
                })
                .count();
            let san_in_loop = sh.m.blocks[b_loop]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(sh.m.insts[id as usize].op, Op::Cmp(pred::IUGT, _, rhs)
                        if sh.m.int_k(rhs) == Some((32, 0x7F80_0000)))
                        || matches!(&sh.m.insts[id as usize].op, Op::Call(f, a)
                            if sh.m.funcs[*f as usize].name == "dx.op.binary.f32"
                                && sh.m.int_k(a[0]) == Some((32, 35)))
                })
                .count();
            sh.m.opt_driver_guards = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (fmax_in_b0, int_nan_in_b0, san_in_loop, dxil)
        };

        let (fmax_in_b0, int_nan_in_b0, san_in_loop, _) = build();
        assert_eq!(
            fmax_in_b0, 1,
            "provably non-negative sq must use 1-op FMax hoisted to b0"
        );
        assert_eq!(
            int_nan_in_b0, 1,
            "signed dyn_f must use 4-op int NaN check hoisted to b0; bitpacked packed_f must be skipped"
        );
        assert_eq!(
            san_in_loop, 0,
            "loop-invariant NaN sanitizers must be hoisted out of loop"
        );
        validate_dual_host(|| build().3);
    }

    #[test]
    fn dg_numbers_fmax_of_potentially_nan_sqrt_and_negative_uses_int_nan_guard() {
        // Counterexample: `sqrt(x)` may be NaN (`x < 0`), so `FMax(sqrt(x), -5.0) = -5.0`
        // (strictly negative!). `compute_fp_nonneg` MUST NOT mark it non-negative, and
        // `dg_numbers` MUST NOT clamp it with `FMax(..., 0.0)` (it must use 4-op int-bit NaN guard
        // if not NonNaN — wait: `FMax(sqrt(x), -5.0)` IS `NonNaN` because `-5.0` is finite NonNaN!
        // To test a potentially-NaN negative `FMax`, use `FMax(sqrt(x), dyn_y)` where `dyn_y` can
        // be `-5.0` or `NaN`!).
        let build = || -> (usize, usize, Vec<u8>) {
            let mut sh = isolated_dg_shader(false, DG_NUMBERS);
            sh.m.opt_dg_numbers_full = false;
            let b0 = sh.entry;
            let srv = sh.root_srv_handle(0);
            let tex_uav = sh.promoted_uav_handle(0, 1, 0x1409);
            let k0 = sh.m.i32(0);
            let k4 = sh.m.i32(4);
            let undef_i = sh.m.undef(sh.t.i32);
            let m15 = sh.m.i8(15);
            let one_f = sh.m.f32(1.0f32.to_bits());

            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, k0, undef_i, m15, k4],
            );
            let x = sh.m.extract(b0, ld, 0);
            let y = sh.m.extract(b0, ld, 1);
            let f32_ty = sh.t.f32;
            let sq_x = sh.op(b0, "unary.f32", Attr::ReadNone, f32_ty, 24, &[x]);
            // Directly prove `FMax(sqrt(x), -5.0)` is NOT marked non-negative (even though it is NonNaN):
            let neg5 = sh.m.f32((-5.0f32).to_bits());
            let fm_neg5 = sh.op(b0, "binary.f32", Attr::ReadNone, f32_ty, 35, &[sq_x, neg5]);
            // `FMax(sqrt(x), y)` can be `-5.0` (when x < 0, y = -5.0) OR `NaN` (when x < 0, y = NaN)!
            let fm_dyn = sh.op(b0, "binary.f32", Attr::ReadNone, f32_ty, 35, &[sq_x, y]);
            let void_ty = sh.t.void;
            sh.op(
                b0,
                "textureStore.f32",
                Attr::NoUnwind,
                void_ty,
                67,
                &[tex_uav, k0, k0, undef_i, fm_dyn, fm_neg5, one_f, one_f, m15],
            );
            sh.m.terminate(b0, Term::Ret);

            let dl = C61Dom::build(&sh.m);
            let clean = compute_fp_clean(&sh.m, &dl.order);
            let nonneg = compute_fp_nonneg(&sh.m, &dl.order, &clean);
            let V::Inst(fm_neg5_id) = fm_neg5 else {
                unreachable!()
            };
            assert!(
                !nonneg[fm_neg5_id as usize],
                "FMax(sqrt(x), -5.0) evaluates to -5.0 when x < 0 and MUST NOT be marked nonneg"
            );

            assert!(sh.apply_driver_guards());
            let fmax_zero_san = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(&sh.m.insts[id as usize].op, Op::Call(f, a)
                        if sh.m.funcs[*f as usize].name == "dx.op.binary.f32"
                            && sh.m.int_k(a[0]) == Some((32, 35))
                            && sh.m.float_k(a[2]) == Some(0.0))
                })
                .count();
            let int_nan_san = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(sh.m.insts[id as usize].op, Op::Cmp(pred::IUGT, _, rhs)
                        if sh.m.int_k(rhs) == Some((32, 0x7F80_0000)))
                })
                .count();
            sh.m.opt_driver_guards = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (fmax_zero_san, int_nan_san, dxil)
        };

        let (fmax_zero_san, int_nan_san, _) = build();
        assert_eq!(
            fmax_zero_san, 0,
            "FMax(sqrt(x), y) can evaluate to negative y when sqrt(x)=NaN; MUST NOT clamp with FMax(..., 0.0)"
        );
        assert_eq!(
            int_nan_san, 1,
            "FMax(sqrt(x), y) must use 4-op integer-bit NaN sanitizer"
        );
        validate_dual_host(|| build().2);
    }

    #[test]
    fn dg_reciprocals_refines_fptoui_under_arcp_and_uses_strict_sdiv_without_arcp() {
        let build = |fast_math: u64| -> (usize, usize, Vec<u8>) {
            let mut sh = isolated_dg_shader(false, DG_RECIPROCALS);
            sh.m.fast_math = fast_math;
            let b0 = sh.entry;
            let srv = sh.root_srv_handle(0);
            let uav = sh.root_uav_handle(1);
            let k0 = sh.m.i32(0);
            let k4 = sh.m.i32(4);
            let undef_i = sh.m.undef(sh.t.i32);
            let m15 = sh.m.i8(15);
            let one_f = sh.m.f32(1.0f32.to_bits());

            let ld = sh.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                sh.t.res_ret,
                139,
                &[srv, k0, undef_i, m15, k4],
            );
            let w = sh.m.extract(b0, ld, 0);
            let d = sh.m.extract(b0, ld, 1);
            let rcp = sh.m.bin(b0, Bin::SDiv, one_f, d);
            let q = sh.m.bin(b0, Bin::Mul, w, rcp);
            let qi = sh.m.cast(b0, Cast::FpToUi, q, sh.t.i32);
            store_uav_i32(&mut sh, b0, uav, k0, qi);
            sh.m.terminate(b0, Term::Ret);

            assert!(sh.apply_driver_guards());
            let fmas = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(&sh.m.insts[id as usize].op, Op::Call(f, a)
                        if sh.m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                            && sh.m.int_k(a[0]) == Some((32, 46)))
                })
                .count();
            let direct_divs = sh.m.blocks[0]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(sh.m.insts[id as usize].op, Op::Bin(Bin::SDiv, num, _) if num == w)
                })
                .count();
            sh.m.opt_driver_guards = 0;
            let dxil = with_c61_opt(0, || with_driver_guards(0, || sh.finish()));
            (fmas, direct_divs, dxil)
        };

        // Under `arcp` (`0x18`, NVIDIA): MUST keep 2-FMA Newton-Raphson refinement (never emit `fdiv arcp`!).
        let (fmas_nv, divs_nv, _) = build(0x18);
        assert_eq!(
            fmas_nv, 2,
            "arcp FpToUi quotient must use 2-FMA 1-ULP refinement"
        );
        assert_eq!(divs_nv, 0, "arcp FpToUi quotient must NOT emit fdiv arcp");

        // Under strict IEEE (`0x0`, AMD): replaces with 1 strict IEEE `fdiv(w, d)` (0 FMAs).
        let (fmas_amd, divs_amd, _) = build(0);
        assert_eq!(fmas_amd, 0);
        assert_eq!(divs_amd, 1);

        validate_dual_host(|| build(0x18).2);
        validate_dual_host(|| build(0).2);
    }
}
