//! Compile-time O(1) AMD RDNA 2 (GFX10.3) ISA mnemonic and classification catalog.
//!
//! Instruction mnemonics are assembled at compile time into a single contiguous
//! ASCII byte pool inside `static CATALOG` (`PackedCatalog`), indexed by dense
//! `u32` descriptors (`(offset << 8) | len`) and `u16` [`IsaFlags`] bitmasks.
//! This emits zero fat-pointer slices, zero PE/COFF relocations, and requires
//! zero runtime initialization or heap allocation.

use std::ops::{BitAnd, BitOr, BitOrAssign};

use super::Encoding;

/// Compile-time instruction classification bitflags for O(1) compiler queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct IsaFlags(pub u16);

impl IsaFlags {
    pub const NONE: Self = Self(0);
    pub const SCALAR_ALU: Self = Self(1 << 0);
    pub const VECTOR_ALU: Self = Self(1 << 1);
    pub const MEMORY: Self = Self(1 << 2);
    pub const LDS: Self = Self(1 << 3);
    pub const RT_BVH: Self = Self(1 << 4);
    pub const CONTROL_FLOW: Self = Self(1 << 5);
    pub const WAIT_SYNC: Self = Self(1 << 6);
    pub const WAVE_LANE: Self = Self(1 << 7);
    pub const FP16_PACKED: Self = Self(1 << 8);

    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for IsaFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for IsaFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for IsaFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

// ---------------------------------------------------------------------------
// Dense flat-array band layout (0 fat pointers, 0 relocations)
// ---------------------------------------------------------------------------

const SOP2_LEN: usize = 0x037;
const SOPK_LEN: usize = 0x01D;
const SOP1_LEN: usize = 0x04A;
const SOPC_LEN: usize = 0x014;
const SOPP_LEN: usize = 0x029;
const SMEM_LEN: usize = 0x0AD;
const VOP2_LEN: usize = 0x03D;
const VOP1_LEN: usize = 0x069;
const VOPC_LEN: usize = 0x100;
const VOP3_LO_MIN: u16 = 0x140;
const VOP3_LO_LEN: usize = 0x039; // 0x140..=0x178
const VOP3_HI_MIN: u16 = 0x2FF;
const VOP3_HI_LEN: usize = 0x081; // 0x2FF..=0x37F
const VOP3P_LEN: usize = 0x023;
const VINTRP_LEN: usize = 0x003;
const DS_LEN: usize = 0x100;
const MUBUF_LEN: usize = 0x088;
const MTBUF_LEN: usize = 0x010;
const MIMG_LEN: usize = 0x0E8;
const FLAT_LEN: usize = 0x061;
const GLOBAL_LEN: usize = 0x061;
const SCRATCH_LEN: usize = 0x026;
const EXP_LEN: usize = 1;

const SOP2_BASE: usize = 0;
const SOPK_BASE: usize = SOP2_BASE + SOP2_LEN;
const SOP1_BASE: usize = SOPK_BASE + SOPK_LEN;
const SOPC_BASE: usize = SOP1_BASE + SOP1_LEN;
const SOPP_BASE: usize = SOPC_BASE + SOPC_LEN;
const SMEM_BASE: usize = SOPP_BASE + SOPP_LEN;
const VOP2_BASE: usize = SMEM_BASE + SMEM_LEN;
const VOP1_BASE: usize = VOP2_BASE + VOP2_LEN;
const VOPC_BASE: usize = VOP1_BASE + VOP1_LEN;
const VOP3_LO_BASE: usize = VOPC_BASE + VOPC_LEN;
const VOP3_HI_BASE: usize = VOP3_LO_BASE + VOP3_LO_LEN;
const VOP3P_BASE: usize = VOP3_HI_BASE + VOP3_HI_LEN;
const VINTRP_BASE: usize = VOP3P_BASE + VOP3P_LEN;
const DS_BASE: usize = VINTRP_BASE + VINTRP_LEN;
const MUBUF_BASE: usize = DS_BASE + DS_LEN;
const MTBUF_BASE: usize = MUBUF_BASE + MUBUF_LEN;
const MIMG_BASE: usize = MTBUF_BASE + MTBUF_LEN;
const FLAT_BASE: usize = MIMG_BASE + MIMG_LEN;
const GLOBAL_BASE: usize = FLAT_BASE + FLAT_LEN;
const SCRATCH_BASE: usize = GLOBAL_BASE + GLOBAL_LEN;
const EXP_BASE: usize = SCRATCH_BASE + SCRATCH_LEN;
const TOTAL_SLOTS: usize = EXP_BASE + EXP_LEN;

#[inline]
const fn slot_for(encoding: Encoding, opcode: u16) -> Option<usize> {
    let op = opcode as usize;
    match encoding {
        Encoding::Sop2 if op < SOP2_LEN => Some(SOP2_BASE + op),
        Encoding::Sopk if op < SOPK_LEN => Some(SOPK_BASE + op),
        Encoding::Sop1 if op < SOP1_LEN => Some(SOP1_BASE + op),
        Encoding::Sopc if op < SOPC_LEN => Some(SOPC_BASE + op),
        Encoding::Sopp if op < SOPP_LEN => Some(SOPP_BASE + op),
        Encoding::Smem if op < SMEM_LEN => Some(SMEM_BASE + op),
        Encoding::Vop2 if op < VOP2_LEN => Some(VOP2_BASE + op),
        Encoding::Vop1 if op < VOP1_LEN => Some(VOP1_BASE + op),
        Encoding::Vopc if op < VOPC_LEN => Some(VOPC_BASE + op),
        // Hardware VOP3 aliases VOPC (0x000..0x100), VOP2 (0x100..0x140), and
        // VOP1 (0x180..0x200); VOP3-exclusive ops live in two compact bands.
        Encoding::Vop3 => match opcode {
            0x000..=0x0FF => Some(VOPC_BASE + op),
            0x100..=0x13F if (op - 0x100) < VOP2_LEN => Some(VOP2_BASE + (op - 0x100)),
            0x180..=0x1FF if (op - 0x180) < VOP1_LEN => Some(VOP1_BASE + (op - 0x180)),
            _ if opcode >= VOP3_LO_MIN && (opcode - VOP3_LO_MIN) < VOP3_LO_LEN as u16 => {
                Some(VOP3_LO_BASE + (opcode - VOP3_LO_MIN) as usize)
            }
            _ if opcode >= VOP3_HI_MIN && (opcode - VOP3_HI_MIN) < VOP3_HI_LEN as u16 => {
                Some(VOP3_HI_BASE + (opcode - VOP3_HI_MIN) as usize)
            }
            _ => None,
        },
        Encoding::Vop3p if op < VOP3P_LEN => Some(VOP3P_BASE + op),
        Encoding::Vintrp if op < VINTRP_LEN => Some(VINTRP_BASE + op),
        Encoding::Ds if op < DS_LEN => Some(DS_BASE + op),
        Encoding::Mubuf if op < MUBUF_LEN => Some(MUBUF_BASE + op),
        Encoding::Mtbuf if op < MTBUF_LEN => Some(MTBUF_BASE + op),
        Encoding::Mimg if op < MIMG_LEN => Some(MIMG_BASE + op),
        Encoding::Exp => Some(EXP_BASE),
        Encoding::Flat if op < FLAT_LEN => Some(FLAT_BASE + op),
        Encoding::Global if op < GLOBAL_LEN => Some(GLOBAL_BASE + op),
        Encoding::Scratch if op < SCRATCH_LEN => Some(SCRATCH_BASE + op),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Compile-time classification helpers
// ---------------------------------------------------------------------------

const fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn bytes_starts_with(hay: &[u8], prefix: &[u8]) -> bool {
    if hay.len() < prefix.len() {
        return false;
    }
    let mut i = 0;
    while i < prefix.len() {
        if hay[i] != prefix[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn bytes_contains(hay: &[u8], needle: &[u8]) -> bool {
    if needle.len() > hay.len() {
        return false;
    }
    let limit = hay.len() - needle.len();
    let mut start = 0;
    while start <= limit {
        let mut j = 0;
        let mut matched = true;
        while j < needle.len() {
            if hay[start + j] != needle[j] {
                matched = false;
                break;
            }
            j += 1;
        }
        if matched {
            return true;
        }
        start += 1;
    }
    false
}

const fn classify(encoding: Encoding, name: &[u8]) -> u16 {
    let mut f = 0u16;
    match encoding {
        Encoding::Sop2 => {
            f |= IsaFlags::SCALAR_ALU.0;
            if bytes_starts_with(name, b"s_pack_") {
                f |= IsaFlags::FP16_PACKED.0;
            }
        }
        Encoding::Sopk => {
            if bytes_starts_with(name, b"s_waitcnt_") {
                f |= IsaFlags::WAIT_SYNC.0;
            } else if bytes_eq(name, b"s_call_b64") || bytes_starts_with(name, b"s_subvector_loop_")
            {
                f |= IsaFlags::CONTROL_FLOW.0;
            } else {
                f |= IsaFlags::SCALAR_ALU.0;
            }
        }
        Encoding::Sop1 => {
            if bytes_eq(name, b"s_setpc_b64")
                || bytes_eq(name, b"s_swappc_b64")
                || bytes_eq(name, b"s_rfe_b64")
            {
                f |= IsaFlags::CONTROL_FLOW.0;
            } else {
                f |= IsaFlags::SCALAR_ALU.0;
            }
            if bytes_starts_with(name, b"s_wqm_")
                || bytes_starts_with(name, b"s_quadmask_")
                || bytes_contains(name, b"_saveexec_")
                || bytes_contains(name, b"_wrexec_")
            {
                f |= IsaFlags::WAVE_LANE.0;
            }
        }
        Encoding::Sopc => f |= IsaFlags::SCALAR_ALU.0,
        Encoding::Sopp => {
            if bytes_eq(name, b"s_branch")
                || bytes_starts_with(name, b"s_cbranch_")
                || bytes_starts_with(name, b"s_endpgm")
                || bytes_eq(name, b"s_code_end")
                || bytes_eq(name, b"s_setkill")
                || bytes_eq(name, b"s_sethalt")
                || bytes_eq(name, b"s_sendmsghalt")
                || bytes_eq(name, b"s_trap")
            {
                f |= IsaFlags::CONTROL_FLOW.0;
            } else if bytes_starts_with(name, b"s_wait")
                || bytes_eq(name, b"s_barrier")
                || bytes_eq(name, b"s_sleep")
                || bytes_eq(name, b"s_wakeup")
                || bytes_eq(name, b"s_clause")
                || bytes_eq(name, b"s_icache_inv")
            {
                f |= IsaFlags::WAIT_SYNC.0;
            } else {
                f |= IsaFlags::SCALAR_ALU.0;
            }
        }
        Encoding::Smem => {
            if bytes_eq(name, b"s_get_waveid_in_workgroup") {
                f |= IsaFlags::SCALAR_ALU.0 | IsaFlags::WAVE_LANE.0;
            } else {
                f |= IsaFlags::MEMORY.0;
                if bytes_eq(name, b"s_gl1_inv")
                    || bytes_eq(name, b"s_dcache_inv")
                    || bytes_eq(name, b"s_dcache_wb")
                {
                    f |= IsaFlags::WAIT_SYNC.0;
                }
            }
        }
        Encoding::Vop2
        | Encoding::Vop1
        | Encoding::Vopc
        | Encoding::Vop3
        | Encoding::Vop3p
        | Encoding::Vintrp => {
            f |= IsaFlags::VECTOR_ALU.0;
            if bytes_eq(name, b"v_pipeflush") {
                f |= IsaFlags::WAIT_SYNC.0;
            }
            if bytes_eq(name, b"v_readfirstlane_b32")
                || bytes_eq(name, b"v_readlane_b32")
                || bytes_eq(name, b"v_writelane_b32")
                || bytes_starts_with(name, b"v_permlane")
                || bytes_starts_with(name, b"v_mbcnt_")
            {
                f |= IsaFlags::WAVE_LANE.0;
            }
            if bytes_contains(name, b"_f16")
                || bytes_contains(name, b"_pk_")
                || bytes_contains(name, b"_pknorm_")
                || bytes_contains(name, b"_pkrtz_")
                || bytes_starts_with(name, b"v_pack_")
            {
                f |= IsaFlags::FP16_PACKED.0;
            }
        }
        Encoding::Ds => {
            f |= IsaFlags::LDS.0;
            if bytes_eq(name, b"ds_swizzle_b32")
                || bytes_eq(name, b"ds_permute_b32")
                || bytes_eq(name, b"ds_bpermute_b32")
            {
                f |= IsaFlags::WAVE_LANE.0;
            }
            if bytes_starts_with(name, b"ds_gws_") {
                f |= IsaFlags::WAIT_SYNC.0;
            }
            if bytes_contains(name, b"_d16") {
                f |= IsaFlags::FP16_PACKED.0;
            }
        }
        Encoding::Mubuf
        | Encoding::Mtbuf
        | Encoding::Flat
        | Encoding::Global
        | Encoding::Scratch => {
            f |= IsaFlags::MEMORY.0;
            if bytes_eq(name, b"buffer_gl0_inv") || bytes_eq(name, b"buffer_gl1_inv") {
                f |= IsaFlags::WAIT_SYNC.0;
            }
            if bytes_contains(name, b"_d16") {
                f |= IsaFlags::FP16_PACKED.0;
            }
        }
        Encoding::Mimg => {
            f |= IsaFlags::MEMORY.0;
            if bytes_contains(name, b"_bvh") {
                f |= IsaFlags::RT_BVH.0;
            }
            if bytes_contains(name, b"_g16") {
                f |= IsaFlags::FP16_PACKED.0;
            }
        }
        Encoding::Exp => f |= IsaFlags::MEMORY.0,
    }
    f
}

macro_rules! ops {
    ($builder:expr, $enc:ident => $( $name:ident = $op:expr ),* $(,)?) => {
        $( $builder.add(Encoding::$enc, $op, stringify!($name)); )*
    };
}

// ---------------------------------------------------------------------------
// Compile-time catalog compiler
// ---------------------------------------------------------------------------

const SCRATCH_POOL_CAP: usize = 20_480;

struct CatalogBuilder {
    pool: [u8; SCRATCH_POOL_CAP],
    used: usize,
    descs: [u32; TOTAL_SLOTS],
    flags: [u16; TOTAL_SLOTS],
}

impl CatalogBuilder {
    const fn new() -> Self {
        Self {
            pool: [0; SCRATCH_POOL_CAP],
            used: 0,
            descs: [0; TOTAL_SLOTS],
            flags: [0; TOTAL_SLOTS],
        }
    }

    const fn insert_parts(&mut self, enc: Encoding, op: u16, parts: &[&[u8]]) {
        let Some(slot) = slot_for(enc, op) else {
            panic!("opcode outside dense GFX10 band");
        };
        assert!(self.descs[slot] == 0, "duplicate GFX10 opcode slot");
        let start = self.used;
        let mut pi = 0;
        while pi < parts.len() {
            let chunk = parts[pi];
            let mut bi = 0;
            while bi < chunk.len() {
                assert!(self.used < SCRATCH_POOL_CAP, "GFX10 mnemonic pool overflow");
                self.pool[self.used] = chunk[bi];
                self.used += 1;
                bi += 1;
            }
            pi += 1;
        }
        let len = self.used - start;
        assert!(len > 0 && len <= 0xFF, "invalid mnemonic byte length");
        assert!(start <= 0xFF_FFFF, "pool offset exceeds 24-bit descriptor");
        self.descs[slot] = ((start as u32) << 8) | (len as u32);
        let mut scratch = [0u8; 40];
        let mut k = 0;
        while k < len {
            scratch[k] = self.pool[start + k];
            k += 1;
        }
        self.flags[slot] = classify(enc, scratch.split_at(len).0);
    }

    const fn add(&mut self, enc: Encoding, op: u16, mnemonic: &str) {
        self.insert_parts(enc, op, &[mnemonic.as_bytes()]);
    }

    const fn add_scalar_families(&mut self) {
        // SOP2 arithmetic, selection, shifts, bitfields, packing
        ops!(self, Sop2 =>
            s_add_u32 = 0x00, s_sub_u32 = 0x01, s_add_i32 = 0x02, s_sub_i32 = 0x03,
            s_addc_u32 = 0x04, s_subb_u32 = 0x05, s_min_i32 = 0x06, s_min_u32 = 0x07,
            s_max_i32 = 0x08, s_max_u32 = 0x09, s_cselect_b32 = 0x0A, s_cselect_b64 = 0x0B,
            s_mul_i32 = 0x26, s_mul_hi_u32 = 0x35, s_mul_hi_i32 = 0x36, s_absdiff_i32 = 0x2C,
            s_lshl1_add_u32 = 0x2E, s_lshl2_add_u32 = 0x2F, s_lshl3_add_u32 = 0x30, s_lshl4_add_u32 = 0x31,
            s_pack_ll_b32_b16 = 0x32, s_pack_lh_b32_b16 = 0x33, s_pack_hh_b32_b16 = 0x34,
            s_ashr_i32 = 0x22, s_ashr_i64 = 0x23,
            s_bfe_u32 = 0x27, s_bfe_i32 = 0x28, s_bfe_u64 = 0x29, s_bfe_i64 = 0x2A,
        );
        // SOP2 paired 32/64-bit bitwise & shift ops
        const SOP2_PAIRS: [(u16, &[u8]); 11] = [
            (0x0E, b"and"),
            (0x10, b"or"),
            (0x12, b"xor"),
            (0x14, b"andn2"),
            (0x16, b"orn2"),
            (0x18, b"nand"),
            (0x1A, b"nor"),
            (0x1C, b"xnor"),
            (0x1E, b"lshl"),
            (0x20, b"lshr"),
            (0x24, b"bfm"),
        ];
        let mut i = 0;
        while i < SOP2_PAIRS.len() {
            let (op, name) = SOP2_PAIRS[i];
            self.insert_parts(Encoding::Sop2, op, &[b"s_", name, b"_b32"]);
            self.insert_parts(Encoding::Sop2, op + 1, &[b"s_", name, b"_b64"]);
            i += 1;
        }

        // SOPK & SOPC integer comparisons
        const CMP_COND: [&[u8]; 6] = [b"eq", b"lg", b"gt", b"ge", b"lt", b"le"];
        let mut c = 0;
        while c < 6 {
            self.insert_parts(
                Encoding::Sopk,
                0x03 + c as u16,
                &[b"s_cmpk_", CMP_COND[c], b"_i32"],
            );
            self.insert_parts(
                Encoding::Sopk,
                0x09 + c as u16,
                &[b"s_cmpk_", CMP_COND[c], b"_u32"],
            );
            self.insert_parts(Encoding::Sopc, c as u16, &[b"s_cmp_", CMP_COND[c], b"_i32"]);
            self.insert_parts(
                Encoding::Sopc,
                0x06 + c as u16,
                &[b"s_cmp_", CMP_COND[c], b"_u32"],
            );
            c += 1;
        }
        ops!(self, Sopk =>
            s_movk_i32 = 0x00, s_version = 0x01, s_cmovk_i32 = 0x02,
            s_addk_i32 = 0x0F, s_mulk_i32 = 0x10,
            s_getreg_b32 = 0x12, s_setreg_b32 = 0x13, s_setreg_imm32_b32 = 0x15,
            s_call_b64 = 0x16, s_subvector_loop_begin = 0x1B, s_subvector_loop_end = 0x1C,
            s_waitcnt_vscnt = 0x17, s_waitcnt_vmcnt = 0x18,
            s_waitcnt_expcnt = 0x19, s_waitcnt_lgkmcnt = 0x1A,
        );
        ops!(self, Sopc =>
            s_bitcmp0_b32 = 0x0C, s_bitcmp1_b32 = 0x0D,
            s_bitcmp0_b64 = 0x0E, s_bitcmp1_b64 = 0x0F,
            s_cmp_eq_u64 = 0x12, s_cmp_lg_u64 = 0x13,
        );

        // SOP1 paired 32/64-bit moves, bit queries, mask ops, and saveexec/wrexec
        const SOP1_PAIRS: [(u16, &[u8]); 14] = [
            (0x03, b"mov"),
            (0x05, b"cmov"),
            (0x07, b"not"),
            (0x09, b"wqm"),
            (0x0B, b"brev"),
            (0x0D, b"bcnt0_i32"),
            (0x0F, b"bcnt1_i32"),
            (0x11, b"ff0_i32"),
            (0x13, b"ff1_i32"),
            (0x15, b"flbit_i32"),
            (0x1B, b"bitset0"),
            (0x1D, b"bitset1"),
            (0x2C, b"quadmask"),
            (0x2E, b"movrels"),
        ];
        let mut p = 0;
        while p < SOP1_PAIRS.len() {
            let (op, stem) = SOP1_PAIRS[p];
            self.insert_parts(Encoding::Sop1, op, &[b"s_", stem, b"_b32"]);
            self.insert_parts(Encoding::Sop1, op + 1, &[b"s_", stem, b"_b64"]);
            p += 1;
        }
        const EXEC_LOGIC: [(u16, u16, &[u8]); 10] = [
            (0x24, 0x3C, b"and"),
            (0x25, 0x3D, b"or"),
            (0x26, 0x3E, b"xor"),
            (0x27, 0x3F, b"andn2"),
            (0x28, 0x40, b"orn2"),
            (0x29, 0x41, b"nand"),
            (0x2A, 0x42, b"nor"),
            (0x2B, 0x43, b"xnor"),
            (0x37, 0x44, b"andn1"),
            (0x38, 0x45, b"orn1"),
        ];
        let mut e = 0;
        while e < EXEC_LOGIC.len() {
            let (op64, op32, name) = EXEC_LOGIC[e];
            self.insert_parts(Encoding::Sop1, op64, &[b"s_", name, b"_saveexec_b64"]);
            self.insert_parts(Encoding::Sop1, op32, &[b"s_", name, b"_saveexec_b32"]);
            e += 1;
        }
        ops!(self, Sop1 =>
            s_flbit_i32 = 0x17, s_flbit_i32_i64 = 0x18,
            s_sext_i32_i8 = 0x19, s_sext_i32_i16 = 0x1A, s_abs_i32 = 0x34,
            s_getpc_b64 = 0x1F, s_setpc_b64 = 0x20, s_swappc_b64 = 0x21, s_rfe_b64 = 0x22,
            s_movreld_b32 = 0x30, s_movreld_b64 = 0x31, s_movrelsd_2_b32 = 0x49,
            s_mov_fed_b32 = 0x35, s_bitreplicate_b64_b32 = 0x3B,
            s_andn1_wrexec_b64 = 0x39, s_andn2_wrexec_b64 = 0x3A,
            s_andn1_wrexec_b32 = 0x46, s_andn2_wrexec_b32 = 0x47,
        );

        // SOPP control flow, synchronization, and shader program control
        ops!(self, Sopp =>
            s_endpgm = 0x01, s_endpgm_saved = 0x1B, s_endpgm_ordered_ps_done = 0x1E,
            s_code_end = 0x1F, s_branch = 0x02,
            s_cbranch_scc0 = 0x04, s_cbranch_scc1 = 0x05,
            s_cbranch_vccz = 0x06, s_cbranch_vccnz = 0x07,
            s_cbranch_execz = 0x08, s_cbranch_execnz = 0x09,
            s_cbranch_cdbgsys = 0x17, s_cbranch_cdbguser = 0x18,
            s_cbranch_cdbgsys_or_user = 0x19, s_cbranch_cdbgsys_and_user = 0x1A,
            s_setkill = 0x0B, s_sethalt = 0x0D, s_sendmsghalt = 0x11, s_trap = 0x12,
            s_barrier = 0x0A, s_waitcnt = 0x0C, s_wait_idle = 0x22, s_waitcnt_depctr = 0x23,
            s_sleep = 0x0E, s_wakeup = 0x03, s_clause = 0x21, s_icache_inv = 0x13,
            s_nop = 0x00, s_setprio = 0x0F, s_sendmsg = 0x10,
            s_incperflevel = 0x14, s_decperflevel = 0x15, s_ttracedata = 0x16,
            s_inst_prefetch = 0x20, s_round_mode = 0x24, s_denorm_mode = 0x25,
            s_ttracedata_imm = 0x28,
        );
    }

    const fn add_smem_family(&mut self) {
        const WIDTHS5: [&[u8]; 5] = [b"", b"x2", b"x4", b"x8", b"x16"];
        let mut w = 0;
        while w < 5 {
            self.insert_parts(Encoding::Smem, w as u16, &[b"s_load_dword", WIDTHS5[w]]);
            self.insert_parts(
                Encoding::Smem,
                0x08 + w as u16,
                &[b"s_buffer_load_dword", WIDTHS5[w]],
            );
            if w < 3 {
                self.insert_parts(
                    Encoding::Smem,
                    0x05 + w as u16,
                    &[b"s_scratch_load_dword", WIDTHS5[w]],
                );
                self.insert_parts(
                    Encoding::Smem,
                    0x10 + w as u16,
                    &[b"s_store_dword", WIDTHS5[w]],
                );
                self.insert_parts(
                    Encoding::Smem,
                    0x15 + w as u16,
                    &[b"s_scratch_store_dword", WIDTHS5[w]],
                );
                self.insert_parts(
                    Encoding::Smem,
                    0x18 + w as u16,
                    &[b"s_buffer_store_dword", WIDTHS5[w]],
                );
            }
            w += 1;
        }
        ops!(self, Smem =>
            s_gl1_inv = 0x1F, s_dcache_inv = 0x20, s_dcache_wb = 0x21,
            s_memtime = 0x24, s_memrealtime = 0x25,
            s_atc_probe = 0x26, s_atc_probe_buffer = 0x27,
            s_dcache_discard = 0x28, s_dcache_discard_x2 = 0x29,
            s_get_waveid_in_workgroup = 0x2A,
        );
        const ATOMICS: [&[u8]; 13] = [
            b"swap", b"cmpswap", b"add", b"sub", b"smin", b"umin", b"smax", b"umax", b"and", b"or",
            b"xor", b"inc", b"dec",
        ];
        const BLOCKS: [(u16, &[u8], &[u8]); 4] = [
            (0x40, b"s_buffer_atomic_", b""),
            (0x60, b"s_buffer_atomic_", b"_x2"),
            (0x80, b"s_atomic_", b""),
            (0xA0, b"s_atomic_", b"_x2"),
        ];
        let mut b = 0;
        while b < BLOCKS.len() {
            let (base, pfx, sfx) = BLOCKS[b];
            let mut i = 0;
            while i < ATOMICS.len() {
                self.insert_parts(Encoding::Smem, base + i as u16, &[pfx, ATOMICS[i], sfx]);
                i += 1;
            }
            b += 1;
        }
    }

    const fn add_vopc_matrix(&mut self) {
        const FLT_CC: [&[u8]; 16] = [
            b"f", b"lt", b"eq", b"le", b"gt", b"lg", b"ge", b"o", b"u", b"nge", b"nlg", b"ngt",
            b"nle", b"neq", b"nlt", b"tru",
        ];
        const INT_CC: [&[u8]; 8] = [b"f", b"lt", b"eq", b"le", b"gt", b"ne", b"ge", b"t"];
        const PREFIXES: [(u16, &[u8]); 2] = [(0x00, b"v_cmp_"), (0x10, b"v_cmpx_")];

        const FLT_GROUPS: [(u16, &[u8]); 2] = [(0x00, b"_f32"), (0x20, b"_f64")];
        let mut g = 0;
        while g < FLT_GROUPS.len() {
            let (base, ty) = FLT_GROUPS[g];
            let mut p = 0;
            while p < 2 {
                let (xoff, pfx) = PREFIXES[p];
                let mut cc = 0;
                while cc < 16 {
                    self.insert_parts(
                        Encoding::Vopc,
                        base + xoff + cc as u16,
                        &[pfx, FLT_CC[cc], ty],
                    );
                    cc += 1;
                }
                p += 1;
            }
            g += 1;
        }

        const INT_GROUPS: [(u16, &[u8]); 4] = [
            (0x80, b"_i32"),
            (0xA0, b"_i64"),
            (0xC0, b"_u32"),
            (0xE0, b"_u64"),
        ];
        let mut g = 0;
        while g < INT_GROUPS.len() {
            let (base, ty) = INT_GROUPS[g];
            let mut p = 0;
            while p < 2 {
                let (xoff, pfx) = PREFIXES[p];
                let mut cc = 0;
                while cc < 8 {
                    self.insert_parts(
                        Encoding::Vopc,
                        base + xoff + cc as u16,
                        &[pfx, INT_CC[cc], ty],
                    );
                    cc += 1;
                }
                p += 1;
            }
            g += 1;
        }

        let mut p = 0;
        while p < 2 {
            let (xoff, pfx) = PREFIXES[p];
            self.insert_parts(Encoding::Vopc, 0x88 + xoff, &[pfx, b"class_f32"]);
            self.insert_parts(Encoding::Vopc, 0x8F + xoff, &[pfx, b"class_f16"]);
            self.insert_parts(Encoding::Vopc, 0xA8 + xoff, &[pfx, b"class_f64"]);
            let mut cc = 1;
            while cc < 7 {
                self.insert_parts(
                    Encoding::Vopc,
                    0x88 + xoff + cc as u16,
                    &[pfx, INT_CC[cc], b"_i16"],
                );
                self.insert_parts(
                    Encoding::Vopc,
                    0xA8 + xoff + cc as u16,
                    &[pfx, INT_CC[cc], b"_u16"],
                );
                cc += 1;
            }
            let mut i = 0;
            while i < 8 {
                self.insert_parts(
                    Encoding::Vopc,
                    0xC8 + xoff + i as u16,
                    &[pfx, FLT_CC[i], b"_f16"],
                );
                self.insert_parts(
                    Encoding::Vopc,
                    0xE8 + xoff + i as u16,
                    &[pfx, FLT_CC[8 + i], b"_f16"],
                );
                i += 1;
            }
            p += 1;
        }
    }

    const fn add_vector_families(&mut self) {
        // VOP2 FP32, integer, carry, bitwise, and FP16 ALU
        ops!(self, Vop2 =>
            v_cndmask_b32 = 0x01, v_dot2c_f32_f16 = 0x02, v_dot4c_i32_i8 = 0x0D,
            v_add_f32 = 0x03, v_sub_f32 = 0x04, v_subrev_f32 = 0x05,
            v_mac_legacy_f32 = 0x06, v_mul_legacy_f32 = 0x07, v_mul_f32 = 0x08,
            v_mac_f32 = 0x1F, v_madmk_f32 = 0x20, v_madak_f32 = 0x21,
            v_fmac_f32 = 0x2B, v_fmamk_f32 = 0x2C, v_fmaak_f32 = 0x2D,
            v_min_f32 = 0x0F, v_max_f32 = 0x10, v_min_i32 = 0x11, v_max_i32 = 0x12,
            v_min_u32 = 0x13, v_max_u32 = 0x14,
            v_mul_i32_i24 = 0x09, v_mul_hi_i32_i24 = 0x0A,
            v_mul_u32_u24 = 0x0B, v_mul_hi_u32_u24 = 0x0C,
            v_lshrrev_b32 = 0x16, v_ashrrev_i32 = 0x18, v_lshlrev_b32 = 0x1A,
            v_and_b32 = 0x1B, v_or_b32 = 0x1C, v_xor_b32 = 0x1D, v_xnor_b32 = 0x1E,
            v_add_nc_u32 = 0x25, v_sub_nc_u32 = 0x26, v_subrev_nc_u32 = 0x27,
            v_add_co_ci_u32 = 0x28, v_sub_co_ci_u32 = 0x29, v_subrev_co_ci_u32 = 0x2A,
            v_cvt_pkrtz_f16_f32 = 0x2F,
            v_add_f16 = 0x32, v_sub_f16 = 0x33, v_subrev_f16 = 0x34, v_mul_f16 = 0x35,
            v_fmac_f16 = 0x36, v_fmamk_f16 = 0x37, v_fmaak_f16 = 0x38,
            v_max_f16 = 0x39, v_min_f16 = 0x3A, v_ldexp_f16 = 0x3B, v_pk_fmac_f16 = 0x3C,
        );

        // VOP1 moves, lane/rel moves, conversions, rounding, transcendentals, FP16
        ops!(self, Vop1 =>
            v_nop = 0x00, v_mov_b32 = 0x01, v_readfirstlane_b32 = 0x02,
            v_pipeflush = 0x1B, v_clrexcp = 0x41, v_swap_b32 = 0x65, v_swaprel_b32 = 0x68,
            v_movreld_b32 = 0x42, v_movrels_b32 = 0x43,
            v_movrelsd_b32 = 0x44, v_movrelsd_2_b32 = 0x48,
            v_not_b32 = 0x37, v_bfrev_b32 = 0x38,
            v_ffbh_u32 = 0x39, v_ffbl_b32 = 0x3A, v_ffbh_i32 = 0x3B,
            v_cvt_i32_f64 = 0x03, v_cvt_f64_i32 = 0x04, v_cvt_f32_i32 = 0x05,
            v_cvt_f32_u32 = 0x06, v_cvt_u32_f32 = 0x07, v_cvt_i32_f32 = 0x08,
            v_cvt_f16_f32 = 0x0A, v_cvt_f32_f16 = 0x0B, v_cvt_rpi_i32_f32 = 0x0C,
            v_cvt_flr_i32_f32 = 0x0D, v_cvt_off_f32_i4 = 0x0E,
            v_cvt_f32_f64 = 0x0F, v_cvt_f64_f32 = 0x10,
            v_cvt_f32_ubyte0 = 0x11, v_cvt_f32_ubyte1 = 0x12,
            v_cvt_f32_ubyte2 = 0x13, v_cvt_f32_ubyte3 = 0x14,
            v_cvt_u32_f64 = 0x15, v_cvt_f64_u32 = 0x16,
            v_trunc_f64 = 0x17, v_ceil_f64 = 0x18, v_rndne_f64 = 0x19, v_floor_f64 = 0x1A,
            v_fract_f32 = 0x20, v_trunc_f32 = 0x21, v_ceil_f32 = 0x22,
            v_rndne_f32 = 0x23, v_floor_f32 = 0x24,
            v_exp_f32 = 0x25, v_log_f32 = 0x27, v_rcp_f32 = 0x2A, v_rcp_iflag_f32 = 0x2B,
            v_rsq_f32 = 0x2E, v_rcp_f64 = 0x2F, v_rsq_f64 = 0x31,
            v_sqrt_f32 = 0x33, v_sqrt_f64 = 0x34, v_sin_f32 = 0x35, v_cos_f32 = 0x36,
            v_frexp_exp_i32_f64 = 0x3C, v_frexp_mant_f64 = 0x3D, v_fract_f64 = 0x3E,
            v_frexp_exp_i32_f32 = 0x3F, v_frexp_mant_f32 = 0x40,
            v_cvt_f16_u16 = 0x50, v_cvt_f16_i16 = 0x51,
            v_cvt_u16_f16 = 0x52, v_cvt_i16_f16 = 0x53,
            v_rcp_f16 = 0x54, v_sqrt_f16 = 0x55, v_rsq_f16 = 0x56,
            v_log_f16 = 0x57, v_exp_f16 = 0x58,
            v_frexp_mant_f16 = 0x59, v_frexp_exp_i16_f16 = 0x5A,
            v_floor_f16 = 0x5B, v_ceil_f16 = 0x5C, v_trunc_f16 = 0x5D,
            v_rndne_f16 = 0x5E, v_fract_f16 = 0x5F, v_sin_f16 = 0x60, v_cos_f16 = 0x61,
            v_sat_pk_u8_i16 = 0x62, v_cvt_norm_i16_f16 = 0x63, v_cvt_norm_u16_f16 = 0x64,
        );

        self.add_vopc_matrix();

        // VOP3 ternary arithmetic, bitfield, f64, 16-bit, and lane permute ops
        ops!(self, Vop3 =>
            v_mad_legacy_f32 = 0x140, v_mad_f32 = 0x141,
            v_mad_i32_i24 = 0x142, v_mad_u32_u24 = 0x143,
            v_cubeid_f32 = 0x144, v_cubesc_f32 = 0x145,
            v_cubetc_f32 = 0x146, v_cubema_f32 = 0x147,
            v_bfe_u32 = 0x148, v_bfe_i32 = 0x149, v_bfi_b32 = 0x14A,
            v_fma_f32 = 0x14B, v_fma_f64 = 0x14C, v_lerp_u8 = 0x14D,
            v_alignbit_b32 = 0x14E, v_alignbyte_b32 = 0x14F, v_mullit_f32 = 0x150,
            v_min3_f32 = 0x151, v_min3_i32 = 0x152, v_min3_u32 = 0x153,
            v_max3_f32 = 0x154, v_max3_i32 = 0x155, v_max3_u32 = 0x156,
            v_med3_f32 = 0x157, v_med3_i32 = 0x158, v_med3_u32 = 0x159,
            v_sad_u8 = 0x15A, v_sad_hi_u8 = 0x15B, v_sad_u16 = 0x15C, v_sad_u32 = 0x15D,
            v_cvt_pk_u8_f32 = 0x15E, v_div_fixup_f32 = 0x15F, v_div_fixup_f64 = 0x160,
            v_add_f64 = 0x164, v_mul_f64 = 0x165, v_min_f64 = 0x166, v_max_f64 = 0x167,
            v_ldexp_f64 = 0x168,
            v_mul_lo_u32 = 0x169, v_mul_hi_u32 = 0x16A,
            v_mul_lo_i32 = 0x16B, v_mul_hi_i32 = 0x16C,
            v_div_scale_f32 = 0x16D, v_div_scale_f64 = 0x16E,
            v_div_fmas_f32 = 0x16F, v_div_fmas_f64 = 0x170,
            v_msad_u8 = 0x171, v_qsad_pk_u16_u8 = 0x172,
            v_mqsad_pk_u16_u8 = 0x173, v_trig_preop_f64 = 0x174, v_mqsad_u32_u8 = 0x175,
            v_mad_u64_u32 = 0x176, v_mad_i64_i32 = 0x177, v_xor3_b32 = 0x178,
            v_lshlrev_b64 = 0x2FF, v_lshrrev_b64 = 0x300, v_ashrrev_i64 = 0x301,
            v_add_nc_u16 = 0x303, v_sub_nc_u16 = 0x304, v_mul_lo_u16 = 0x305,
            v_lshrrev_b16 = 0x307, v_ashrrev_i16 = 0x308,
            v_max_u16 = 0x309, v_max_i16 = 0x30A, v_min_u16 = 0x30B, v_min_i16 = 0x30C,
            v_add_nc_i16 = 0x30D, v_sub_nc_i16 = 0x30E,
            v_add_co_u32 = 0x30F, v_sub_co_u32 = 0x310, v_subrev_co_u32 = 0x319,
            v_pack_b32_f16 = 0x311,
            v_cvt_pknorm_i16_f16 = 0x312, v_cvt_pknorm_u16_f16 = 0x313,
            v_lshlrev_b16 = 0x314,
            v_mad_u16 = 0x340, v_mad_i16 = 0x35E,
            v_interp_p1ll_f16 = 0x342, v_interp_p1lv_f16 = 0x343, v_interp_p2_f16 = 0x35A,
            v_perm_b32 = 0x344, v_xad_u32 = 0x345,
            v_lshl_add_u32 = 0x346, v_add_lshl_u32 = 0x347,
            v_fma_f16 = 0x34B, v_div_fixup_f16 = 0x35F,
            v_min3_f16 = 0x351, v_min3_i16 = 0x352, v_min3_u16 = 0x353,
            v_max3_f16 = 0x354, v_max3_i16 = 0x355, v_max3_u16 = 0x356,
            v_med3_f16 = 0x357, v_med3_i16 = 0x358, v_med3_u16 = 0x359,
            v_readlane_b32 = 0x360, v_writelane_b32 = 0x361,
            v_ldexp_f32 = 0x362, v_bfm_b32 = 0x363, v_bcnt_u32_b32 = 0x364,
            v_mbcnt_lo_u32_b32 = 0x365, v_mbcnt_hi_u32_b32 = 0x366,
            v_cvt_pknorm_i16_f32 = 0x368, v_cvt_pknorm_u16_f32 = 0x369,
            v_cvt_pk_u16_u32 = 0x36A, v_cvt_pk_i16_i32 = 0x36B,
            v_add3_u32 = 0x36D, v_lshl_or_b32 = 0x36F,
            v_and_or_b32 = 0x371, v_or3_b32 = 0x372,
            v_mad_u32_u16 = 0x373, v_mad_i32_i16 = 0x375,
            v_sub_nc_i32 = 0x376, v_add_nc_i32 = 0x37F,
            v_permlane16_b32 = 0x377, v_permlanex16_b32 = 0x378,
        );

        // VOP3P packed 16-bit, dot-product, and mixed-precision FMA
        ops!(self, Vop3p =>
            v_pk_mad_i16 = 0x00, v_pk_mul_lo_u16 = 0x01, v_pk_add_i16 = 0x02,
            v_pk_sub_i16 = 0x03, v_pk_lshlrev_b16 = 0x04, v_pk_lshrrev_b16 = 0x05,
            v_pk_ashrrev_i16 = 0x06, v_pk_max_i16 = 0x07, v_pk_min_i16 = 0x08,
            v_pk_mad_u16 = 0x09, v_pk_add_u16 = 0x0A, v_pk_sub_u16 = 0x0B,
            v_pk_max_u16 = 0x0C, v_pk_min_u16 = 0x0D,
            v_pk_fma_f16 = 0x0E, v_pk_add_f16 = 0x0F, v_pk_mul_f16 = 0x10,
            v_pk_min_f16 = 0x11, v_pk_max_f16 = 0x12,
            v_dot2_f32_f16 = 0x13, v_dot2_i32_i16 = 0x14, v_dot2_u32_u16 = 0x15,
            v_dot4_i32_i8 = 0x16, v_dot4_u32_u8 = 0x17, v_dot8_u32_u4 = 0x19,
            v_fma_mix_f32 = 0x20, v_fma_mixlo_f16 = 0x21, v_fma_mixhi_f16 = 0x22,
        );

        ops!(self, Vintrp =>
            v_interp_p1_f32 = 0x00, v_interp_p2_f32 = 0x01, v_interp_mov_f32 = 0x02,
        );
    }

    const fn add_ds_family(&mut self) {
        const OPS: [&[u8]; 13] = [
            b"add", b"sub", b"rsub", b"inc", b"dec", b"min", b"max", b"min", b"max", b"and", b"or",
            b"xor", b"mskor",
        ];
        const TYS32: [&[u8]; 13] = [
            b"u32", b"u32", b"u32", b"u32", b"u32", b"i32", b"i32", b"u32", b"u32", b"b32", b"b32",
            b"b32", b"b32",
        ];
        const TYS64: [&[u8]; 13] = [
            b"u64", b"u64", b"u64", b"u64", b"u64", b"i64", b"i64", b"u64", b"u64", b"b64", b"b64",
            b"b64", b"b64",
        ];
        const GROUPS: [(u16, &[u8], bool, usize); 6] = [
            (0x00, b"", false, 13),
            (0x20, b"_rtn", false, 13),
            (0x80, b"_src2", false, 12),
            (0x40, b"", true, 13),
            (0x60, b"_rtn", true, 13),
            (0xC0, b"_src2", true, 12),
        ];
        let mut g = 0;
        while g < GROUPS.len() {
            let (base, mid, wide, count) = GROUPS[g];
            let mut i = 0;
            while i < count {
                let ty = if wide { TYS64[i] } else { TYS32[i] };
                self.insert_parts(
                    Encoding::Ds,
                    base + i as u16,
                    &[b"ds_", OPS[i], mid, b"_", ty],
                );
                i += 1;
            }
            g += 1;
        }

        ops!(self, Ds =>
            ds_write_b32 = 0x0D, ds_write2_b32 = 0x0E, ds_write2st64_b32 = 0x0F,
            ds_write_b8 = 0x1E, ds_write_b16 = 0x1F,
            ds_write_b64 = 0x4D, ds_write2_b64 = 0x4E, ds_write2st64_b64 = 0x4F,
            ds_write_src2_b32 = 0x8D, ds_write_src2_b64 = 0xCD,
            ds_write_b8_d16_hi = 0xA0, ds_write_b16_d16_hi = 0xA1,
            ds_write_addtid_b32 = 0xB0, ds_write_b96 = 0xDE, ds_write_b128 = 0xDF,
            ds_read_b32 = 0x36, ds_read2_b32 = 0x37, ds_read2st64_b32 = 0x38,
            ds_read_i8 = 0x39, ds_read_u8 = 0x3A, ds_read_i16 = 0x3B, ds_read_u16 = 0x3C,
            ds_read_b64 = 0x76, ds_read2_b64 = 0x77, ds_read2st64_b64 = 0x78,
            ds_read_u8_d16 = 0xA2, ds_read_u8_d16_hi = 0xA3,
            ds_read_i8_d16 = 0xA4, ds_read_i8_d16_hi = 0xA5,
            ds_read_u16_d16 = 0xA6, ds_read_u16_d16_hi = 0xA7,
            ds_read_addtid_b32 = 0xB1, ds_read_b96 = 0xFE, ds_read_b128 = 0xFF,
            ds_cmpst_b32 = 0x10, ds_cmpst_f32 = 0x11, ds_min_f32 = 0x12, ds_max_f32 = 0x13,
            ds_nop = 0x14, ds_add_f32 = 0x15,
            ds_cmpst_rtn_b32 = 0x30, ds_cmpst_rtn_f32 = 0x31,
            ds_min_rtn_f32 = 0x32, ds_max_rtn_f32 = 0x33, ds_wrap_rtn_b32 = 0x34,
            ds_add_rtn_f32 = 0x55, ds_min_src2_f32 = 0x92, ds_max_src2_f32 = 0x93,
            ds_add_src2_f32 = 0x95,
            ds_cmpst_b64 = 0x50, ds_cmpst_f64 = 0x51, ds_min_f64 = 0x52, ds_max_f64 = 0x53,
            ds_cmpst_rtn_b64 = 0x70, ds_cmpst_rtn_f64 = 0x71,
            ds_min_rtn_f64 = 0x72, ds_max_rtn_f64 = 0x73,
            ds_min_src2_f64 = 0xD2, ds_max_src2_f64 = 0xD3,
            ds_wrxchg_rtn_b32 = 0x2D, ds_wrxchg2_rtn_b32 = 0x2E, ds_wrxchg2st64_rtn_b32 = 0x2F,
            ds_wrxchg_rtn_b64 = 0x6D, ds_wrxchg2_rtn_b64 = 0x6E, ds_wrxchg2st64_rtn_b64 = 0x6F,
            ds_condxchg32_rtn_b64 = 0x7E,
            ds_swizzle_b32 = 0x35, ds_permute_b32 = 0xB2, ds_bpermute_b32 = 0xB3,
            ds_consume = 0x3D, ds_append = 0x3E, ds_ordered_count = 0x3F,
            ds_gws_sema_release_all = 0x18, ds_gws_init = 0x19, ds_gws_sema_v = 0x1A,
            ds_gws_sema_br = 0x1B, ds_gws_sema_p = 0x1C, ds_gws_barrier = 0x1D,
        );
    }

    const fn add_vmem_common(
        &mut self,
        enc: Encoding,
        prefix: &[u8],
        include_atomics: bool,
        has_csub: bool,
    ) {
        const LDST: [(u16, &[u8]); 22] = [
            (0x08, b"load_ubyte"),
            (0x09, b"load_sbyte"),
            (0x0A, b"load_ushort"),
            (0x0B, b"load_sshort"),
            (0x0C, b"load_dword"),
            (0x0D, b"load_dwordx2"),
            (0x0E, b"load_dwordx4"),
            (0x0F, b"load_dwordx3"),
            (0x18, b"store_byte"),
            (0x19, b"store_byte_d16_hi"),
            (0x1A, b"store_short"),
            (0x1B, b"store_short_d16_hi"),
            (0x1C, b"store_dword"),
            (0x1D, b"store_dwordx2"),
            (0x1E, b"store_dwordx4"),
            (0x1F, b"store_dwordx3"),
            (0x20, b"load_ubyte_d16"),
            (0x21, b"load_ubyte_d16_hi"),
            (0x22, b"load_sbyte_d16"),
            (0x23, b"load_sbyte_d16_hi"),
            (0x24, b"load_short_d16"),
            (0x25, b"load_short_d16_hi"),
        ];
        let mut i = 0;
        while i < LDST.len() {
            self.insert_parts(enc, LDST[i].0, &[prefix, LDST[i].1]);
            i += 1;
        }
        if !include_atomics {
            return;
        }

        const ATOMIC_TAIL: [(u16, &[u8]); 16] = [
            (0x00, b"atomic_swap"),
            (0x01, b"atomic_cmpswap"),
            (0x02, b"atomic_add"),
            (0x03, b"atomic_sub"),
            (0x05, b"atomic_smin"),
            (0x06, b"atomic_umin"),
            (0x07, b"atomic_smax"),
            (0x08, b"atomic_umax"),
            (0x09, b"atomic_and"),
            (0x0A, b"atomic_or"),
            (0x0B, b"atomic_xor"),
            (0x0C, b"atomic_inc"),
            (0x0D, b"atomic_dec"),
            (0x0E, b"atomic_fcmpswap"),
            (0x0F, b"atomic_fmin"),
            (0x10, b"atomic_fmax"),
        ];
        if has_csub {
            self.insert_parts(enc, 0x34, &[prefix, b"atomic_csub"]);
        }
        let mut a = 0;
        while a < ATOMIC_TAIL.len() {
            let (off, name) = ATOMIC_TAIL[a];
            self.insert_parts(enc, 0x30 + off, &[prefix, name]);
            self.insert_parts(enc, 0x50 + off, &[prefix, name, b"_x2"]);
            a += 1;
        }
    }

    const fn add_buffer_families(&mut self) {
        const CHANS: [&[u8]; 4] = [b"x", b"xy", b"xyz", b"xyzw"];
        let mut c = 0;
        while c < 4 {
            self.insert_parts(
                Encoding::Mubuf,
                c as u16,
                &[b"buffer_load_format_", CHANS[c]],
            );
            self.insert_parts(
                Encoding::Mubuf,
                4 + c as u16,
                &[b"buffer_store_format_", CHANS[c]],
            );
            self.insert_parts(
                Encoding::Mubuf,
                0x80 + c as u16,
                &[b"buffer_load_format_d16_", CHANS[c]],
            );
            self.insert_parts(
                Encoding::Mubuf,
                0x84 + c as u16,
                &[b"buffer_store_format_d16_", CHANS[c]],
            );
            self.insert_parts(
                Encoding::Mtbuf,
                c as u16,
                &[b"tbuffer_load_format_", CHANS[c]],
            );
            self.insert_parts(
                Encoding::Mtbuf,
                4 + c as u16,
                &[b"tbuffer_store_format_", CHANS[c]],
            );
            self.insert_parts(
                Encoding::Mtbuf,
                8 + c as u16,
                &[b"tbuffer_load_format_d16_", CHANS[c]],
            );
            self.insert_parts(
                Encoding::Mtbuf,
                12 + c as u16,
                &[b"tbuffer_store_format_d16_", CHANS[c]],
            );
            c += 1;
        }
        self.add_vmem_common(Encoding::Mubuf, b"buffer_", true, true);
        ops!(self, Mubuf =>
            buffer_load_format_d16_hi_x = 0x26, buffer_store_format_d16_hi_x = 0x27,
            buffer_gl0_inv = 0x71, buffer_gl1_inv = 0x72,
        );
        self.add_vmem_common(Encoding::Flat, b"flat_", true, false);
        self.add_vmem_common(Encoding::Global, b"global_", true, true);
        ops!(self, Global =>
            global_load_dword_addtid = 0x16, global_store_dword_addtid = 0x17,
        );
        self.add_vmem_common(Encoding::Scratch, b"scratch_", false, false);
    }

    const fn add_mimg_family(&mut self) {
        const SAMPLE_MODS: [&[u8]; 8] =
            [b"", b"_cl", b"_d", b"_d_cl", b"_l", b"_b", b"_b_cl", b"_lz"];
        const O_BITS: [(u16, &[u8]); 2] = [(0x00, b""), (0x10, b"_o")];
        const C_BITS: [(u16, &[u8]); 2] = [(0x00, b""), (0x08, b"_c")];
        const CL_BITS: [(u16, &[u8]); 2] = [(0x00, b""), (0x01, b"_cl")];

        let mut oi = 0;
        while oi < 2 {
            let (ob, osfx) = O_BITS[oi];
            let mut ci = 0;
            while ci < 2 {
                let (cb, cpfx) = C_BITS[ci];
                let mut mi = 0;
                while mi < 8 {
                    self.insert_parts(
                        Encoding::Mimg,
                        0x20 + ob + cb + mi as u16,
                        &[b"image_sample", cpfx, SAMPLE_MODS[mi], osfx],
                    );
                    if mi != 2 && mi != 3 {
                        self.insert_parts(
                            Encoding::Mimg,
                            0x40 + ob + cb + mi as u16,
                            &[b"image_gather4", cpfx, SAMPLE_MODS[mi], osfx],
                        );
                    }
                    mi += 1;
                }
                let mut cli = 0;
                while cli < 2 {
                    let (clb, clsfx) = CL_BITS[cli];
                    self.insert_parts(
                        Encoding::Mimg,
                        0x68 + (oi as u16) * 4 + (ci as u16) * 2 + clb,
                        &[b"image_sample", cpfx, b"_cd", clsfx, osfx],
                    );
                    self.insert_parts(
                        Encoding::Mimg,
                        0xA2 + ob + cb + clb,
                        &[b"image_sample", cpfx, b"_d", clsfx, osfx, b"_g16"],
                    );
                    cli += 1;
                }
                ci += 1;
            }
            oi += 1;
        }

        ops!(self, Mimg =>
            image_load = 0x00, image_load_mip = 0x01,
            image_load_pck = 0x02, image_load_pck_sgn = 0x03,
            image_load_mip_pck = 0x04, image_load_mip_pck_sgn = 0x05,
            image_store = 0x08, image_store_mip = 0x09,
            image_store_pck = 0x0A, image_store_mip_pck = 0x0B,
            image_get_resinfo = 0x0E, image_get_lod = 0x60, image_msaa_load = 0x80,
            image_atomic_swap = 0x0F, image_atomic_cmpswap = 0x10,
            image_atomic_add = 0x11, image_atomic_sub = 0x12,
            image_atomic_smin = 0x14, image_atomic_umin = 0x15,
            image_atomic_smax = 0x16, image_atomic_umax = 0x17,
            image_atomic_and = 0x18, image_atomic_or = 0x19, image_atomic_xor = 0x1A,
            image_atomic_inc = 0x1B, image_atomic_dec = 0x1C,
            image_atomic_fcmpswap = 0x1D, image_atomic_fmin = 0x1E, image_atomic_fmax = 0x1F,
            image_bvh_intersect_ray = 0xE6, image_bvh64_intersect_ray = 0xE7,
        );
    }

    const fn finish(mut self) -> Self {
        self.add_scalar_families();
        self.add_smem_family();
        self.add_vector_families();
        self.add_ds_family();
        self.add_buffer_families();
        self.add_mimg_family();
        self.add(Encoding::Exp, 0, "exp");
        self
    }
}

const BUILT_POOL_LEN: usize = CatalogBuilder::new().finish().used;

/// Exact packed byte size of the contiguous GFX10 mnemonic string pool.
#[cfg(test)]
pub(super) const POOL_LEN: usize = BUILT_POOL_LEN;

/// Total number of dense direct-indexed catalog slots across all 20 encodings.
#[cfg(test)]
pub(super) const CATALOG_SLOTS: usize = TOTAL_SLOTS;

struct PackedCatalog {
    pool: [u8; BUILT_POOL_LEN],
    descs: [u32; TOTAL_SLOTS],
    flags: [u16; TOTAL_SLOTS],
}

static CATALOG: PackedCatalog = {
    let built = CatalogBuilder::new().finish();
    let mut pool = [0u8; BUILT_POOL_LEN];
    let mut i = 0;
    while i < BUILT_POOL_LEN {
        assert!(
            built.pool[i].is_ascii(),
            "GFX10 mnemonic pool must be ASCII"
        );
        pool[i] = built.pool[i];
        i += 1;
    }
    PackedCatalog {
        pool,
        descs: built.descs,
        flags: built.flags,
    }
};

/// Resolves an AMD RDNA 2 / GFX10 opcode mnemonic in O(1) with zero relocations.
#[inline]
pub fn lookup_name(encoding: Encoding, opcode: u16) -> Option<&'static str> {
    let slot = slot_for(encoding, opcode)?;
    let desc = CATALOG.descs[slot];
    if desc == 0 {
        return None;
    }
    let offset = (desc >> 8) as usize;
    let len = (desc & 0xFF) as usize;
    let bytes = &CATALOG.pool[offset..offset + len];
    // SAFETY: Every byte in `CATALOG.pool` is asserted ASCII at compile time.
    Some(unsafe { std::str::from_utf8_unchecked(bytes) })
}

/// Returns compile-time [`IsaFlags`] for `(encoding, opcode)` in O(1), or
/// [`IsaFlags::NONE`] for unmapped opcodes.
#[inline]
pub fn lookup_flags(encoding: Encoding, opcode: u16) -> IsaFlags {
    match slot_for(encoding, opcode) {
        Some(slot) => IsaFlags(CATALOG.flags[slot]),
        None => IsaFlags::NONE,
    }
}
