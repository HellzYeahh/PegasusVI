//! Static-table and code-patch catalog for scaling RAGE parallel command-list
//! recording beyond the Xbox Series build's compiled 5 worker threads.
//!
//! Each recording worker reads its TLS flag byte (`+0x1110`) and worker index
//! byte (`+0x1294`) to address fixed static arrays (indexed either by worker
//! `0..5` or by slot `index + flag` in `0..6`). Adding workers assigns fresh
//! non-overlapping index bytes (`21..=25`), relocates all 52 static tables via
//! `pegasus_loader::move_data`, replays off-worker state setters across added
//! slots, and expands heap-allocated per-worker arrays.

use crate::mip_catalog::DirectCallSite;

type ImgRva = usize;
type ByteSpan = usize;
type ElemStride = usize;
type RefCount = u32;
type TblIndex = usize;
type ByteSlice = &'static [u8];
type OffsetSlice = &'static [usize];
type SignedOffsetSlice = &'static [isize];
type ExtraSiteSlice = &'static [u32];
type DispFieldSlice = &'static [(u32, i32)];

/// Addressing index scheme used by a relocated per-worker static table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexBasis {
    Slot,   // TLS index + recording flag (6 baseline entries: main + 5 workers)
    Worker, // TLS index byte directly (5 baseline worker entries)
    Thread, // sequential recording-worker ordinal (0, 1, 2, ...)
    Rank,   // concurrent task depth / rank at dispatch time
}

/// Public compatibility alias for [`IndexBasis`].
pub use IndexBasis as By;

/// Initialization policy for newly added elements appended past baseline entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitPattern {
    Zero, // zero-initialized bytes
    Ones, // 0xFF-filled bytes (-1 sentinels)
    Copy, // cloned from the last baseline entry after title static init
}

/// Public compatibility alias for [`InitPattern`].
pub use InitPattern as Fill;

/// Relocation descriptor for one per-worker / per-slot static array in `.data`.
#[derive(Debug, Clone, Copy)]
pub struct RelocTableSpec {
    pub rva: ImgRva,
    pub len: ByteSpan,
    pub stride: ElemStride,
    pub rows: OffsetSlice,
    pub by: IndexBasis,
    pub fill: InitPattern,
    pub sites: RefCount,
    pub extra: ExtraSiteSlice,
    pub fields: DispFieldSlice,
    pub fix: OffsetSlice,
}

/// Public compatibility alias for [`RelocTableSpec`].
pub type Table = RelocTableSpec;

/// Verified in-place code patch site `(image_rva, expected_bytes)`.
#[derive(Debug, Clone, Copy)]
pub struct CodePatchSite {
    pub rva: ImgRva,
    pub old: ByteSlice,
}

/// Public compatibility alias for [`CodePatchSite`].
pub type Site = CodePatchSite;

/// Post-call action executed for each added element after an unrolled initializer
/// finishes the last baseline element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrayPostAction {
    Call, // re-invoke the callee with each added element's address
    Copy, // memcpy from the last baseline element into each added element
}

/// Public compatibility alias for [`ArrayPostAction`].
pub use ArrayPostAction as Act;

/// Unrolled per-worker/per-slot constructor or update call targeting the last baseline element.
#[derive(Debug, Clone, Copy)]
pub struct UnrolledInitCall {
    pub call: DirectCallSite,
    pub stride: ElemStride,
    pub by: IndexBasis,
    pub act: ArrayPostAction,
    pub rows: SignedOffsetSlice,
    pub into: Option<TblIndex>,
}

/// Public compatibility alias for [`UnrolledInitCall`].
pub type Built = UnrolledInitCall;

/// Per-slot dynamically allocated viewport pool (`create`, `refresh`, `xmem_new16`, size).
#[derive(Debug, Clone, Copy)]
pub struct ViewportPoolSpec {
    pub table: TblIndex,
    pub create: ImgRva,
    pub refresh: ImgRva,
    pub allocate: ImgRva,
    pub size: ByteSpan,
}

/// Public compatibility alias for [`ViewportPoolSpec`].
pub type SlotViewports = ViewportPoolSpec;

/// Async compute queue object whose trailing per-slot event array must expand.
#[derive(Debug, Clone, Copy)]
pub struct AsyncQueueSpec {
    pub alloc: CodePatchSite,
    pub free: CodePatchSite,
    pub size: ByteSpan,
    pub construct: DirectCallSite,
    pub events_at: ByteSpan,
    pub event_create: ImgRva,
}

/// Public compatibility alias for [`AsyncQueueSpec`].
pub type AsyncQueue = AsyncQueueSpec;

/// Particle manager object containing three inline per-worker arrays relocated to its tail.
#[derive(Debug, Clone, Copy)]
pub struct ParticleArraysSpec {
    pub alloc: CodePatchSite,
    pub free: CodePatchSite,
    pub size: ByteSpan,
    pub constructor: ImgRva,
    pub arrays: [(ByteSpan, ElemStride, u8); 3],
    pub uses: &'static [(ImgRva, TblIndex)],
}

/// Public compatibility alias for [`ParticleArraysSpec`].
pub type Particles = ParticleArraysSpec;

/// Full per-build worker-scaling specification consumed by `apps/pegasus/src/subrender.rs`.
#[derive(Debug, Clone, Copy)]
pub struct WorkerScaleConfig {
    pub tables: &'static [RelocTableSpec],
    pub wait_semaphores: TblIndex,
    pub semaphore_create: ImgRva,
    pub replay: &'static [(ImgRva, u32)],
    pub dirty_words: TblIndex,
    pub run_phases: ImgRva,
    pub count: CodePatchSite,
    pub index_store: CodePatchSite,
    pub tag_index: CodePatchSite,
    pub rank_bounds: [CodePatchSite; 3],
    pub async_compute: CodePatchSite,
    pub async_queue: AsyncQueueSpec,
    pub context_slots: CodePatchSite,
    /// Verified leaf release function for the graphics context slot bitmask (`0x1475ddb7c`).
    pub context_slot_release: CodePatchSite,
    /// Verified inline CAS acquire block for `0x1475ddb7c` (ends immediately before `mov [rsi+0x12300], eax`).
    pub context_slot_acquire: CodePatchSite,
    /// Verified 12-slot context tracker acquire leaf (`0x1475e7eb8`, `0x0FFF`).
    pub tracker_acquire: CodePatchSite,
    /// Verified 12-slot context tracker release leaf (`0x1475e7eb8`).
    pub tracker_release: CodePatchSite,
    pub track_slots: [CodePatchSite; 6],
    pub shadow_views: [CodePatchSite; 2],
    pub track_made: DirectCallSite,
    pub built: &'static [UnrolledInitCall],
    pub slot_viewports: ViewportPoolSpec,
    pub grown: &'static [(CodePatchSite, u32)],
    pub reset: (ImgRva, TblIndex),
    pub particles: ParticleArraysSpec,
    pub flag_at: ByteSpan,
    pub index_at: ByteSpan,
    pub added: ByteSlice,
}

/// Public compatibility alias for [`WorkerScaleConfig`].
pub type Subrender = WorkerScaleConfig;

// -----------------------------------------------------------------------------
// Const builders for compact, strongly-typed retail build definitions
// -----------------------------------------------------------------------------

const ROW0: OffsetSlice = &[0x0];

const fn tbl(
    rva: ImgRva,
    len: ByteSpan,
    stride: ElemStride,
    by: IndexBasis,
    fill: InitPattern,
    sites: RefCount,
) -> RelocTableSpec {
    RelocTableSpec {
        rva,
        len,
        stride,
        rows: ROW0,
        by,
        fill,
        sites,
        extra: &[],
        fields: &[],
        fix: &[],
    }
}

const fn tbl_rows(
    rva: ImgRva,
    len: ByteSpan,
    stride: ElemStride,
    rows: OffsetSlice,
    by: IndexBasis,
    fill: InitPattern,
    sites: RefCount,
) -> RelocTableSpec {
    RelocTableSpec {
        rva,
        len,
        stride,
        rows,
        by,
        fill,
        sites,
        extra: &[],
        fields: &[],
        fix: &[],
    }
}

const fn site(rva: ImgRva, old: ByteSlice) -> CodePatchSite {
    CodePatchSite { rva, old }
}

const fn call5(rva: ImgRva, bytes: [u8; 5]) -> DirectCallSite {
    DirectCallSite { rva, bytes }
}

const fn vp_copy_worker(rva: ImgRva, bytes: [u8; 5], rows: &'static [isize]) -> UnrolledInitCall {
    UnrolledInitCall {
        call: call5(rva, bytes),
        stride: 0x730,
        by: IndexBasis::Worker,
        act: ArrayPostAction::Copy,
        rows,
        into: None,
    }
}

// -----------------------------------------------------------------------------
// Retail Xbox Series Master (1.0.2.1) verified worker-scaling tables
// -----------------------------------------------------------------------------

const STAGING_TBL_IDX: usize = 0;
const VP_PTRS_TBL_IDX: usize = 3;
const SEMA_TBL_IDX: usize = 13;
const DIRTY_TBL_IDX: usize = 40;
const RESET_TBL_IDX: usize = 47;

const RETAIL_TABLES: &[RelocTableSpec] = &[
    // 0: per-slot staging descriptor SRVs
    tbl(0x75E_75A0, 0x30, 8, IndexBasis::Slot, InitPattern::Zero, 7),
    // 1: per-slot 1280B state with two internal self-pointers
    RelocTableSpec {
        rva: 0x78A_9C00,
        len: 0x1E00,
        stride: 1280,
        rows: ROW0,
        by: IndexBasis::Slot,
        fill: InitPattern::Copy,
        sites: 81,
        extra: &[],
        fields: &[],
        fix: &[0x8, 0x190],
    },
    // 2..=6: worker viewports, slot viewport pointers, multi-row worker objects, large slot state
    tbl(
        0x84A_3600,
        0x23F0,
        1840,
        IndexBasis::Worker,
        InitPattern::Zero,
        11,
    ),
    tbl(0x876_69C0, 0x38, 8, IndexBasis::Slot, InitPattern::Zero, 53),
    tbl(
        0x876_7770,
        0x23F0,
        1840,
        IndexBasis::Worker,
        InitPattern::Zero,
        17,
    ),
    tbl_rows(
        0x877_03E0,
        0xDA70,
        3728,
        &[0x0, 0x48D0, 0x91A0],
        IndexBasis::Worker,
        InitPattern::Copy,
        79,
    ),
    tbl(
        0x8FE_F390,
        0x14040,
        13664,
        IndexBasis::Slot,
        InitPattern::Copy,
        13,
    ),
    // 7..=10: vbuf index, 3-row slot mask records, embedded u32/qword worker arrays
    tbl(
        0x689_1A10,
        0x14,
        4,
        IndexBasis::Worker,
        InitPattern::Ones,
        4,
    ),
    tbl_rows(
        0x75E_AC00,
        0x58,
        4,
        &[0x0, 0x1C, 0x38],
        IndexBasis::Slot,
        InitPattern::Copy,
        17,
    ),
    RelocTableSpec {
        rva: 0x84D_CBA8,
        len: 0x14,
        stride: 4,
        rows: ROW0,
        by: IndexBasis::Worker,
        fill: InitPattern::Zero,
        sites: 5,
        extra: &[],
        fields: &[(0x53_755E, 0x1E8), (0x4EA_6662, 0x1E8), (0x55B_C90D, 0x1E8)],
        fix: &[],
    },
    RelocTableSpec {
        rva: 0x9DD_8F38,
        len: 0x28,
        stride: 8,
        rows: ROW0,
        by: IndexBasis::Worker,
        fill: InitPattern::Zero,
        sites: 0,
        extra: &[0x533_8D1A],
        fields: &[],
        fix: &[],
    },
    // 11..=17: slot u32s, worker flags, wait semaphores (13), pass vbuf state, slot flags
    tbl(0x68B_6EA0, 0x18, 4, IndexBasis::Slot, InitPattern::Copy, 3),
    tbl(0x6B4_D702, 0x5, 1, IndexBasis::Worker, InitPattern::Zero, 3),
    tbl(
        0x75D_EFC0,
        0x28,
        8,
        IndexBasis::Thread,
        InitPattern::Zero,
        12,
    ),
    tbl(
        0x75E_ACC0,
        0x14,
        4,
        IndexBasis::Worker,
        InitPattern::Zero,
        5,
    ),
    tbl(
        0x75E_ACE0,
        0x14,
        4,
        IndexBasis::Worker,
        InitPattern::Zero,
        8,
    ),
    tbl(0x765_8960, 0x6, 1, IndexBasis::Slot, InitPattern::Copy, 3),
    tbl_rows(
        0x77A_EBE8,
        0x12,
        1,
        &[0x0, 0xC],
        IndexBasis::Slot,
        InitPattern::Copy,
        11,
    ),
    // 18..=31: worker render-state & scratch arrays
    tbl(
        0x84A_1030,
        0x23F0,
        1840,
        IndexBasis::Worker,
        InitPattern::Zero,
        8,
    ),
    tbl(
        0x84A_3420,
        0x28,
        8,
        IndexBasis::Worker,
        InitPattern::Zero,
        3,
    ),
    tbl(
        0x852_83E0,
        0x14,
        4,
        IndexBasis::Worker,
        InitPattern::Zero,
        2,
    ),
    tbl(
        0x852_8400,
        0x28,
        8,
        IndexBasis::Worker,
        InitPattern::Zero,
        1,
    ),
    tbl(
        0x852_8430,
        0x28,
        8,
        IndexBasis::Worker,
        InitPattern::Zero,
        2,
    ),
    tbl(
        0x852_8460,
        0x50,
        16,
        IndexBasis::Worker,
        InitPattern::Zero,
        2,
    ),
    tbl(
        0x855_A520,
        0x23F0,
        1840,
        IndexBasis::Worker,
        InitPattern::Zero,
        6,
    ),
    tbl(
        0x855_D060,
        0x23F0,
        1840,
        IndexBasis::Worker,
        InitPattern::Zero,
        6,
    ),
    tbl(0x876_7740, 0x5, 1, IndexBasis::Worker, InitPattern::Zero, 3),
    tbl(0x876_7745, 0x5, 1, IndexBasis::Worker, InitPattern::Zero, 3),
    tbl(
        0x876_FEB0,
        0x140,
        64,
        IndexBasis::Worker,
        InitPattern::Zero,
        3,
    ),
    tbl(
        0x876_FFF0,
        0x50,
        16,
        IndexBasis::Worker,
        InitPattern::Zero,
        3,
    ),
    tbl(
        0x877_0040,
        0x50,
        16,
        IndexBasis::Worker,
        InitPattern::Zero,
        25,
    ),
    tbl(
        0x87B_AA00,
        0x168,
        72,
        IndexBasis::Worker,
        InitPattern::Zero,
        19,
    ),
    // 32..=45: per-slot skeleton, state, and dirty-word tables (40 = dirty)
    tbl(
        0x8FC_A220,
        0x300,
        128,
        IndexBasis::Slot,
        InitPattern::Copy,
        96,
    ),
    tbl(
        0x8FC_A520,
        0x198,
        68,
        IndexBasis::Slot,
        InitPattern::Copy,
        30,
    ),
    tbl(
        0x8FC_A6C0,
        0x7F8,
        340,
        IndexBasis::Slot,
        InitPattern::Copy,
        28,
    ),
    tbl(
        0x8FC_AEC0,
        0x2FE8,
        2044,
        IndexBasis::Slot,
        InitPattern::Copy,
        132,
    ),
    tbl(
        0x8FC_DEB0,
        0xF60,
        656,
        IndexBasis::Slot,
        InitPattern::Copy,
        83,
    ),
    tbl(0x8FC_EE10, 0x48, 12, IndexBasis::Slot, InitPattern::Copy, 8),
    tbl(
        0x8FC_EE60,
        0x6C0,
        288,
        IndexBasis::Slot,
        InitPattern::Copy,
        78,
    ),
    tbl(
        0x8FC_F520,
        0x198,
        68,
        IndexBasis::Slot,
        InitPattern::Copy,
        16,
    ),
    tbl_rows(
        0x8FC_F880,
        0x48,
        4,
        &[0x0, 0x18, 0x30],
        IndexBasis::Slot,
        InitPattern::Copy,
        3251,
    ),
    tbl(0x8FC_F8D4, 0x6, 1, IndexBasis::Slot, InitPattern::Copy, 6),
    tbl(0x8FC_F8E0, 0x18, 4, IndexBasis::Slot, InitPattern::Copy, 12),
    tbl(0x8FC_F900, 0x18, 4, IndexBasis::Slot, InitPattern::Copy, 4),
    tbl(0x908_F660, 0x30, 8, IndexBasis::Slot, InitPattern::Copy, 6),
    tbl(0x908_F690, 0x30, 8, IndexBasis::Slot, InitPattern::Copy, 6),
    // 46..=51: worker resettable arrays (47 = reset), worker bytes/16B, threads & rank budgets
    tbl(
        0x9C3_B750,
        0x14,
        4,
        IndexBasis::Worker,
        InitPattern::Ones,
        4,
    ),
    tbl(
        0x9C3_B770,
        0x14,
        4,
        IndexBasis::Worker,
        InitPattern::Ones,
        9,
    ),
    tbl(
        0xA94_2F20,
        0x5,
        1,
        IndexBasis::Worker,
        InitPattern::Zero,
        17,
    ),
    tbl(
        0xA94_2F30,
        0x50,
        16,
        IndexBasis::Worker,
        InitPattern::Zero,
        7,
    ),
    tbl(
        0x9C3_D670,
        0x140,
        64,
        IndexBasis::Thread,
        InitPattern::Zero,
        5,
    ),
    tbl(0x9C3_D7F0, 0x14, 4, IndexBasis::Rank, InitPattern::Zero, 8),
];

/// Off-worker state setters replayed across added slots (`dirty_mask == 0` -> full call replay;
/// non-zero -> OR `dirty_mask` into added slots' dirty words after return).
const RETAIL_REPLAY_SETTERS: &[(ImgRva, u32)] = &[
    (0x20_6EA0, 0x000),
    (0x20_9050, 0x800),
    (0x8C_BED0, 0x000),
    (0x8C_C5D0, 0x000),
    (0x97_8E60, 0x000),
    (0xA6_89C0, 0x000),
    (0xFF_0120, 0x410),
    (0x103_4A30, 0x000),
    (0x118_1470, 0x000),
    (0x118_18D0, 0x000),
    (0x15B_FC30, 0x000),
    (0x175_E380, 0x000),
    (0x204_FEC0, 0x000),
    (0x205_0590, 0x000),
    (0x205_3340, 0x000),
    (0x205_3670, 0x000),
    (0x205_3D20, 0x000),
    (0x205_43E0, 0x000),
    (0x205_4740, 0x000),
    (0x375_10C0, 0x000),
    (0x375_17B0, 0x000),
    (0x375_21B0, 0x000),
    (0x4E3_5520, 0x000),
    (0x4E5_5390, 0x000),
    (0x4E5_5600, 0x000),
    (0x4E5_5D80, 0x000),
    (0x4E5_65A0, 0x000),
    (0x4E5_7340, 0x000),
    (0x4E7_BD10, 0x000),
    (0x4E9_6E50, 0x000),
    (0x4EF_BE60, 0x000),
    (0x4F1_92A0, 0x100),
    (0x4F1_9610, 0x100),
    (0x4F1_99D0, 0x100),
    (0x4F1_9DC0, 0x100),
    (0x4F4_DC10, 0x000),
    (0x4FA_7AD0, 0x618),
    (0x4FA_8650, 0x000),
    (0x4FA_8840, 0x618),
    (0x500_4200, 0x800),
    (0x500_4850, 0x800),
    (0x500_4C30, 0x800),
    (0x500_50D0, 0x000),
    (0x500_5BC0, 0x800),
    (0x501_78C0, 0x000),
    (0x509_5490, 0x000),
    (0x509_5DE0, 0x000),
    (0x509_6530, 0x000),
    (0x50C_D410, 0x000),
    (0x50C_F790, 0x000),
    (0x50D_2200, 0x000),
    (0x50D_30E0, 0x000),
    (0x50D_3FC0, 0x000),
    (0x50D_4700, 0x000),
    (0x50D_4DC0, 0x000),
    (0x50D_54E0, 0x000),
    (0x50D_6C20, 0x000),
    (0x50D_75D0, 0x000),
    (0x51D_A8C0, 0x000),
    (0x51F_AB80, 0x000),
    (0x521_6120, 0x000),
    (0x521_68A0, 0x000),
    (0x525_C1F0, 0x000),
    (0x525_CB20, 0x000),
    (0x533_9BE0, 0x020),
    (0x533_9F90, 0x000),
    (0x533_A630, 0x000),
    (0x533_ADA0, 0x000),
    (0x533_B480, 0x000),
    (0x533_BB70, 0x000),
    (0x533_C260, 0x000),
    (0x533_C970, 0x000),
    (0x533_D270, 0x000),
    (0x533_DB70, 0x000),
    (0x533_E470, 0x000),
    (0x533_ED70, 0x000),
    (0x533_F4A0, 0x000),
    (0x533_FE70, 0x000),
    (0x534_0B70, 0x000),
    (0x534_1290, 0x000),
    (0x534_19F0, 0x000),
    (0x534_2B30, 0x000),
    (0x534_3C80, 0x000),
    (0x53B_3B70, 0x000),
    (0x53C_8630, 0x000),
    (0x53C_8F20, 0x000),
    (0x53C_B980, 0x000),
    (0x550_DC10, 0x000),
    (0x557_CD60, 0x000),
    (0x557_D730, 0x000),
    (0x557_DE80, 0x000),
    (0x557_E540, 0x000),
    (0x557_EC50, 0x000),
    (0x557_F310, 0x000),
    (0x557_F9D0, 0x000),
    (0x558_0080, 0x000),
    (0x558_0730, 0x000),
    (0x558_0DE0, 0x000),
    (0x558_1630, 0x000),
    (0x558_1DC0, 0x000),
];

/// Displacement field RVAs inside the particle manager referencing its 3 inline worker arrays.
const RETAIL_PARTICLE_USES: &[(ImgRva, TblIndex)] = &[
    (0x00C_530A, 0),
    (0x4DE_565F, 0),
    (0x4F5_DD35, 0),
    (0x00C_5335, 1),
    (0x04A_A60D, 1),
    (0x04A_A666, 1),
    (0x04A_A698, 1),
    (0x4F5_DD60, 1),
    (0x533_8C0E, 2),
];

const SINGLE_ROW: &[isize] = &[0];
const TRIPLE_VP_ROWS: &[isize] = &[-0x23F0, 0, 0x23F0];

const RETAIL_UNROLLED_CALLS: &[UnrolledInitCall] = &[
    vp_copy_worker(0x325_219D, [0xE8, 0xFE, 0xF5, 0xF7, 0x01], SINGLE_ROW),
    vp_copy_worker(0x32B_2E09, [0xE8, 0x92, 0xE9, 0xF1, 0x01], SINGLE_ROW),
    vp_copy_worker(0x32B_439B, [0xE8, 0x00, 0xD4, 0xF1, 0x01], SINGLE_ROW),
    vp_copy_worker(0x106_5E98, [0xE8, 0x03, 0xB9, 0x16, 0x04], SINGLE_ROW),
    vp_copy_worker(0x354_C846, [0xE8, 0x55, 0x4F, 0xC8, 0x01], SINGLE_ROW),
    vp_copy_worker(0x106_5707, [0xE8, 0x54, 0xAE, 0xED, 0x04], SINGLE_ROW),
    vp_copy_worker(0x01D_C3DE, [0xE8, 0x5D, 0x57, 0xFF, 0x04], SINGLE_ROW),
    vp_copy_worker(0x5D4_48D7, [0xE8, 0xC4, 0xCE, 0x48, 0xFF], SINGLE_ROW),
    vp_copy_worker(0x32B_5CB1, [0xE8, 0xEA, 0xBA, 0xF1, 0x01], SINGLE_ROW),
    vp_copy_worker(0x1D1_8650, [0xE8, 0x0B, 0x7F, 0x22, 0x04], SINGLE_ROW),
    vp_copy_worker(0x5C0_C668, [0xE8, 0x33, 0x51, 0x5C, 0xFF], SINGLE_ROW),
    vp_copy_worker(0x5C0_C6A4, [0xE8, 0xF7, 0x50, 0x5C, 0xFF], SINGLE_ROW),
    vp_copy_worker(0x5C0_C6E0, [0xE8, 0xBB, 0x50, 0x5C, 0xFF], SINGLE_ROW),
    vp_copy_worker(0x200_EC63, [0xE8, 0xE8, 0x6B, 0x34, 0x03], SINGLE_ROW),
    vp_copy_worker(0x557_74CC, [0xE8, 0x7F, 0xE3, 0xDD, 0xFF], SINGLE_ROW),
    vp_copy_worker(0x0CD_FE4D, [0xE8, 0x0E, 0x07, 0x26, 0x05], SINGLE_ROW),
    vp_copy_worker(0x065_4996, [0xE8, 0xA5, 0xD1, 0xB7, 0x04], TRIPLE_VP_ROWS),
    UnrolledInitCall {
        call: call5(0x247_92E5, [0xE8, 0x76, 0x4B, 0xBF, 0xFD]),
        stride: 8,
        by: IndexBasis::Slot,
        act: ArrayPostAction::Call,
        rows: SINGLE_ROW,
        into: Some(STAGING_TBL_IDX),
    },
];

const RETAIL_GROWN_PHASE_OBJS: &[(CodePatchSite, u32)] = &[
    (site(0x1D8_86E7, &[0xB9, 0x90, 0x2B, 0x00, 0x00]), 0x0_D0C0),
    (site(0x32B_0B04, &[0xBA, 0x90, 0x2B, 0x00, 0x00]), 0x0_D0C0),
    (site(0x1D8_8669, &[0xB9, 0xE0, 0x2B, 0x00, 0x00]), 0x0_D100),
    (site(0x32B_9E34, &[0xBA, 0xE0, 0x2B, 0x00, 0x00]), 0x0_D100),
    (site(0x1D8_85FF, &[0xB9, 0x60, 0x99, 0x00, 0x00]), 0x0_D0F0),
    (site(0x329_B604, &[0xBA, 0x60, 0x99, 0x00, 0x00]), 0x0_D0F0),
    (site(0x1D8_81A5, &[0xB9, 0xC0, 0x73, 0x00, 0x00]), 0x1_4030),
    (site(0x329_6154, &[0xBA, 0xC0, 0x73, 0x00, 0x00]), 0x1_4030),
];

const RETAIL_RANK_BOUNDS: [CodePatchSite; 3] = [
    site(0x055C_C060, &[0x41, 0x83, 0xF9, 0x04]),
    site(0x055C_C066, &[0x41, 0x83, 0xFA, 0x04]),
    site(0x04DE_B657, &[0x48, 0x83, 0xF8, 0x04]),
];

const RETAIL_TRACK_SLOTS: [CodePatchSite; 6] = [
    site(0x04DB_D74D, &[0x4D, 0x8B, 0x64, 0xFD, 0x00]),
    site(0x04DB_D7E0, &[0x4D, 0x89, 0x64, 0xFD, 0x00]),
    site(
        0x04DB_D7E9,
        &[0x49, 0xC7, 0x44, 0xFD, 0x28, 0x00, 0x00, 0x00, 0x00],
    ),
    site(0x04DB_E4EF, &[0x4B, 0x8B, 0x5C, 0xE6, 0x28]),
    site(0x04DB_E572, &[0x4B, 0x89, 0x5C, 0xE6, 0x28]),
    site(
        0x04DB_E57C,
        &[0x4B, 0xC7, 0x04, 0xE6, 0x00, 0x00, 0x00, 0x00],
    ),
];

const RETAIL_SHADOW_VIEWS: [CodePatchSite; 2] = [
    site(
        0x0106_4B45,
        &[0x48, 0x8B, 0x04, 0x10, 0x4C, 0x8B, 0x24, 0xC8],
    ),
    site(
        0x0106_5347,
        &[0x48, 0x8B, 0x04, 0x10, 0x4C, 0x8B, 0x3C, 0xC8],
    ),
];

const EXTRA_WORKER_SLOTS: ByteSlice = &[21u8, 22, 23, 24, 25, 26, 27];

/// Verified worker-scaling descriptor for `game_scarlett_master.exe` (1.0.2.1).
pub(crate) const RETAIL_SUBRENDER: WorkerScaleConfig = WorkerScaleConfig {
    tables: RETAIL_TABLES,
    wait_semaphores: SEMA_TBL_IDX,
    semaphore_create: 0x0166_2430,
    replay: RETAIL_REPLAY_SETTERS,
    dirty_words: DIRTY_TBL_IDX,
    run_phases: 0x043C_38A0,
    count: site(
        0x043C_38DC,
        &[0xC7, 0x05, 0x7A, 0x9D, 0x87, 0x05, 0x05, 0x00, 0x00, 0x00],
    ),
    index_store: site(0x043C_41DB, &[0xC6, 0x80, 0x10, 0x11, 0x00, 0x00, 0x01]),
    tag_index: site(
        0x0003_7A5D,
        &[0x44, 0x0F, 0xB6, 0x90, 0x94, 0x12, 0x00, 0x00],
    ),
    rank_bounds: RETAIL_RANK_BOUNDS,
    async_compute: site(0x019F_4F78, &[0xC6, 0x05, 0xDA, 0xE9, 0xF4, 0x08, 0x01]),
    async_queue: AsyncQueueSpec {
        alloc: site(0x0247_89AC, &[0xB9, 0x60, 0x08, 0x00, 0x00]),
        free: site(0x0248_B607, &[0xBA, 0x60, 0x08, 0x00, 0x00]),
        size: 0x0860,
        construct: call5(0x0247_89C8, [0xE8, 0xA3, 0x1C, 0x00, 0x00]),
        events_at: 0x0830,
        event_create: 0x019E_CD00,
    },
    context_slots: site(0x0247_0CE4, &[0xC6, 0x05, 0x91, 0xCE, 0x16, 0x05, 0x1F]),
    context_slot_release: site(
        0x0248_3AB0,
        &[
            0x83, 0xF9, 0xFF, 0x74, 0x11, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC4, 0xE2, 0x71, 0xF7,
            0xC0, 0xF0, 0x08, 0x05, 0xB6, 0xA0, 0x15, 0x05, 0xC3,
        ],
    ),
    context_slot_acquire: site(
        0x0583_645C,
        &[
            0x8A, 0x0D, 0x1A, 0x77, 0xDA, 0x01, 0x89, 0xCA, 0x41, 0x89, 0xC8, 0x89, 0xC8, 0xF6,
            0xDA, 0x20, 0xCA, 0x41, 0x28, 0xD0, 0xF0, 0x44, 0x0F, 0xB0, 0x05, 0x03, 0x77, 0xDA,
            0x01, 0x38, 0xC1, 0x89, 0xC1, 0x75, 0xE3, 0x0F, 0xB6, 0xC2, 0xF3, 0x0F, 0xBD, 0xC8,
            0xB8, 0x1F, 0x00, 0x00, 0x00, 0x29, 0xC8,
        ],
    ),
    tracker_acquire: site(
        0x05EB_21B0,
        &[
            0x66, 0x8B, 0x15, 0x01, 0x5D, 0x73, 0x01, 0xC4, 0xE2, 0x38, 0xF3, 0xDA, 0x41, 0x89,
            0xD1, 0x89, 0xD0, 0x45, 0x29, 0xC1, 0x66, 0xF0, 0x44, 0x0F, 0xB1, 0x0D, 0xEA, 0x5C,
            0x73, 0x01, 0x66, 0x39, 0xC2, 0x89, 0xC2, 0x75, 0xE2, 0x41, 0x0F, 0xB7, 0xC0, 0xBA,
            0x1F, 0x00, 0x00, 0x00, 0xF3, 0x0F, 0xBD, 0xC0, 0x29, 0xC2, 0x89, 0x91, 0x90, 0x21,
            0x01, 0x00, 0xC3,
        ],
    ),
    tracker_release: site(
        0x0247_51C0,
        &[
            0x8A, 0x81, 0x90, 0x21, 0x01, 0x00, 0xBA, 0x01, 0x00, 0x00, 0x00, 0xC4, 0xE2, 0x79,
            0xF7, 0xC2, 0x66, 0xF0, 0x09, 0x05, 0xE0, 0x2C, 0x17, 0x05, 0xC7, 0x81, 0x90, 0x21,
            0x01, 0x00, 0x80, 0x80, 0x80, 0x80, 0xC3,
        ],
    ),
    track_slots: RETAIL_TRACK_SLOTS,
    shadow_views: RETAIL_SHADOW_VIEWS,
    track_made: call5(0x0048_D881, [0xE8, 0xFA, 0x2C, 0xAB, 0x05]),
    built: RETAIL_UNROLLED_CALLS,
    slot_viewports: ViewportPoolSpec {
        table: VP_PTRS_TBL_IDX,
        create: 0x0580_45B0,
        refresh: 0x0249_3310,
        allocate: 0x04F9_7130,
        size: 0x0730,
    },
    grown: RETAIL_GROWN_PHASE_OBJS,
    reset: (0x0051_1AF0, RESET_TBL_IDX),
    particles: ParticleArraysSpec {
        alloc: site(0x015E_08D1, &[0xB9, 0xB0, 0xB7, 0x02, 0x00]),
        free: site(0x04AD_E444, &[0xBA, 0xB0, 0xB7, 0x02, 0x00]),
        size: 0x0002_B7B0,
        constructor: 0x058A_4210,
        arrays: [
            (0x0002_95E8, 4, 0xFF),
            (0x0002_95FC, 4, 0xFF),
            (0x0002_9610, 1, 0x00),
        ],
        uses: RETAIL_PARTICLE_USES,
    },
    flag_at: 0x0000_1110,
    index_at: 0x0000_1294,
    added: EXTRA_WORKER_SLOTS,
};

/// Verified RAGE subrender ring and worker-dispatch hook descriptor for
/// Longest-Processing-Time-First (LPT) scheduling (`PEGASUS_LPT_DISPATCH`).
#[derive(Debug, Clone, Copy)]
pub struct SubrenderSchedSpec {
    /// `call 0x1455cc030` inside `frame_run_render_phases` initializing slot `r12` (`slot_idx = r9d`).
    pub slot_init_call: DirectCallSite,
    /// `call 0x144e9b640` locking the worker ring right before pushing `NULL` end-of-batch sentinels.
    pub sentinel_lock_call: DirectCallSite,
    /// `call 0x144e9b640` locking the worker ring inside the Subrender worker pop path.
    pub worker_pop_lock_call: DirectCallSite,
    /// `call 0x1443c4370` executing the popped drawlist slot on the Subrender worker thread.
    pub worker_exec_slot_call: DirectCallSite,
    /// Image RVA of the 128-entry circular pointer ring (`[usize; 128]`).
    pub ring_entries_rva: ImgRva,
    /// Image RVA of the ring consumer read cursor (`u32`, incremented before reading).
    pub ring_read_idx_rva: ImgRva,
    /// Image RVA of the ring live item count (`u32`, `0..=128`).
    pub ring_count_rva: ImgRva,
    /// Image RVA of the 128-entry parallel slot table (`0x30` stride, drained in `0..r12` order).
    pub slot_table_rva: ImgRva,
    /// Number of entries in both the ring buffer and the slot table.
    pub ring_capacity: usize,
    /// Byte stride of each entry in the slot table.
    pub slot_stride: usize,
    /// Byte offset of `type_id: u32` inside each slot-table entry.
    pub slot_type_id_offset: usize,
    /// Byte offset of the worker index byte inside the title's static TLS block (`0` = Worker 0).
    pub tls_worker_index_offset: usize,
    /// Image RVA of RAGE's `wake_worker(u32 *budget_word)` (`0x140019CE0`), whose stock
    /// non-atomic `and dword ptr [rcx], 0x0fffffff` races with concurrent `lock xadd`
    /// (`DL_END_DRAW` bit 25 at `0x1455ACF16`) and `lock cmpxchg` (`budget_redistribute`
    /// at `0x144DEB6BF`).
    pub wake_worker_rva: ImgRva,
    /// Exact 8-byte entry prefix at `wake_worker_rva`:
    /// `mov eax, [rcx]; and dword ptr [rcx], 0x0fffffff`.
    pub wake_worker_head: [u8; 8],
    /// Exact 19-byte tail at `wake_worker_rva + 15` (immediately after the 7-byte
    /// `lea rcx, [rip + disp32]` semaphore-table load which `worker_scaling` may relocate).
    pub wake_worker_tail: [u8; 19],
    /// Image RVA of RAGE's `ReleaseSemaphore(sem, count)` tail-call target (`0x144DAA220`).
    pub release_sem_rva: ImgRva,
}

/// Verified LPT subrender scheduling addresses and exact 5-byte call sites for
/// retail `game_scarlett_master.exe` (1.0.2.1).
pub const RETAIL_SUBRENDER_SCHED: SubrenderSchedSpec = SubrenderSchedSpec {
    slot_init_call: call5(0x043C_3C67, [0xE8, 0xC4, 0x83, 0x20, 0x01]),
    sentinel_lock_call: call5(0x043C_3B41, [0xE8, 0xFA, 0x7A, 0xAD, 0x00]),
    worker_pop_lock_call: call5(0x043C_42AC, [0xE8, 0x8F, 0x73, 0xAD, 0x00]),
    worker_exec_slot_call: call5(0x043C_430F, [0xE8, 0x5C, 0x00, 0x00, 0x00]),
    ring_entries_rva: 0x09C3_BA30,
    ring_read_idx_rva: 0x09C3_BE4C,
    ring_count_rva: 0x09C3_BE50,
    slot_table_rva: 0x09C3_BE60,
    ring_capacity: 128,
    slot_stride: 0x30,
    slot_type_id_offset: 0x08,
    tls_worker_index_offset: 0x1294,
    wake_worker_rva: 0x0001_9CE0,
    wake_worker_head: [0x8B, 0x01, 0x81, 0x21, 0xFF, 0xFF, 0xFF, 0x0F],
    wake_worker_tail: [
        0xBA, 0x01, 0x00, 0x00, 0x00, 0xC1, 0xE8, 0x1C, 0xFF, 0xC8, 0x48, 0x8B, 0x0C, 0xC1, 0xE9,
        0x1E, 0x05, 0xD9, 0x04,
    ],
    release_sem_rva: 0x04DA_A220,
};

/// Returns the verified LPT subrender scheduling spec for a known executable build hash.
#[must_use]
pub fn subrender_sched(blake3_hex: &str) -> Option<&'static SubrenderSchedSpec> {
    blake3_hex
        .eq_ignore_ascii_case(crate::RETAIL_SCARLETT_BLAKE3)
        .then_some(&RETAIL_SUBRENDER_SCHED)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retail_worker_scaling_indices_and_call_opcodes_are_consistent() {
        let cfg = &RETAIL_SUBRENDER;
        assert_eq!(cfg.tables.len(), 52);
        assert_eq!(cfg.replay.len(), 100);
        assert_eq!(cfg.particles.uses.len(), 9);
        assert!(cfg.wait_semaphores < cfg.tables.len());
        assert!(cfg.dirty_words < cfg.tables.len());
        assert!(cfg.slot_viewports.table < cfg.tables.len());
        assert!(cfg.reset.1 < cfg.tables.len());
        assert_eq!(cfg.track_made.bytes[0], 0xE8);
        assert_eq!(cfg.async_queue.construct.bytes[0], 0xE8);
        for item in cfg.built {
            assert_eq!(item.call.bytes[0], 0xE8);
            if let Some(tbl_idx) = item.into {
                assert!(tbl_idx < cfg.tables.len());
            }
        }
    }

    #[test]
    fn retail_subrender_sched_call_sites_and_targets_are_verified() {
        let sched = subrender_sched(crate::RETAIL_SCARLETT_BLAKE3).expect("retail sched spec");
        assert!(subrender_sched("0000").is_none());

        let target_of = |site: DirectCallSite| -> usize {
            assert_eq!(site.bytes[0], 0xE8);
            let disp =
                i32::from_le_bytes([site.bytes[1], site.bytes[2], site.bytes[3], site.bytes[4]]);
            site.rva.wrapping_add(5).wrapping_add_signed(disp as isize)
        };
        assert_eq!(target_of(sched.slot_init_call), 0x055C_C030);
        assert_eq!(target_of(sched.sentinel_lock_call), 0x04E9_B640);
        assert_eq!(target_of(sched.worker_pop_lock_call), 0x04E9_B640);
        assert_eq!(target_of(sched.worker_exec_slot_call), 0x043C_4370);
        assert_eq!(sched.ring_capacity, 128);
        assert_eq!(sched.slot_stride, 0x30);
        assert_eq!(sched.slot_type_id_offset, 0x08);
        assert_eq!(sched.tls_worker_index_offset, 0x1294);
        assert_eq!(sched.wake_worker_rva, 0x0001_9CE0);
        assert_eq!(sched.wake_worker_tail[14], 0xE9);
        let wake_jmp_disp = i32::from_le_bytes(sched.wake_worker_tail[15..19].try_into().unwrap());
        let wake_jmp_target =
            (sched.wake_worker_rva + 34).wrapping_add_signed(wake_jmp_disp as isize);
        assert_eq!(wake_jmp_target, sched.release_sem_rva);

        // Verify none of the scheduler ring/slot globals overlap relocated worker-scaling tables.
        let ring_lo = sched.ring_entries_rva;
        let slot_hi = sched.slot_table_rva + sched.ring_capacity * sched.slot_stride;
        for tbl in RETAIL_SUBRENDER.tables {
            let tbl_hi = tbl.rva + tbl.len;
            assert!(
                tbl_hi <= ring_lo || tbl.rva >= slot_hi,
                "relocated table {:#x}..{:#x} overlaps subrender ring/slot globals",
                tbl.rva,
                tbl_hi
            );
        }
    }
}
