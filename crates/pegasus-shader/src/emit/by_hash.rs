//! Per-shader override registry for Xbox Series (`GFX10`) translation.
//!
//! General lowering and wave-emulation passes handle nearly all title shaders;
//! this registry captures the narrow set of per-program overrides dictated by
//! specific console machine-code idioms. Lookups are partitioned into three
//! key spaces matching the inputs available at each compilation phase:
//!
//! 1. **Pre-decode binary patches** ([`CODE`], [`CODE_FULL_RT`]): keyed by
//!    `(byte_len, fnv1a_64)` via [`code_key`] and applied in place by
//!    [`replace_code`] before instruction decoding. Full-RT patches are masked
//!    by [`set_full_rt`] so disabling Full RT leaves base caches untouched.
//! 2. **DXIL-section overrides** ([`Rules`], [`Unread`]): keyed by the
//!    big-endian 64-bit BLAKE3 prefix of the container's `DXIL` chunk.
//! 3. **Container-level overrides** ([`Rule`], [`Lowering`], idle/unwritten LDS
//!    guards, stripped-form dead-wave marks): keyed by the big-endian 64-bit
//!    BLAKE3 prefix of the entire shader container ([`hash`]).
//!
//! Every data file under `emit/by_hash/` begins with `// @pegasus-shader-data`
//! and is excluded from the global compiler fingerprint (`crate::sources`).
//! Per-program shader cache invalidation is driven instead by [`rules_for`],
//! which digests only the active overrides matching a given container.

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::{
    dxbc::{Container, FourCC},
    ir::Reg,
};

/// 64-bit big-endian BLAKE3 prefix identifying a shader container or DXIL chunk.
pub(super) type ShaderHash = u64;
/// Byte length / offset alias for raw GFX10 shader streams.
pub(crate) type ByteLen = usize;

/// Canonical 64-bit FNV-1a offset basis used by [`code_key`].
const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// Canonical 64-bit FNV-1a prime multiplier used by [`code_key`].
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;
/// GFX10 `s_nop 0` instruction word used to pad patched instruction spans.
const GFX10_S_NOP: u32 = 0xBF80_0000;

/// Shadow and raster tile-classification shaders whose packed tile flags are
/// backed by an `R32_UINT` UAV descriptor at user-data slot 4, dword offset 480.
const UINT_TILE_BUFFER_OVERRIDES: &[(ShaderHash, (u8, u32))] = &[
    (0x9991_e29f_eaa2_6e3e, (4, 480)),
    (0x6735_3810_417f_6c19, (4, 480)),
    (0x4e9b_58cc_637d_9272, (4, 480)),
];

/// Declarative builder for hash-set data tables under `emit/by_hash/`.
macro_rules! hash_set {
    (
        $( $prog_hash:literal => $label:literal, )*
    ) => {
        &[ $( $prog_hash, )* ]
    };
}

/// Declarative builder for `(hash, value)` mapping tables under `emit/by_hash/`.
macro_rules! hash_kv_table {
    (
        $( $prog_hash:literal => $value:expr ; $label:literal, )*
    ) => {
        &[ $( ($prog_hash, $value), )* ]
    };
}

/// Declarative builder for instruction-grouped GFX10 machine-code streams.
macro_rules! gfx10_stream {
    (
        $( $pc:literal => [ $( $word:literal ),+ ] $( $note:literal )?, )*
    ) => {
        &[ $( $( $word, )+ )* ]
    };
}

/// Maps readable host-scope identifiers to [`Gfx10Patch::every_host`].
macro_rules! patch_scope {
    (all_hosts) => {
        true
    };
    (wave32_only) => {
        false
    };
}

/// Declarative builder for unconditional pre-decode GFX10 patch tables.
macro_rules! gfx10_patch_table {
    (
        $(
            patch $label:literal {
                program: ($len:literal, $fnv:literal),
                span: $from:literal .. $to:literal,
                scope: $scope:ident,
                body: $words:expr,
            },
        )*
    ) => {
        &[
            $(
                Gfx10Patch {
                    len: $len,
                    fnv: $fnv,
                    from: $from,
                    to: $to,
                    words: $words,
                    every_host: patch_scope!($scope),
                },
            )*
        ]
    };
}

/// Declarative builder for feature-gated Full-RT GFX10 patch tables.
macro_rules! full_rt_patch_table {
    (
        $(
            part $mask:literal => $label:literal {
                program: ($len:literal, $fnv:literal),
                span: $from:literal .. $to:literal,
                scope: $scope:ident,
                body: $words:expr,
            },
        )*
    ) => {
        &[
            $(
                (
                    $mask,
                    Gfx10Patch {
                        len: $len,
                        fnv: $fnv,
                        from: $from,
                        to: $to,
                        words: $words,
                        every_host: patch_scope!($scope),
                    },
                ),
            )*
        ]
    };
}

/// Declarative builder for DXIL-keyed IR/lowering override tables.
macro_rules! dxil_rule_table {
    (
        $(
            $dxil_hash:literal => $label:literal {
                exec_swizzle: $swizzle:expr,
                dead_edges: [
                    $( $join:literal <- $from:literal : [ $( $reg:expr ),+ ], )*
                ],
            },
        )*
    ) => {
        &[
            $(
                DxilRuleRow {
                    dxil_hash: $dxil_hash,
                    overrides: DxilOverrides::from_parts(
                        $swizzle,
                        &[
                            $(
                                DeadJoinEdge {
                                    join: $join,
                                    from: $from,
                                    regs: &[ $( $reg ),+ ],
                                },
                            )*
                        ],
                    ),
                },
            )*
        ]
    };
}

/// Single contiguous GFX10 machine-code patch applied prior to decoding.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Gfx10Patch {
    /// Expected byte length of the unpatched GFX10 instruction stream.
    pub(crate) len: ByteLen,
    /// 64-bit FNV-1a digest of the unpatched GFX10 instruction stream.
    pub(crate) fnv: u64,
    /// Inclusive starting byte offset (dword-aligned) of the patched span.
    pub(crate) from: usize,
    /// Exclusive ending byte offset (dword-aligned) of the patched span.
    pub(crate) to: usize,
    /// Replacement 32-bit instruction words; trailing span space is `s_nop`-padded.
    pub(crate) words: &'static [u32],
    /// `true` to apply on every host GPU; `false` to restrict to Wave32 hosts.
    pub(crate) every_host: bool,
}

/// Crate-visible alias preserving the [`Code`] patch record name.
pub(crate) type Code = Gfx10Patch;

/// Replacement scan kernel for `CS_DefragHeap_ComputeRelocations` (`0x0cc..0x5dc`).
const DEFRAG_SCAN_SEQ: &[u32] = include!("by_hash/defrag_scan.rs");

/// Always-active pre-decode GFX10 code patches.
pub(crate) const CODE: &[Code] = include!("by_hash/code.rs");

/// Feature-gated Full-RT GFX10 patches paired with their activation bitmask.
pub(crate) const CODE_FULL_RT: &[(u32, Code)] = include!("by_hash/code_full_rt.rs");

/// Process-wide bitmask selecting which [`CODE_FULL_RT`] partitions are active.
static ACTIVE_FULL_RT_MASK: AtomicU32 = AtomicU32::new(0);

/// Configures the active Full-RT patch bitmask (`0` disables all Full-RT patches).
///
/// Must be set prior to shader translation so cache keys ([`rules_for`]) and
/// translated binaries observe identical patch sets.
pub fn set_full_rt(parts: u32) {
    ACTIVE_FULL_RT_MASK.store(parts, Ordering::Relaxed);
}

/// Compact identity key for matching raw GFX10 instruction buffers.
#[derive(Clone, Copy)]
struct ProgramFingerprint {
    byte_len: usize,
    fnv64: u64,
}

impl ProgramFingerprint {
    fn from_code(raw_code: &[u8]) -> Self {
        Self {
            byte_len: raw_code.len(),
            fnv64: code_key(raw_code),
        }
    }

    fn matches(self, patch: &Gfx10Patch) -> bool {
        patch.len == self.byte_len && patch.fnv == self.fnv64
    }
}

/// Computes the 64-bit FNV-1a hash of a raw GFX10 shader binary.
pub fn code_key(raw_code: &[u8]) -> u64 {
    let mut state = FNV1A_64_OFFSET;
    for &octet in raw_code {
        state ^= u64::from(octet);
        state = state.wrapping_mul(FNV1A_64_PRIME);
    }
    state
}

/// Iterates [`CODE_FULL_RT`] entries enabled by `mask` in table order.
fn active_full_rt_patches(mask: u32) -> impl Iterator<Item = &'static Gfx10Patch> {
    CODE_FULL_RT
        .iter()
        .filter(move |&&(part_bit, _)| (part_bit & mask) != 0)
        .map(|(_, patch)| patch)
}

/// Iterates all active base and Full-RT patches matching `fp` on this host.
fn matching_code_patches(
    fp: ProgramFingerprint,
    full_rt_mask: u32,
    is_wave32: bool,
) -> impl Iterator<Item = &'static Gfx10Patch> {
    let combined = CODE.iter().chain(active_full_rt_patches(full_rt_mask));
    combined.filter(move |patch| (patch.every_host || is_wave32) && fp.matches(patch))
}

/// Returns how many currently active Full-RT code patches apply to `raw_container`.
pub fn full_rt_stretches(raw_container: &[u8]) -> usize {
    let mask = ACTIVE_FULL_RT_MASK.load(Ordering::Relaxed);
    if mask == 0 {
        return 0;
    }
    let Ok(parsed) = Container::parse(raw_container) else {
        return 0;
    };
    let Ok(program) = super::extract_stage_program(&parsed) else {
        return 0;
    };
    let fp = ProgramFingerprint::from_code(&program.code);
    active_full_rt_patches(mask)
        .filter(|patch| fp.matches(patch))
        .count()
}

/// Applies all matching base and Full-RT GFX10 patches in place before decode.
///
/// The fingerprint is computed once up front so multiple spans on the same
/// binary match against the original unpatched bytes with zero heap allocation.
pub(crate) fn replace_code(code_buf: &mut [u8]) {
    let fp = ProgramFingerprint::from_code(code_buf);
    let mask = ACTIVE_FULL_RT_MASK.load(Ordering::Relaxed);
    let is_wave32 = super::host_uses_wave32();

    for patch in matching_code_patches(fp, mask, is_wave32) {
        let target_span = &mut code_buf[patch.from..patch.to];
        for (word_idx, dst_slot) in target_span.chunks_exact_mut(4).enumerate() {
            let word = patch.words.get(word_idx).copied().unwrap_or(GFX10_S_NOP);
            dst_slot.copy_from_slice(&word.to_le_bytes());
        }
    }
}

/// Computes the big-endian 64-bit prefix of the BLAKE3 digest of `payload`.
fn blake3_prefix_u64(payload: &[u8]) -> ShaderHash {
    let digest = blake3::hash(payload);
    let raw = digest.as_bytes();
    u64::from_be_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ])
}

/// Returns the 64-bit container identifier used across override tables and logs.
pub(super) fn hash(dxbc: &Container) -> ShaderHash {
    blake3_prefix_u64(dxbc.raw)
}

/// Returns the 64-bit DXIL-section key for `dxbc`, if a `DXIL` chunk is present.
fn dxil_section_key(dxbc: &Container) -> Option<ShaderHash> {
    dxbc.part(FourCC::DXIL)
        .map(|part| blake3_prefix_u64(part.data))
}

/// Linear lookup helper for small static `(ShaderHash, V)` tables.
fn lookup_kv<V: Copy>(table: &[(ShaderHash, V)], key: ShaderHash) -> Option<V> {
    for &(entry_key, entry_val) in table {
        if entry_key == key {
            return Some(entry_val);
        }
    }
    None
}

/// Control-flow edge into a join block whose listed registers are provably unread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DeadJoinEdge {
    /// Byte offset of the join block's first instruction.
    pub(super) join: usize,
    /// Byte offset of the predecessor block's first instruction.
    pub(super) from: usize,
    /// Registers carried along `from -> join` that no lane reads downstream.
    pub(super) regs: &'static [Reg],
}

/// DXIL-keyed semantic overrides applied during SSA/DXIL lowering.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct DxilOverrides {
    /// Enforce exact `EXEC`-masked zero returns for `ds_swizzle_b32` reads from inactive lanes.
    pub(super) swizzle_exec: bool,
    /// Join-edge register entries treated as dead during phi liveness analysis.
    pub(super) unread: &'static [DeadJoinEdge],
}

impl DxilOverrides {
    const fn empty() -> Self {
        Self {
            swizzle_exec: false,
            unread: &[],
        }
    }

    const fn from_parts(swizzle_exec: bool, unread: &'static [DeadJoinEdge]) -> Self {
        Self {
            swizzle_exec,
            unread,
        }
    }
}

/// Module-visible alias preserving the [`Rules`] override struct name.
pub(super) type Rules = DxilOverrides;

/// Internal row layout for the DXIL-section override table.
#[derive(Clone, Copy)]
struct DxilRuleRow {
    dxil_hash: ShaderHash,
    overrides: DxilOverrides,
}

const DXIL_RULES: &[DxilRuleRow] = include!("by_hash/rules.rs");

/// Looks up DXIL-keyed lowering overrides for `dxbc`.
pub(super) fn rules(dxbc: &Container) -> DxilOverrides {
    let Some(dxil_hash) = dxil_section_key(dxbc) else {
        return DxilOverrides::empty();
    };
    for row in DXIL_RULES {
        if row.dxil_hash == dxil_hash {
            return row.overrides;
        }
    }
    DxilOverrides::empty()
}

/// Whole-program Wave64-on-Wave32 emulation strategy override.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub(super) enum WaveStrategy {
    /// Single-wave threadgroup widened around cross-lane regions with LDS exchange,
    /// tried ahead of skip-stripping and approximate forms.
    WaveWide = 0,
    /// Pack two console lanes per host thread so one Wave32 executes a full Wave64
    /// without LDS exchanges or extra group barriers.
    LanePairs = 1,
    /// Single-wave threadgroup widened with intact skips, per-lane resource tracking,
    /// and console-branch lowering rules (`with_console_branches`).
    ConsoleBranches = 2,
    /// Single-wave threadgroup widened with intact skips plus scalar-derived
    /// first-lane reconstruction (`with_made`) avoiding unnecessary LDS exchanges.
    WaveWideMade = 3,
    /// Independent Wave32 execution (`with_local_waves`) for allocation-idiom shaders
    /// where each host wave reserves its own output slots.
    LocalWaves = 4,
}

/// Module-visible alias preserving the [`Rule`] strategy enum name.
pub(super) type Rule = WaveStrategy;

const PROGRAM_STRATEGIES: &[(ShaderHash, WaveStrategy)] = include!("by_hash/whole.rs");
const IDLE_LDS_READ_SET: &[ShaderHash] = include!("by_hash/idle_lds_reads.rs");
const UNWRITTEN_LDS_BOUNDS: &[(ShaderHash, u32)] = include!("by_hash/unwritten_lds.rs");
const ALIKE_WAVE_SET: &[ShaderHash] = include!("by_hash/alike.rs");
const HALF_WAVE_LDS_SET: &[ShaderHash] = include!("by_hash/half_wave_lds.rs");
const BATCHED_LANE_READ_SET: &[ShaderHash] = include!("by_hash/batched_lane_reads.rs");
const COUNTED_VIEW_SET: &[ShaderHash] = include!("by_hash/counted_views.rs");
const CHOSEN_SAMPLER_SET: &[ShaderHash] = include!("by_hash/chosen_samplers.rs");
const OWN_BARRIER_LDS_LIMITS: &[(ShaderHash, u32)] = include!("by_hash/own_barriers.rs");
const ORDERED_VIEW_SET: &[ShaderHash] = include!("by_hash/ordered_views.rs");
const EXCHANGED_ADD_SET: &[ShaderHash] = include!("by_hash/exchanged_adds.rs");

/// Shaders whose stripped forms (`without_early_outs` / `without_skips`) retain
/// `s_cbranch_execz` empty-wave guards (`ir::with_gone`) to avoid runaway scalar loops.
pub(super) const STRIPPED_GONE: &[ShaderHash] = include!("by_hash/stripped_gone.rs");

/// Fine-grained lowering toggles enabled for a single shader container.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct LoweringFlags {
    /// Enable wave-uniform VGPR equivalence propagation (`emit::alike`).
    pub(super) alike: bool,
    /// Restrict LDS barrier synthesis around single-half-wave lane regions.
    pub(super) halves: bool,
    /// Batch adjacent cross-half `v_readlane_b32` transfers under one barrier pair.
    pub(super) batch: bool,
    /// Synthesize buffer record counts for descriptor loads used only for dword 2.
    pub(super) counted: bool,
    /// Expand branch-selected immediate static samplers into dual-sample selects.
    pub(super) chosen_samplers: bool,
    /// Cap shader-owned LDS dwords when console barriers suffice under local waves.
    pub(super) own_barriers: Option<u32>,
    /// Declare pixel-shader UAV handles as Rasterizer-Ordered Views (ROVs).
    pub(super) ordered_views: bool,
    /// Lower LDS `ds_add` atomics to compare-exchange loops for driver compatibility.
    pub(super) exchanged_adds: bool,
    /// Override a table buffer descriptor (`(user_data_slot, table_dword)`) as `R32_UINT`.
    pub(super) uint_buffer: Option<(u8, u32)>,
}

impl LoweringFlags {
    const fn empty() -> Self {
        Self {
            alike: false,
            halves: false,
            batch: false,
            counted: false,
            chosen_samplers: false,
            own_barriers: None,
            ordered_views: false,
            exchanged_adds: false,
            uint_buffer: None,
        }
    }

    fn for_hash(prog_hash: ShaderHash) -> Self {
        Self {
            alike: ALIKE_WAVE_SET.contains(&prog_hash),
            halves: HALF_WAVE_LDS_SET.contains(&prog_hash),
            batch: BATCHED_LANE_READ_SET.contains(&prog_hash),
            counted: COUNTED_VIEW_SET.contains(&prog_hash),
            chosen_samplers: CHOSEN_SAMPLER_SET.contains(&prog_hash),
            own_barriers: lookup_kv(OWN_BARRIER_LDS_LIMITS, prog_hash),
            ordered_views: ORDERED_VIEW_SET.contains(&prog_hash),
            exchanged_adds: EXCHANGED_ADD_SET.contains(&prog_hash),
            uint_buffer: lookup_kv(UINT_TILE_BUFFER_OVERRIDES, prog_hash),
        }
    }
}

/// Returns whether `dxbc` needs out-of-EXEC LDS address clamping for stripped forms.
pub(super) fn idle_lds_reads(dxbc: &Container) -> bool {
    IDLE_LDS_READ_SET.contains(&hash(dxbc))
}

/// Returns the first unwritten LDS byte offset for `dxbc` when out-of-range reads yield 0.
pub(super) fn unwritten_lds(dxbc: &Container) -> Option<u32> {
    lookup_kv(UNWRITTEN_LDS_BOUNDS, hash(dxbc))
}

/// Returns whether `dxbc` retains empty-wave guards in stripped IR forms.
pub(super) fn stripped_gone(dxbc: &Container) -> bool {
    STRIPPED_GONE.contains(&hash(dxbc))
}

/// Returns the whole-program strategy override for `dxbc`, if listed.
pub(super) fn rule(dxbc: &Container) -> Option<WaveStrategy> {
    lookup_kv(PROGRAM_STRATEGIES, hash(dxbc))
}

/// Returns the container-keyed lowering toggles for `dxbc`.
pub(super) fn lowering(dxbc: &Container) -> LoweringFlags {
    LoweringFlags::for_hash(hash(dxbc))
}

/// Unified thread-local emission state for the shader currently being lowered.
#[derive(Clone, Copy)]
struct EmissionContext {
    rules: DxilOverrides,
    prog_hash: ShaderHash,
    lowering: LoweringFlags,
}

impl EmissionContext {
    const fn empty() -> Self {
        Self {
            rules: DxilOverrides::empty(),
            prog_hash: 0,
            lowering: LoweringFlags::empty(),
        }
    }
}

thread_local! {
    static ACTIVE_EMISSION: Cell<EmissionContext> = const { Cell::new(EmissionContext::empty()) };
}

/// Generic RAII guard restoring a single [`EmissionContext`] field on drop.
pub(super) struct ContextGuard<T: Copy> {
    saved: T,
    restore: fn(&mut EmissionContext, T),
}

impl<T: Copy> Drop for ContextGuard<T> {
    fn drop(&mut self) {
        let restore_fn = self.restore;
        let saved_val = self.saved;
        ACTIVE_EMISSION.with(|slot| {
            let mut ctx = slot.get();
            restore_fn(&mut ctx, saved_val);
            slot.set(ctx);
        });
    }
}

fn swap_emission_field<T: Copy>(
    next_val: T,
    read_fn: fn(&EmissionContext) -> T,
    write_fn: fn(&mut EmissionContext, T),
) -> ContextGuard<T> {
    let saved = ACTIVE_EMISSION.with(|slot| {
        let mut ctx = slot.get();
        let old_val = read_fn(&ctx);
        write_fn(&mut ctx, next_val);
        slot.set(ctx);
        old_val
    });
    ContextGuard {
        saved,
        restore: write_fn,
    }
}

/// RAII guard restoring the previous thread-local [`Rules`] on drop.
pub(super) type Entered = ContextGuard<DxilOverrides>;
/// RAII guard restoring the previous thread-local container hash on drop.
pub(super) type EnteredHash = ContextGuard<ShaderHash>;
/// RAII guard restoring the previous thread-local [`Lowering`] flags on drop.
pub(super) type EnteredLowering = ContextGuard<LoweringFlags>;

/// Installs `next_rules` on the current thread until the returned guard drops.
pub(super) fn enter(next_rules: DxilOverrides) -> Entered {
    swap_emission_field(next_rules, |c| c.rules, |c, v| c.rules = v)
}

/// Returns the active thread-local [`Rules`] (default empty outside [`enter`]).
pub(super) fn current() -> DxilOverrides {
    ACTIVE_EMISSION.with(|slot| slot.get().rules)
}

/// Installs `prog_hash` on the current thread until the returned guard drops.
pub(super) fn enter_hash(prog_hash: ShaderHash) -> EnteredHash {
    swap_emission_field(prog_hash, |c| c.prog_hash, |c, v| c.prog_hash = v)
}

/// Returns the active thread-local container hash (`0` outside [`enter_hash`]).
pub(super) fn current_hash() -> ShaderHash {
    ACTIVE_EMISSION.with(|slot| slot.get().prog_hash)
}

/// Installs `next_lowering` on the current thread until the returned guard drops.
pub(super) fn enter_lowering(next_lowering: LoweringFlags) -> EnteredLowering {
    swap_emission_field(next_lowering, |c| c.lowering, |c, v| c.lowering = v)
}

/// Returns the active thread-local [`Lowering`] (default empty outside [`enter_lowering`]).
pub(super) fn current_lowering() -> LoweringFlags {
    ACTIVE_EMISSION.with(|slot| slot.get().lowering)
}

/// Sentinel digest returned by [`rules_for`] when no override applies to a shader.
pub const NO_RULES: [u8; 32] = [0u8; 32];

/// Canonical section tags fed into [`DigestEncoder`] by [`rules_for`].
/// Tag `7` is reserved for `super::sites::feed`.
#[repr(u64)]
enum DigestSection {
    CodePatch = 1,
    DxilRules = 2,
    WholeStrategy = 3,
    LoweringFlags = 4,
    IdleLdsReads = 5,
    StrippedGone = 6,
    UnwrittenLds = 8,
}

/// Canonical little-endian BLAKE3 stream encoder for per-shader rule digests.
pub(super) struct DigestEncoder {
    hasher: blake3::Hasher,
}

/// Module-visible alias preserving the [`Feed`] encoder name used by `emit::sites`.
pub(super) type Feed = DigestEncoder;

impl DigestEncoder {
    fn new() -> Self {
        Self {
            hasher: blake3::Hasher::new(),
        }
    }

    fn finish(self) -> [u8; 32] {
        *self.hasher.finalize().as_bytes()
    }

    fn section(&mut self, tag: DigestSection) {
        self.u64(tag as u64);
    }

    pub(super) fn u64(&mut self, value: u64) {
        self.hasher.update(&value.to_le_bytes());
    }

    pub(super) fn usize(&mut self, value: usize) {
        self.u64(value as u64);
    }

    pub(super) fn u32(&mut self, value: u32) {
        self.u64(u64::from(value));
    }

    pub(super) fn u8(&mut self, value: u8) {
        self.u64(u64::from(value));
    }

    pub(super) fn bool(&mut self, flag: bool) {
        self.u64(u64::from(flag));
    }

    pub(super) fn reg(&mut self, reg: Reg) {
        let (kind_tag, reg_idx) = match reg {
            Reg::S(idx) => (0u64, Some(idx)),
            Reg::Scc => (1u64, None),
            Reg::V(idx) => (2u64, Some(idx)),
        };
        self.u64(kind_tag);
        if let Some(idx) = reg_idx {
            self.u8(idx);
        }
    }

    pub(super) fn list<T>(&mut self, items: &[T], mut encode_item: impl FnMut(&mut Self, &T)) {
        self.u64(items.len() as u64);
        for item in items {
            encode_item(self, item);
        }
    }

    fn encode_code_patch(&mut self, patch: &Gfx10Patch) {
        self.section(DigestSection::CodePatch);
        self.usize(patch.len);
        self.u64(patch.fnv);
        self.usize(patch.from);
        self.usize(patch.to);
        self.list(patch.words, |enc, &word| enc.u32(word));
        self.bool(patch.every_host);
    }

    fn encode_dxil_rules(&mut self, overrides: DxilOverrides) {
        self.section(DigestSection::DxilRules);
        self.bool(overrides.swizzle_exec);
        self.list(overrides.unread, |enc, edge| {
            enc.usize(edge.join);
            enc.usize(edge.from);
            enc.list(edge.regs, |inner, &reg| inner.reg(reg));
        });
    }

    fn encode_strategy(&mut self, strategy: WaveStrategy) {
        self.section(DigestSection::WholeStrategy);
        self.u64(strategy as u64);
    }

    fn encode_lowering(&mut self, cfg: LoweringFlags) {
        self.section(DigestSection::LoweringFlags);
        self.bool(cfg.alike);
        self.bool(cfg.halves);
        self.bool(cfg.batch);
        self.bool(cfg.counted);
        self.bool(cfg.chosen_samplers);
        match cfg.own_barriers {
            None => self.u64(0),
            Some(limit_dwords) => {
                self.u64(1);
                self.u32(limit_dwords);
            }
        }
        self.bool(cfg.ordered_views);
        self.bool(cfg.exchanged_adds);
        if let Some((user_data, table_dword)) = cfg.uint_buffer {
            self.u64(8);
            self.u64(u64::from(user_data));
            self.u32(table_dword);
        }
    }
}

/// Computes the canonical 32-byte digest of all active per-shader overrides
/// matching `raw_container`, or [`NO_RULES`] if no override applies.
///
/// Consumed by `pegasus-gpu` shader caching so edits to `emit/by_hash/*` or
/// `emit/sites/table.rs` invalidate only the affected shader binaries.
pub fn rules_for(raw_container: &[u8]) -> [u8; 32] {
    let parsed = match Container::parse(raw_container) {
        Ok(dxbc) => dxbc,
        Err(_) => return NO_RULES,
    };
    let prog_hash = hash(&parsed);
    let mut encoder = DigestEncoder::new();
    let mut matched_any = false;

    if let Ok(program) = super::extract_stage_program(&parsed) {
        let fp = ProgramFingerprint::from_code(&program.code);
        let mask = ACTIVE_FULL_RT_MASK.load(Ordering::Relaxed);
        let is_wave32 = super::host_uses_wave32();
        for patch in matching_code_patches(fp, mask, is_wave32) {
            encoder.encode_code_patch(patch);
            matched_any = true;
        }
    }

    let dxil_overrides = rules(&parsed);
    if dxil_overrides != DxilOverrides::empty() {
        encoder.encode_dxil_rules(dxil_overrides);
        matched_any = true;
    }

    if let Some(strategy) = lookup_kv(PROGRAM_STRATEGIES, prog_hash) {
        encoder.encode_strategy(strategy);
        matched_any = true;
    }

    let lower_cfg = LoweringFlags::for_hash(prog_hash);
    if lower_cfg != LoweringFlags::empty() {
        encoder.encode_lowering(lower_cfg);
        matched_any = true;
    }

    if IDLE_LDS_READ_SET.contains(&prog_hash) {
        encoder.section(DigestSection::IdleLdsReads);
        matched_any = true;
    }

    if STRIPPED_GONE.contains(&prog_hash) {
        encoder.section(DigestSection::StrippedGone);
        matched_any = true;
    }

    if let Some(unwritten_byte) = lookup_kv(UNWRITTEN_LDS_BOUNDS, prog_hash) {
        encoder.section(DigestSection::UnwrittenLds);
        encoder.u32(unwritten_byte);
        matched_any = true;
    }

    if super::sites::feed(prog_hash, &mut encoder) {
        matched_any = true;
    }

    if matched_any {
        encoder.finish()
    } else {
        NO_RULES
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn validate_patch_bounds(patch: &Gfx10Patch) -> bool {
        let aligned = (patch.from & 3) == 0 && (patch.to & 3) == 0;
        let ordered = patch.from < patch.to && patch.to <= patch.len;
        let fits = patch.words.len().saturating_mul(4) <= (patch.to - patch.from);
        aligned && ordered && fits
    }

    #[test]
    fn the_stretches_of_both_code_tables_are_well_formed() {
        for patch in CODE.iter().chain(active_full_rt_patches(u32::MAX)) {
            assert!(
                validate_patch_bounds(patch),
                "malformed patch span for fnv={:#018x}: {:#x}..{:#x} (len={}, words={})",
                patch.fnv,
                patch.from,
                patch.to,
                patch.len,
                patch.words.len()
            );
        }
    }

    #[test]
    fn full_rt_rules_have_one_part_each_and_none_applies_unasked() {
        assert_eq!(active_full_rt_patches(0).count(), 0);
        assert_eq!(active_full_rt_patches(u32::MAX).count(), CODE_FULL_RT.len());

        for &(part_bit, _) in CODE_FULL_RT {
            assert!(
                part_bit.is_power_of_two(),
                "Full-RT mask {part_bit:#x} must set exactly one bit"
            );
            let expected = CODE_FULL_RT
                .iter()
                .filter(|&&(mask, _)| mask == part_bit)
                .count();
            assert_eq!(active_full_rt_patches(part_bit).count(), expected);
        }
    }

    #[test]
    fn no_two_stretches_of_a_program_overlap() {
        let combined: Vec<&Gfx10Patch> = CODE
            .iter()
            .chain(active_full_rt_patches(u32::MAX))
            .collect();
        for (lhs_idx, lhs) in combined.iter().enumerate() {
            for rhs in &combined[lhs_idx + 1..] {
                if lhs.len == rhs.len && lhs.fnv == rhs.fnv {
                    let disjoint = lhs.to <= rhs.from || rhs.to <= lhs.from;
                    assert!(
                        disjoint,
                        "overlapping patches on fnv={:#018x}: {:#x}..{:#x} vs {:#x}..{:#x}",
                        lhs.fnv, lhs.from, lhs.to, rhs.from, rhs.to
                    );
                }
            }
        }
    }

    #[test]
    fn tables_name_each_program_once() -> Result<(), String> {
        let registries: [(&str, Vec<ShaderHash>); 14] = [
            (
                "DXIL_RULES",
                DXIL_RULES.iter().map(|r| r.dxil_hash).collect(),
            ),
            (
                "PROGRAM_STRATEGIES",
                PROGRAM_STRATEGIES.iter().map(|&(h, _)| h).collect(),
            ),
            (
                "OWN_BARRIER_LDS_LIMITS",
                OWN_BARRIER_LDS_LIMITS.iter().map(|&(h, _)| h).collect(),
            ),
            (
                "UNWRITTEN_LDS_BOUNDS",
                UNWRITTEN_LDS_BOUNDS.iter().map(|&(h, _)| h).collect(),
            ),
            (
                "UINT_TILE_BUFFER_OVERRIDES",
                UINT_TILE_BUFFER_OVERRIDES.iter().map(|&(h, _)| h).collect(),
            ),
            ("IDLE_LDS_READ_SET", IDLE_LDS_READ_SET.to_vec()),
            ("ALIKE_WAVE_SET", ALIKE_WAVE_SET.to_vec()),
            ("HALF_WAVE_LDS_SET", HALF_WAVE_LDS_SET.to_vec()),
            ("BATCHED_LANE_READ_SET", BATCHED_LANE_READ_SET.to_vec()),
            ("COUNTED_VIEW_SET", COUNTED_VIEW_SET.to_vec()),
            ("CHOSEN_SAMPLER_SET", CHOSEN_SAMPLER_SET.to_vec()),
            ("ORDERED_VIEW_SET", ORDERED_VIEW_SET.to_vec()),
            ("EXCHANGED_ADD_SET", EXCHANGED_ADD_SET.to_vec()),
            ("STRIPPED_GONE_SET", STRIPPED_GONE.to_vec()),
        ];

        for (registry_name, hashes) in registries {
            let mut visited = BTreeSet::new();
            let duplicates: Vec<String> = hashes
                .into_iter()
                .filter(|&item| !visited.insert(item))
                .map(|dup| format!("{dup:016x}"))
                .collect();
            if !duplicates.is_empty() {
                return Err(format!(
                    "duplicate hash(es) in {registry_name}: {duplicates:?}"
                ));
            }
        }
        Ok(())
    }

    #[test]
    fn thread_local_guards_restore_independent_fields() {
        let initial_rules = current();
        let initial_hash = current_hash();
        let initial_lowering = current_lowering();

        let custom_rules = DxilOverrides {
            swizzle_exec: true,
            unread: &[],
        };
        let custom_lowering = LoweringFlags {
            ordered_views: true,
            own_barriers: Some(1024),
            ..LoweringFlags::empty()
        };

        let guard_rules = enter(custom_rules);
        let guard_hash = enter_hash(0x1122_3344_5566_7788);
        let guard_lowering = enter_lowering(custom_lowering);

        assert_eq!(current(), custom_rules);
        assert_eq!(current_hash(), 0x1122_3344_5566_7788);
        assert_eq!(current_lowering(), custom_lowering);

        // Drop out of LIFO order to confirm field-level isolation.
        drop(guard_rules);
        assert_eq!(current(), initial_rules);
        assert_eq!(current_hash(), 0x1122_3344_5566_7788);
        assert_eq!(current_lowering(), custom_lowering);

        drop(guard_lowering);
        assert_eq!(current_lowering(), initial_lowering);
        assert_eq!(current_hash(), 0x1122_3344_5566_7788);

        drop(guard_hash);
        assert_eq!(current_hash(), initial_hash);
    }

    #[test]
    fn fnv1a_code_key_and_empty_container_digest() {
        assert_eq!(code_key(&[]), FNV1A_64_OFFSET);
        assert_eq!(code_key(b"foobar"), 0x8594_4171_f739_67e8);
        assert_eq!(rules_for(&[]), NO_RULES);
    }

    #[test]
    fn volumetrics_022eb453_bounds_guard_decodes_cleanly_and_blocks_odd_grid_overflow() {
        let patch = CODE
            .iter()
            .find(|p| p.len == 2240 && p.fnv == 0x344d_95a2_00f6_26b7)
            .expect("022eb4531da1421b patch present");
        assert_eq!(patch.from, 0x0700);
        assert_eq!(patch.to, 0x07b8);
        assert!(patch.every_host);
        assert_eq!(patch.words.len() * 4, patch.to - patch.from);

        // Decode the patched GFX10 tail directly with the crate's decoder to prove every
        // instruction encoding, operand, and branch offset is valid.
        let raw_tail: Vec<u8> = patch.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let decoded = crate::gfx10::decode(&raw_tail).expect("patched tail decodes cleanly");
        let disasm: Vec<String> = decoded.iter().map(|i| i.text(false)).collect();
        assert!(
            disasm
                .iter()
                .any(|s| s.contains("v_cmpx_gt_u32") && s.contains("s4") && s.contains("v0")),
            "missing tile_x < tiles_x guard in {disasm:?}"
        );
        assert!(
            disasm
                .iter()
                .any(|s| s.contains("v_cmpx_gt_u32") && s.contains("s5") && s.contains("v5")),
            "missing tile_y < tiles_y guard in {disasm:?}"
        );
        assert_eq!(
            decoded.last().map(|i| i.offset),
            Some(0x00b4),
            "s_endpgm must land at 0x07b4 (rel +0xb4)"
        );

        // Verify the exact tile-emission count for odd-grid PS5 Pro 2224x1248 (`[53, 30, 1]`
        // over `105x59` recon tiles) vs even-grid (`[60, 34, 1]` over `120x68` recon tiles).
        let simulate_emitted =
            |groups_x: u32, groups_y: u32, tiles_x: u32, tiles_y: u32, guarded: bool| {
                let mut emitted = 0u32;
                let mut oob = 0u32;
                for gx in 0..groups_x {
                    for gy in 0..groups_y {
                        for sub_x in 0..2u32 {
                            for sub_y in 0..2u32 {
                                let tx = gx * 2 + sub_x;
                                let ty = gy * 2 + sub_y;
                                let in_bounds = tx < tiles_x && ty < tiles_y;
                                if !guarded || in_bounds {
                                    emitted += 1;
                                    if !in_bounds {
                                        oob += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                (emitted, oob)
            };

        // Odd grid [53, 30, 1] with 105x59 recon tiles: stock overflows by 165 entries (6,360 vs 6,195).
        assert_eq!(simulate_emitted(53, 30, 105, 59, false), (6_360, 165));
        assert_eq!(simulate_emitted(53, 30, 105, 59, true), (6_195, 0));

        // Even grid [60, 34, 1] with 120x68 recon tiles: 100% identical (8,160 writes, 0 OOB).
        assert_eq!(simulate_emitted(60, 34, 120, 68, false), (8_160, 0));
        assert_eq!(simulate_emitted(60, 34, 120, 68, true), (8_160, 0));

        // Optional end-to-end dual-heap (1M NVIDIA Wave32 + 2M AMD Wave64 & Wave32) dxil.dll
        // validation when `PEGASUS_TEST_022EB453_CDXIL` points to the extracted retail container.
        if let Ok(path) = std::env::var("PEGASUS_TEST_022EB453_CDXIL") {
            let bytes = std::fs::read(&path).expect("read 022eb453 cdxil");
            let dxil_path = std::env::var_os("PEGASUS_DXIL").map(std::path::PathBuf::from);
            let mut validator = crate::emit::validator::Validator::load(dxil_path.as_deref())
                .expect("load dxil.dll");
            let configs = [
                ("1M_NVIDIA_W32", true, 32u32, 999_999u32, 1_000_000u32),
                ("2M_AMD_W64", false, 64u32, 2_097_151u32, 2_097_152u32),
                ("2M_AMD_W32", false, 32u32, 2_097_151u32, 2_097_152u32),
            ];
            for (tag, is_nv, wave, null_slot, heap_size) in configs {
                crate::emit::set_host_nvidia(is_nv);
                crate::emit::set_host_max_wave(wave);
                crate::emit::set_host_native_16bit(true);
                crate::emit::set_view_heap_limit(null_slot);
                crate::emit::set_view_title_limit(heap_size - (131_072 + 262_144 + 2));
                let mut host = crate::emit::translate(&bytes)
                    .unwrap_or_else(|e| panic!("{tag} translate failed: {e:?}"));
                validator
                    .validate(&mut host.dxil)
                    .unwrap_or_else(|e| panic!("{tag} dxil validate failed: {e:?}"));
                if let Ok(dump_dir) = std::env::var("PEGASUS_TEST_022EB453_DUMP_DIR") {
                    let out = std::path::Path::new(&dump_dir).join(format!("022eb453_{tag}.dxil"));
                    std::fs::write(&out, &host.dxil).expect("write validated dxil");
                }
            }
        }
    }
}
