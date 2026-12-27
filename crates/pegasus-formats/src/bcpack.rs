//! Lossless Xbox BCPack block-stream decoder (BC1, BC3, BC4, BC5, BC6H, BC7).
//!
//! Xbox DirectStorage hardware unpacks headerless streams composed of 12 or 16
//! interleaved rANS lanes fed on a deterministic 8-byte-per-round schedule.
//! Each lane decodes runs of fragments using 128 static probability models to
//! produce per-block residual records, which are reconstructed against either
//! a 256-block sliding history ring or a 255-entry format dictionary stored in
//! our compact clean-room `PCPT` v1 archive (`bcpack-tables.pcp`).

use std::cell::RefCell;
use std::fmt;

/// Error returned when BCPack table data or compressed streams are invalid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Error(pub &'static str);

impl std::error::Error for Error {}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

const MODEL_COUNT: usize = 128;
const BUCKET_COUNT: usize = 9;
const HISTORY_LEN: usize = 256;
const DICT_LEN: usize = 255;
const RANS_LOW_BOUND: u32 = 1 << 24;
const BYTES_PER_ROUND: usize = 8;

/// Fingerprint over decoder source and embedded compact table archive for cache invalidation.
pub const IDENTITY: [&[u8]; 2] = [
    include_bytes!("bcpack.rs"),
    crate::bcpack_archive::ARCHIVE_BYTES,
];

const fn compute_tables_size() -> usize {
    let model_freqs = MODEL_COUNT * BUCKET_COUNT * size_of::<u16>();
    let rank_tables = 256 + 64 + 256 + 64 + 64;
    let bc7_ctrl_table = 512 * size_of::<u16>();
    let per_dict_entry = (6 + 16) + (8 + 32) + (2 + 16) + (4 + 32) + (25 + 33) + (50 + 66);
    model_freqs + rank_tables + bc7_ctrl_table + DICT_LEN * per_dict_entry
}

/// Exact byte length of unpacked Xbox BCPack hardware tables expected by [`Tables::parse`].
pub const TABLES_SIZE: usize = compute_tables_size();

/// Cache-line aligned (`384 B` = 6 cache lines) precomputed rANS probability model.
///
/// Memory layout:
/// - Lines 0..1 (`0..128`): `start_m1[10]` (20 B), `freq[10]` (20 B), `recip[9]` (72 B)
///   with `start_m1[b] = start[b] - 1` and `recip[0] = 0` so bucket 0 and buckets `1..=8`
///   execute through a single unified branchless decode path.
/// - Lines 2..5 (`128..384`): direct 256-slot coarse bucket lookup window.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct RansModel {
    start_m1: [u16; BUCKET_COUNT + 1],
    freq: [u16; BUCKET_COUNT + 1],
    recip: [u64; BUCKET_COUNT],
    window: [u8; 256],
}

const _: () = assert!(size_of::<RansModel>() == 384);

/// Leading symbol index for each rANS magnitude bucket (`0` for bucket 0, `1 << (b-1)` for `b>=1`).
const BUCKET_BASE_SYM: [u32; BUCKET_COUNT] = [0, 1, 2, 4, 8, 16, 32, 64, 128];

impl Default for RansModel {
    fn default() -> Self {
        Self {
            start_m1: [u16::MAX; BUCKET_COUNT + 1],
            freq: [0; BUCKET_COUNT + 1],
            recip: [0; BUCKET_COUNT],
            window: [0; 256],
        }
    }
}

/// Endpoint and pixel-index history state for BC1, BC3, BC4, and BC5 blocks.
#[derive(Clone, Copy, Default)]
struct PlainBlockState {
    endpoints: [u8; 8],
    indices: [u8; 32],
}

/// Left-aligned, biased RGB endpoint history for BC6H blocks.
#[derive(Clone, Copy, Default)]
struct Bc6EndpointState {
    channels: [[u16; 3]; 4],
}

/// Decoded mode and signed pixel indices for BC6H history.
#[derive(Clone, Copy, Default)]
struct Bc6IndexState {
    mode: u8,
    pixels: [i16; 16],
}

/// Control word and left-aligned subset RGBA endpoint history for BC7 blocks.
#[derive(Clone, Copy, Default)]
struct Bc7EndpointState {
    ctrl: u16,
    subsets: [[u16; 8]; 3],
}

/// Index bit widths and signed pixel index sets for BC7 history.
#[derive(Clone, Copy, Default)]
struct Bc7IndexState {
    widths: [u8; 2],
    sets: [[i16; 16]; 2],
}

/// Per-format rank tables plus pre-unpacked 2x2 quad and 3-bit alpha pair LUTs.
struct RankTables {
    bc1: [u8; 256],
    bc1_quad_top: [u16; 256],
    bc1_quad_bot: [u16; 256],
    bc3_alpha: [u8; 64],
    bc3_alpha_pair: [u16; 64],
    bc3_color: [u8; 256],
    bc3_quad_top: [u16; 256],
    bc3_quad_bot: [u16; 256],
    bc4: [u8; 64],
    bc4_pair: [u16; 64],
    bc5: [u8; 64],
    bc5_pair: [u16; 64],
}

/// Pre-decoded 255-entry static predictor dictionaries for every supported BC format.
struct FormatDictionaries {
    bc1_soa_ep: Box<[[u8; 6]; DICT_LEN]>,
    bc1_soa_ix: Box<[[u8; 16]; DICT_LEN]>,
    bc3_dict: Vec<PlainBlockState>,
    bc4_dict: Vec<PlainBlockState>,
    bc5_dict: Vec<PlainBlockState>,
    bc6_dict: Vec<(Bc6EndpointState, Bc6IndexState)>,
    bc7_dict: Vec<(Bc7EndpointState, Bc7IndexState)>,
}

/// Parsed and prepared constant tables required by [`decode`].
pub struct Tables {
    models: Box<[RansModel; MODEL_COUNT]>,
    ranks: RankTables,
    bc7_controls: [u16; 512],
    dicts: FormatDictionaries,
}

/// Sequential binary reader over a verified fixed-size table buffer.
struct TableCursor<'a> {
    rem: &'a [u8],
}

impl<'a> TableCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { rem: bytes }
    }

    fn take_array<const N: usize>(&mut self) -> [u8; N] {
        let (head, tail) = self.rem.split_at(N);
        self.rem = tail;
        head.try_into().expect("validated table slice length")
    }

    fn take_u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take_array::<2>())
    }

    fn take_u16_array<const N: usize>(&mut self) -> [u16; N] {
        std::array::from_fn(|_| self.take_u16())
    }

    fn take_plain_dict<const EP_BYTES: usize, const IX_BYTES: usize>(
        &mut self,
    ) -> Vec<PlainBlockState> {
        (0..DICT_LEN)
            .map(|_| {
                let mut state = PlainBlockState::default();
                state.endpoints[..EP_BYTES].copy_from_slice(&self.take_array::<EP_BYTES>());
                state.indices[..IX_BYTES].copy_from_slice(&self.take_array::<IX_BYTES>());
                state
            })
            .collect()
    }
}

fn build_rans_models(
    raw_freqs: &[[u16; BUCKET_COUNT]; MODEL_COUNT],
) -> Result<Box<[RansModel; MODEL_COUNT]>, Error> {
    let mut models = Box::new([RansModel::default(); MODEL_COUNT]);
    for (m, model) in models.iter_mut().enumerate() {
        let active_buckets = 2 + (m / 16);
        let mut cursor = 0u32;
        let mut win_start = 0usize;
        for b in 0..active_buckets {
            let f16 = raw_freqs[m][b];
            if f16 == 0 {
                return Err(Error("a model has an empty bucket"));
            }
            let f = u32::from(f16);
            if b == 0 {
                // Pre-bias bucket 0 so the unified branchless decode formula yields
                // `sym = 0`, `freq = f - 1`, `rem = slot.wrapping_sub(1)`.
                model.start_m1[0] = 0;
                model.freq[0] = f16 - 1;
                model.recip[0] = 0;
            } else {
                model.start_m1[b] = (cursor - 1) as u16;
                model.freq[b] = f16;
                model.recip[b] = (1u64 << 32).div_ceil(u64::from(f));
            }
            let span = f << b.saturating_sub(1);
            cursor = cursor.saturating_add(span);
            let win_end = cursor.div_ceil(256).min(256) as usize;
            model.window[win_start..win_end].fill(b as u8);
            win_start = win_end;
        }
        if cursor != 65_536 {
            return Err(Error("a model does not tile 65536"));
        }
    }
    Ok(models)
}

fn unpack_quad_rank(rank: &[u8; 256]) -> ([u16; 256], [u16; 256]) {
    let mut top = [0u16; 256];
    let mut bot = [0u16; 256];
    for (idx, &packed) in rank.iter().enumerate() {
        top[idx] = u16::from_le_bytes([packed & 3, (packed >> 2) & 3]);
        bot[idx] = u16::from_le_bytes([(packed >> 4) & 3, (packed >> 6) & 3]);
    }
    (top, bot)
}

fn unpack_alpha_rank(rank: &[u8; 64]) -> [u16; 64] {
    std::array::from_fn(|i| u16::from_le_bytes([rank[i] & 7, (rank[i] >> 4) & 7]))
}

impl Tables {
    /// Parses the embedded PegasusVI BCPack tables from the compact `PCPT` archive.
    pub fn builtin() -> Result<Tables, Error> {
        Self::parse(crate::bcpack_archive::unpacked_tables()?)
    }

    /// Parses raw BCPack table bytes according to `PEGASUS_BCPACK_OLD_BC7`.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        Self::parse_with(bytes, legacy_bc7_mode())
    }

    /// Parses raw BCPack table bytes, optionally skipping the leading BC7 index word
    /// when `legacy_bc7_offset` is requested for A/B diagnostics.
    pub fn parse_with(bytes: &[u8], legacy_bc7_offset: bool) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error("table file has the wrong size"));
        }
        let mut cur = TableCursor::new(bytes);

        let raw_freqs: [[u16; BUCKET_COUNT]; MODEL_COUNT] =
            std::array::from_fn(|_| cur.take_u16_array::<BUCKET_COUNT>());
        let models = build_rans_models(&raw_freqs)?;

        let rank_bc1 = cur.take_array::<256>();
        let rank_bc3a = cur.take_array::<64>();
        let rank_bc3c = cur.take_array::<256>();
        let rank_bc4 = cur.take_array::<64>();
        let rank_bc5 = cur.take_array::<64>();
        let bc7_controls = cur.take_u16_array::<512>();

        let mut bc1_soa_ep = Box::new([[0u8; 6]; DICT_LEN]);
        let mut bc1_soa_ix = Box::new([[0u8; 16]; DICT_LEN]);
        for idx in 0..DICT_LEN {
            bc1_soa_ep[idx] = cur.take_array::<6>();
            bc1_soa_ix[idx] = cur.take_array::<16>();
        }
        let bc3 = cur.take_plain_dict::<8, 32>();
        let bc4 = cur.take_plain_dict::<2, 16>();
        let bc5 = cur.take_plain_dict::<4, 32>();

        let mut bc6 = Vec::with_capacity(DICT_LEN);
        for _ in 0..DICT_LEN {
            let [_ep_mode] = cur.take_array::<1>();
            let channels = std::array::from_fn(|_| cur.take_u16_array::<3>());
            let [mode] = cur.take_array::<1>();
            let pixels = cur.take_u16_array::<16>().map(|w| w as i16);
            bc6.push((
                Bc6EndpointState { channels },
                Bc6IndexState { mode, pixels },
            ));
        }

        let mut bc7 = Vec::with_capacity(DICT_LEN);
        for _ in 0..DICT_LEN {
            let ctrl = cur.take_u16();
            let subsets = std::array::from_fn(|_| cur.take_u16_array::<8>());
            let widths = cur.take_array::<2>();
            let mut ix = Bc7IndexState {
                widths,
                sets: [[0; 16]; 2],
            };
            // Hardware/GDK BCPack loads all 32 i16 index slots directly after the two
            // width bytes (slot 0 mirrors packed widths for entries > 0). Legacy mode
            // skips that leading word and loads 31 slots for A/B diagnostics.
            let flat = ix.sets.as_flattened_mut();
            if legacy_bc7_offset {
                let _ = cur.take_u16();
                for dst_word in &mut flat[..31] {
                    *dst_word = cur.take_u16() as i16;
                }
            } else {
                for dst_word in flat {
                    *dst_word = cur.take_u16() as i16;
                }
            }
            bc7.push((Bc7EndpointState { ctrl, subsets }, ix));
        }
        debug_assert!(cur.rem.is_empty());

        let (bc1_quad_top, bc1_quad_bot) = unpack_quad_rank(&rank_bc1);
        let (bc3_quad_top, bc3_quad_bot) = unpack_quad_rank(&rank_bc3c);
        let bc3_alpha_pair = unpack_alpha_rank(&rank_bc3a);
        let bc4_pair = unpack_alpha_rank(&rank_bc4);
        let bc5_pair = unpack_alpha_rank(&rank_bc5);

        Ok(Tables {
            models,
            ranks: RankTables {
                bc1: rank_bc1,
                bc1_quad_top,
                bc1_quad_bot,
                bc3_alpha: rank_bc3a,
                bc3_alpha_pair,
                bc3_color: rank_bc3c,
                bc3_quad_top,
                bc3_quad_bot,
                bc4: rank_bc4,
                bc4_pair,
                bc5: rank_bc5,
                bc5_pair,
            },
            bc7_controls,
            dicts: FormatDictionaries {
                bc1_soa_ep,
                bc1_soa_ix,
                bc3_dict: bc3,
                bc4_dict: bc4,
                bc5_dict: bc5,
                bc6_dict: bc6,
                bc7_dict: bc7,
            },
        })
    }
}

/// Checks `PEGASUS_BCPACK_OLD_BC7=1` to toggle the legacy 31-slot BC7 dictionary shift.
pub fn legacy_bc7_mode() -> bool {
    std::env::var_os("PEGASUS_BCPACK_OLD_BC7")
        .is_some_and(|val| val.to_string_lossy().trim() == "1")
}

pub use legacy_bc7_mode as old_bc7_reading;

// ---------------------------------------------------------------------------
// Per-thread scratch buffer pool
// ---------------------------------------------------------------------------

const SCRATCH_RETAIN_LIMIT: usize = 8 * 1024 * 1024;

thread_local! {
    static LANE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn with_scratch_buffer<R>(required: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    LANE_SCRATCH.with(|slot| {
        let mut buf = slot.borrow_mut();
        if buf.len() < required {
            buf.resize(required, 0);
        }
        let outcome = f(&mut buf[..required]);
        if buf.capacity() > SCRATCH_RETAIN_LIMIT {
            buf.clear();
            buf.shrink_to(SCRATCH_RETAIN_LIMIT);
        }
        outcome
    })
}

// ---------------------------------------------------------------------------
// Shared rANS lane engine & format lane configurations
// ---------------------------------------------------------------------------

const BC1_LANES: usize = 12;
const BC1_TILE_BLOCKS: usize = 64;
const BC1_DONE_MASK: u16 = (1u16 << BC1_LANES) - 1;

const BC1_LANE_WIDTHS: [u8; 12] = [7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7];
const BC3_LANE_WIDTHS: [u8; 12] = [3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7];
const BC4_LANE_WIDTHS: [u8; 12] = [7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];
const BC5_LANE_WIDTHS: [u8; 12] = [3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];
const BC6_LANE_WIDTHS: [u8; 16] = [3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4];
const BC7_LANE_WIDTHS: [u8; 16] = [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];

struct FormatLaneProfile {
    widths: &'static [u8],
    syms_per_lane: usize,
}

impl FormatLaneProfile {
    fn for_bc(bc: u8) -> Result<Self, Error> {
        let (widths, syms_per_lane): (&'static [u8], usize) = match bc {
            1 => (&BC1_LANE_WIDTHS, 1),
            3 => (&BC3_LANE_WIDTHS, 2),
            4 => (&BC4_LANE_WIDTHS, 1),
            5 => (&BC5_LANE_WIDTHS, 2),
            6 => (&BC6_LANE_WIDTHS, 2),
            7 => (&BC7_LANE_WIDTHS, 2),
            _ => return Err(Error("unsupported BC format")),
        };
        Ok(Self {
            widths,
            syms_per_lane,
        })
    }

    #[inline]
    fn block_bytes(&self) -> usize {
        8 * self.syms_per_lane
    }

    #[inline]
    fn record_stride(&self) -> usize {
        self.widths.len() * self.syms_per_lane
    }
}

const FLAG_LONG_LEN: u8 = 1 << 0;
const FLAG_RESET_STATE: u8 = 1 << 1;
const FLAG_NEEDS_BYTE: u8 = 1 << 2;
const FLAG_STALLED: u8 = 1 << 3;

/// Single rANS entropy lane state (16 bytes, cache-line compact).
#[derive(Clone, Copy)]
#[repr(C)]
struct RansLane {
    state: u32,
    remaining: u32,
    base_width: u8,
    stage: u8,
    model_idx: u8,
    flags: u8,
    pending_byte: i16,
    emitted: i16,
}

const _: () = assert!(size_of::<RansLane>() == 16);

impl RansLane {
    #[inline(always)]
    const fn init(base_width: u8) -> Self {
        Self {
            state: 0,
            remaining: 0,
            base_width,
            stage: 0,
            model_idx: 0,
            flags: FLAG_NEEDS_BYTE,
            pending_byte: -1,
            emitted: -1,
        }
    }

    #[inline(never)]
    #[cold]
    fn advance_header(&mut self) {
        if self.pending_byte < 0 {
            return;
        }
        let byte = self.pending_byte as u8;
        self.pending_byte = -1;
        self.flags |= FLAG_NEEDS_BYTE;

        match self.stage {
            0 => {
                let width_group = self.base_width - (byte >> 6);
                self.model_idx = width_group * 16 + (byte & 0x0F);
                let mut updated = self.flags & !(FLAG_RESET_STATE | FLAG_LONG_LEN);
                if (byte & 0x10) != 0 {
                    updated |= FLAG_RESET_STATE;
                }
                if (byte & 0x20) != 0 {
                    updated |= FLAG_LONG_LEN;
                }
                self.flags = updated;
                self.remaining = 0;
                self.stage = 1;
            }
            1 => {
                if (self.flags & FLAG_LONG_LEN) != 0 {
                    self.remaining = u32::from(byte);
                    self.stage = 2;
                } else {
                    self.remaining = u32::from(byte) + 1;
                    self.stage = 3;
                }
            }
            _ => {
                self.remaining = ((u32::from(byte) << 8) | self.remaining) + 257;
                self.stage = 3;
            }
        }
    }

    #[inline(always)]
    fn advance(&mut self, models: &[RansModel; MODEL_COUNT]) {
        if self.stage != 3 {
            self.advance_header();
            return;
        }

        let mut x = self.state;
        if x < RANS_LOW_BOUND && self.pending_byte >= 0 {
            let byte = self.pending_byte as u8;
            self.pending_byte = -1;
            self.remaining = self.remaining.wrapping_sub(1);
            x = (x << 8) | u32::from(byte);
        }

        if self.remaining != 0 && self.pending_byte < 0 {
            self.flags |= FLAG_NEEDS_BYTE;
        } else {
            self.flags &= !FLAG_NEEDS_BYTE;
        }

        if x > RANS_LOW_BOUND {
            let model = &models[usize::from(self.model_idx)];
            let slot16 = x as u16;
            let mut bucket = usize::from(model.window[usize::from(slot16 >> 8)]);
            // Branchless CMOV step covers >99.9% of coarse bins; cold loop handles multi-boundary bins.
            bucket += usize::from(model.start_m1[bucket + 1] < slot16);
            if model.start_m1[bucket + 1] < slot16 {
                while model.start_m1[bucket + 1] < slot16 {
                    bucket += 1;
                }
            }
            let offset = u32::from(slot16)
                .wrapping_sub(1)
                .wrapping_sub(u32::from(model.start_m1[bucket]));
            let freq = u32::from(model.freq[bucket]);
            let quot = ((u64::from(offset) * model.recip[bucket]) >> 32) as u32;
            let sym = BUCKET_BASE_SYM[bucket] + quot;
            let rem = offset.wrapping_sub(quot.wrapping_mul(freq));
            self.state = (x >> 16).wrapping_mul(freq).wrapping_add(rem);
            self.emitted = i16::from(sym as u8);
        } else if self.remaining != 0 {
            self.state = x;
        } else {
            self.stage = 0;
            if self.pending_byte < 0 {
                self.flags |= FLAG_NEEDS_BYTE;
            } else {
                self.flags &= !FLAG_NEEDS_BYTE;
            }
            if (self.flags & FLAG_RESET_STATE) != 0 {
                self.state = 0;
            }
        }
    }
}

/// Direct-slice monomorphized 8-byte-per-round rANS scheduler for 12 or 16 lanes.
fn run_lane_schedule_slice<const LANES: usize, const SYMS: usize>(
    tables: &Tables,
    widths: &[u8; LANES],
    block_count: usize,
    src: &[u8],
    records_out: &mut [u8],
) -> Result<(), Error> {
    let mut lanes: [RansLane; LANES] = std::array::from_fn(|i| RansLane::init(widths[i]));
    let models = &*tables.models;
    let stride = LANES * SYMS;
    let full_mask = (1u32 << LANES) - 1;
    let src_len = src.len();
    let mut pos = 0usize;

    for record in records_out[..block_count * stride].chunks_exact_mut(stride) {
        for col in 0..SYMS {
            let mut pending_mask = full_mask;
            let mut stagnant_rounds = 0u32;

            while pending_mask != 0 {
                let mask_before = pending_mask;
                let mut bytes_left = BYTES_PER_ROUND;

                for (lane_idx, lane) in lanes.iter_mut().enumerate() {
                    let lane_bit = 1u32 << lane_idx;
                    if (lane.flags & FLAG_STALLED) == 0 {
                        lane.advance(models);
                    }
                    // Freeze lanes holding a lookahead symbol until the next column starts.
                    if lane.emitted >= 0 && (pending_mask & lane_bit) == 0 {
                        lane.flags |= FLAG_STALLED;
                        continue;
                    }
                    if (lane.flags & FLAG_NEEDS_BYTE) != 0 {
                        if bytes_left == 0 {
                            lane.flags |= FLAG_STALLED;
                            continue;
                        }
                        if pos < src_len {
                            lane.pending_byte = i16::from(src[pos]);
                            pos += 1;
                            bytes_left -= 1;
                        }
                    }
                    lane.flags &= !FLAG_STALLED;
                    if lane.emitted >= 0 {
                        record[lane_idx * SYMS + col] = lane.emitted as u8;
                        lane.emitted = -1;
                        pending_mask &= !lane_bit;
                    }
                }

                let progressed = bytes_left != BYTES_PER_ROUND || pending_mask != mask_before;
                stagnant_rounds = if progressed { 0 } else { stagnant_rounds + 1 };
                if stagnant_rounds >= 4 {
                    return Err(Error("the stream ends early or is corrupt"));
                }
            }
        }
    }
    Ok(())
}

/// Runs the deterministic 8-byte-per-round hardware schedule across 12 or 16 rANS lanes.
#[cfg(test)]
fn run_lane_schedule(
    tables: &Tables,
    widths: &[u8],
    syms_per_lane: usize,
    block_count: usize,
    mut next_byte: impl FnMut(usize) -> Option<u8>,
    records_out: &mut [u8],
) -> Result<(), Error> {
    let mut lane_bank = [RansLane::init(0); 16];
    let lane_count = widths.len();
    let lanes = &mut lane_bank[..lane_count];
    for (slot, &w) in lanes.iter_mut().zip(widths.iter()) {
        *slot = RansLane::init(w);
    }

    let models = &*tables.models;
    let stride = lane_count * syms_per_lane;
    let full_mask = (1u32 << lane_count) - 1;

    for record in records_out[..block_count * stride].chunks_exact_mut(stride) {
        for col in 0..syms_per_lane {
            let mut pending_mask = full_mask;
            let mut stagnant_rounds = 0u32;

            while pending_mask != 0 {
                let mask_before = pending_mask;
                let mut bytes_left = BYTES_PER_ROUND;

                for (lane_idx, lane) in lanes.iter_mut().enumerate() {
                    let lane_bit = 1u32 << lane_idx;
                    if (lane.flags & FLAG_STALLED) == 0 {
                        lane.advance(models);
                    }
                    // Freeze lanes that produced one symbol ahead until the next column.
                    if lane.emitted >= 0 && (pending_mask & lane_bit) == 0 {
                        lane.flags |= FLAG_STALLED;
                        continue;
                    }
                    if (lane.flags & FLAG_NEEDS_BYTE) != 0 {
                        if bytes_left == 0 {
                            lane.flags |= FLAG_STALLED;
                            continue;
                        }
                        if let Some(byte) = next_byte(lane_idx) {
                            lane.pending_byte = i16::from(byte);
                            bytes_left -= 1;
                        }
                    }
                    lane.flags &= !FLAG_STALLED;
                    if lane.emitted >= 0 {
                        record[lane_idx * syms_per_lane + col] = lane.emitted as u8;
                        lane.emitted = -1;
                        pending_mask &= !lane_bit;
                    }
                }

                let progressed = bytes_left != BYTES_PER_ROUND || pending_mask != mask_before;
                stagnant_rounds = if progressed { 0 } else { stagnant_rounds + 1 };
                if stagnant_rounds >= 4 {
                    return Err(Error("the stream ends early or is corrupt"));
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Bit-math LUTs, zigzag decoding, and 256-entry block history ring
// ---------------------------------------------------------------------------

const fn generate_zigzag_lut(bit_width: u32) -> [u8; 256] {
    let mask = ((1u32 << bit_width) - 1) as u8;
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let code = i as u8;
        let sign = if (code & 1) != 0 { mask } else { 0 };
        lut[i] = ((code >> 1) ^ sign) & mask;
        i += 1;
    }
    lut
}

const fn generate_morton_spread8() -> [u16; 256] {
    let mut lut = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut spread = 0u16;
        let mut bit = 0u32;
        while bit < 8 {
            if ((i >> bit) & 1) != 0 {
                spread |= 1u16 << (2 * bit);
            }
            bit += 1;
        }
        lut[i] = spread;
        i += 1;
    }
    lut
}

const ZZ5_LUT: [u8; 256] = generate_zigzag_lut(5);
const ZZ6_LUT: [u8; 256] = generate_zigzag_lut(6);
const MORTON_SPREAD8: [u16; 256] = generate_morton_spread8();

#[inline(always)]
fn interleave_bytes(even: u8, odd: u8) -> u16 {
    MORTON_SPREAD8[usize::from(even)] | (MORTON_SPREAD8[usize::from(odd)] << 1)
}

#[inline(always)]
fn decode_zigzag16(code: u16) -> u16 {
    (code >> 1) ^ (code & 1).wrapping_neg()
}

#[inline(always)]
fn add_left_aligned_residual(predictor: u16, code: u16, width: u8) -> u16 {
    let shift = 16 - width;
    (predictor >> shift).wrapping_add(decode_zigzag16(code)) << shift
}

fn with_tls_ring<T: 'static, R>(
    key: &'static std::thread::LocalKey<RefCell<Vec<T>>>,
    f: impl FnOnce(&mut Vec<T>) -> R,
) -> R {
    let mut f = Some(f);
    if let Ok(Ok(res)) = key.try_with(|slot| {
        slot.try_borrow_mut()
            .map(|mut v| (f.take().unwrap())(&mut v))
    }) {
        return res;
    }
    let mut fallback = Vec::new();
    (f.take().unwrap())(&mut fallback)
}

/// Per-thread reusable history-ring backing storage so BCPack decodes avoid
/// allocating a fresh 256-entry `Vec` on every texture block stream.
trait HistoryScratch: Copy + Default + 'static {
    fn with_ring<R>(f: impl FnOnce(&mut Vec<Self>) -> R) -> R;
}

impl HistoryScratch for PlainBlockState {
    fn with_ring<R>(f: impl FnOnce(&mut Vec<Self>) -> R) -> R {
        thread_local! {
            static PLAIN_HISTORY: RefCell<Vec<PlainBlockState>> = const { RefCell::new(Vec::new()) };
        }
        with_tls_ring(&PLAIN_HISTORY, f)
    }
}

impl HistoryScratch for (Bc6EndpointState, Bc6IndexState) {
    fn with_ring<R>(f: impl FnOnce(&mut Vec<Self>) -> R) -> R {
        thread_local! {
            static BC6_HISTORY: RefCell<Vec<(Bc6EndpointState, Bc6IndexState)>> =
                const { RefCell::new(Vec::new()) };
        }
        with_tls_ring(&BC6_HISTORY, f)
    }
}

impl HistoryScratch for (Bc7EndpointState, Bc7IndexState) {
    fn with_ring<R>(f: impl FnOnce(&mut Vec<Self>) -> R) -> R {
        thread_local! {
            static BC7_HISTORY: RefCell<Vec<(Bc7EndpointState, Bc7IndexState)>> =
                const { RefCell::new(Vec::new()) };
        }
        with_tls_ring(&BC7_HISTORY, f)
    }
}

/// 256-block sliding history ring backed by a 255-entry static dictionary for pre-block-0 refs.
struct HistoryBuffer<'d, 'r, T> {
    ring: &'r mut Vec<T>,
    dict: &'d [T],
    zero: T,
}

impl<'d, 'r, T: Copy + Default> HistoryBuffer<'d, 'r, T> {
    fn with_storage(ring: &'r mut Vec<T>, dict: &'d [T], _expected_blocks: usize) -> Self {
        if ring.len() < HISTORY_LEN {
            ring.resize(HISTORY_LEN, T::default());
        }
        Self {
            ring,
            dict,
            zero: T::default(),
        }
    }

    #[inline(always)]
    fn resolve(&self, block_idx: usize, dist: u8) -> &T {
        if dist == 0 {
            return &self.zero;
        }
        let d = usize::from(dist);
        if let Some(prev) = block_idx.checked_sub(d) {
            &self.ring[prev & (HISTORY_LEN - 1)]
        } else {
            &self.dict[d - 1 - block_idx]
        }
    }

    #[inline(always)]
    fn record(&mut self, block_idx: usize, state: T) {
        self.ring[block_idx & (HISTORY_LEN - 1)] = state;
    }
}

#[inline]
fn decode_backref_distances(rec: &[u8], paired_refs: bool) -> (u8, u8) {
    let (ep_delta, ix_dist) = if paired_refs {
        (
            interleave_bytes(rec[0], rec[1]) as u8,
            interleave_bytes(rec[2], rec[3]) as u8,
        )
    } else {
        (rec[0], rec[1])
    };
    let ep_dist = ix_dist.wrapping_add(decode_zigzag16(u16::from(ep_delta)) as u8);
    (ep_dist, ix_dist)
}

fn drive_reconstruction<'a, T: HistoryScratch>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[T],
    paired_refs: bool,
    mut decode_block: impl FnMut(&[u8], &T, &T, &mut [u8]) -> Result<T, Error>,
) -> Result<(), Error> {
    let expected = records.size_hint().0;
    T::with_ring(|ring| {
        let mut history = HistoryBuffer::with_storage(ring, dictionary, expected);
        for (idx, (rec, dst)) in records.zip(blocks).enumerate() {
            let (ep_dist, ix_dist) = decode_backref_distances(rec, paired_refs);
            let ep_pred = history.resolve(idx, ep_dist);
            let ix_pred = history.resolve(idx, ix_dist);
            let next_state = decode_block(rec, ep_pred, ix_pred, dst)?;
            history.record(idx, next_state);
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Plain BC1 / BC3 / BC4 / BC5 block reconstruction
// ---------------------------------------------------------------------------

const BC1_INDEX_REMAP: [u32; 4] = [0, 2, 3, 1];
const BC4_INDEX_REMAP: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

#[inline]
fn predict_u8(base: u8, residual_code: u8) -> u8 {
    base.wrapping_add(decode_zigzag16(u16::from(residual_code)) as u8)
}

#[allow(clippy::too_many_arguments)]
fn pack_color_plane(
    rec: &[u8],
    ep_pred: &PlainBlockState,
    ix_pred: &PlainBlockState,
    next: &mut PlainBlockState,
    plane_ix_base: usize,
    ep_src_slots: [usize; 6],
    quad_src_start: usize,
    rank: &[u8; 256],
) -> u64 {
    const SHIFTS: [u32; 6] = [11, 5, 0, 27, 21, 16];
    const MASKS: [u8; 6] = [31, 63, 31, 31, 63, 31];
    const QUAD_ORIGINS: [usize; 4] = [0, 2, 8, 10];
    const PIXEL_OFFSETS: [usize; 4] = [0, 1, 4, 5];

    let mut word = 0u64;
    for k in 0..6 {
        let ch = predict_u8(ep_pred.endpoints[k], rec[ep_src_slots[k]]) & MASKS[k];
        next.endpoints[k] = ch;
        word |= u64::from(ch) << SHIFTS[k];
    }
    for (q, &origin) in QUAD_ORIGINS.iter().enumerate() {
        let quad_delta = rank[usize::from(rec[quad_src_start + q])];
        for (k, &delta_p) in PIXEL_OFFSETS.iter().enumerate() {
            let p = origin + delta_p;
            let idx = ix_pred.indices[plane_ix_base + p].wrapping_add(quad_delta >> (2 * k)) & 3;
            next.indices[plane_ix_base + p] = idx;
            word |= u64::from(BC1_INDEX_REMAP[usize::from(idx)]) << (32 + 2 * p);
        }
    }
    word
}

#[allow(clippy::too_many_arguments)]
fn pack_alpha_plane(
    rec: &[u8],
    ep_pred: &PlainBlockState,
    ix_pred: &PlainBlockState,
    next: &mut PlainBlockState,
    plane_ix_base: usize,
    ep_dst_slot: usize,
    ep_src_slot: usize,
    pair_src_start: usize,
    rank: &[u8; 64],
) -> u64 {
    let e0 = predict_u8(ep_pred.endpoints[ep_dst_slot], rec[ep_src_slot]);
    let e1 = predict_u8(ep_pred.endpoints[ep_dst_slot + 1], rec[ep_src_slot + 1]);
    next.endpoints[ep_dst_slot] = e0;
    next.endpoints[ep_dst_slot + 1] = e1;

    let mut word = u64::from(u16::from_le_bytes([e0, e1]) ^ 0x8080);
    for k in 0..8 {
        let pair = rank[usize::from(rec[pair_src_start + k] & 63)];
        let i0 = ix_pred.indices[plane_ix_base + 2 * k].wrapping_add(pair) & 7;
        let i1 = ix_pred.indices[plane_ix_base + 2 * k + 1].wrapping_add(pair >> 4) & 7;
        next.indices[plane_ix_base + 2 * k] = i0;
        next.indices[plane_ix_base + 2 * k + 1] = i1;
        let pair_bits = BC4_INDEX_REMAP[usize::from(i0)] | (BC4_INDEX_REMAP[usize::from(i1)] << 3);
        word |= pair_bits << (16 + 6 * k);
    }
    word
}

#[inline]
fn has_avx2_bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_color_plane_avx2_bmi2(
    rec: &[u8],
    ep_pred: &PlainBlockState,
    ix_pred: &PlainBlockState,
    next: &mut PlainBlockState,
    plane_ix_base: usize,
    ep_src_slots: [usize; 6],
    quad_src_start: usize,
    qtop: &[u16; 256],
    qbot: &[u16; 256],
) -> u64 {
    use core::arch::x86_64::*;

    let r0 = ep_pred.endpoints[0].wrapping_add(ZZ5_LUT[usize::from(rec[ep_src_slots[0]])]) & 31;
    let g0 = ep_pred.endpoints[1].wrapping_add(ZZ6_LUT[usize::from(rec[ep_src_slots[1]])]) & 63;
    let b0 = ep_pred.endpoints[2].wrapping_add(ZZ5_LUT[usize::from(rec[ep_src_slots[2]])]) & 31;
    let r1 = ep_pred.endpoints[3].wrapping_add(ZZ5_LUT[usize::from(rec[ep_src_slots[3]])]) & 31;
    let g1 = ep_pred.endpoints[4].wrapping_add(ZZ6_LUT[usize::from(rec[ep_src_slots[4]])]) & 63;
    let b1 = ep_pred.endpoints[5].wrapping_add(ZZ5_LUT[usize::from(rec[ep_src_slots[5]])]) & 31;
    next.endpoints[..6].copy_from_slice(&[r0, g0, b0, r1, g1, b1]);
    let c0 = (u32::from(r0) << 11) | (u32::from(g0) << 5) | u32::from(b0);
    let c1 = (u32::from(r1) << 11) | (u32::from(g1) << 5) | u32::from(b1);

    let q0 = usize::from(rec[quad_src_start]);
    let q1 = usize::from(rec[quad_src_start + 1]);
    let q2 = usize::from(rec[quad_src_start + 2]);
    let q3 = usize::from(rec[quad_src_start + 3]);
    let row0 = u32::from(qtop[q0]) | (u32::from(qtop[q1]) << 16);
    let row1 = u32::from(qbot[q0]) | (u32::from(qbot[q1]) << 16);
    let row2 = u32::from(qtop[q2]) | (u32::from(qtop[q3]) << 16);
    let row3 = u32::from(qbot[q2]) | (u32::from(qbot[q3]) << 16);
    let res_vec = _mm_set_epi32(row3 as i32, row2 as i32, row1 as i32, row0 as i32);

    // SAFETY: `plane_ix_base` is 0 or 16 within a 32-byte `indices` array.
    let pred_vec = unsafe { _mm_loadu_si128(ix_pred.indices[plane_ix_base..].as_ptr().cast()) };
    let cur_ix = _mm_and_si128(_mm_add_epi8(res_vec, pred_vec), _mm_set1_epi8(3));
    unsafe {
        _mm_storeu_si128(next.indices[plane_ix_base..].as_mut_ptr().cast(), cur_ix);
    }

    let b1_top = _mm_slli_epi16(cur_ix, 6);
    let b0_top = _mm_slli_epi16(cur_ix, 7);
    let lo_mask = _mm_movemask_epi8(b1_top) as u32;
    let hi_mask = _mm_movemask_epi8(_mm_xor_si128(b1_top, b0_top)) as u32;
    let idx_bits = _pdep_u32(lo_mask, 0x5555_5555) | _pdep_u32(hi_mask, 0xAAAA_AAAA);

    u64::from(c0) | (u64::from(c1) << 16) | (u64::from(idx_bits) << 32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_alpha_plane_avx2_bmi2(
    rec: &[u8],
    ep_pred: &PlainBlockState,
    ix_pred: &PlainBlockState,
    next: &mut PlainBlockState,
    plane_ix_base: usize,
    ep_dst_slot: usize,
    ep_src_slot: usize,
    pair_src_start: usize,
    pair_lut: &[u16; 64],
) -> u64 {
    use core::arch::x86_64::*;

    let e0 = predict_u8(ep_pred.endpoints[ep_dst_slot], rec[ep_src_slot]);
    let e1 = predict_u8(ep_pred.endpoints[ep_dst_slot + 1], rec[ep_src_slot + 1]);
    next.endpoints[ep_dst_slot] = e0;
    next.endpoints[ep_dst_slot + 1] = e1;

    let p0 = pair_lut[usize::from(rec[pair_src_start] & 63)] as i16;
    let p1 = pair_lut[usize::from(rec[pair_src_start + 1] & 63)] as i16;
    let p2 = pair_lut[usize::from(rec[pair_src_start + 2] & 63)] as i16;
    let p3 = pair_lut[usize::from(rec[pair_src_start + 3] & 63)] as i16;
    let p4 = pair_lut[usize::from(rec[pair_src_start + 4] & 63)] as i16;
    let p5 = pair_lut[usize::from(rec[pair_src_start + 5] & 63)] as i16;
    let p6 = pair_lut[usize::from(rec[pair_src_start + 6] & 63)] as i16;
    let p7 = pair_lut[usize::from(rec[pair_src_start + 7] & 63)] as i16;
    let res_vec = _mm_set_epi16(p7, p6, p5, p4, p3, p2, p1, p0);

    // SAFETY: `plane_ix_base` is 0 or 16 within a 32-byte `indices` array.
    let pred_vec = unsafe { _mm_loadu_si128(ix_pred.indices[plane_ix_base..].as_ptr().cast()) };
    let cur_ix = _mm_and_si128(_mm_add_epi8(pred_vec, res_vec), _mm_set1_epi8(7));
    unsafe {
        _mm_storeu_si128(next.indices[plane_ix_base..].as_mut_ptr().cast(), cur_ix);
    }

    // Remap through `BC4_INDEX_REMAP = [0, 2, 3, 4, 5, 6, 7, 1]` and bit-pack 16x3 bits.
    let remap_lut = _mm_setr_epi8(0, 2, 3, 4, 5, 6, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let mapped = _mm_shuffle_epi8(remap_lut, cur_ix);
    let lo64 = _mm_cvtsi128_si64(mapped) as u64;
    let hi64 = _mm_extract_epi64::<1>(mapped) as u64;
    let idx_lo = _pext_u64(lo64, 0x0707_0707_0707_0707);
    let idx_hi = _pext_u64(hi64, 0x0707_0707_0707_0707);

    u64::from(u16::from_le_bytes([e0, e1]) ^ 0x8080) | (idx_lo << 16) | (idx_hi << 40)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn decode_plain_blocks_avx2_bmi2<'a, const BC: u8>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    dict: &[PlainBlockState],
    tables: &Tables,
) -> Result<(), Error> {
    let paired = BC == 3 || BC == 5;
    let mut ring = [PlainBlockState::default(); HISTORY_LEN];
    let zero = PlainBlockState::default();

    for (idx, (rec, out_block)) in records.zip(blocks).enumerate() {
        let (ep_dist, ix_dist) = decode_backref_distances(rec, paired);
        let ep = if ep_dist == 0 {
            &zero
        } else if let Some(prev) = idx.checked_sub(usize::from(ep_dist)) {
            &ring[prev & (HISTORY_LEN - 1)]
        } else {
            &dict[usize::from(ep_dist) - 1 - idx]
        };
        let ix = if ix_dist == 0 {
            &zero
        } else if let Some(prev) = idx.checked_sub(usize::from(ix_dist)) {
            &ring[prev & (HISTORY_LEN - 1)]
        } else {
            &dict[usize::from(ix_dist) - 1 - idx]
        };

        let mut next = PlainBlockState::default();
        for (plane, dst_word) in out_block.chunks_exact_mut(8).enumerate() {
            let ix_base = plane * 16;
            // SAFETY: Executing inside `#[target_feature(enable = "avx2,bmi2")]` with no closure boundary.
            let packed = unsafe {
                match (BC, plane) {
                    (1, _) => pack_color_plane_avx2_bmi2(
                        rec,
                        ep,
                        ix,
                        &mut next,
                        ix_base,
                        [2, 3, 4, 5, 6, 7],
                        8,
                        &tables.ranks.bc1_quad_top,
                        &tables.ranks.bc1_quad_bot,
                    ),
                    (3, 1) => pack_color_plane_avx2_bmi2(
                        rec,
                        ep,
                        ix,
                        &mut next,
                        ix_base,
                        [14, 16, 18, 15, 17, 19],
                        20,
                        &tables.ranks.bc3_quad_top,
                        &tables.ranks.bc3_quad_bot,
                    ),
                    (3, _) => pack_alpha_plane_avx2_bmi2(
                        rec,
                        ep,
                        ix,
                        &mut next,
                        ix_base,
                        6,
                        4,
                        6,
                        &tables.ranks.bc3_alpha_pair,
                    ),
                    (4, _) => pack_alpha_plane_avx2_bmi2(
                        rec,
                        ep,
                        ix,
                        &mut next,
                        ix_base,
                        0,
                        2,
                        4,
                        &tables.ranks.bc4_pair,
                    ),
                    _ => pack_alpha_plane_avx2_bmi2(
                        rec,
                        ep,
                        ix,
                        &mut next,
                        ix_base,
                        2 * plane,
                        4 + 2 * plane,
                        8 + 8 * plane,
                        &tables.ranks.bc5_pair,
                    ),
                }
            };
            dst_word.copy_from_slice(&packed.to_le_bytes());
        }
        ring[idx & (HISTORY_LEN - 1)] = next;
    }
    Ok(())
}

fn decode_plain_blocks_scalar<'a, const BC: u8>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    dict: &[PlainBlockState],
    tables: &Tables,
) -> Result<(), Error> {
    let paired = BC == 3 || BC == 5;
    drive_reconstruction(records, blocks, dict, paired, |rec, ep, ix, out_block| {
        let mut next = PlainBlockState::default();
        for (plane, dst_word) in out_block.chunks_exact_mut(8).enumerate() {
            let ix_base = plane * 16;
            let packed = match (BC, plane) {
                (1, _) => pack_color_plane(
                    rec,
                    ep,
                    ix,
                    &mut next,
                    ix_base,
                    [2, 3, 4, 5, 6, 7],
                    8,
                    &tables.ranks.bc1,
                ),
                (3, 1) => pack_color_plane(
                    rec,
                    ep,
                    ix,
                    &mut next,
                    ix_base,
                    [14, 16, 18, 15, 17, 19],
                    20,
                    &tables.ranks.bc3_color,
                ),
                (3, _) => pack_alpha_plane(
                    rec,
                    ep,
                    ix,
                    &mut next,
                    ix_base,
                    6,
                    4,
                    6,
                    &tables.ranks.bc3_alpha,
                ),
                (4, _) => {
                    pack_alpha_plane(rec, ep, ix, &mut next, ix_base, 0, 2, 4, &tables.ranks.bc4)
                }
                _ => pack_alpha_plane(
                    rec,
                    ep,
                    ix,
                    &mut next,
                    ix_base,
                    2 * plane,
                    4 + 2 * plane,
                    8 + 8 * plane,
                    &tables.ranks.bc5,
                ),
            };
            dst_word.copy_from_slice(&packed.to_le_bytes());
        }
        Ok(next)
    })
}

fn decode_plain_blocks<'a, const BC: u8>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    dict: &[PlainBlockState],
    tables: &Tables,
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_bmi2() {
        // SAFETY: Runtime CPUID confirmed both `avx2` and `bmi2`.
        return unsafe { decode_plain_blocks_avx2_bmi2::<BC>(records, blocks, dict, tables) };
    }
    decode_plain_blocks_scalar::<BC>(records, blocks, dict, tables)
}

// ---------------------------------------------------------------------------
// Shared BC6H / BC7 index predictor & MSB-to-LSB 128-bit block assembler
// ---------------------------------------------------------------------------

const fn extract_even_bits_const(v: u8) -> u8 {
    let a = v & 0x55;
    let b = (a | (a >> 1)) & 0x33;
    (b | (b >> 2)) & 0x0F
}

const fn zigzag_nibble_i16(code: u8) -> i16 {
    let c = code as u16;
    ((c >> 1) ^ (c & 1).wrapping_neg()) as i16
}

/// Precomputed deinterleaved + zigzag-decoded signed residual pairs for BC6H/BC7
/// index lanes `0..6` (odd-bit pixel first, even-bit pixel second).
const DEINTERLEAVE_ZZ_LO: [[i16; 2]; 256] = {
    let mut lut = [[0i16; 2]; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = i as u8;
        lut[i] = [
            zigzag_nibble_i16(extract_even_bits_const(v >> 1)),
            zigzag_nibble_i16(extract_even_bits_const(v)),
        ];
        i += 1;
    }
    lut
};

/// Precomputed deinterleaved + zigzag-decoded signed residual pairs for BC6H/BC7
/// index lanes `6..8` (even-bit pixel first, odd-bit pixel second).
const DEINTERLEAVE_ZZ_HI: [[i16; 2]; 256] = {
    let mut lut = [[0i16; 2]; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = i as u8;
        lut[i] = [
            zigzag_nibble_i16(extract_even_bits_const(v)),
            zigzag_nibble_i16(extract_even_bits_const(v >> 1)),
        ];
        i += 1;
    }
    lut
};

#[inline(always)]
fn pack_u32_pair(pair: [i16; 2]) -> u32 {
    u32::from(pair[0] as u16) | (u32::from(pair[1] as u16) << 16)
}

/// AVX2+BMI2 16-pixel vector index predictor and anchor-stripping bit-packer for BC6H/BC7.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn predict_and_pack_indices_avx2_bmi2(
    paired_bytes: [u8; 8],
    prev_indices: &[i16; 16],
    prev_bits: u8,
    out_indices: &mut [i16; 16],
    dst_bits: u8,
    anchor_mask: u16,
    xor_bias: u16,
) -> u64 {
    use core::arch::x86_64::*;

    debug_assert!((1..=4).contains(&dst_bits));

    let zz_vec = _mm256_setr_epi32(
        pack_u32_pair(DEINTERLEAVE_ZZ_LO[usize::from(paired_bytes[0])]) as i32,
        pack_u32_pair(DEINTERLEAVE_ZZ_LO[usize::from(paired_bytes[1])]) as i32,
        pack_u32_pair(DEINTERLEAVE_ZZ_LO[usize::from(paired_bytes[2])]) as i32,
        pack_u32_pair(DEINTERLEAVE_ZZ_LO[usize::from(paired_bytes[3])]) as i32,
        pack_u32_pair(DEINTERLEAVE_ZZ_LO[usize::from(paired_bytes[4])]) as i32,
        pack_u32_pair(DEINTERLEAVE_ZZ_LO[usize::from(paired_bytes[5])]) as i32,
        pack_u32_pair(DEINTERLEAVE_ZZ_HI[usize::from(paired_bytes[6])]) as i32,
        pack_u32_pair(DEINTERLEAVE_ZZ_HI[usize::from(paired_bytes[7])]) as i32,
    );

    let shift_dst = _mm_cvtsi32_si128(i32::from(16 - dst_bits));
    let base_shr = if (1..=16).contains(&prev_bits) {
        // SAFETY: `prev_indices` is a 32-byte `[i16; 16]` reference.
        let prev = unsafe { _mm256_loadu_si256(prev_indices.as_ptr().cast()) };
        let aligned_prev = _mm256_sll_epi16(prev, _mm_cvtsi32_si128(i32::from(16 - prev_bits)));
        _mm256_srl_epi16(aligned_prev, shift_dst)
    } else {
        _mm256_setzero_si256()
    };

    let sum = _mm256_add_epi16(base_shr, zz_vec);
    let signed = _mm256_sra_epi16(_mm256_sll_epi16(sum, shift_dst), shift_dst);
    // SAFETY: `out_indices` is a 32-byte `[i16; 16]` mutable reference.
    unsafe { _mm256_storeu_si256(out_indices.as_mut_ptr().cast(), signed) };

    let mask_vec = _mm256_set1_epi16(((1u16 << dst_bits) - 1) as i16);
    let biased = _mm256_and_si256(
        _mm256_xor_si256(signed, _mm256_set1_epi16(xor_bias as i16)),
        mask_vec,
    );
    // In-lane pack keeps lanes 0..8 in the low 128-bit half and lanes 8..16 in the high half.
    let packed_u8 = _mm256_packus_epi16(biased, biased);
    let lo64 = _mm_cvtsi128_si64(_mm256_castsi256_si128(packed_u8)) as u64;
    let hi64 = _mm_cvtsi128_si64(_mm256_extracti128_si256::<1>(packed_u8)) as u64;

    let per_byte_full = 0x0101_0101_0101_0101u64 * ((1u64 << dst_bits) - 1);
    let msb_slots = 0x0101_0101_0101_0101u64 << (dst_bits - 1);
    let lo_anchor = u64::from(anchor_mask & 0xFF);
    let hi_anchor = u64::from(anchor_mask >> 8);
    let lo_mask = per_byte_full ^ _pdep_u64(lo_anchor, msb_slots);
    let hi_mask = per_byte_full ^ _pdep_u64(hi_anchor, msb_slots);
    let lo_bits = _pext_u64(lo64, lo_mask);
    let hi_bits = _pext_u64(hi64, hi_mask);
    let lo_width = 8 * u32::from(dst_bits) - lo_anchor.count_ones();
    lo_bits | (hi_bits << lo_width)
}

/// Packs 16 predicted signed indices into a contiguous bitfield, omitting the
/// leading zero bit at every anchor pixel identified in `anchor_mask`.
fn predict_and_pack_indices_scalar(
    paired_bytes: [u8; 8],
    prev_indices: &[i16; 16],
    prev_bits: u8,
    out_indices: &mut [i16; 16],
    dst_bits: u8,
    anchor_mask: u16,
    xor_bias: u16,
) -> u64 {
    let shift = 16 - dst_bits;
    let prev_valid = (1..=16).contains(&prev_bits);
    let prev_shift = if prev_valid { 16 - prev_bits } else { 0 };
    let mut packed = 0u64;
    let mut bit_cursor = 0u32;
    for (pair_idx, raw_pair) in paired_bytes.into_iter().enumerate() {
        let deltas = if pair_idx < 6 {
            DEINTERLEAVE_ZZ_LO[usize::from(raw_pair)]
        } else {
            DEINTERLEAVE_ZZ_HI[usize::from(raw_pair)]
        };
        for (sub, delta) in deltas.into_iter().enumerate() {
            let px = pair_idx * 2 + sub;
            let base = if prev_valid {
                (prev_indices[px] as u16) << prev_shift
            } else {
                0
            };
            let aligned = (base >> shift).wrapping_add(delta as u16) << shift;
            out_indices[px] = (aligned as i16) >> shift;
            let field_bits = dst_bits - (((anchor_mask >> px) & 1) as u8);
            let stored = ((out_indices[px] as u16) ^ xor_bias) & ((1u16 << field_bits) - 1);
            packed |= u64::from(stored) << bit_cursor;
            bit_cursor += u32::from(field_bits);
        }
    }
    packed
}

/// Builds a 128-bit BC6H or BC7 block by prepending fields from MSB down to LSB.
#[derive(Default)]
struct HighToLowBitStream(u128);

impl HighToLowBitStream {
    #[inline(always)]
    fn push_low(&mut self, value: u16, width: u8) {
        if width > 0 {
            let mask = (1u128 << width) - 1;
            self.0 = (self.0 << width) | (u128::from(value) & mask);
        }
    }

    #[inline(always)]
    fn push_wide(&mut self, value: u64, width: u32) {
        self.0 = (self.0 << width) | u128::from(value);
    }

    #[inline(always)]
    fn finish_with_code(self, code: u64, width: u32) -> [u8; 16] {
        let word = (self.0 << width) | u128::from(code);
        word.to_le_bytes()
    }
}

// ---------------------------------------------------------------------------
// BC7 specification tables & decoder
// ---------------------------------------------------------------------------

/// Published BC7 anchor index triples per partition `0..64`:
/// `(subset2_anchor, subset3_second_anchor, subset3_third_anchor)`.
const BC7_PARTITION_ANCHORS: [(u8, u8, u8); 64] = [
    (15, 3, 15),
    (15, 3, 8),
    (15, 15, 8),
    (15, 15, 3),
    (15, 8, 15),
    (15, 3, 15),
    (15, 15, 3),
    (15, 15, 8),
    (15, 8, 15),
    (15, 8, 15),
    (15, 6, 15),
    (15, 6, 15),
    (15, 6, 15),
    (15, 5, 15),
    (15, 3, 15),
    (15, 3, 8),
    (15, 3, 15),
    (2, 3, 8),
    (8, 8, 15),
    (2, 15, 3),
    (2, 3, 15),
    (8, 3, 8),
    (8, 6, 15),
    (15, 10, 8),
    (2, 5, 3),
    (8, 8, 15),
    (2, 8, 6),
    (2, 6, 10),
    (8, 8, 15),
    (8, 5, 15),
    (2, 15, 10),
    (2, 15, 8),
    (15, 8, 15),
    (15, 15, 3),
    (6, 3, 15),
    (8, 5, 10),
    (2, 6, 10),
    (8, 10, 8),
    (15, 8, 9),
    (15, 15, 10),
    (2, 15, 6),
    (8, 3, 15),
    (2, 15, 8),
    (2, 5, 15),
    (2, 15, 3),
    (15, 15, 6),
    (15, 15, 6),
    (6, 15, 8),
    (6, 3, 15),
    (2, 15, 3),
    (6, 5, 15),
    (8, 5, 15),
    (15, 5, 15),
    (15, 8, 15),
    (2, 5, 15),
    (2, 10, 15),
    (15, 5, 15),
    (15, 10, 15),
    (15, 8, 15),
    (15, 13, 15),
    (15, 15, 3),
    (2, 12, 15),
    (2, 3, 15),
    (15, 3, 8),
];

#[derive(Clone, Copy)]
enum Bc7PBitPolicy {
    None,
    PerEndpoint,
    SharedPerSubset,
}

#[derive(Clone, Copy)]
enum Bc7HeaderPolicy {
    Partition4,
    Partition6,
    CtrlShift3Width3,
    CtrlShift3Width2,
    Empty,
}

#[derive(Clone, Copy)]
struct Bc7ModeSpec {
    channel_bits: [u8; 4],
    index_bits: [u8; 2],
    pbits: Bc7PBitPolicy,
    header: Bc7HeaderPolicy,
}

const BC7_MODE_SPECS: [Bc7ModeSpec; 8] = [
    Bc7ModeSpec {
        channel_bits: [4, 4, 4, 0],
        index_bits: [3, 0],
        pbits: Bc7PBitPolicy::PerEndpoint,
        header: Bc7HeaderPolicy::Partition4,
    },
    Bc7ModeSpec {
        channel_bits: [6, 6, 6, 0],
        index_bits: [3, 0],
        pbits: Bc7PBitPolicy::SharedPerSubset,
        header: Bc7HeaderPolicy::Partition6,
    },
    Bc7ModeSpec {
        channel_bits: [5, 5, 5, 0],
        index_bits: [2, 0],
        pbits: Bc7PBitPolicy::None,
        header: Bc7HeaderPolicy::Partition6,
    },
    Bc7ModeSpec {
        channel_bits: [7, 7, 7, 0],
        index_bits: [2, 0],
        pbits: Bc7PBitPolicy::PerEndpoint,
        header: Bc7HeaderPolicy::Partition6,
    },
    Bc7ModeSpec {
        channel_bits: [5, 5, 5, 6],
        index_bits: [3, 2],
        pbits: Bc7PBitPolicy::None,
        header: Bc7HeaderPolicy::CtrlShift3Width3,
    },
    Bc7ModeSpec {
        channel_bits: [7, 7, 7, 8],
        index_bits: [2, 2],
        pbits: Bc7PBitPolicy::None,
        header: Bc7HeaderPolicy::CtrlShift3Width2,
    },
    Bc7ModeSpec {
        channel_bits: [7, 7, 7, 7],
        index_bits: [4, 0],
        pbits: Bc7PBitPolicy::PerEndpoint,
        header: Bc7HeaderPolicy::Empty,
    },
    Bc7ModeSpec {
        channel_bits: [5, 5, 5, 5],
        index_bits: [2, 0],
        pbits: Bc7PBitPolicy::PerEndpoint,
        header: Bc7HeaderPolicy::Partition6,
    },
];

fn bc7_anchor_mask(subsets: usize, partition: usize) -> u16 {
    let (a2, a3a, a3b) = BC7_PARTITION_ANCHORS[partition];
    match subsets {
        2 => 1u16 | (1u16 << a2),
        3 => 1u16 | (1u16 << a3a) | (1u16 << a3b),
        _ => 1u16,
    }
}

#[inline(always)]
fn reconstruct_bc7_block(
    rec: &[u8],
    ep_pred: &(Bc7EndpointState, Bc7IndexState),
    ix_pred: &(Bc7EndpointState, Bc7IndexState),
    out_block: &mut [u8],
    tables: &Tables,
    mut predict_indices: impl FnMut([u8; 8], &[i16; 16], u8, &mut [i16; 16], u8, u16, u16) -> u64,
) -> Result<(Bc7EndpointState, Bc7IndexState), Error> {
    let ctrl_key = usize::from(rec[30] & 0x1F) | (usize::from(rec[31] & 0x0F) << 5);
    let ctrl = tables.bc7_controls[ctrl_key];
    if ctrl == 0 {
        return Err(Error("unused BC7 control code"));
    }

    let mode = usize::from(ctrl & 7);
    let rotation = usize::from((ctrl >> 3) & 3);
    let subset_count = usize::from((ctrl >> 6) & 3);
    let partition = usize::from((ctrl >> 8) & 63);
    let spec = BC7_MODE_SPECS[mode];
    let anchors = bc7_anchor_mask(subset_count, partition);

    let mut next_ix = Bc7IndexState {
        widths: spec.index_bits,
        sets: [[0; 16]; 2],
    };
    let mut stream = HighToLowBitStream::default();

    let set_order = if mode == 4 { [0usize, 1] } else { [1usize, 0] };
    for set_idx in set_order {
        let width = next_ix.widths[set_idx];
        if width == 0 {
            continue;
        }
        let src_slots = if set_idx == 0 {
            [22, 23, 24, 25, 26, 27, 28, 29]
        } else {
            [12, 13, 14, 15, 16, 17, 20, 21]
        };
        let packed_ix = predict_indices(
            src_slots.map(|pos| rec[pos]),
            &ix_pred.1.sets[set_idx],
            ix_pred.1.widths[set_idx],
            &mut next_ix.sets[set_idx],
            width,
            anchors,
            0,
        );
        let bit_len = 16 * u32::from(width) - anchors.count_ones();
        stream.push_wide(packed_ix, bit_len);
    }

    let mut next_ep = Bc7EndpointState {
        ctrl,
        subsets: [[0; 8]; 3],
    };
    let mut ch_order = [0usize, 1, 2, 3];
    let mut ch_bits = spec.channel_bits;
    let has_pbits = !matches!(spec.pbits, Bc7PBitPolicy::None);
    if rotation != 0 {
        ch_order.swap(3, rotation - 1);
        ch_bits.swap(3, rotation - 1);
    } else if has_pbits {
        ch_bits[0] += 1;
    }

    let pred_subsets = usize::from((ep_pred.0.ctrl >> 6) & 3);
    let mut pbits_word = 0u16;
    let mut pbit_count = 0u8;
    const SUBSET_SLOTS: [[usize; 4]; 3] = [[4, 6, 8, 10], [12, 14, 16, 18], [20, 10, 18, 0]];

    for row in 0..subset_count {
        let base_row = &ep_pred.0.subsets[if row < pred_subsets { row } else { 0 }];
        let slots = SUBSET_SLOTS[row];
        for (ch, &bits) in ch_bits.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            for side in 0..2 {
                let lane = 2 * ch + side;
                let code = if subset_count == 3 && ch == 3 {
                    0
                } else {
                    rec[slots[ch] + side]
                };
                let val = add_left_aligned_residual(base_row[lane], u16::from(code), bits);
                next_ep.subsets[row][lane] = val;

                let capture_pbit = ch == 0
                    && match spec.pbits {
                        Bc7PBitPolicy::None => false,
                        Bc7PBitPolicy::PerEndpoint => true,
                        Bc7PBitPolicy::SharedPerSubset => side == 0,
                    };
                if capture_pbit {
                    pbits_word |= ((val >> (16 - bits)) & 1) << pbit_count;
                    pbit_count += 1;
                }
            }
        }
    }

    stream.push_low(pbits_word, pbit_count);
    for ch in ch_order.into_iter().rev() {
        let emit_bits = ch_bits[ch].saturating_sub(u8::from(has_pbits && ch == 0));
        if emit_bits == 0 {
            continue;
        }
        for row in next_ep.subsets[..subset_count].iter().rev() {
            for side in [1usize, 0] {
                let raw = row[2 * ch + side] >> (16 - emit_bits);
                stream.push_low(raw, emit_bits);
            }
        }
    }

    match spec.header {
        Bc7HeaderPolicy::Partition4 => stream.push_low(partition as u16, 4),
        Bc7HeaderPolicy::Partition6 => stream.push_low(partition as u16, 6),
        Bc7HeaderPolicy::CtrlShift3Width3 => stream.push_low(ctrl >> 3, 3),
        Bc7HeaderPolicy::CtrlShift3Width2 => stream.push_low(ctrl >> 3, 2),
        Bc7HeaderPolicy::Empty => {}
    }

    out_block.copy_from_slice(&stream.finish_with_code(1u64 << mode, (mode + 1) as u32));
    Ok((next_ep, next_ix))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn decode_bc7_blocks_avx2_bmi2<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    tables: &Tables,
) -> Result<(), Error> {
    let dict = &tables.dicts.bc7_dict;
    let zero = (Bc7EndpointState::default(), Bc7IndexState::default());
    <(Bc7EndpointState, Bc7IndexState)>::with_ring(|ring| {
        if ring.len() < HISTORY_LEN {
            ring.resize(HISTORY_LEN, zero);
        }
        // SAFETY: Helper executes directly inside this `avx2,bmi2` function with zero transitions.
        unsafe { decode_bc7_ring_avx2_bmi2(records, blocks, ring, dict, tables) }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn decode_bc7_ring_avx2_bmi2<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    ring: &mut [(Bc7EndpointState, Bc7IndexState)],
    dict: &[(Bc7EndpointState, Bc7IndexState)],
    tables: &Tables,
) -> Result<(), Error> {
    let zero = (Bc7EndpointState::default(), Bc7IndexState::default());
    for (idx, (rec, out_block)) in records.zip(blocks).enumerate() {
        let (ep_dist, ix_dist) = decode_backref_distances(rec, true);
        let ep_pred = if ep_dist == 0 {
            &zero
        } else if let Some(prev) = idx.checked_sub(usize::from(ep_dist)) {
            &ring[prev & (HISTORY_LEN - 1)]
        } else {
            &dict[usize::from(ep_dist) - 1 - idx]
        };
        let ix_pred = if ix_dist == 0 {
            &zero
        } else if let Some(prev) = idx.checked_sub(usize::from(ix_dist)) {
            &ring[prev & (HISTORY_LEN - 1)]
        } else {
            &dict[usize::from(ix_dist) - 1 - idx]
        };

        let ctrl_key = usize::from(rec[30] & 0x1F) | (usize::from(rec[31] & 0x0F) << 5);
        let ctrl = tables.bc7_controls[ctrl_key];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }

        let mode = usize::from(ctrl & 7);
        let rotation = usize::from((ctrl >> 3) & 3);
        let subset_count = usize::from((ctrl >> 6) & 3);
        let partition = usize::from((ctrl >> 8) & 63);
        let spec = BC7_MODE_SPECS[mode];
        let anchors = bc7_anchor_mask(subset_count, partition);

        let mut next_ix = Bc7IndexState {
            widths: spec.index_bits,
            sets: [[0; 16]; 2],
        };
        let mut stream = HighToLowBitStream::default();

        let set_order = if mode == 4 { [0usize, 1] } else { [1usize, 0] };
        for set_idx in set_order {
            let width = next_ix.widths[set_idx];
            if width == 0 {
                continue;
            }
            let src_slots = if set_idx == 0 {
                [22, 23, 24, 25, 26, 27, 28, 29]
            } else {
                [12, 13, 14, 15, 16, 17, 20, 21]
            };
            // SAFETY: Executing inside `#[target_feature(enable = "avx2,bmi2")]`.
            let packed_ix = unsafe {
                predict_and_pack_indices_avx2_bmi2(
                    src_slots.map(|pos| rec[pos]),
                    &ix_pred.1.sets[set_idx],
                    ix_pred.1.widths[set_idx],
                    &mut next_ix.sets[set_idx],
                    width,
                    anchors,
                    0,
                )
            };
            let bit_len = 16 * u32::from(width) - anchors.count_ones();
            stream.push_wide(packed_ix, bit_len);
        }

        let mut next_ep = Bc7EndpointState {
            ctrl,
            subsets: [[0; 8]; 3],
        };
        let mut ch_order = [0usize, 1, 2, 3];
        let mut ch_bits = spec.channel_bits;
        let has_pbits = !matches!(spec.pbits, Bc7PBitPolicy::None);
        if rotation != 0 {
            ch_order.swap(3, rotation - 1);
            ch_bits.swap(3, rotation - 1);
        } else if has_pbits {
            ch_bits[0] += 1;
        }

        let pred_subsets = usize::from((ep_pred.0.ctrl >> 6) & 3);
        let mut pbits_word = 0u16;
        let mut pbit_count = 0u8;
        const SUBSET_SLOTS: [[usize; 4]; 3] = [[4, 6, 8, 10], [12, 14, 16, 18], [20, 10, 18, 0]];

        for row in 0..subset_count {
            let base_row = &ep_pred.0.subsets[if row < pred_subsets { row } else { 0 }];
            let slots = SUBSET_SLOTS[row];
            for (ch, &bits) in ch_bits.iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                for side in 0..2 {
                    let lane = 2 * ch + side;
                    let code = if subset_count == 3 && ch == 3 {
                        0
                    } else {
                        rec[slots[ch] + side]
                    };
                    let val = add_left_aligned_residual(base_row[lane], u16::from(code), bits);
                    next_ep.subsets[row][lane] = val;

                    let capture_pbit = ch == 0
                        && match spec.pbits {
                            Bc7PBitPolicy::None => false,
                            Bc7PBitPolicy::PerEndpoint => true,
                            Bc7PBitPolicy::SharedPerSubset => side == 0,
                        };
                    if capture_pbit {
                        pbits_word |= ((val >> (16 - bits)) & 1) << pbit_count;
                        pbit_count += 1;
                    }
                }
            }
        }

        stream.push_low(pbits_word, pbit_count);
        for ch in ch_order.into_iter().rev() {
            let emit_bits = ch_bits[ch].saturating_sub(u8::from(has_pbits && ch == 0));
            if emit_bits == 0 {
                continue;
            }
            for row in next_ep.subsets[..subset_count].iter().rev() {
                for side in [1usize, 0] {
                    let raw = row[2 * ch + side] >> (16 - emit_bits);
                    stream.push_low(raw, emit_bits);
                }
            }
        }

        match spec.header {
            Bc7HeaderPolicy::Partition4 => stream.push_low(partition as u16, 4),
            Bc7HeaderPolicy::Partition6 => stream.push_low(partition as u16, 6),
            Bc7HeaderPolicy::CtrlShift3Width3 => stream.push_low(ctrl >> 3, 3),
            Bc7HeaderPolicy::CtrlShift3Width2 => stream.push_low(ctrl >> 3, 2),
            Bc7HeaderPolicy::Empty => {}
        }

        out_block.copy_from_slice(&stream.finish_with_code(1u64 << mode, (mode + 1) as u32));
        ring[idx & (HISTORY_LEN - 1)] = (next_ep, next_ix);
    }
    Ok(())
}

fn decode_bc7_blocks_scalar<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    tables: &Tables,
) -> Result<(), Error> {
    drive_reconstruction(
        records,
        blocks,
        &tables.dicts.bc7_dict,
        true,
        |rec, ep_pred, ix_pred, out_block| {
            reconstruct_bc7_block(
                rec,
                ep_pred,
                ix_pred,
                out_block,
                tables,
                predict_and_pack_indices_scalar,
            )
        },
    )
}

fn decode_bc7_blocks<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    tables: &Tables,
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_bmi2() {
        // SAFETY: Runtime CPUID confirmed both `avx2` and `bmi2`.
        return unsafe { decode_bc7_blocks_avx2_bmi2(records, blocks, tables) };
    }
    decode_bc7_blocks_scalar(records, blocks, tables)
}

// ---------------------------------------------------------------------------
// BC6H specification tables & decoder
// ---------------------------------------------------------------------------

/// Single contiguous bitfield emitted into a BC6H block header.
#[derive(Clone, Copy)]
enum Bc6HeaderField {
    Endpoint { ep: u8, ch: u8, lsb: u8, len: u8 },
    Partition5,
}

const fn ep_r(ep: u8, lsb: u8, len: u8) -> Bc6HeaderField {
    Bc6HeaderField::Endpoint {
        ep,
        ch: 0,
        lsb,
        len,
    }
}

const fn ep_g(ep: u8, lsb: u8, len: u8) -> Bc6HeaderField {
    Bc6HeaderField::Endpoint {
        ep,
        ch: 1,
        lsb,
        len,
    }
}

const fn ep_b(ep: u8, lsb: u8, len: u8) -> Bc6HeaderField {
    Bc6HeaderField::Endpoint {
        ep,
        ch: 2,
        lsb,
        len,
    }
}

const PART5: Bc6HeaderField = Bc6HeaderField::Partition5;

/// Unified descriptor for each BC6H mode (modes 1..=14).
struct Bc6ModeSpec {
    wire_code: u8,
    code_bits: u8,
    index_bits: u8,
    ep_widths: [u8; 4], // [base_ep0, delta_r, delta_g, delta_b]
    fields: &'static [Bc6HeaderField],
}

const BC6_MODE_SPECS: [Bc6ModeSpec; 14] = [
    // Mode 1 (2-bit code 0b00)
    Bc6ModeSpec {
        wire_code: 0,
        code_bits: 2,
        index_bits: 3,
        ep_widths: [10, 5, 5, 5],
        fields: &[
            ep_g(2, 4, 1),
            ep_b(2, 4, 1),
            ep_b(3, 4, 1),
            ep_r(0, 0, 10),
            ep_g(0, 0, 10),
            ep_b(0, 0, 10),
            ep_r(1, 0, 5),
            ep_g(3, 4, 1),
            ep_g(2, 0, 4),
            ep_g(1, 0, 5),
            ep_b(3, 0, 1),
            ep_g(3, 0, 4),
            ep_b(1, 0, 5),
            ep_b(3, 1, 1),
            ep_b(2, 0, 4),
            ep_r(2, 0, 5),
            ep_b(3, 2, 1),
            ep_r(3, 0, 5),
            ep_b(3, 3, 1),
            PART5,
        ],
    },
    // Mode 2 (2-bit code 0b01)
    Bc6ModeSpec {
        wire_code: 1,
        code_bits: 2,
        index_bits: 3,
        ep_widths: [7, 6, 6, 6],
        fields: &[
            ep_g(2, 5, 1),
            ep_g(3, 4, 1),
            ep_g(3, 5, 1),
            ep_r(0, 0, 7),
            ep_b(3, 0, 1),
            ep_b(3, 1, 1),
            ep_b(2, 4, 1),
            ep_g(0, 0, 7),
            ep_b(2, 5, 1),
            ep_b(3, 2, 1),
            ep_g(2, 4, 1),
            ep_b(0, 0, 7),
            ep_b(3, 3, 1),
            ep_b(3, 5, 1),
            ep_b(3, 4, 1),
            ep_r(1, 0, 6),
            ep_g(2, 0, 4),
            ep_g(1, 0, 6),
            ep_g(3, 0, 4),
            ep_b(1, 0, 6),
            ep_b(2, 0, 4),
            ep_r(2, 0, 6),
            ep_r(3, 0, 6),
            PART5,
        ],
    },
    // Mode 3 (5-bit code 0b00010)
    Bc6ModeSpec {
        wire_code: 2,
        code_bits: 5,
        index_bits: 3,
        ep_widths: [11, 5, 4, 4],
        fields: &[
            ep_r(0, 0, 10),
            ep_g(0, 0, 10),
            ep_b(0, 0, 10),
            ep_r(1, 0, 5),
            ep_r(0, 10, 1),
            ep_g(2, 0, 4),
            ep_g(1, 0, 4),
            ep_g(0, 10, 1),
            ep_b(3, 0, 1),
            ep_g(3, 0, 4),
            ep_b(1, 0, 4),
            ep_b(0, 10, 1),
            ep_b(3, 1, 1),
            ep_b(2, 0, 4),
            ep_r(2, 0, 5),
            ep_b(3, 2, 1),
            ep_r(3, 0, 5),
            ep_b(3, 3, 1),
            PART5,
        ],
    },
    // Mode 4 (5-bit code 0b00110)
    Bc6ModeSpec {
        wire_code: 6,
        code_bits: 5,
        index_bits: 3,
        ep_widths: [11, 4, 5, 4],
        fields: &[
            ep_r(0, 0, 10),
            ep_g(0, 0, 10),
            ep_b(0, 0, 10),
            ep_r(1, 0, 4),
            ep_r(0, 10, 1),
            ep_g(3, 4, 1),
            ep_g(2, 0, 4),
            ep_g(1, 0, 5),
            ep_g(0, 10, 1),
            ep_g(3, 0, 4),
            ep_b(1, 0, 4),
            ep_b(0, 10, 1),
            ep_b(3, 1, 1),
            ep_b(2, 0, 4),
            ep_r(2, 0, 4),
            ep_b(3, 0, 1),
            ep_b(3, 2, 1),
            ep_r(3, 0, 4),
            ep_g(2, 4, 1),
            ep_b(3, 3, 1),
            PART5,
        ],
    },
    // Mode 5 (5-bit code 0b01010)
    Bc6ModeSpec {
        wire_code: 10,
        code_bits: 5,
        index_bits: 3,
        ep_widths: [11, 4, 4, 5],
        fields: &[
            ep_r(0, 0, 10),
            ep_g(0, 0, 10),
            ep_b(0, 0, 10),
            ep_r(1, 0, 4),
            ep_r(0, 10, 1),
            ep_b(2, 4, 1),
            ep_g(2, 0, 4),
            ep_g(1, 0, 4),
            ep_g(0, 10, 1),
            ep_b(3, 0, 1),
            ep_g(3, 0, 4),
            ep_b(1, 0, 5),
            ep_b(0, 10, 1),
            ep_b(2, 0, 4),
            ep_r(2, 0, 4),
            ep_b(3, 1, 1),
            ep_b(3, 2, 1),
            ep_r(3, 0, 4),
            ep_b(3, 4, 1),
            ep_b(3, 3, 1),
            PART5,
        ],
    },
    // Mode 6 (5-bit code 0b01110)
    Bc6ModeSpec {
        wire_code: 14,
        code_bits: 5,
        index_bits: 3,
        ep_widths: [9, 5, 5, 5],
        fields: &[
            ep_r(0, 0, 9),
            ep_b(2, 4, 1),
            ep_g(0, 0, 9),
            ep_g(2, 4, 1),
            ep_b(0, 0, 9),
            ep_b(3, 4, 1),
            ep_r(1, 0, 5),
            ep_g(3, 4, 1),
            ep_g(2, 0, 4),
            ep_g(1, 0, 5),
            ep_b(3, 0, 1),
            ep_g(3, 0, 4),
            ep_b(1, 0, 5),
            ep_b(3, 1, 1),
            ep_b(2, 0, 4),
            ep_r(2, 0, 5),
            ep_b(3, 2, 1),
            ep_r(3, 0, 5),
            ep_b(3, 3, 1),
            PART5,
        ],
    },
    // Mode 7 (5-bit code 0b10010)
    Bc6ModeSpec {
        wire_code: 18,
        code_bits: 5,
        index_bits: 3,
        ep_widths: [8, 6, 5, 5],
        fields: &[
            ep_r(0, 0, 8),
            ep_g(3, 4, 1),
            ep_b(2, 4, 1),
            ep_g(0, 0, 8),
            ep_b(3, 2, 1),
            ep_g(2, 4, 1),
            ep_b(0, 0, 8),
            ep_b(3, 3, 1),
            ep_b(3, 4, 1),
            ep_r(1, 0, 6),
            ep_g(2, 0, 4),
            ep_g(1, 0, 5),
            ep_b(3, 0, 1),
            ep_g(3, 0, 4),
            ep_b(1, 0, 5),
            ep_b(3, 1, 1),
            ep_b(2, 0, 4),
            ep_r(2, 0, 6),
            ep_r(3, 0, 6),
            PART5,
        ],
    },
    // Mode 8 (5-bit code 0b10110)
    Bc6ModeSpec {
        wire_code: 22,
        code_bits: 5,
        index_bits: 3,
        ep_widths: [8, 5, 6, 5],
        fields: &[
            ep_r(0, 0, 8),
            ep_b(3, 0, 1),
            ep_b(2, 4, 1),
            ep_g(0, 0, 8),
            ep_g(2, 5, 1),
            ep_g(2, 4, 1),
            ep_b(0, 0, 8),
            ep_g(3, 5, 1),
            ep_b(3, 4, 1),
            ep_r(1, 0, 5),
            ep_g(3, 4, 1),
            ep_g(2, 0, 4),
            ep_g(1, 0, 6),
            ep_g(3, 0, 4),
            ep_b(1, 0, 5),
            ep_b(3, 1, 1),
            ep_b(2, 0, 4),
            ep_r(2, 0, 5),
            ep_b(3, 2, 1),
            ep_r(3, 0, 5),
            ep_b(3, 3, 1),
            PART5,
        ],
    },
    // Mode 9 (5-bit code 0b11010)
    Bc6ModeSpec {
        wire_code: 26,
        code_bits: 5,
        index_bits: 3,
        ep_widths: [8, 5, 5, 6],
        fields: &[
            ep_r(0, 0, 8),
            ep_b(3, 1, 1),
            ep_b(2, 4, 1),
            ep_g(0, 0, 8),
            ep_b(2, 5, 1),
            ep_g(2, 4, 1),
            ep_b(0, 0, 8),
            ep_b(3, 5, 1),
            ep_b(3, 4, 1),
            ep_r(1, 0, 5),
            ep_g(3, 4, 1),
            ep_g(2, 0, 4),
            ep_g(1, 0, 5),
            ep_b(3, 0, 1),
            ep_g(3, 0, 4),
            ep_b(1, 0, 6),
            ep_b(2, 0, 4),
            ep_r(2, 0, 5),
            ep_b(3, 2, 1),
            ep_r(3, 0, 5),
            ep_b(3, 3, 1),
            PART5,
        ],
    },
    // Mode 10 (5-bit code 0b11110)
    Bc6ModeSpec {
        wire_code: 30,
        code_bits: 5,
        index_bits: 3,
        ep_widths: [6, 6, 6, 6],
        fields: &[
            ep_r(0, 0, 6),
            ep_g(3, 4, 1),
            ep_b(3, 0, 1),
            ep_b(3, 1, 1),
            ep_b(2, 4, 1),
            ep_g(0, 0, 6),
            ep_g(2, 5, 1),
            ep_b(2, 5, 1),
            ep_b(3, 2, 1),
            ep_g(2, 4, 1),
            ep_b(0, 0, 6),
            ep_g(3, 5, 1),
            ep_b(3, 3, 1),
            ep_b(3, 5, 1),
            ep_b(3, 4, 1),
            ep_r(1, 0, 6),
            ep_g(2, 0, 4),
            ep_g(1, 0, 6),
            ep_g(3, 0, 4),
            ep_b(1, 0, 6),
            ep_b(2, 0, 4),
            ep_r(2, 0, 6),
            ep_r(3, 0, 6),
            PART5,
        ],
    },
    // Mode 11 (5-bit code 0b00011, 1-subset 10-bit)
    Bc6ModeSpec {
        wire_code: 3,
        code_bits: 5,
        index_bits: 4,
        ep_widths: [10, 10, 10, 10],
        fields: &[
            ep_r(0, 0, 10),
            ep_g(0, 0, 10),
            ep_b(0, 0, 10),
            ep_r(1, 0, 10),
            ep_g(1, 0, 10),
            ep_b(1, 0, 10),
        ],
    },
    // Mode 12 (5-bit code 0b00111, 1-subset 11+9)
    Bc6ModeSpec {
        wire_code: 7,
        code_bits: 5,
        index_bits: 4,
        ep_widths: [11, 9, 9, 9],
        fields: &[
            ep_r(0, 0, 10),
            ep_g(0, 0, 10),
            ep_b(0, 0, 10),
            ep_r(1, 0, 9),
            ep_r(0, 10, 1),
            ep_g(1, 0, 9),
            ep_g(0, 10, 1),
            ep_b(1, 0, 9),
            ep_b(0, 10, 1),
        ],
    },
    // Mode 13 (5-bit code 0b01011, 1-subset 12+8; console packer emits high base bits ascending)
    Bc6ModeSpec {
        wire_code: 11,
        code_bits: 5,
        index_bits: 4,
        ep_widths: [12, 8, 8, 8],
        fields: &[
            ep_r(0, 0, 10),
            ep_g(0, 0, 10),
            ep_b(0, 0, 10),
            ep_r(1, 0, 8),
            ep_r(0, 10, 2),
            ep_g(1, 0, 8),
            ep_g(0, 10, 2),
            ep_b(1, 0, 8),
            ep_b(0, 10, 2),
        ],
    },
    // Mode 14 (5-bit code 0b01111, 1-subset 16+4; console packer emits high base bits ascending)
    Bc6ModeSpec {
        wire_code: 15,
        code_bits: 5,
        index_bits: 4,
        ep_widths: [16, 4, 4, 4],
        fields: &[
            ep_r(0, 0, 10),
            ep_g(0, 0, 10),
            ep_b(0, 0, 10),
            ep_r(1, 0, 4),
            ep_r(0, 10, 6),
            ep_g(1, 0, 4),
            ep_g(0, 10, 6),
            ep_b(1, 0, 4),
            ep_b(0, 10, 6),
        ],
    },
];

#[inline]
fn bc6_mode_index_width(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

#[inline(always)]
fn reconstruct_bc6_block(
    rec: &[u8],
    ep_pred: &(Bc6EndpointState, Bc6IndexState),
    ix_pred: &(Bc6EndpointState, Bc6IndexState),
    out_block: &mut [u8],
    mut predict_indices: impl FnMut([u8; 8], &[i16; 16], u8, &mut [i16; 16], u8, u16, u16) -> u64,
) -> Result<(Bc6EndpointState, Bc6IndexState), Error> {
    let mode_idx = usize::from(rec[30]);
    let Some(spec) = BC6_MODE_SPECS.get(mode_idx) else {
        return Err(Error("BC6H mode out of range"));
    };
    let mode_num = (mode_idx + 1) as u8;
    let idx_bits = spec.index_bits;
    let partition = rec[31] & 0x1F;
    let mut anchors = 1u16;
    if idx_bits == 3 {
        anchors |= 1u16 << BC7_PARTITION_ANCHORS[usize::from(partition)].0;
    }

    let mut next_ix = Bc6IndexState {
        mode: mode_num,
        pixels: [0; 16],
    };
    let packed_ix = predict_indices(
        std::array::from_fn(|k| rec[22 + k]),
        &ix_pred.1.pixels,
        bc6_mode_index_width(ix_pred.1.mode),
        &mut next_ix.pixels,
        idx_bits,
        anchors,
        1u16 << (idx_bits - 1),
    );

    let mut next_ep = Bc6EndpointState::default();
    let mut wire_eps = [[0u16; 3]; 4];
    let active_eps = if idx_bits == 3 { 4 } else { 2 };

    for ch in 0..3 {
        let base_slot = 4 + 2 * ch;
        let codes = [
            interleave_bytes(rec[base_slot], rec[base_slot + 1]),
            interleave_bytes(rec[base_slot + 6], rec[base_slot + 7]),
            u16::from(rec[base_slot + 12]),
            u16::from(rec[base_slot + 13]),
        ];
        for ep_i in 0..active_eps {
            let width = spec.ep_widths[if ep_i == 0 { 0 } else { ch + 1 }];
            let val = add_left_aligned_residual(ep_pred.0.channels[ep_i][ch], codes[ep_i], width);
            next_ep.channels[ep_i][ch] = val;
            wire_eps[ep_i][ch] = (val ^ 0x8000) >> (16 - width);
        }
        if idx_bits == 4 {
            // Single-subset blocks still maintain 4 predictor slots in history.
            next_ep.channels[2][ch] =
                (next_ep.channels[0][ch] >> (16 - spec.ep_widths[0])) << (16 - spec.ep_widths[1]);
            next_ep.channels[3][ch] = next_ep.channels[1][ch];
        }
    }

    let mut stream = HighToLowBitStream(u128::from(packed_ix));
    for &field in spec.fields.iter().rev() {
        match field {
            Bc6HeaderField::Partition5 => stream.push_low(u16::from(partition), 5),
            Bc6HeaderField::Endpoint { ep, ch, lsb, len } => {
                let bits = wire_eps[usize::from(ep)][usize::from(ch)] >> lsb;
                stream.push_low(bits, len);
            }
        }
    }

    out_block.copy_from_slice(
        &stream.finish_with_code(u64::from(spec.wire_code), u32::from(spec.code_bits)),
    );
    Ok((next_ep, next_ix))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn decode_bc6_blocks_avx2_bmi2<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[(Bc6EndpointState, Bc6IndexState)],
) -> Result<(), Error> {
    let zero = (Bc6EndpointState::default(), Bc6IndexState::default());
    <(Bc6EndpointState, Bc6IndexState)>::with_ring(|ring| {
        if ring.len() < HISTORY_LEN {
            ring.resize(HISTORY_LEN, zero);
        }
        // SAFETY: Helper executes directly inside this `avx2,bmi2` function with zero transitions.
        unsafe { decode_bc6_ring_avx2_bmi2(records, blocks, ring, dictionary) }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn decode_bc6_ring_avx2_bmi2<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    ring: &mut [(Bc6EndpointState, Bc6IndexState)],
    dictionary: &[(Bc6EndpointState, Bc6IndexState)],
) -> Result<(), Error> {
    let zero = (Bc6EndpointState::default(), Bc6IndexState::default());
    for (idx, (rec, out_block)) in records.zip(blocks).enumerate() {
        let (ep_dist, ix_dist) = decode_backref_distances(rec, true);
        let ep_pred = if ep_dist == 0 {
            &zero
        } else if let Some(prev) = idx.checked_sub(usize::from(ep_dist)) {
            &ring[prev & (HISTORY_LEN - 1)]
        } else {
            &dictionary[usize::from(ep_dist) - 1 - idx]
        };
        let ix_pred = if ix_dist == 0 {
            &zero
        } else if let Some(prev) = idx.checked_sub(usize::from(ix_dist)) {
            &ring[prev & (HISTORY_LEN - 1)]
        } else {
            &dictionary[usize::from(ix_dist) - 1 - idx]
        };

        let mode_idx = usize::from(rec[30]);
        let Some(spec) = BC6_MODE_SPECS.get(mode_idx) else {
            return Err(Error("BC6H mode out of range"));
        };
        let mode_num = (mode_idx + 1) as u8;
        let idx_bits = spec.index_bits;
        let partition = rec[31] & 0x1F;
        let mut anchors = 1u16;
        if idx_bits == 3 {
            anchors |= 1u16 << BC7_PARTITION_ANCHORS[usize::from(partition)].0;
        }

        let mut next_ix = Bc6IndexState {
            mode: mode_num,
            pixels: [0; 16],
        };
        // SAFETY: Executing inside `#[target_feature(enable = "avx2,bmi2")]`.
        let packed_ix = unsafe {
            predict_and_pack_indices_avx2_bmi2(
                std::array::from_fn(|k| rec[22 + k]),
                &ix_pred.1.pixels,
                bc6_mode_index_width(ix_pred.1.mode),
                &mut next_ix.pixels,
                idx_bits,
                anchors,
                1u16 << (idx_bits - 1),
            )
        };

        let mut next_ep = Bc6EndpointState::default();
        let mut wire_eps = [[0u16; 3]; 4];
        let active_eps = if idx_bits == 3 { 4 } else { 2 };

        for ch in 0..3 {
            let base_slot = 4 + 2 * ch;
            let codes = [
                interleave_bytes(rec[base_slot], rec[base_slot + 1]),
                interleave_bytes(rec[base_slot + 6], rec[base_slot + 7]),
                u16::from(rec[base_slot + 12]),
                u16::from(rec[base_slot + 13]),
            ];
            for ep_i in 0..active_eps {
                let width = spec.ep_widths[if ep_i == 0 { 0 } else { ch + 1 }];
                let val =
                    add_left_aligned_residual(ep_pred.0.channels[ep_i][ch], codes[ep_i], width);
                next_ep.channels[ep_i][ch] = val;
                wire_eps[ep_i][ch] = (val ^ 0x8000) >> (16 - width);
            }
            if idx_bits == 4 {
                next_ep.channels[2][ch] = (next_ep.channels[0][ch] >> (16 - spec.ep_widths[0]))
                    << (16 - spec.ep_widths[1]);
                next_ep.channels[3][ch] = next_ep.channels[1][ch];
            }
        }

        let mut stream = HighToLowBitStream(u128::from(packed_ix));
        for &field in spec.fields.iter().rev() {
            match field {
                Bc6HeaderField::Partition5 => stream.push_low(u16::from(partition), 5),
                Bc6HeaderField::Endpoint { ep, ch, lsb, len } => {
                    let bits = wire_eps[usize::from(ep)][usize::from(ch)] >> lsb;
                    stream.push_low(bits, len);
                }
            }
        }

        out_block.copy_from_slice(
            &stream.finish_with_code(u64::from(spec.wire_code), u32::from(spec.code_bits)),
        );
        ring[idx & (HISTORY_LEN - 1)] = (next_ep, next_ix);
    }
    Ok(())
}

fn decode_bc6_blocks_scalar<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[(Bc6EndpointState, Bc6IndexState)],
) -> Result<(), Error> {
    drive_reconstruction(
        records,
        blocks,
        dictionary,
        true,
        |rec, ep_pred, ix_pred, out_block| {
            reconstruct_bc6_block(
                rec,
                ep_pred,
                ix_pred,
                out_block,
                predict_and_pack_indices_scalar,
            )
        },
    )
}

fn decode_bc6_blocks<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    blocks: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[(Bc6EndpointState, Bc6IndexState)],
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_bmi2() {
        // SAFETY: Runtime CPUID confirmed both `avx2` and `bmi2`.
        return unsafe { decode_bc6_blocks_avx2_bmi2(records, blocks, dictionary) };
    }
    decode_bc6_blocks_scalar(records, blocks, dictionary)
}

// ---------------------------------------------------------------------------
// Specialized L1D-tiled BC1 fast-path (AVX2+BMI2 / SSE2 / portable scalar)
// ---------------------------------------------------------------------------

struct Bc1StreamDecoder<'a> {
    lanes: [RansLane; BC1_LANES],
    src: &'a [u8],
    cursor: usize,
    completed_mask: u16,
    stagnant_rounds: u32,
}

impl<'a> Bc1StreamDecoder<'a> {
    fn new(src: &'a [u8]) -> Self {
        let lanes = std::array::from_fn(|idx| RansLane::init(BC1_LANE_WIDTHS[idx]));
        Self {
            lanes,
            src,
            cursor: 0,
            completed_mask: 0,
            stagnant_rounds: 0,
        }
    }

    fn decode_tile(
        &mut self,
        tables: &Tables,
        tile_out: &mut [[u8; BC1_LANES]],
    ) -> Result<(), Error> {
        let models = &*tables.models;
        let input = self.src;
        let input_len = input.len();
        let mut lanes = self.lanes;
        let mut pos = self.cursor;
        let mut done_mask = self.completed_mask;
        let mut idle_count = self.stagnant_rounds;
        let mut block_idx = 0usize;
        let block_target = tile_out.len();

        while block_idx < block_target {
            let cur_rec = &mut tile_out[block_idx];
            let mut bytes_left = BYTES_PER_ROUND;
            let mask_before = done_mask;

            for (lane_idx, lane) in lanes.iter_mut().enumerate() {
                let bit = 1u16 << lane_idx;
                if (lane.flags & FLAG_STALLED) == 0 {
                    lane.advance(models);
                }
                if lane.emitted >= 0 && (done_mask & bit) != 0 {
                    lane.flags |= FLAG_STALLED;
                    continue;
                }
                if (lane.flags & FLAG_NEEDS_BYTE) != 0 {
                    if bytes_left == 0 {
                        lane.flags |= FLAG_STALLED;
                        continue;
                    }
                    if pos < input_len {
                        lane.pending_byte = i16::from(input[pos]);
                        pos += 1;
                        bytes_left -= 1;
                    }
                }
                lane.flags &= !FLAG_STALLED;
                if lane.emitted >= 0 {
                    cur_rec[lane_idx] = lane.emitted as u8;
                    lane.emitted = -1;
                    done_mask |= bit;
                }
            }

            let made_progress = bytes_left != BYTES_PER_ROUND || done_mask != mask_before;
            if done_mask == BC1_DONE_MASK {
                block_idx += 1;
                done_mask = 0;
            }
            if made_progress {
                idle_count = 0;
            } else {
                idle_count += 1;
                if idle_count >= 4 {
                    return Err(Error("the stream ends early or is corrupt"));
                }
            }
        }

        self.lanes = lanes;
        self.cursor = pos;
        self.completed_mask = done_mask;
        self.stagnant_rounds = idle_count;
        Ok(())
    }
}

#[repr(C, align(16))]
struct AlignedBc1Indices([[u8; 16]; HISTORY_LEN]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bc1SimdTier {
    #[cfg(target_arch = "x86_64")]
    Avx2Bmi2,
    #[cfg(target_arch = "x86_64")]
    Sse2,
    #[cfg(any(test, not(target_arch = "x86_64")))]
    Scalar,
}

#[inline]
fn select_bc1_simd_tier() -> Bc1SimdTier {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2") {
            return Bc1SimdTier::Avx2Bmi2;
        }
        Bc1SimdTier::Sse2
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Bc1SimdTier::Scalar
    }
}

#[inline(always)]
fn bc1_backrefs(rec: &[u8; BC1_LANES]) -> (usize, usize) {
    let delta_code = rec[0];
    let ix_dist = rec[1];
    let signed_delta = (delta_code >> 1) ^ (delta_code & 1).wrapping_neg();
    (
        usize::from(ix_dist.wrapping_add(signed_delta)),
        usize::from(ix_dist),
    )
}

#[inline(always)]
fn lookup_soa_ref<'a, const W: usize>(
    block_idx: usize,
    dist: usize,
    ring: &'a [[u8; W]; HISTORY_LEN],
    dict: &'a [[u8; W]; DICT_LEN],
    zero: &'a [u8; W],
) -> &'a [u8; W] {
    if dist == 0 {
        zero
    } else if dist <= block_idx {
        &ring[(block_idx - dist) & (HISTORY_LEN - 1)]
    } else {
        &dict[dist - block_idx - 1]
    }
}

#[inline(always)]
fn reconstruct_bc1_rgb565(rec: &[u8; BC1_LANES], pred: &[u8; 6]) -> ([u8; 6], u32, u32) {
    let r0 = pred[0].wrapping_add(ZZ5_LUT[usize::from(rec[2])]) & 31;
    let g0 = pred[1].wrapping_add(ZZ6_LUT[usize::from(rec[3])]) & 63;
    let b0 = pred[2].wrapping_add(ZZ5_LUT[usize::from(rec[4])]) & 31;
    let r1 = pred[3].wrapping_add(ZZ5_LUT[usize::from(rec[5])]) & 31;
    let g1 = pred[4].wrapping_add(ZZ6_LUT[usize::from(rec[6])]) & 63;
    let b1 = pred[5].wrapping_add(ZZ5_LUT[usize::from(rec[7])]) & 31;
    let color0 = (u32::from(r0) << 11) | (u32::from(g0) << 5) | u32::from(b0);
    let color1 = (u32::from(r1) << 11) | (u32::from(g1) << 5) | u32::from(b1);
    ([r0, g0, b0, r1, g1, b1], color0, color1)
}

#[inline(always)]
fn morton_spread16(bits: u32) -> u32 {
    u32::from(MORTON_SPREAD8[(bits & 0xFF) as usize])
        | (u32::from(MORTON_SPREAD8[((bits >> 8) & 0xFF) as usize]) << 16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn bc1_tile_avx2_bmi2(
    base_block: usize,
    recs: &[[u8; BC1_LANES]],
    dst_bytes: &mut [u8],
    tables: &Tables,
    ep_ring: &mut [[u8; 6]; HISTORY_LEN],
    ix_ring: &mut AlignedBc1Indices,
) {
    use core::arch::x86_64::*;

    const ZERO_EP: [u8; 6] = [0; 6];
    const ZERO_IX: [u8; 16] = [0; 16];

    let dict_ep = &*tables.dicts.bc1_soa_ep;
    let dict_ix = &*tables.dicts.bc1_soa_ix;
    let qtop = &tables.ranks.bc1_quad_top;
    let qbot = &tables.ranks.bc1_quad_bot;
    let mask_2bit = _mm_set1_epi8(3);

    for (offset, (rec, out_block)) in recs.iter().zip(dst_bytes.chunks_exact_mut(8)).enumerate() {
        let block_idx = base_block + offset;
        let (ep_dist, ix_dist) = bc1_backrefs(rec);
        let ep_pred = lookup_soa_ref(block_idx, ep_dist, ep_ring, dict_ep, &ZERO_EP);
        let (ep_cur, c0, c1) = reconstruct_bc1_rgb565(rec, ep_pred);
        ep_ring[block_idx & (HISTORY_LEN - 1)] = ep_cur;

        let q0 = usize::from(rec[8]);
        let q1 = usize::from(rec[9]);
        let q2 = usize::from(rec[10]);
        let q3 = usize::from(rec[11]);
        let row0 = u32::from(qtop[q0]) | (u32::from(qtop[q1]) << 16);
        let row1 = u32::from(qbot[q0]) | (u32::from(qbot[q1]) << 16);
        let row2 = u32::from(qtop[q2]) | (u32::from(qtop[q3]) << 16);
        let row3 = u32::from(qbot[q2]) | (u32::from(qbot[q3]) << 16);
        let residual_vec = _mm_set_epi32(row3 as i32, row2 as i32, row1 as i32, row0 as i32);

        let ix_pred = lookup_soa_ref(block_idx, ix_dist, &ix_ring.0, dict_ix, &ZERO_IX);
        // SAFETY: `ix_pred` is a 16-byte array reference.
        let pred_vec = unsafe { _mm_loadu_si128(ix_pred.as_ptr().cast()) };
        let cur_ix = _mm_and_si128(_mm_add_epi8(residual_vec, pred_vec), mask_2bit);
        // SAFETY: `ix_ring` is 16-byte aligned and each slot holds 16 bytes.
        unsafe {
            _mm_store_si128(
                ix_ring.0[block_idx & (HISTORY_LEN - 1)].as_mut_ptr().cast(),
                cur_ix,
            )
        };

        // Map 2-bit index (b1, b0) through BC1_INDEX_REMAP = [0, 2, 3, 1]:
        // low bit = b1, high bit = b0 ^ b1.
        let b1_top = _mm_slli_epi16(cur_ix, 6);
        let b0_top = _mm_slli_epi16(cur_ix, 7);
        let lo_mask = _mm_movemask_epi8(b1_top) as u32;
        let hi_mask = _mm_movemask_epi8(_mm_xor_si128(b1_top, b0_top)) as u32;
        let idx_bits = _pdep_u32(lo_mask, 0x5555_5555) | _pdep_u32(hi_mask, 0xAAAA_AAAA);

        let packed = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(idx_bits) << 32);
        out_block.copy_from_slice(&packed.to_le_bytes());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn bc1_tile_sse2(
    base_block: usize,
    recs: &[[u8; BC1_LANES]],
    dst_bytes: &mut [u8],
    tables: &Tables,
    ep_ring: &mut [[u8; 6]; HISTORY_LEN],
    ix_ring: &mut AlignedBc1Indices,
) {
    use core::arch::x86_64::*;

    const ZERO_EP: [u8; 6] = [0; 6];
    const ZERO_IX: [u8; 16] = [0; 16];

    let dict_ep = &*tables.dicts.bc1_soa_ep;
    let dict_ix = &*tables.dicts.bc1_soa_ix;
    let qtop = &tables.ranks.bc1_quad_top;
    let qbot = &tables.ranks.bc1_quad_bot;
    let mask_2bit = _mm_set1_epi8(3);

    for (offset, (rec, out_block)) in recs.iter().zip(dst_bytes.chunks_exact_mut(8)).enumerate() {
        let block_idx = base_block + offset;
        let (ep_dist, ix_dist) = bc1_backrefs(rec);
        let ep_pred = lookup_soa_ref(block_idx, ep_dist, ep_ring, dict_ep, &ZERO_EP);
        let (ep_cur, c0, c1) = reconstruct_bc1_rgb565(rec, ep_pred);
        ep_ring[block_idx & (HISTORY_LEN - 1)] = ep_cur;

        let q0 = usize::from(rec[8]);
        let q1 = usize::from(rec[9]);
        let q2 = usize::from(rec[10]);
        let q3 = usize::from(rec[11]);
        let row0 = u32::from(qtop[q0]) | (u32::from(qtop[q1]) << 16);
        let row1 = u32::from(qbot[q0]) | (u32::from(qbot[q1]) << 16);
        let row2 = u32::from(qtop[q2]) | (u32::from(qtop[q3]) << 16);
        let row3 = u32::from(qbot[q2]) | (u32::from(qbot[q3]) << 16);
        let residual_vec = _mm_set_epi32(row3 as i32, row2 as i32, row1 as i32, row0 as i32);

        let ix_pred = lookup_soa_ref(block_idx, ix_dist, &ix_ring.0, dict_ix, &ZERO_IX);
        // SAFETY: `ix_pred` is a 16-byte array reference.
        let pred_vec = unsafe { _mm_loadu_si128(ix_pred.as_ptr().cast()) };
        let cur_ix = _mm_and_si128(_mm_add_epi8(residual_vec, pred_vec), mask_2bit);
        // SAFETY: `ix_ring` is 16-byte aligned and each slot holds 16 bytes.
        unsafe {
            _mm_store_si128(
                ix_ring.0[block_idx & (HISTORY_LEN - 1)].as_mut_ptr().cast(),
                cur_ix,
            )
        };

        let b1_top = _mm_slli_epi16(cur_ix, 6);
        let b0_top = _mm_slli_epi16(cur_ix, 7);
        let lo_mask = _mm_movemask_epi8(b1_top) as u32;
        let hi_mask = _mm_movemask_epi8(_mm_xor_si128(b1_top, b0_top)) as u32;
        let idx_bits = morton_spread16(lo_mask) | (morton_spread16(hi_mask) << 1);

        let packed = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(idx_bits) << 32);
        out_block.copy_from_slice(&packed.to_le_bytes());
    }
}

#[cfg(any(test, not(target_arch = "x86_64")))]
fn bc1_tile_scalar(
    base_block: usize,
    recs: &[[u8; BC1_LANES]],
    dst_bytes: &mut [u8],
    tables: &Tables,
    ep_ring: &mut [[u8; 6]; HISTORY_LEN],
    ix_ring: &mut AlignedBc1Indices,
) {
    const ZERO_EP: [u8; 6] = [0; 6];
    const ZERO_IX: [u8; 16] = [0; 16];

    let dict_ep = &*tables.dicts.bc1_soa_ep;
    let dict_ix = &*tables.dicts.bc1_soa_ix;
    let qtop = &tables.ranks.bc1_quad_top;
    let qbot = &tables.ranks.bc1_quad_bot;

    for (offset, (rec, out_block)) in recs.iter().zip(dst_bytes.chunks_exact_mut(8)).enumerate() {
        let block_idx = base_block + offset;
        let (ep_dist, ix_dist) = bc1_backrefs(rec);
        let ep_pred = lookup_soa_ref(block_idx, ep_dist, ep_ring, dict_ep, &ZERO_EP);
        let (ep_cur, c0, c1) = reconstruct_bc1_rgb565(rec, ep_pred);
        ep_ring[block_idx & (HISTORY_LEN - 1)] = ep_cur;

        let q0 = usize::from(rec[8]);
        let q1 = usize::from(rec[9]);
        let q2 = usize::from(rec[10]);
        let q3 = usize::from(rec[11]);
        let mut res = [0u8; 16];
        res[0..2].copy_from_slice(&qtop[q0].to_le_bytes());
        res[2..4].copy_from_slice(&qtop[q1].to_le_bytes());
        res[4..6].copy_from_slice(&qbot[q0].to_le_bytes());
        res[6..8].copy_from_slice(&qbot[q1].to_le_bytes());
        res[8..10].copy_from_slice(&qtop[q2].to_le_bytes());
        res[10..12].copy_from_slice(&qtop[q3].to_le_bytes());
        res[12..14].copy_from_slice(&qbot[q2].to_le_bytes());
        res[14..16].copy_from_slice(&qbot[q3].to_le_bytes());

        let ix_pred = lookup_soa_ref(block_idx, ix_dist, &ix_ring.0, dict_ix, &ZERO_IX);
        let mut cur_ix = [0u8; 16];
        let mut idx_bits = 0u32;
        for px in 0..16 {
            let v = res[px].wrapping_add(ix_pred[px]) & 3;
            cur_ix[px] = v;
            idx_bits |= BC1_INDEX_REMAP[usize::from(v)] << (2 * px);
        }
        ix_ring.0[block_idx & (HISTORY_LEN - 1)] = cur_ix;

        let packed = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(idx_bits) << 32);
        out_block.copy_from_slice(&packed.to_le_bytes());
    }
}

fn decode_bc1_tiled(
    src: &[u8],
    dst: &mut [u8],
    tables: &Tables,
    tier: Bc1SimdTier,
) -> Result<(), Error> {
    let total_blocks = dst.len() / 8;
    let mut decoder = Bc1StreamDecoder::new(src);
    let mut ep_ring = [[0u8; 6]; HISTORY_LEN];
    let mut ix_ring = AlignedBc1Indices([[0u8; 16]; HISTORY_LEN]);
    let mut tile_recs = [[0u8; BC1_LANES]; BC1_TILE_BLOCKS];

    let mut completed = 0usize;
    while completed < total_blocks {
        let count = (total_blocks - completed).min(BC1_TILE_BLOCKS);
        let active_recs = &mut tile_recs[..count];
        decoder.decode_tile(tables, active_recs)?;

        let out_slice = &mut dst[completed * 8..(completed + count) * 8];
        match tier {
            #[cfg(target_arch = "x86_64")]
            Bc1SimdTier::Avx2Bmi2 => {
                // SAFETY: Caller probed `avx2` + `bmi2` via `is_x86_feature_detected!`.
                unsafe {
                    bc1_tile_avx2_bmi2(
                        completed,
                        active_recs,
                        out_slice,
                        tables,
                        &mut ep_ring,
                        &mut ix_ring,
                    );
                }
            }
            #[cfg(target_arch = "x86_64")]
            Bc1SimdTier::Sse2 => {
                // SAFETY: `sse2` is mandatory on all x86-64 CPUs.
                unsafe {
                    bc1_tile_sse2(
                        completed,
                        active_recs,
                        out_slice,
                        tables,
                        &mut ep_ring,
                        &mut ix_ring,
                    );
                }
            }
            #[cfg(any(test, not(target_arch = "x86_64")))]
            Bc1SimdTier::Scalar => {
                bc1_tile_scalar(
                    completed,
                    active_recs,
                    out_slice,
                    tables,
                    &mut ep_ring,
                    &mut ix_ring,
                );
            }
        }
        completed += count;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public decode entry point
// ---------------------------------------------------------------------------

/// Decompresses a BCPack stream (`bc` in `1` or `3..=7`) into `dst`.
///
/// The destination byte length determines the number of output blocks. Extra trailing
/// bytes in `src` are ignored; running out of input before all blocks complete returns
/// an error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
    let profile = FormatLaneProfile::for_bc(bc)?;
    let block_bytes = profile.block_bytes();
    if dst.is_empty() || !dst.len().is_multiple_of(block_bytes) {
        return Err(Error("destination is not a whole number of blocks"));
    }
    if bc == 1 {
        return decode_bc1_tiled(src, dst, tables, select_bc1_simd_tier());
    }

    // Complete entropy decoding into thread-local scratch before writing any blocks,
    // guaranteeing that a truncated stream leaves `dst` completely untouched.
    let stride = profile.record_stride();
    let block_count = dst.len() / block_bytes;
    with_scratch_buffer(block_count * stride, |scratch| {
        match bc {
            3 => run_lane_schedule_slice::<12, 2>(
                tables,
                &BC3_LANE_WIDTHS,
                block_count,
                src,
                scratch,
            )?,
            4 => run_lane_schedule_slice::<12, 1>(
                tables,
                &BC4_LANE_WIDTHS,
                block_count,
                src,
                scratch,
            )?,
            5 => run_lane_schedule_slice::<12, 2>(
                tables,
                &BC5_LANE_WIDTHS,
                block_count,
                src,
                scratch,
            )?,
            6 => run_lane_schedule_slice::<16, 2>(
                tables,
                &BC6_LANE_WIDTHS,
                block_count,
                src,
                scratch,
            )?,
            _ => run_lane_schedule_slice::<16, 2>(
                tables,
                &BC7_LANE_WIDTHS,
                block_count,
                src,
                scratch,
            )?,
        }
        let records = scratch.chunks_exact(stride);
        let blocks = dst.chunks_exact_mut(block_bytes);

        match bc {
            3 => decode_plain_blocks::<3>(records, blocks, &tables.dicts.bc3_dict, tables),
            4 => decode_plain_blocks::<4>(records, blocks, &tables.dicts.bc4_dict, tables),
            5 => decode_plain_blocks::<5>(records, blocks, &tables.dicts.bc5_dict, tables),
            6 => decode_bc6_blocks(records, blocks, &tables.dicts.bc6_dict),
            _ => decode_bc7_blocks(records, blocks, tables),
        }
    })
}

#[cfg(test)]
mod bcpack_unit_tests {
    use super::{
        BC1_LANE_WIDTHS, BC1_LANES, Bc1SimdTier, Error, FormatLaneProfile, LANE_SCRATCH,
        RANS_LOW_BOUND, Tables, decode, decode_bc1_tiled, decode_bc6_blocks,
        decode_bc6_blocks_scalar, decode_bc7_blocks, decode_bc7_blocks_scalar, decode_plain_blocks,
        decode_plain_blocks_scalar, predict_and_pack_indices_scalar, run_lane_schedule,
    };

    fn raw_tables() -> &'static [u8] {
        crate::bcpack_archive::unpacked_tables()
            .expect("PCPT archive unpack")
            .as_slice()
    }

    fn decode_bc1_via_generic(src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
        let blocks = dst.len() / 8;
        let stride = BC1_LANE_WIDTHS.len();
        let mut scratch = vec![0u8; blocks * stride];
        let mut input = src.iter().copied();
        run_lane_schedule(
            tables,
            &BC1_LANE_WIDTHS,
            1,
            blocks,
            |_| input.next(),
            &mut scratch,
        )?;
        let bc1_plain: Vec<super::PlainBlockState> = (0..super::DICT_LEN)
            .map(|idx| {
                let mut entry = super::PlainBlockState::default();
                entry.endpoints[..6].copy_from_slice(&tables.dicts.bc1_soa_ep[idx]);
                entry.indices[..16].copy_from_slice(&tables.dicts.bc1_soa_ix[idx]);
                entry
            })
            .collect();
        decode_plain_blocks::<1>(
            scratch.chunks_exact(stride),
            dst.chunks_exact_mut(8),
            &bc1_plain,
            tables,
        )
    }

    /// Reference rANS encoder for a single lane fragment (`reset = true`, short or long header).
    fn encode_rans_fragment(
        tables: &Tables,
        width: u8,
        shape: u8,
        symbols: &[u8],
        force_long: bool,
    ) -> Vec<u8> {
        let model_idx = usize::from(width) * 16 + usize::from(shape & 0x0F);
        let model = &tables.models[model_idx];
        let mut payload_rev = Vec::with_capacity(symbols.len() + 4);
        let mut state: u32 = RANS_LOW_BOUND;

        for &sym in symbols.iter().rev() {
            let (freq, slot_base) = if sym == 0 {
                (u32::from(model.freq[0]), 1u32)
            } else {
                let bucket = 1 + (31 - u32::from(sym).leading_zeros()) as usize;
                let base_sym = 1u32 << (bucket - 1);
                let f = u32::from(model.freq[bucket]);
                let start = u32::from(model.start_m1[bucket]) + 1;
                (f, start + (u32::from(sym) - base_sym) * f)
            };
            let limit = freq << 16;
            while state >= limit {
                payload_rev.push((state & 0xFF) as u8);
                state >>= 8;
            }
            state = ((state / freq) << 16) + slot_base + (state % freq);
        }
        while state > 0 {
            payload_rev.push((state & 0xFF) as u8);
            state >>= 8;
        }
        payload_rev.reverse();

        let len = payload_rev.len();
        let use_long = (force_long && len >= 257) || len > 256;
        let mut fragment = Vec::with_capacity(len + 3);
        let header = (shape & 0x0F) | 0x10 | if use_long { 0x20 } else { 0 };
        fragment.push(header);
        if use_long {
            let encoded = (len - 257) as u16;
            fragment.push((encoded & 0xFF) as u8);
            fragment.push((encoded >> 8) as u8);
        } else {
            fragment.push((len - 1) as u8);
        }
        fragment.extend_from_slice(&payload_rev);
        fragment
    }

    fn encode_interleaved_fixture(tables: &Tables, bc: u8, records: &[[u8; 32]]) -> Vec<u8> {
        let profile = FormatLaneProfile::for_bc(bc).unwrap();
        let mut lane_iters: Vec<_> = profile
            .widths
            .iter()
            .enumerate()
            .map(|(j, &w)| {
                let mask = 0xFFu8 >> (7 - w);
                let mut syms = Vec::new();
                for rec in records {
                    syms.extend(
                        rec[j * profile.syms_per_lane..][..profile.syms_per_lane]
                            .iter()
                            .map(|v| v & mask),
                    );
                }
                syms.extend([1u8; 8]);
                encode_rans_fragment(tables, w, j as u8, &syms, false).into_iter()
            })
            .collect();

        let mut wire = Vec::new();
        let mut scratch = vec![0u8; records.len() * profile.record_stride()];
        run_lane_schedule(
            tables,
            profile.widths,
            profile.syms_per_lane,
            records.len(),
            |j| {
                let b = lane_iters[j].next()?;
                wire.push(b);
                Some(b)
            },
            &mut scratch,
        )
        .unwrap();
        wire
    }

    #[test]
    fn bc6h_mode_11_preserves_signed_endpoint_bits() {
        let mut record = [0u8; 32];
        record[30] = 10;
        record[4..16].copy_from_slice(&[1, 0, 0, 1, 0, 0, 31, 31, 30, 31, 0, 2]);
        let mut block = [0u8; 16];
        decode_bc6_blocks(
            std::iter::once(record.as_slice()),
            std::iter::once(block.as_mut_slice()),
            &[],
        )
        .unwrap();

        let packed = u128::from_le_bytes(block);
        assert_eq!(packed & 31, 3);
        let signed: [i16; 6] = std::array::from_fn(|i| {
            let field = (packed >> (5 + i * 10)) as i16;
            (field << 6) >> 6
        });
        assert_eq!(signed, [511, -511, -512, 0, -1, -508]);
        assert_eq!(packed >> 65, 0x4444_4444_4444_4440);
    }

    #[test]
    fn packed_blocks_match_fixed_vectors_for_every_mode() {
        let cases: &[(u8, usize, &[u128])] = &[
            (1, 99, &[0xc64ffb2568321f7e, 0x7a85183b3620b1ea]),
            (
                3,
                120,
                &[
                    0x3280f2a4c37229eba1462b346bcedb2b,
                    0x2762710e17670a161af3bf4260677af6,
                ],
            ),
            (4, 98, &[0x9a5ad3fa8e984efd, 0x842658795fd9e259]),
            (
                5,
                123,
                &[
                    0x55705f2776cd76f2846cef9692d1e728,
                    0xfcfed419fa935098596aef1d2f347e34,
                ],
            ),
            (
                6,
                657,
                &[
                    0x0caff6d2a060c09e01cbea840da61ff0,
                    0x13ace5ee88adb57bafbc25ba3f9e4f51,
                    0x74d550ff08529043b94a05bd177cf4e2,
                    0x38e873423fbf78ae4dd07c9d628fc926,
                    0x828f58b494a44f4a5e8a24614af5ebaa,
                    0x7d154acfb6dd277f24cae888c2d4128e,
                    0xb6b7c29c29920d8b3fe5b9596554fe72,
                    0x26b9d29cd3aaf8e07cb69ec6aa03f9b6,
                    0x698c8a2faf37da999fd8136e6222effa,
                    0x401ba6550474b156ebe9b84c6f92e7de,
                    0x127cad31165ddaac82b67a6a9f10e1e3,
                    0x5d8deaa46a4c707b9fc9353c5307af27,
                    0x28eff338fdc36b2209f0b598ea85b7ab,
                    0xdab4a10f7bfab9999a5e6d665e24feef,
                ],
            ),
            (
                7,
                423,
                &[
                    0x4fd30e3d3ec81db24ad105dc5b86d21d,
                    0x8794b2765f1ba1ef0a80cd384e3759e2,
                    0xc5ff10e4f8e8e8a74c7fd9860d2671fc,
                    0x3661d7ceb64d00e5cf29a787e8337bf8,
                    0x11f548db3f9557a3763dec89f233f190,
                    0x4edc5ea17eedabf9aa09b690d97ef060,
                    0x457e589a100713db99be7669beb6d740,
                    0x2f1c7546a4bb5df5187707f31e153f80,
                ],
            ),
        ];
        let tables = Tables::parse_with(raw_tables(), false).unwrap();
        for &(bc, expected_wire_len, expected_blocks) in cases {
            let records: Vec<[u8; 32]> = (0..expected_blocks.len())
                .map(|i| {
                    let mut s = std::array::from_fn(|k| (i * 71 + k * 37 + 11) as u8);
                    if bc == 6 {
                        s[30] = i as u8;
                    } else if bc == 7 {
                        let key = [93, 61, 55, 24, 23, 21, 20, 0][i];
                        assert_eq!(tables.bc7_controls[key] & 7, i as u16);
                        s[30] = (key & 31) as u8;
                        s[31] = (key >> 5) as u8;
                    }
                    s
                })
                .collect();

            let mut wire = encode_interleaved_fixture(&tables, bc, &records);
            assert_eq!(wire.len(), expected_wire_len);

            let block_size = if matches!(bc, 1 | 4) { 8 } else { 16 };
            let mut out = vec![0xA5u8; block_size * expected_blocks.len()];
            assert_eq!(
                decode(bc, &wire[..expected_wire_len / 2], &mut out, &tables),
                Err(Error("the stream ends early or is corrupt"))
            );
            assert!(out.iter().all(|&b| b == 0xA5));

            wire.extend([0xDE, 0xAD]);
            decode(bc, &wire, &mut out, &tables).unwrap();
            for (idx, (&want_word, got_block)) in expected_blocks
                .iter()
                .zip(out.chunks_exact(block_size))
                .enumerate()
            {
                let want_slice = &want_word.to_le_bytes()[..block_size];
                assert_eq!(got_block, want_slice, "BC{bc} block {idx} mismatch");
            }
        }
        assert_eq!(cases.len(), 6);
    }

    #[test]
    fn invalid_block_preserves_decoded_prefix_and_stops() {
        let tables = Tables::parse_with(raw_tables(), false).unwrap();
        for (bc, bad_key, expected_msg) in [
            (6u8, 14u8, "BC6H mode out of range"),
            (7u8, 127u8, "unused BC7 control code"),
        ] {
            let mut recs = [[0u8; 32]; 2];
            recs[1][30] = bad_key & 31;
            recs[1][31] = bad_key >> 5;
            let wire = encode_interleaved_fixture(&tables, bc, &recs);

            let mut out = [0x55u8; 32];
            assert_eq!(
                decode(bc, &wire, &mut out, &tables),
                Err(Error(expected_msg))
            );

            let mut single = [0u8; 16];
            decode(bc, &wire, &mut single, &tables).unwrap();
            assert_eq!(out[..16], single);
            assert_eq!(out[16..], [0x55; 16]);
        }
    }

    #[test]
    fn rejects_corrupt_tables_and_unaligned_destinations() {
        let mut raw = raw_tables().to_vec();
        assert_eq!(
            Tables::parse(&raw[1..]).err(),
            Some(Error("table file has the wrong size"))
        );
        raw[..2].fill(0);
        assert_eq!(
            Tables::parse(&raw).err(),
            Some(Error("a model has an empty bucket"))
        );
        raw[..2].fill(0xFF);
        assert_eq!(
            Tables::parse(&raw).err(),
            Some(Error("a model does not tile 65536"))
        );

        let tables = Tables::builtin().unwrap();
        assert_eq!(
            decode(2, &[], &mut [], &tables),
            Err(Error("unsupported BC format"))
        );
        for (bc, len) in [(1, 0), (3, 8), (4, 9), (5, 17), (6, 1), (7, 0)] {
            let mut buf = [0u8; 17];
            assert_eq!(
                decode(bc, &[], &mut buf[..len], &tables),
                Err(Error("destination is not a whole number of blocks"))
            );
        }
    }

    fn encode_bc1_stream(tables: &Tables, records: &[[u8; BC1_LANES]]) -> Vec<u8> {
        let lane_streams: [Vec<u8>; BC1_LANES] = std::array::from_fn(|j| {
            let w = BC1_LANE_WIDTHS[j];
            let mask = ((1u32 << (w + 1)) - 1) as u8;
            let syms: Vec<u8> = records.iter().map(|r| r[j] & mask).collect();
            let mut bytes = Vec::new();
            let split = syms.len().min(37);
            if split > 0 {
                bytes.extend_from_slice(&encode_rans_fragment(
                    tables,
                    w,
                    (j as u8) & 15,
                    &syms[..split],
                    false,
                ));
            }
            if split < syms.len() {
                bytes.extend_from_slice(&encode_rans_fragment(
                    tables,
                    w,
                    ((j as u8) + 3) & 15,
                    &syms[split..],
                    syms.len() - split > 200,
                ));
            }
            bytes
        });

        let mut cursors = [0usize; BC1_LANES];
        let mut interleaved = Vec::new();
        let mut scratch = vec![0u8; records.len() * BC1_LANES];
        run_lane_schedule(
            tables,
            &BC1_LANE_WIDTHS,
            1,
            records.len(),
            |j| {
                let c = cursors[j];
                if c < lane_streams[j].len() {
                    let b = lane_streams[j][c];
                    cursors[j] = c + 1;
                    interleaved.push(b);
                    Some(b)
                } else {
                    None
                }
            },
            &mut scratch,
        )
        .expect("BC1 stream schedule");

        for (i, rec) in records.iter().enumerate() {
            for j in 0..BC1_LANES {
                let mask = ((1u32 << (BC1_LANE_WIDTHS[j] + 1)) - 1) as u8;
                assert_eq!(scratch[i * BC1_LANES + j], rec[j] & mask);
            }
        }
        interleaved
    }

    fn build_bc1_test_records(count: usize) -> Vec<[u8; BC1_LANES]> {
        let mut rng = 0x5EED_BC10_CAFE_BABEu64;
        let mut next_u8 = || -> u8 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u8
        };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let mut rec = [0u8; BC1_LANES];
            rec[0] = match i % 5 {
                0 => 0,
                1 => (i & 0xFF) as u8,
                _ => next_u8(),
            };
            rec[1] = match i % 7 {
                0 => 0,
                1 => ((i % 255) + 1) as u8,
                _ => next_u8(),
            };
            for slot in &mut rec[2..8] {
                *slot = next_u8();
            }
            rec[8] = (i & 0xFF) as u8;
            rec[9] = ((i * 7 + 13) & 0xFF) as u8;
            rec[10] = next_u8();
            rec[11] = next_u8();
            out.push(rec);
        }
        out
    }

    #[test]
    fn bc1_fast_path_matches_generic_across_all_simd_tiers() {
        let tables = Tables::builtin().unwrap();
        let records = build_bc1_test_records(600);
        let stream = encode_bc1_stream(&tables, &records);

        let mut generic_out = vec![0xAAu8; records.len() * 8];
        decode_bc1_via_generic(&stream, &mut generic_out, &tables).expect("generic BC1 decode");

        let mut public_out = vec![0x55u8; records.len() * 8];
        decode(1, &stream, &mut public_out, &tables).expect("public BC1 decode");
        assert_eq!(public_out, generic_out);

        let mut tiers = vec![Bc1SimdTier::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            tiers.push(Bc1SimdTier::Sse2);
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2") {
                tiers.push(Bc1SimdTier::Avx2Bmi2);
            }
        }
        for tier in tiers {
            let mut out = vec![0x33u8; records.len() * 8];
            decode_bc1_tiled(&stream, &mut out, &tables, tier).unwrap();
            assert_eq!(out, generic_out, "tier {tier:?} diverged");
        }

        let truncated = &stream[..stream.len() / 4];
        let mut err_ref = vec![0u8; records.len() * 8];
        let mut err_fast = vec![0u8; records.len() * 8];
        assert_eq!(
            decode_bc1_via_generic(truncated, &mut err_ref, &tables),
            decode(1, truncated, &mut err_fast, &tables)
        );
    }

    #[test]
    fn bc1_tiled_fast_path_matches_generic_under_benchmark_workload() {
        let tables = Tables::builtin().unwrap();
        let blocks = 4096usize;
        let records = build_bc1_test_records(blocks);
        let stream = encode_bc1_stream(&tables, &records);
        let mut ref_out = vec![0u8; blocks * 8];
        let mut fast_out = vec![0u8; blocks * 8];

        decode_bc1_via_generic(&stream, &mut ref_out, &tables).unwrap();
        decode(1, &stream, &mut fast_out, &tables).unwrap();
        assert_eq!(fast_out, ref_out);

        let skewed: Vec<[u8; BC1_LANES]> = (0..blocks)
            .map(|i| {
                let z = u8::from((i & 3) == 0);
                [
                    if i % 8 == 0 { 1 } else { 0 },
                    if i % 4 == 0 { (i & 7) as u8 } else { 1 },
                    z,
                    (i & 3) as u8,
                    0,
                    z,
                    (i & 1) as u8,
                    0,
                    if i % 3 == 0 { (i & 15) as u8 } else { 0 },
                    0,
                    if i % 5 == 0 { (i & 7) as u8 } else { 0 },
                    0,
                ]
            })
            .collect();
        let skewed_stream = encode_bc1_stream(&tables, &skewed);
        decode_bc1_via_generic(&skewed_stream, &mut ref_out, &tables).unwrap();
        decode(1, &skewed_stream, &mut fast_out, &tables).unwrap();
        assert_eq!(fast_out, ref_out);
    }

    #[test]
    fn bc7_dictionary_matches_hardware_and_legacy_offset_shift() {
        let hw = Tables::parse_with(raw_tables(), false).unwrap();
        let legacy = Tables::parse_with(raw_tables(), true).unwrap();
        for (idx, ((_, hw_ix), (_, leg_ix))) in hw
            .dicts
            .bc7_dict
            .iter()
            .zip(legacy.dicts.bc7_dict.iter())
            .enumerate()
        {
            assert!(
                hw_ix.widths[1] != 0 || hw_ix.sets[1][1..] == [0; 15],
                "bc7 dict entry {idx} set1 tail unexpectedly populated"
            );
            if idx != 0 {
                let packed_widths = i16::from(hw_ix.widths[0]) | (i16::from(hw_ix.widths[1]) << 8);
                assert_eq!(hw_ix.sets[0][0], packed_widths, "bc7 entry {idx} slot 0");
            }
            let hw_shifted = &hw_ix.sets.as_flattened()[1..32];
            let leg_head = &leg_ix.sets.as_flattened()[0..31];
            assert_eq!(hw_shifted, leg_head, "bc7 entry {idx} legacy shift");
        }
        assert_eq!(hw.dicts.bc7_dict.len(), super::DICT_LEN);
    }

    #[test]
    fn thread_local_scratch_pool_reuses_capacity() {
        let tables = Tables::parse_with(raw_tables(), false).unwrap();
        let zeros = [0u8; 4096];
        let mut out = vec![0u8; 256];
        let _ = decode(7, &zeros, &mut out, &tables);
        let cap_after_bc7 = LANE_SCRATCH.with(|cell| cell.borrow().capacity());
        assert!(cap_after_bc7 >= 512);
        let _ = decode(1, &zeros, &mut out[..64], &tables);
        let cap_after_bc1 = LANE_SCRATCH.with(|cell| cell.borrow().capacity());
        assert_eq!(cap_after_bc1, cap_after_bc7);

        // Verify TLS HistoryBuffer ring retains capacity across decodes.
        use super::{HistoryBuffer, HistoryScratch, PlainBlockState};
        let mut cap_first = 0usize;
        PlainBlockState::with_ring(|ring| {
            let mut hb = HistoryBuffer::with_storage(ring, &tables.dicts.bc3_dict, 32);
            for i in 0..32 {
                hb.record(i, PlainBlockState::default());
            }
            cap_first = hb.ring.capacity();
        });
        assert!(cap_first >= 32);
        let mut cap_second = 0usize;
        PlainBlockState::with_ring(|ring| {
            let hb = HistoryBuffer::with_storage(ring, &tables.dicts.bc3_dict, 16);
            assert_eq!(hb.ring.len(), super::HISTORY_LEN);
            cap_second = hb.ring.capacity();
        });
        assert_eq!(cap_second, cap_first);
    }

    #[test]
    fn simd_kernels_match_scalar_oracle_for_bc3_bc4_bc5_bc6_bc7() {
        let tables = Tables::parse_with(raw_tables(), false).unwrap();
        let mut rng = 0xA1B2_C3D4_E5F6_0718u64;
        let mut next_u8 = || -> u8 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u8
        };

        #[cfg(target_arch = "x86_64")]
        if super::has_avx2_bmi2() {
            for dst_bits in [2u8, 3, 4] {
                for prev_bits in [0u8, 2, 3, 4] {
                    for xor_bias in [0u16, 1u16 << (dst_bits - 1)] {
                        for part in 0..64usize {
                            let (a2, a3a, a3b) = super::BC7_PARTITION_ANCHORS[part];
                            for anchors in [
                                1u16,
                                1u16 | (1u16 << a2),
                                1u16 | (1u16 << a3a) | (1u16 << a3b),
                            ] {
                                let pb = std::array::from_fn(|_| next_u8());
                                let prev: [i16; 16] =
                                    std::array::from_fn(|_| (next_u8() as i8) as i16);
                                let mut out_scalar = [0i16; 16];
                                let mut out_simd = [0i16; 16];
                                let p_scalar = predict_and_pack_indices_scalar(
                                    pb,
                                    &prev,
                                    prev_bits,
                                    &mut out_scalar,
                                    dst_bits,
                                    anchors,
                                    xor_bias,
                                );
                                // SAFETY: `has_avx2_bmi2()` checked above.
                                let p_simd = unsafe {
                                    super::predict_and_pack_indices_avx2_bmi2(
                                        pb,
                                        &prev,
                                        prev_bits,
                                        &mut out_simd,
                                        dst_bits,
                                        anchors,
                                        xor_bias,
                                    )
                                };
                                assert_eq!(
                                    out_simd, out_scalar,
                                    "index state mismatch dst={dst_bits} prev={prev_bits} part={part}"
                                );
                                assert_eq!(
                                    p_simd, p_scalar,
                                    "packed bits mismatch dst={dst_bits} prev={prev_bits} part={part} anc={anchors:#06x}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Cross-check BC3, BC4, BC5, BC6H, BC7 SIMD vs scalar over 512 synthetic blocks.
        let count = 512usize;
        let valid_bc7_keys: [usize; 8] = [93, 61, 55, 24, 23, 21, 20, 0];
        let recs_24: Vec<[u8; 24]> = (0..count)
            .map(|_| std::array::from_fn(|_| next_u8()))
            .collect();
        let recs_12: Vec<[u8; 12]> = (0..count)
            .map(|_| std::array::from_fn(|_| next_u8()))
            .collect();
        let recs_bc6: Vec<[u8; 32]> = (0..count)
            .map(|i| {
                let mut r = std::array::from_fn(|_| next_u8());
                r[30] = (i % 14) as u8;
                r
            })
            .collect();
        let recs_bc7: Vec<[u8; 32]> = (0..count)
            .map(|i| {
                let mut r = std::array::from_fn(|_| next_u8());
                let key = valid_bc7_keys[i & 7];
                r[30] = (key & 31) as u8;
                r[31] = (key >> 5) as u8;
                r
            })
            .collect();

        let mut sc = vec![0u8; count * 16];
        let mut fa = vec![0u8; count * 16];
        decode_plain_blocks_scalar::<3>(
            recs_24.iter().map(|r| r.as_slice()),
            sc.chunks_exact_mut(16),
            &tables.dicts.bc3_dict,
            &tables,
        )
        .unwrap();
        decode_plain_blocks::<3>(
            recs_24.iter().map(|r| r.as_slice()),
            fa.chunks_exact_mut(16),
            &tables.dicts.bc3_dict,
            &tables,
        )
        .unwrap();
        assert_eq!(fa, sc, "BC3 SIMD/scalar divergence");

        let mut sc4 = vec![0u8; count * 8];
        let mut fa4 = vec![0u8; count * 8];
        decode_plain_blocks_scalar::<4>(
            recs_12.iter().map(|r| r.as_slice()),
            sc4.chunks_exact_mut(8),
            &tables.dicts.bc4_dict,
            &tables,
        )
        .unwrap();
        decode_plain_blocks::<4>(
            recs_12.iter().map(|r| r.as_slice()),
            fa4.chunks_exact_mut(8),
            &tables.dicts.bc4_dict,
            &tables,
        )
        .unwrap();
        assert_eq!(fa4, sc4, "BC4 SIMD/scalar divergence");

        decode_plain_blocks_scalar::<5>(
            recs_24.iter().map(|r| r.as_slice()),
            sc.chunks_exact_mut(16),
            &tables.dicts.bc5_dict,
            &tables,
        )
        .unwrap();
        decode_plain_blocks::<5>(
            recs_24.iter().map(|r| r.as_slice()),
            fa.chunks_exact_mut(16),
            &tables.dicts.bc5_dict,
            &tables,
        )
        .unwrap();
        assert_eq!(fa, sc, "BC5 SIMD/scalar divergence");

        decode_bc6_blocks_scalar(
            recs_bc6.iter().map(|r| r.as_slice()),
            sc.chunks_exact_mut(16),
            &tables.dicts.bc6_dict,
        )
        .unwrap();
        decode_bc6_blocks(
            recs_bc6.iter().map(|r| r.as_slice()),
            fa.chunks_exact_mut(16),
            &tables.dicts.bc6_dict,
        )
        .unwrap();
        assert_eq!(fa, sc, "BC6H SIMD/scalar divergence");

        decode_bc7_blocks_scalar(
            recs_bc7.iter().map(|r| r.as_slice()),
            sc.chunks_exact_mut(16),
            &tables,
        )
        .unwrap();
        decode_bc7_blocks(
            recs_bc7.iter().map(|r| r.as_slice()),
            fa.chunks_exact_mut(16),
            &tables,
        )
        .unwrap();
        assert_eq!(fa, sc, "BC7 SIMD/scalar divergence");
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_bcpack_decode_throughput() {
        use std::time::Instant;

        // 1. Measure table load time (parse from embedded raw / archive).
        let load_iters = 50usize;
        let t0 = Instant::now();
        for _ in 0..load_iters {
            let t = Tables::builtin().unwrap();
            std::hint::black_box(&t);
        }
        let load_us = t0.elapsed().as_secs_f64() * 1e6 / load_iters as f64;

        let tables = Tables::builtin().unwrap();

        // 2. BC1 throughput (4096 blocks = 32 KiB per decode x 200 iters = 6.4 MiB)
        let bc1_blocks = 4096usize;
        let bc1_recs = build_bc1_test_records(bc1_blocks);
        let bc1_stream = encode_bc1_stream(&tables, &bc1_recs);
        let mut bc1_out = vec![0u8; bc1_blocks * 8];
        decode(1, &bc1_stream, &mut bc1_out, &tables).unwrap(); // warmup
        let bc1_iters = 200usize;
        let t1 = Instant::now();
        for _ in 0..bc1_iters {
            decode(1, &bc1_stream, &mut bc1_out, &tables).unwrap();
            std::hint::black_box(&bc1_out);
        }
        let bc1_s = t1.elapsed().as_secs_f64();
        let bc1_mbs = (bc1_blocks * 8 * bc1_iters) as f64 / (1024.0 * 1024.0) / bc1_s;

        // 3. BC7 throughput (4096 blocks = 64 KiB per decode x 100 iters = 6.4 MiB)
        let bc7_blocks = 4096usize;
        let valid_bc7_keys: [usize; 8] = [93, 61, 55, 24, 23, 21, 20, 0];
        let mut rng = 0xD36B_C700_1234_5678u64;
        let mut next_u8 = || -> u8 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u8
        };
        let bc7_recs: Vec<[u8; 32]> = (0..bc7_blocks)
            .map(|i| {
                let mut rec = std::array::from_fn(|_| next_u8());
                let key = valid_bc7_keys[i & 7];
                rec[30] = (key & 31) as u8;
                rec[31] = (key >> 5) as u8;
                rec
            })
            .collect();
        let bc7_stream = encode_interleaved_fixture(&tables, 7, &bc7_recs);
        let mut bc7_out = vec![0u8; bc7_blocks * 16];
        decode(7, &bc7_stream, &mut bc7_out, &tables).unwrap(); // warmup
        let bc7_iters = 100usize;
        let t2 = Instant::now();
        for _ in 0..bc7_iters {
            decode(7, &bc7_stream, &mut bc7_out, &tables).unwrap();
            std::hint::black_box(&bc7_out);
        }
        let bc7_s = t2.elapsed().as_secs_f64();
        let bc7_mbs = (bc7_blocks * 16 * bc7_iters) as f64 / (1024.0 * 1024.0) / bc7_s;

        // 4. BC3 throughput (4096 blocks = 64 KiB x 100 iters)
        let bc3_recs: Vec<[u8; 32]> = (0..4096)
            .map(|_| std::array::from_fn(|_| next_u8()))
            .collect();
        let bc3_stream = encode_interleaved_fixture(&tables, 3, &bc3_recs);
        let mut bc3_out = vec![0u8; 4096 * 16];
        decode(3, &bc3_stream, &mut bc3_out, &tables).unwrap();
        let t3 = Instant::now();
        for _ in 0..100 {
            decode(3, &bc3_stream, &mut bc3_out, &tables).unwrap();
            std::hint::black_box(&bc3_out);
        }
        let bc3_mbs = (4096 * 16 * 100) as f64 / (1024.0 * 1024.0) / t3.elapsed().as_secs_f64();

        // 5. BC6H throughput (4096 blocks = 64 KiB x 100 iters)
        let bc6_recs: Vec<[u8; 32]> = (0..4096)
            .map(|i| {
                let mut rec = std::array::from_fn(|_| next_u8());
                rec[30] = (i % 14) as u8;
                rec
            })
            .collect();
        let bc6_stream = encode_interleaved_fixture(&tables, 6, &bc6_recs);
        let mut bc6_out = vec![0u8; 4096 * 16];
        decode(6, &bc6_stream, &mut bc6_out, &tables).unwrap();
        let t4 = Instant::now();
        for _ in 0..100 {
            decode(6, &bc6_stream, &mut bc6_out, &tables).unwrap();
            std::hint::black_box(&bc6_out);
        }
        let bc6_mbs = (4096 * 16 * 100) as f64 / (1024.0 * 1024.0) / t4.elapsed().as_secs_f64();

        // Deterministic digests of outputs so before-vs-after bit-exactness is also locked!
        let fnv = |buf: &[u8]| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in buf {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        };
        eprintln!(
            "BCPACK_BENCH: load={load_us:.1} us | BC1={bc1_mbs:.1} MB/s (fnv={:#018x}) | BC3={bc3_mbs:.1} MB/s (fnv={:#018x}) | BC6H={bc6_mbs:.1} MB/s (fnv={:#018x}) | BC7={bc7_mbs:.1} MB/s (fnv={:#018x})",
            fnv(&bc1_out),
            fnv(&bc3_out),
            fnv(&bc6_out),
            fnv(&bc7_out),
        );
    }
}
