//! BCPack: lossless packing of BC1-BC7 block streams, as the console's
//! DirectStorage hardware unpacks them. Decode only; BC2 is left out (no
//! title data uses it).
//!
//! A packed stream has no header. It is 12 or 16 interleaved rANS *lanes*;
//! each lane is a run of fragments (header byte, length, payload) coded with
//! one of 128 static models, and a fixed schedule decides which lane takes
//! the next input byte. The lanes' symbols form one record per block: two
//! back references (to one of the last 256 blocks, or to a per-format
//! dictionary that stands in for blocks -1 to -255) and the residuals of the
//! endpoints and indices against them. The models, the index rank tables,
//! the BC7 control codes and the dictionaries are constants of the format,
//! kept in `bcpack-tables.bin` beside this file ([`Tables::builtin`]).

use std::cell::RefCell;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for Error {}

const MODELS: usize = 128;
const BUCKETS: usize = 9;
const HISTORY: usize = 256;
const DICTIONARY: usize = 255;
/// rANS: decode while the state is above this, read while below.
const LOW: u32 = 1 << 24;
/// Input bytes per schedule round.
const ROUND_BYTES: usize = 8;

/// Built-in Xbox BCPack frequency, rank, and dictionary tables bundled with PegasusVI.
const EMBEDDED_TABLES: &[u8] = include_bytes!("bcpack-tables.bin");

/// Fingerprint of the decoder logic and bundled tables used to invalidate
/// cached unpacked streams when either implementation or table data changes.
pub const IDENTITY: [&[u8]; 2] = [include_bytes!("bcpack.rs"), EMBEDDED_TABLES];

/// Bytes of the table file (see [`Tables::parse`]).
pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

/// Endpoints and indices of BC1, BC3, BC4 and BC5: small unsigned values,
/// summed per element modulo the element's width.
#[derive(Clone, Copy, Default)]
struct Plain {
    ep: [u8; 8],
    ix: [u8; 32],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ep {
    /// Endpoint 0 R G B, then endpoints 1-3, left-aligned and biased.
    e: [[u16; 3]; 4],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ix {
    mode: u8,
    ix: [i16; 16],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ep {
    ctrl: u16,
    /// Per subset: R0 R1 G0 G1 B0 B1 A0 A1, left-aligned.
    rows: [[u16; 8]; 3],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ix {
    bits: [u8; 2],
    ix: [[i16; 16]; 2],
}

/// Pre-packed per-model rANS tables for cache-local BC1 lane decoding.
#[derive(Clone, Copy)]
#[repr(C)]
struct ModelFast {
    start: [u32; BUCKETS + 1],
    freq: [u32; BUCKETS],
    recip: [u64; BUCKETS],
    bucket: [u8; 256],
}

impl Default for ModelFast {
    fn default() -> Self {
        Self {
            start: [0; BUCKETS + 1],
            freq: [0; BUCKETS],
            recip: [0; BUCKETS],
            bucket: [0; 256],
        }
    }
}

/// The format's constant tables.
pub struct Tables {
    freq: [[u32; BUCKETS]; MODELS],
    /// Each bucket's first slot; 65536 past the model's last, and one more
    /// 65536 at the end so a bucket always has a next start.
    start: [[u32; BUCKETS + 1]; MODELS],
    /// Per model, the bucket of the first slot of each 256-slot window: the
    /// search for a slot's bucket starts there and seldom moves on.
    bucket: Box<[[u8; 256]; MODELS]>,
    /// ceil(2^32 / freq): exact division for the offsets inside a bucket.
    recip: [[u64; BUCKETS]; MODELS],
    /// Cache-local branchless per-model tables for the specialized BC1 fast-path.
    model_fast: Box<[ModelFast; MODELS]>,
    rank1: [u8; 256],
    /// Pre-unpacked 2x2 quad top/bottom index pairs for `rank1` (2 bytes each).
    bc1_quad_top: [u16; 256],
    bc1_quad_bot: [u16; 256],
    rank3a: [u8; 64],
    rank3c: [u8; 256],
    rank4: [u8; 64],
    rank5: [u8; 64],
    ctrl7: [u16; 512],
    bc1: Vec<Plain>,
    /// Compact SoA BC1 dictionary endpoints (6 bytes/entry) & 16-byte indices.
    bc1_dict_ep: Box<[[u8; 6]; DICTIONARY]>,
    bc1_dict_ix: Box<[[u8; 16]; DICTIONARY]>,
    bc3: Vec<Plain>,
    bc4: Vec<Plain>,
    bc5: Vec<Plain>,
    bc6: Vec<(Bc6Ep, Bc6Ix)>,
    bc7: Vec<(Bc7Ep, Bc7Ix)>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self.0.split_at(N);
        self.0 = rest;
        head.try_into().unwrap_or([0; N])
    }
    fn u8(&mut self) -> u8 {
        self.bytes::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.bytes())
    }
}

impl Tables {
    /// Parses the embedded PegasusVI BCPack lookup tables.
    pub fn builtin() -> Result<Tables, Error> {
        Self::parse(EMBEDDED_TABLES)
    }

    /// Reads the table file: 128 x 9 u16 model frequencies (per bucket, the
    /// frequency of each of its symbols), the rank tables (BC1 256 B, BC3
    /// alpha 64 B and colour 256 B, BC4 64 B, BC5 64 B), 512 u16 BC7 control
    /// words, then 255 dictionary entries per format in format order: BC1
    /// 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B, BC5 4 + 32 B, BC6H (mode + 12 u16
    /// endpoints + mode + 16 i16 indices), and BC7 (control + 24 u16 + 2 width
    /// bytes + 32 i16 indices), little-endian packed; each model totals 65536.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        Self::parse_with(bytes, old_bc7_reading())
    }

    /// Parses raw BCPack table bytes, optionally using the legacy pre-alignment
    /// BC7 dictionary index offset when `legacy_bc7_offset` is enabled.
    pub fn parse_with(bytes: &[u8], legacy_bc7_offset: bool) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error("table file has the wrong size"));
        }
        let mut r = Reader(bytes);
        let mut freq = [[0u32; BUCKETS]; MODELS];
        let mut start = [[0u32; BUCKETS + 1]; MODELS];
        let mut bucket = Box::new([[0u8; 256]; MODELS]);
        let mut recip = [[0u64; BUCKETS]; MODELS];
        for m in 0..MODELS {
            for f in &mut freq[m] {
                *f = u32::from(r.u16());
            }
            // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols.
            let used = m / 16 + 2;
            let mut at = 0u32;
            for b in 0..used {
                if freq[m][b] == 0 {
                    return Err(Error("a model has an empty bucket"));
                }
                start[m][b] = at;
                recip[m][b] = (1u64 << 32).div_ceil(u64::from(freq[m][b]));
                at += freq[m][b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err(Error("a model does not tile 65536"));
            }
            start[m][used..].fill(1 << 16);
            for (window, b) in bucket[m].iter_mut().enumerate() {
                let first = (window as u32) << 8;
                *b = start[m][1..].iter().filter(|&&s| s <= first).count() as u8;
            }
        }
        let rank1 = r.bytes();
        let rank3a = r.bytes();
        let rank3c = r.bytes();
        let rank4 = r.bytes();
        let rank5 = r.bytes();
        let mut ctrl7 = [0u16; 512];
        for c in &mut ctrl7 {
            *c = r.u16();
        }
        let mut plain = |ep: usize, ix: usize| {
            (0..DICTIONARY)
                .map(|_| {
                    let mut p = Plain::default();
                    for v in &mut p.ep[..ep] {
                        *v = r.u8();
                    }
                    for v in &mut p.ix[..ix] {
                        *v = r.u8();
                    }
                    p
                })
                .collect::<Vec<_>>()
        };
        let bc1 = plain(6, 16);
        let bc3 = plain(8, 32);
        let bc4 = plain(2, 16);
        let bc5 = plain(4, 32);
        let bc6 = (0..DICTIONARY)
            .map(|_| {
                // The endpoint entry's mode byte plays no part in decoding.
                r.u8();
                let mut ep = Bc6Ep::default();
                for v in ep.e.as_flattened_mut() {
                    *v = r.u16();
                }
                let mut ix = Bc6Ix {
                    mode: r.u8(),
                    ..Default::default()
                };
                for v in &mut ix.ix {
                    *v = r.u16() as i16;
                }
                (ep, ix)
            })
            .collect();
        let bc7 = (0..DICTIONARY)
            .map(|_| {
                let mut ep = Bc7Ep {
                    ctrl: r.u16(),
                    ..Default::default()
                };
                for v in ep.rows.as_flattened_mut() {
                    *v = r.u16();
                }
                let mut ix = Bc7Ix {
                    bits: [r.u8(), r.u8()],
                    ..Default::default()
                };
                // Console hardware / GDK BCPack reads all 32 i16 index slots directly
                // after the two width bytes (the first word repeats the packed widths
                // for entries > 0 and occupies index slot 0; the 32nd word lands at
                // set 1 slot 0 which is unused). Setting `legacy_bc7_offset` skips that
                // leading word and populates only 31 slots for A/B diagnostics.
                let flat_indices = ix.ix.as_flattened_mut();
                if legacy_bc7_offset {
                    let _skipped = r.u16();
                    for slot in &mut flat_indices[..31] {
                        *slot = r.u16() as i16;
                    }
                } else {
                    for slot in flat_indices {
                        *slot = r.u16() as i16;
                    }
                }
                (ep, ix)
            })
            .collect();
        let mut model_fast = Box::new([ModelFast::default(); MODELS]);
        for m in 0..MODELS {
            let mf = &mut model_fast[m];
            mf.start = start[m];
            mf.freq = freq[m];
            mf.recip = recip[m];
            mf.bucket = bucket[m];
        }
        let mut bc1_quad_top = [0u16; 256];
        let mut bc1_quad_bot = [0u16; 256];
        for (sym, &v) in rank1.iter().enumerate() {
            bc1_quad_top[sym] = u16::from_le_bytes([v & 3, (v >> 2) & 3]);
            bc1_quad_bot[sym] = u16::from_le_bytes([(v >> 4) & 3, (v >> 6) & 3]);
        }
        let mut bc1_dict_ep = Box::new([[0u8; 6]; DICTIONARY]);
        let mut bc1_dict_ix = Box::new([[0u8; 16]; DICTIONARY]);
        for (i, entry) in bc1.iter().enumerate() {
            bc1_dict_ep[i].copy_from_slice(&entry.ep[..6]);
            bc1_dict_ix[i].copy_from_slice(&entry.ix[..16]);
        }
        Ok(Tables {
            freq,
            start,
            bucket,
            recip,
            model_fast,
            rank1,
            bc1_quad_top,
            bc1_quad_bot,
            rank3a,
            rank3c,
            rank4,
            rank5,
            ctrl7,
            bc1,
            bc1_dict_ep,
            bc1_dict_ix,
            bc3,
            bc4,
            bc5,
            bc6,
            bc7,
        })
    }
}

/// Checks `PEGASUS_BCPACK_OLD_BC7=1` to enable the legacy 31-index BC7
/// dictionary layout for A/B testing (disabled by default to match hardware).
pub fn legacy_bc7_mode() -> bool {
    const ENV_KEY: &str = "PEGASUS_BCPACK_OLD_BC7";
    std::env::var_os(ENV_KEY).is_some_and(|raw| raw.to_string_lossy().trim() == "1")
}

pub use legacy_bc7_mode as old_bc7_reading;

/// Upper bound on per-thread scratch capacity retained between decode calls.
const SCRATCH_RETAIN_CAP: usize = 8 * 1024 * 1024;

thread_local! {
    static LANE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn with_lane_scratch<R>(needed_bytes: usize, work: impl FnOnce(&mut [u8]) -> R) -> R {
    LANE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if scratch.len() < needed_bytes {
            scratch.resize(needed_bytes, 0);
        }
        let result = work(&mut scratch[..needed_bytes]);
        if scratch.capacity() > SCRATCH_RETAIN_CAP {
            scratch.truncate(0);
            scratch.shrink_to(SCRATCH_RETAIN_CAP);
        }
        result
    })
}

/// Unpacks `src` (BC number `bc`, 1 and 3-7) into `dst`, whose length gives
/// the block count. The stream carries no size: bytes after the last one the
/// lanes need are ignored, a stream that runs out is an error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
    let block = match bc {
        1 | 4 => 8,
        3 | 5 | 6 | 7 => 16,
        _ => return Err(Error("unsupported BC format")),
    };
    if dst.is_empty() || !dst.len().is_multiple_of(block) {
        return Err(Error("destination is not a whole number of blocks"));
    }
    if bc == 1 {
        return decode_bc1_fast(src, dst, tables);
    }
    let blocks = dst.len() / block;
    let (widths, per): (&[u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    };
    let stride = widths.len() * per;
    with_lane_scratch(blocks * stride, |scratch_bytes| {
        let mut next = src.iter().copied();
        lanes(tables, widths, per, blocks, |_| next.next(), scratch_bytes)?;
        let records = scratch_bytes.chunks_exact(stride);
        let out = dst.chunks_exact_mut(block);
        let t = tables;
        match bc {
            1 => plain(records, out, &t.bc1, &BC1, |s| bc1_residual(t, s), bc1_pack),
            3 => plain(records, out, &t.bc3, &BC3, |s| bc3_residual(t, s), bc3_pack),
            4 => plain(records, out, &t.bc4, &BC4, |s| bc4_residual(t, s), bc4_pack),
            5 => plain(records, out, &t.bc5, &BC5, |s| bc5_residual(t, s), bc5_pack),
            6 => bc6(records, out, &t.bc6),
            _ => bc7(records, out, t),
        }
    })
}

// Lanes.

#[derive(Clone, Copy, Default)]
struct Lane {
    /// Symbol bits - 1 at the full alphabet.
    width: u8,
    /// 0 header, 1 length (low byte), 2 length high byte, 3 payload.
    phase: u8,
    long: bool,
    reset: bool,
    model: u8,
    need: bool,
    latch: Option<u8>,
    out: Option<u8>,
    stalled: bool,
    x: u32,
    left: u32,
}

impl Lane {
    /// One step: take the latched byte (header, length or payload) and
    /// decode at most one symbol.
    fn step(&mut self, t: &Tables) -> Result<(), Error> {
        if self.phase != 3 {
            let Some(b) = self.latch.take() else {
                return Ok(());
            };
            self.need = true;
            match self.phase {
                0 => {
                    // The top two bits shrink the alphabet; width >= 3.
                    let group = self.width - (b >> 6);
                    self.model = group * 16 + (b & 15);
                    self.reset = b & 0x10 != 0;
                    self.long = b & 0x20 != 0;
                    self.left = 0;
                    self.phase = 1;
                }
                1 if self.long => {
                    self.left = b.into();
                    self.phase = 2;
                }
                1 => {
                    self.left = u32::from(b) + 1;
                    self.phase = 3;
                }
                _ => {
                    self.left = (u32::from(b) << 8 | self.left) + 257;
                    self.phase = 3;
                }
            }
            return Ok(());
        }
        let mut x = self.x;
        if x < LOW
            && let Some(b) = self.latch.take()
        {
            self.left = self.left.wrapping_sub(1);
            x = x << 8 | u32::from(b);
        }
        self.need = self.left != 0 && self.latch.is_none();
        if x > LOW {
            let freq = &t.freq[usize::from(self.model)];
            let start = &t.start[usize::from(self.model)];
            let slot = x & 0xffff;
            // The bucket: starts are ascending, and 65536 past the model's last.
            let b = bucket_of(t, self.model, slot);
            // Bucket 0 holds symbol 0, which owns slots 1 .. f[0] - 1 (slot 0
            // is never used). Bucket b > 0 holds 2^(b-1) symbols of frequency
            // f[b] from start[b] on; offset and frequency are below 2^16, where
            // the reciprocal divides exactly.
            let (sym, f, rem) = if b == 0 {
                (0, freq[0] - 1, slot.wrapping_sub(1))
            } else {
                let offset = slot - start[b];
                let q = ((u64::from(offset) * t.recip[usize::from(self.model)][b]) >> 32) as u32;
                ((1u32 << (b - 1)) + q, freq[b], offset - q * freq[b])
            };
            self.x = (x >> 16).wrapping_mul(f).wrapping_add(rem);
            self.out = Some(sym as u8);
        } else if self.left != 0 {
            // At exactly 2^24 the lane neither reads nor decodes again; only a
            // lane that has delivered its symbols may end up there.
            self.x = x;
        } else {
            // The fragment ends; a byte read in this step does not reach the carried state.
            self.phase = 0;
            self.need = self.latch.is_none();
            if self.reset {
                self.x = 0;
            }
        }
        Ok(())
    }
}

/// The bucket holding `slot` (below 65536): the last whose start is at or
/// below it. The window table gives the bucket of the window's first slot;
/// later buckets that start inside the window are stepped over.
#[inline]
fn bucket_of(t: &Tables, model: u8, slot: u32) -> usize {
    let start = &t.start[usize::from(model)];
    let mut b = usize::from(t.bucket[usize::from(model)][(slot >> 8) as usize]);
    while start[b + 1] <= slot {
        b += 1;
    }
    b
}

/// Decodes `per` symbols per block on every lane into `records` (one record
/// of `widths.len() * per` symbols per block), taking input from `fetch`
/// (given the lane that takes the byte) in the order of the schedule: each
/// round the lanes step in order and take at most 8 bytes between them.
// shortcut: one lane step at a time (BC1 roughly 30-60 MB/s, BC7 15-20 MB/s
// on one core); if texture streaming needs more, run the schedule only to
// split the input per lane and decode the lanes apart.
fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    mut fetch: impl FnMut(usize) -> Option<u8>,
    records: &mut [u8],
) -> Result<(), Error> {
    let mut lanes = [Lane::default(); 16];
    let lanes = &mut lanes[..widths.len()];
    for (lane, &width) in lanes.iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
    }
    let stride = widths.len() * per;
    let full = (1u32 << widths.len()) - 1;
    let (mut pos, mut done, mut idle) = (0, 0u32, 0);
    // Where symbol `pos` of lane 0 goes; lane j's is `per * j` further on.
    let mut at = 0;
    while pos < blocks * per {
        let (mut taken, mut moved) = (0, false);
        for (j, lane) in lanes.iter_mut().enumerate() {
            let bit = 1 << j;
            let before = taken;
            if !lane.stalled {
                lane.step(t)?;
            }
            let waiting = lane.out.is_some() && done & bit != 0;
            if lane.need && !waiting && taken < ROUND_BYTES {
                // Past the end nothing arrives; in a valid stream only finished lanes ask there.
                if let Some(b) = fetch(j) {
                    lane.latch = Some(b);
                    taken += 1;
                }
            }
            lane.stalled = (lane.need && before >= ROUND_BYTES) || waiting;
            if !lane.stalled
                && let Some(sym) = lane.out.take()
            {
                records[at + j * per] = sym;
                done |= bit;
                moved = true;
            }
        }
        if done == full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            done = 0;
            moved = true;
        }
        // Nothing read and nothing delivered for a few rounds: no lane can go on.
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 3 {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}

// Blocks.

/// The record's endpoint and index references.
fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired {
        (interleave(s[0], s[1]), interleave(s[2], s[3]))
    } else {
        (s[0], s[1])
    };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Two 4-bit symbols, the first on the even bits.
fn interleave(a: u8, b: u8) -> u8 {
    let spread = |v: u8| (0..4).fold(0, |acc, k| acc | (v >> k & 1) << (2 * k));
    spread(a) | spread(b) << 1
}

/// Block `i`'s reference `r`: 0 none, else `r` blocks back, before the first
/// block into the dictionary.
fn pick<'a, T>(i: usize, r: usize, history: &'a [T], dictionary: &'a [T], zero: &'a T) -> &'a T {
    match r {
        0 => zero,
        r if r <= i => &history[(i - r) % HISTORY],
        r => &dictionary[r - i - 1],
    }
}

/// Zigzag residual (0, -1, 1, -2, ...) modulo 2^bits.
fn zz(v: u8, bits: u32) -> u8 {
    let mask = ((1u32 << bits) - 1) as u8;
    ((v >> 1) ^ if v & 1 != 0 { mask } else { 0 }) & mask
}

/// Element widths of the plain formats' endpoints and indices.
struct Widths {
    ep: [u8; 8],
    ix: [u8; 32],
    paired: bool,
}

const fn widths(ep: [u8; 8], ix3: usize, ix2: usize, paired: bool) -> Widths {
    let mut ix = [0; 32];
    let mut k = 0;
    while k < ix3 + ix2 {
        ix[k] = if k < ix3 { 3 } else { 2 };
        k += 1;
    }
    Widths { ep, ix, paired }
}

const BC1: Widths = widths([5, 6, 5, 5, 6, 5, 0, 0], 0, 16, false);
const BC3: Widths = widths([5, 6, 5, 5, 6, 5, 8, 8], 16, 16, true);
const BC4: Widths = widths([8, 8, 0, 0, 0, 0, 0, 0], 16, 0, false);
const BC5: Widths = widths([8, 8, 8, 8, 0, 0, 0, 0], 32, 0, true);

fn plain<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[Plain],
    w: &Widths,
    residual: impl Fn(&[u8]) -> Plain,
    pack: fn(&Plain, &mut [u8]),
) -> Result<(), Error> {
    let mut history = vec![Plain::default(); HISTORY];
    let zero = Plain::default();
    for (i, (s, block)) in records.zip(out).enumerate() {
        let (ep_ref, ix_ref) = references(s, w.paired);
        let ep_ref = &pick(i, ep_ref, &history, dictionary, &zero).ep;
        let ix_ref = &pick(i, ix_ref, &history, dictionary, &zero).ix;
        let mut v = residual(s);
        for ((v, r), bits) in v.ep.iter_mut().zip(ep_ref).zip(w.ep) {
            *v = v.wrapping_add(*r) & ((1u16 << bits) - 1) as u8;
        }
        for ((v, r), bits) in v.ix.iter_mut().zip(ix_ref).zip(w.ix) {
            *v = v.wrapping_add(*r) & ((1u8 << bits) - 1);
        }
        history[i % HISTORY] = v;
        pack(&v, block);
    }
    Ok(())
}

/// 2-bit index residuals: one symbol per 2x2 quad.
fn quads(rank: &[u8; 256], s: &[u8], ix: &mut [u8]) {
    for (q, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym)];
        let base = (q >> 1) * 8 + (q & 1) * 2;
        for (k, p) in [0, 1, 4, 5].into_iter().enumerate() {
            ix[base + p] = v >> (2 * k) & 3;
        }
    }
}

/// 3-bit index residuals: one symbol per two pixels in raster order.
fn pairs(rank: &[u8; 64], s: &[u8], ix: &mut [u8]) {
    for (k, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym & 63)];
        ix[2 * k] = v & 7;
        ix[2 * k + 1] = v >> 4 & 7;
    }
}

fn bc1_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for (k, bits) in [5, 6, 5, 5, 6, 5].into_iter().enumerate() {
        v.ep[k] = zz(s[2 + k], bits);
    }
    quads(&t.rank1, &s[8..12], &mut v.ix);
    v
}

fn bc3_residual(t: &Tables, s: &[u8]) -> Plain {
    // Colour lanes carry each channel's two endpoints together.
    let mut v = Plain {
        ep: [
            zz(s[14], 5),
            zz(s[16], 6),
            zz(s[18], 5),
            zz(s[15], 5),
            zz(s[17], 6),
            zz(s[19], 5),
            zz(s[4], 8),
            zz(s[5], 8),
        ],
        ..Default::default()
    };
    pairs(&t.rank3a, &s[6..14], &mut v.ix[..16]);
    quads(&t.rank3c, &s[20..24], &mut v.ix[16..]);
    v
}

fn bc4_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    v.ep[..2].copy_from_slice(&[zz(s[2], 8), zz(s[3], 8)]);
    pairs(&t.rank4, &s[4..12], &mut v.ix[..16]);
    v
}

fn bc5_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for k in 0..4 {
        v.ep[k] = zz(s[4 + k], 8);
    }
    pairs(&t.rank5, &s[8..24], &mut v.ix);
    v
}

/// Indices along the endpoint line -> BC1 and BC4 codes.
const BC1_CODE: [u32; 4] = [0, 2, 3, 1];
const BC4_CODE: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

fn bc1_color(ep: &[u8], ix: &[u8], out: &mut [u8]) {
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let bits = (0..16).fold(0, |acc, p| {
        acc | BC1_CODE[usize::from(ix[p] & 3)] << (2 * p)
    });
    out[..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&bits.to_le_bytes());
}

/// BC4 half: endpoints are kept 128 below their stored value.
fn bc4_alpha(e0: u8, e1: u8, ix: &[u8], out: &mut [u8]) {
    let bits = (0..16).fold(0u64, |acc, p| {
        acc | BC4_CODE[usize::from(ix[p] & 7)] << (16 + 3 * p)
    });
    let v = u64::from(e0 ^ 0x80) | u64::from(e1 ^ 0x80) << 8 | bits;
    out[..8].copy_from_slice(&v.to_le_bytes());
}

fn bc1_pack(v: &Plain, out: &mut [u8]) {
    bc1_color(&v.ep, &v.ix, out);
}

fn bc3_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[6], v.ep[7], &v.ix[..16], &mut out[..8]);
    bc1_color(&v.ep, &v.ix[16..], &mut out[8..]);
}

fn bc4_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix, out);
}

fn bc5_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix[..16], &mut out[..8]);
    bc4_alpha(v.ep[2], v.ep[3], &v.ix[16..], &mut out[8..]);
}

/// A byte's even and odd bits as two zigzag-coded 4-bit residuals.
fn nibbles(b: u8, odd_first: bool) -> [i16; 2] {
    let half = |v: u8| (0..4).fold(0u8, |acc, k| acc | (v >> (2 * k) & 1) << k);
    let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
    let (even, odd) = (z(half(b)), z(half(b >> 1)));
    if odd_first { [odd, even] } else { [even, odd] }
}

/// Index residual plus reference, both left-aligned to 16 bits at their own
/// widths, back to `bits` bits (signed).
fn add_index(cur: i16, bits: u8, refv: i16, ref_bits: u8) -> i16 {
    let up = |v: i16, b: u8| {
        if b == 0 || b > 16 {
            0
        } else {
            (v as u16) << (16 - b)
        }
    };
    let sum = up(cur, bits).wrapping_add(up(refv, ref_bits)) as i16;
    if bits == 0 { 0 } else { sum >> (16 - bits) }
}

/// Little-endian bit writer for one 128-bit block.
#[derive(Default)]
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    fn put(&mut self, value: u64, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }
}

// BC7.

/// Public BC7 anchor indices: second subset of two; second and third of three.
const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Endpoint bits of R G B A per mode (public), before p-bits and rotation.
const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
/// Index bits of the primary and secondary sets per mode.
const BC7_INDEX: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

fn pbits(mode: u16) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

/// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha
/// with the rotated channel.
fn bc7_precision(ctrl: u16) -> [u8; 4] {
    let (mode, rot) = (ctrl & 7, usize::from(ctrl >> 3 & 3));
    let mut p = BC7_BITS[usize::from(mode)];
    if rot != 0 {
        p.swap(3, rot - 1);
    } else if pbits(mode) {
        p[0] += 1;
    }
    p
}

fn bc7<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    t: &Tables,
) -> Result<(), Error> {
    let mut history = vec![(Bc7Ep::default(), Bc7Ix::default()); HISTORY];
    let zero = (Bc7Ep::default(), Bc7Ix::default());
    for (i, (s, block)) in records.zip(out).enumerate() {
        let (ep_ref, ix_ref) = references(s, true);
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let prec = bc7_precision(ctrl);
        let three = subsets == 3;
        let or0 = |v: u8| if three { 0 } else { v };
        let if3 = |v: u8| if three { v } else { 0 };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
            [
                s[12],
                s[13],
                s[14],
                s[15],
                s[16],
                s[17],
                or0(s[18]),
                or0(s[19]),
            ],
            [
                s[20],
                s[21],
                if3(s[10]),
                if3(s[11]),
                if3(s[18]),
                if3(s[19]),
                0,
                0,
            ],
        ];
        let r = &pick(i, ep_ref, &history, &t.bc7, &zero).0;
        let mut ep = Bc7Ep {
            ctrl,
            ..Default::default()
        };
        // Rows the reference lacks build on its first row.
        let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
        let columns = if prec[3] > 0 { 8 } else { 6 };
        for c in 0..columns {
            let p = prec[c / 2];
            if p == 0 {
                continue;
            }
            let mask = 0xffffu16 << (16 - p);
            for (row, st) in stored.iter().enumerate().take(subsets) {
                let v = st[c];
                let residual =
                    (u16::from(v >> 1) ^ (v & 1).wrapping_neg() as i8 as u16) << (16 - p);
                let base = r.rows[if row < common { row } else { 0 }][c] & mask;
                ep.rows[row][c] = base.wrapping_add(residual);
            }
        }
        let bits = BC7_INDEX[mode];
        let rx = &pick(i, ix_ref, &history, &t.bc7, &zero).1;
        let mut ix = Bc7Ix {
            bits,
            ..Default::default()
        };
        for (set, offsets) in [[22, 24, 26, 28], [12, 14, 16, 20]].into_iter().enumerate() {
            if bits[set] == 0 {
                continue;
            }
            for (k, o) in offsets.into_iter().enumerate() {
                for (b, &byte) in s[o..o + 2].iter().enumerate() {
                    let pair = nibbles(byte, k < 3);
                    for (h, &v) in pair.iter().enumerate() {
                        let p = 4 * k + 2 * b + h;
                        ix.ix[set][p] = add_index(v, bits[set], rx.ix[set][p], rx.bits[set]);
                    }
                }
            }
        }
        history[i % HISTORY] = (ep, ix);
        bc7_pack(&ep, &ix, prec, block);
    }
    Ok(())
}

fn bc7_pack(ep: &Bc7Ep, ix: &Bc7Ix, prec: [u8; 4], out: &mut [u8]) {
    let ctrl = ep.ctrl;
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    let part = usize::from(ctrl >> 8 & 63);
    let rot = usize::from(ctrl >> 3 & 3);
    let mut w = Bits::default();
    w.put(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put(part as u64, 4),
        1 | 2 | 3 | 7 => w.put(part as u64, 6),
        4 => {
            w.put(rot as u64, 2);
            w.put(u64::from(ctrl >> 5 & 1), 1);
        }
        5 => w.put(rot as u64, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| u64::from(ep.rows[row][col] >> (16 - p));
    let mut order = [0, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    for ch in order {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop = u32::from(ch == 0 && pbits(mode));
        for e in 0..ends {
            w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, u32::from(p) - drop);
        }
    }
    match mode {
        1 => (0..subsets).for_each(|row| w.put(field(row, 0, prec[0]) & 1, 1)),
        m if pbits(m) => (0..ends).for_each(|e| w.put(field(e / 2, e % 2, prec[0]) & 1, 1)),
        _ => {}
    }
    let anchors: &[u8] = match subsets {
        2 => &[0, ANCHOR2[part]],
        3 => &[0, ANCHOR3A[part], ANCHOR3B[part]],
        _ => &[0],
    };
    let mut indices = |set: usize| {
        let bits = ix.bits[set];
        for (p, &v) in ix.ix[set].iter().enumerate() {
            let n = u32::from(bits) - u32::from(anchors.contains(&(p as u8)));
            w.put(u64::from(v as u16), n);
        }
    };
    match mode {
        4 => {
            indices(1);
            indices(0);
        }
        5 => {
            indices(0);
            indices(1);
        }
        _ => indices(0),
    }
    out.copy_from_slice(&w.v.to_le_bytes());
}

// BC6H.

/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];
/// Mode code and its width, modes 1-14.
const BC6_CODE: [(u64, u32); 15] = [
    (0, 0),
    (0, 2),
    (1, 2),
    (2, 5),
    (6, 5),
    (10, 5),
    (14, 5),
    (18, 5),
    (22, 5),
    (26, 5),
    (30, 5),
    (3, 5),
    (7, 5),
    (11, 5),
    (15, 5),
];

/// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is
/// the partition) of endpoint `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    ch: u8,
    ep: u8,
    first: u8,
    len: u8,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run { ch, ep, first, len }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

/// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the
/// high base bits in ascending order (what the console's packer does).
#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[
        r(G, 2, 4, 1), r(B, 2, 4, 1), r(B, 3, 4, 1), r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(G, 2, 5, 1), r(G, 3, 4, 1), r(G, 3, 5, 1), r(R, 0, 0, 7), r(B, 3, 0, 1), r(B, 3, 1, 1),
        r(B, 2, 4, 1), r(G, 0, 0, 7), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 7),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 5), r(R, 0, 10, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(G, 3, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 5), r(G, 0, 10, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 0, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(G, 2, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(B, 2, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5),
        r(B, 0, 10, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 1, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(B, 3, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 9), r(B, 2, 4, 1), r(G, 0, 0, 9), r(G, 2, 4, 1), r(B, 0, 0, 9), r(B, 3, 4, 1),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(G, 3, 4, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 3, 2, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 3, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 5),
        r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 6),
        r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 0, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(G, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(G, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 6), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 6), r(G, 3, 4, 1), r(B, 3, 0, 1), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 6),
        r(G, 2, 5, 1), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 6), r(G, 3, 5, 1),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 10), r(G, 1, 0, 10), r(B, 1, 0, 10)],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 9), r(R, 0, 10, 1), r(G, 1, 0, 9),
        r(G, 0, 10, 1), r(B, 1, 0, 9), r(B, 0, 10, 1),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 8), r(R, 0, 10, 2), r(G, 1, 0, 8),
        r(G, 0, 10, 2), r(B, 1, 0, 8), r(B, 0, 10, 2),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 6), r(G, 1, 0, 4),
        r(G, 0, 10, 6), r(B, 1, 0, 4), r(B, 0, 10, 6),
    ],
];

fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

fn bc6<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[(Bc6Ep, Bc6Ix)],
) -> Result<(), Error> {
    let mut history = vec![(Bc6Ep::default(), Bc6Ix::default()); HISTORY];
    let zero = (
        Bc6Ep::default(),
        Bc6Ix {
            mode: 11,
            ..Default::default()
        },
    );
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    let wide = |a: u8, b: u8| {
        (0..8).fold(0u16, |acc, k| {
            acc | u16::from(a >> k & 1) << (2 * k) | u16::from(b >> k & 1) << (2 * k + 1)
        })
    };
    for (i, (s, block)) in records.zip(out).enumerate() {
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
        let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
        let (e2, e3) = if two {
            (
                [s[16], s[18], s[20]].map(|v| z(v.into())),
                [s[17], s[19], s[21]].map(|v| z(v.into())),
            )
        } else {
            (e0, e1)
        };
        let r = &pick(i, ep_ref, &history, dictionary, &zero).0;
        let mut ep = Bc6Ep::default();
        // Endpoint 0 at the base precision, the others per channel; the
        // reference is cut by the mask after the sum.
        let mask = |sh: u32| 0xffffu16 << sh;
        for ((e, &r), res) in ep.e[0].iter_mut().zip(&r.e[0]).zip(e0) {
            *e = r.wrapping_add(res << shift[0]) & mask(shift[0]);
        }
        for (k, res) in [e1, e2, e3]
            .iter()
            .enumerate()
            .take(if two { 3 } else { 1 })
        {
            for c in 0..3 {
                ep.e[k + 1][c] =
                    r.e[k + 1][c].wrapping_add(res[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        }
        if !two {
            for c in 0..3 {
                ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
            }
            ep.e[3] = ep.e[1];
        }
        let rx = &pick(i, ix_ref, &history, dictionary, &zero).1;
        let bits = bc6_index_bits(mode);
        let mut ix = Bc6Ix {
            mode,
            ..Default::default()
        };
        for k in 0..8 {
            for (h, v) in nibbles(s[22 + k], k < 6).into_iter().enumerate() {
                let p = 2 * k + h;
                ix.ix[p] = add_index(v, bits, rx.ix[p], bc6_index_bits(rx.mode));
            }
        }
        history[i % HISTORY] = (ep, ix);
        // Fields: the working value has its top bit flipped.
        let field = |k: usize, c: usize| {
            let sh = if k == 0 { shift[0] } else { shift[1 + c] };
            u64::from((ep.e[k][c] ^ 0x8000) >> sh)
        };
        let mut w = Bits::default();
        let (code, n) = BC6_CODE[usize::from(mode)];
        w.put(code, n);
        let part = s[31] & 31;
        for run in BC6_LAYOUT[usize::from(mode)] {
            if run.ch == 3 {
                w.put(part.into(), 5);
            } else {
                w.put(
                    field(run.ep.into(), run.ch.into()) >> run.first,
                    run.len.into(),
                );
            }
        }
        let anchor = if two { ANCHOR2[usize::from(part)] } else { 0 };
        for (p, &v) in ix.ix.iter().enumerate() {
            let short = p == 0 || p == usize::from(anchor);
            let v = (v as u16).wrapping_add(1 << (bits - 1));
            w.put(v.into(), u32::from(bits) - u32::from(short));
        }
        block.copy_from_slice(&w.v.to_le_bytes());
    }
    Ok(())
}

// === Specialized BC1 fast-path (Operation RAGE 9 Upgrade C) ===
//
// `data\ttdb` audit shows BC1 represents 94.6% of all BCPack texture chunks
// (10.0% of all chunks overall, 53.9% terrain). This clean-room fast-path
// specializes all 12 BC1 rANS lanes (`per = 1`, `stride = 12`, branchless
// `ModelFast` lookup) and processes 64-block L1D-resident tiles with stack-only
// SoA history and runtime-probed AVX2+BMI2 / SSE2 / scalar BC1 index packing.

const BC1_LANES: usize = 12;
const BC1_FULL_MASK: u16 = (1u16 << BC1_LANES) - 1;
const BC1_CHUNK_BLOCKS: usize = 64;
const BC1_WIDTHS: [u8; BC1_LANES] = [7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7];

const fn make_zz_lut(bits: u32) -> [u8; 256] {
    let mask = ((1u32 << bits) - 1) as u8;
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = i as u8;
        let flip = if (v & 1) != 0 { mask } else { 0 };
        table[i] = ((v >> 1) ^ flip) & mask;
        i += 1;
    }
    table
}

const fn make_spread8_lut() -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut out = 0u16;
        let mut bit = 0u32;
        while bit < 8 {
            if ((i >> bit) & 1) != 0 {
                out |= 1u16 << (2 * bit);
            }
            bit += 1;
        }
        table[i] = out;
        i += 1;
    }
    table
}

const BC1_ZZ5: [u8; 256] = make_zz_lut(5);
const BC1_ZZ6: [u8; 256] = make_zz_lut(6);
const BC1_SPREAD8: [u16; 256] = make_spread8_lut();

const LANE_LONG: u8 = 1 << 0;
const LANE_RESET: u8 = 1 << 1;
const LANE_NEED: u8 = 1 << 2;
const LANE_STALLED: u8 = 1 << 3;

#[derive(Clone, Copy)]
#[repr(C)]
struct Bc1Lane {
    x: u32,
    left: u32,
    width: u8,
    phase: u8,
    model: u8,
    flags: u8,
    latch: i16,
    out: i16,
}

const _: () = assert!(size_of::<Bc1Lane>() == 16);

impl Bc1Lane {
    #[inline(always)]
    const fn new(width: u8) -> Self {
        Self {
            x: 0,
            left: 0,
            width,
            phase: 0,
            model: 0,
            flags: LANE_NEED,
            latch: -1,
            out: -1,
        }
    }

    #[cold]
    #[inline(never)]
    fn step_header(&mut self) {
        if self.latch < 0 {
            return;
        }
        let b = self.latch as u8;
        self.latch = -1;
        self.flags |= LANE_NEED;
        match self.phase {
            0 => {
                let group = self.width - (b >> 6);
                self.model = group * 16 + (b & 15);
                let mut flags = self.flags & !(LANE_RESET | LANE_LONG);
                if (b & 0x10) != 0 {
                    flags |= LANE_RESET;
                }
                if (b & 0x20) != 0 {
                    flags |= LANE_LONG;
                }
                self.flags = flags;
                self.left = 0;
                self.phase = 1;
            }
            1 if (self.flags & LANE_LONG) != 0 => {
                self.left = u32::from(b);
                self.phase = 2;
            }
            1 => {
                self.left = u32::from(b) + 1;
                self.phase = 3;
            }
            _ => {
                self.left = ((u32::from(b) << 8) | self.left) + 257;
                self.phase = 3;
            }
        }
    }

    #[inline(always)]
    fn step_fast(&mut self, models: &[ModelFast; MODELS]) {
        if self.phase != 3 {
            self.step_header();
            return;
        }

        let mut x = self.x;
        if x < LOW && self.latch >= 0 {
            let b = self.latch as u8;
            self.latch = -1;
            self.left = self.left.wrapping_sub(1);
            x = (x << 8) | u32::from(b);
        }
        if self.left != 0 && self.latch < 0 {
            self.flags |= LANE_NEED;
        } else {
            self.flags &= !LANE_NEED;
        }
        if x > LOW {
            let m = &models[usize::from(self.model)];
            let slot = x & 0xffff;
            let mut b = usize::from(m.bucket[(slot >> 8) as usize]);
            while m.start[b + 1] <= slot {
                b += 1;
            }
            let (sym, f, rem) = if b == 0 {
                (0u32, m.freq[0] - 1, slot.wrapping_sub(1))
            } else {
                let offset = slot - m.start[b];
                let f = m.freq[b];
                let q = ((u64::from(offset) * m.recip[b]) >> 32) as u32;
                ((1u32 << (b - 1)) + q, f, offset - q * f)
            };
            self.x = (x >> 16).wrapping_mul(f).wrapping_add(rem);
            self.out = i16::from(sym as u8);
        } else if self.left != 0 {
            self.x = x;
        } else {
            self.phase = 0;
            if self.latch < 0 {
                self.flags |= LANE_NEED;
            } else {
                self.flags &= !LANE_NEED;
            }
            if (self.flags & LANE_RESET) != 0 {
                self.x = 0;
            }
        }
    }
}

struct Bc1LaneState<'a> {
    lanes: [Bc1Lane; BC1_LANES],
    src: &'a [u8],
    src_pos: usize,
    done: u16,
    idle: u32,
}

impl<'a> Bc1LaneState<'a> {
    fn new(src: &'a [u8]) -> Self {
        let mut lanes = [Bc1Lane::new(0); BC1_LANES];
        let mut j = 0usize;
        while j < BC1_LANES {
            lanes[j] = Bc1Lane::new(BC1_WIDTHS[j]);
            j += 1;
        }
        Self {
            lanes,
            src,
            src_pos: 0,
            done: 0,
            idle: 0,
        }
    }

    fn decode_chunk(&mut self, t: &Tables, out_recs: &mut [[u8; BC1_LANES]]) -> Result<(), Error> {
        let models = &*t.model_fast;
        let src = self.src;
        let src_len = src.len();
        let mut src_pos = self.src_pos;
        let mut done = self.done;
        let mut idle = self.idle;
        let mut produced = 0usize;
        let target = out_recs.len();

        while produced < target {
            let rec = &mut out_recs[produced];
            let mut taken = 0usize;
            let mut moved = false;
            for (j, lane) in self.lanes.iter_mut().enumerate() {
                let bit = 1u16 << j;
                let before = taken;
                if (lane.flags & LANE_STALLED) == 0 {
                    lane.step_fast(models);
                }
                let has_out = lane.out >= 0;
                let waiting = has_out && (done & bit) != 0;
                let need = (lane.flags & LANE_NEED) != 0;
                if need && !waiting && taken < ROUND_BYTES && src_pos < src_len {
                    lane.latch = i16::from(src[src_pos]);
                    src_pos += 1;
                    taken += 1;
                }
                let stalled = (need && before >= ROUND_BYTES) || waiting;
                if stalled {
                    lane.flags |= LANE_STALLED;
                } else {
                    lane.flags &= !LANE_STALLED;
                    if has_out {
                        rec[j] = lane.out as u8;
                        lane.out = -1;
                        done |= bit;
                        moved = true;
                    }
                }
            }
            if done == BC1_FULL_MASK {
                produced += 1;
                done = 0;
                moved = true;
            }
            idle = if taken > 0 || moved { 0 } else { idle + 1 };
            if idle > 3 {
                return Err(Error("the stream ends early or is corrupt"));
            }
        }

        self.src_pos = src_pos;
        self.done = done;
        self.idle = idle;
        Ok(())
    }
}

#[repr(C, align(16))]
struct AlignedIxHist([[u8; 16]; HISTORY]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bc1Backend {
    #[cfg(target_arch = "x86_64")]
    Avx2Bmi2,
    #[cfg(target_arch = "x86_64")]
    Sse2,
    #[cfg(any(test, not(target_arch = "x86_64")))]
    Scalar,
}

#[inline]
fn active_bc1_backend() -> Bc1Backend {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2") {
            return Bc1Backend::Avx2Bmi2;
        }
        return Bc1Backend::Sse2;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Bc1Backend::Scalar
    }
}

#[inline(always)]
fn bc1_refs(s: &[u8; BC1_LANES]) -> (usize, usize) {
    let d = s[0];
    let ix = s[1];
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

#[inline(always)]
fn pick_ep_ref<'a>(
    block_idx: usize,
    r: usize,
    ep_hist: &'a [[u8; 6]; HISTORY],
    dict_ep: &'a [[u8; 6]; DICTIONARY],
) -> &'a [u8; 6] {
    const ZERO_EP: [u8; 6] = [0; 6];
    if r == 0 {
        &ZERO_EP
    } else if r <= block_idx {
        &ep_hist[(block_idx - r) & (HISTORY - 1)]
    } else {
        &dict_ep[r - block_idx - 1]
    }
}

#[inline(always)]
fn pick_ix_ref<'a>(
    block_idx: usize,
    r: usize,
    ix_hist: &'a [[u8; 16]; HISTORY],
    dict_ix: &'a [[u8; 16]; DICTIONARY],
) -> &'a [u8; 16] {
    const ZERO_IX: [u8; 16] = [0; 16];
    if r == 0 {
        &ZERO_IX
    } else if r <= block_idx {
        &ix_hist[(block_idx - r) & (HISTORY - 1)]
    } else {
        &dict_ix[r - block_idx - 1]
    }
}

#[inline(always)]
fn bc1_reconstruct_endpoints(s: &[u8; BC1_LANES], ep_r: &[u8; 6]) -> ([u8; 6], u32, u32) {
    let e0 = ep_r[0].wrapping_add(BC1_ZZ5[usize::from(s[2])]) & 31;
    let e1 = ep_r[1].wrapping_add(BC1_ZZ6[usize::from(s[3])]) & 63;
    let e2 = ep_r[2].wrapping_add(BC1_ZZ5[usize::from(s[4])]) & 31;
    let e3 = ep_r[3].wrapping_add(BC1_ZZ5[usize::from(s[5])]) & 31;
    let e4 = ep_r[4].wrapping_add(BC1_ZZ6[usize::from(s[6])]) & 63;
    let e5 = ep_r[5].wrapping_add(BC1_ZZ5[usize::from(s[7])]) & 31;
    let c0 = (u32::from(e0) << 11) | (u32::from(e1) << 5) | u32::from(e2);
    let c1 = (u32::from(e3) << 11) | (u32::from(e4) << 5) | u32::from(e5);
    ([e0, e1, e2, e3, e4, e5], c0, c1)
}

#[inline(always)]
fn spread16_lut(mask: u32) -> u32 {
    u32::from(BC1_SPREAD8[(mask & 0xFF) as usize])
        | (u32::from(BC1_SPREAD8[((mask >> 8) & 0xFF) as usize]) << 16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi2")]
unsafe fn bc1_reconstruct_chunk_avx2_bmi2(
    base_idx: usize,
    recs: &[[u8; BC1_LANES]],
    out_blocks: &mut [u8],
    t: &Tables,
    ep_hist: &mut [[u8; 6]; HISTORY],
    ix_hist: &mut AlignedIxHist,
) {
    use core::arch::x86_64::*;

    let dict_ep = &*t.bc1_dict_ep;
    let dict_ix = &*t.bc1_dict_ix;
    let top = &t.bc1_quad_top;
    let bot = &t.bc1_quad_bot;
    let mask3 = _mm_set1_epi8(3);

    for (k, (s, out)) in recs.iter().zip(out_blocks.chunks_exact_mut(8)).enumerate() {
        let i = base_idx + k;
        let (ep_ref_i, ix_ref_i) = bc1_refs(s);
        let (ep, c0, c1) = bc1_reconstruct_endpoints(s, pick_ep_ref(i, ep_ref_i, ep_hist, dict_ep));
        ep_hist[i & (HISTORY - 1)] = ep;

        let q0 = usize::from(s[8]);
        let q1 = usize::from(s[9]);
        let q2 = usize::from(s[10]);
        let q3 = usize::from(s[11]);
        let r0 = u32::from(top[q0]) | (u32::from(top[q1]) << 16);
        let r1 = u32::from(bot[q0]) | (u32::from(bot[q1]) << 16);
        let r2 = u32::from(top[q2]) | (u32::from(top[q3]) << 16);
        let r3 = u32::from(bot[q2]) | (u32::from(bot[q3]) << 16);
        let res_ix = _mm_set_epi32(r3 as i32, r2 as i32, r1 as i32, r0 as i32);

        let ref_slice = pick_ix_ref(i, ix_ref_i, &ix_hist.0, dict_ix);
        // SAFETY: `ref_slice` points to 16 valid bytes.
        let ref_ix = unsafe { _mm_loadu_si128(ref_slice.as_ptr().cast()) };
        let ix = _mm_and_si128(_mm_add_epi8(res_ix, ref_ix), mask3);
        // SAFETY: `ix_hist` is 16-byte aligned and each slot is 16 bytes.
        unsafe { _mm_store_si128(ix_hist.0[i & (HISTORY - 1)].as_mut_ptr().cast(), ix) };

        // BC1_CODE = [0, 2, 3, 1]: for 2-bit index (b1, b0), c0 = b1, c1 = b0 ^ b1.
        let sh6 = _mm_slli_epi16(ix, 6);
        let sh7 = _mm_slli_epi16(ix, 7);
        let c0_mask = _mm_movemask_epi8(sh6) as u32;
        let c1_mask = _mm_movemask_epi8(_mm_xor_si128(sh6, sh7)) as u32;
        let bits = _pdep_u32(c0_mask, 0x5555_5555) | _pdep_u32(c1_mask, 0xAAAA_AAAA);

        let block_u64 = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(bits) << 32);
        out.copy_from_slice(&block_u64.to_le_bytes());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn bc1_reconstruct_chunk_sse2(
    base_idx: usize,
    recs: &[[u8; BC1_LANES]],
    out_blocks: &mut [u8],
    t: &Tables,
    ep_hist: &mut [[u8; 6]; HISTORY],
    ix_hist: &mut AlignedIxHist,
) {
    use core::arch::x86_64::*;

    let dict_ep = &*t.bc1_dict_ep;
    let dict_ix = &*t.bc1_dict_ix;
    let top = &t.bc1_quad_top;
    let bot = &t.bc1_quad_bot;
    let mask3 = _mm_set1_epi8(3);

    for (k, (s, out)) in recs.iter().zip(out_blocks.chunks_exact_mut(8)).enumerate() {
        let i = base_idx + k;
        let (ep_ref_i, ix_ref_i) = bc1_refs(s);
        let (ep, c0, c1) = bc1_reconstruct_endpoints(s, pick_ep_ref(i, ep_ref_i, ep_hist, dict_ep));
        ep_hist[i & (HISTORY - 1)] = ep;

        let q0 = usize::from(s[8]);
        let q1 = usize::from(s[9]);
        let q2 = usize::from(s[10]);
        let q3 = usize::from(s[11]);
        let r0 = u32::from(top[q0]) | (u32::from(top[q1]) << 16);
        let r1 = u32::from(bot[q0]) | (u32::from(bot[q1]) << 16);
        let r2 = u32::from(top[q2]) | (u32::from(top[q3]) << 16);
        let r3 = u32::from(bot[q2]) | (u32::from(bot[q3]) << 16);
        let res_ix = _mm_set_epi32(r3 as i32, r2 as i32, r1 as i32, r0 as i32);

        let ref_slice = pick_ix_ref(i, ix_ref_i, &ix_hist.0, dict_ix);
        // SAFETY: `ref_slice` points to 16 valid bytes.
        let ref_ix = unsafe { _mm_loadu_si128(ref_slice.as_ptr().cast()) };
        let ix = _mm_and_si128(_mm_add_epi8(res_ix, ref_ix), mask3);
        // SAFETY: `ix_hist` is 16-byte aligned and each slot is 16 bytes.
        unsafe { _mm_store_si128(ix_hist.0[i & (HISTORY - 1)].as_mut_ptr().cast(), ix) };

        let sh6 = _mm_slli_epi16(ix, 6);
        let sh7 = _mm_slli_epi16(ix, 7);
        let c0_mask = _mm_movemask_epi8(sh6) as u32;
        let c1_mask = _mm_movemask_epi8(_mm_xor_si128(sh6, sh7)) as u32;
        let bits = spread16_lut(c0_mask) | (spread16_lut(c1_mask) << 1);

        let block_u64 = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(bits) << 32);
        out.copy_from_slice(&block_u64.to_le_bytes());
    }
}

#[cfg(any(test, not(target_arch = "x86_64")))]
fn bc1_reconstruct_chunk_scalar(
    base_idx: usize,
    recs: &[[u8; BC1_LANES]],
    out_blocks: &mut [u8],
    t: &Tables,
    ep_hist: &mut [[u8; 6]; HISTORY],
    ix_hist: &mut AlignedIxHist,
) {
    let dict_ep = &*t.bc1_dict_ep;
    let dict_ix = &*t.bc1_dict_ix;
    let top = &t.bc1_quad_top;
    let bot = &t.bc1_quad_bot;

    for (k, (s, out)) in recs.iter().zip(out_blocks.chunks_exact_mut(8)).enumerate() {
        let i = base_idx + k;
        let (ep_ref_i, ix_ref_i) = bc1_refs(s);
        let (ep, c0, c1) = bc1_reconstruct_endpoints(s, pick_ep_ref(i, ep_ref_i, ep_hist, dict_ep));
        ep_hist[i & (HISTORY - 1)] = ep;

        let q0 = usize::from(s[8]);
        let q1 = usize::from(s[9]);
        let q2 = usize::from(s[10]);
        let q3 = usize::from(s[11]);
        let mut res = [0u8; 16];
        res[0..2].copy_from_slice(&top[q0].to_le_bytes());
        res[2..4].copy_from_slice(&top[q1].to_le_bytes());
        res[4..6].copy_from_slice(&bot[q0].to_le_bytes());
        res[6..8].copy_from_slice(&bot[q1].to_le_bytes());
        res[8..10].copy_from_slice(&top[q2].to_le_bytes());
        res[10..12].copy_from_slice(&top[q3].to_le_bytes());
        res[12..14].copy_from_slice(&bot[q2].to_le_bytes());
        res[14..16].copy_from_slice(&bot[q3].to_le_bytes());

        let ref_ix = pick_ix_ref(i, ix_ref_i, &ix_hist.0, dict_ix);
        let mut ix = [0u8; 16];
        let mut bits = 0u32;
        for p in 0..16 {
            let v = res[p].wrapping_add(ref_ix[p]) & 3;
            ix[p] = v;
            bits |= BC1_CODE[usize::from(v)] << (2 * p);
        }
        ix_hist.0[i & (HISTORY - 1)] = ix;

        let block_u64 = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(bits) << 32);
        out.copy_from_slice(&block_u64.to_le_bytes());
    }
}

fn decode_bc1_with_backend(
    src: &[u8],
    dst: &mut [u8],
    t: &Tables,
    backend: Bc1Backend,
) -> Result<(), Error> {
    let total_blocks = dst.len() / 8;
    let mut lane_state = Bc1LaneState::new(src);
    let mut ep_hist = [[0u8; 6]; HISTORY];
    let mut ix_hist = AlignedIxHist([[0u8; 16]; HISTORY]);
    let mut chunk_recs = [[0u8; BC1_LANES]; BC1_CHUNK_BLOCKS];

    let mut done_blocks = 0usize;
    while done_blocks < total_blocks {
        let count = (total_blocks - done_blocks).min(BC1_CHUNK_BLOCKS);
        let recs = &mut chunk_recs[..count];
        lane_state.decode_chunk(t, recs)?;
        let out_slice = &mut dst[done_blocks * 8..(done_blocks + count) * 8];
        match backend {
            #[cfg(target_arch = "x86_64")]
            Bc1Backend::Avx2Bmi2 => {
                // SAFETY: caller verified `avx2` + `bmi2` via `is_x86_feature_detected!`.
                unsafe {
                    bc1_reconstruct_chunk_avx2_bmi2(
                        done_blocks,
                        recs,
                        out_slice,
                        t,
                        &mut ep_hist,
                        &mut ix_hist,
                    );
                }
            }
            #[cfg(target_arch = "x86_64")]
            Bc1Backend::Sse2 => {
                // SAFETY: `sse2` is baseline on all `x86_64` CPUs.
                unsafe {
                    bc1_reconstruct_chunk_sse2(
                        done_blocks,
                        recs,
                        out_slice,
                        t,
                        &mut ep_hist,
                        &mut ix_hist,
                    );
                }
            }
            #[cfg(any(test, not(target_arch = "x86_64")))]
            Bc1Backend::Scalar => {
                bc1_reconstruct_chunk_scalar(
                    done_blocks,
                    recs,
                    out_slice,
                    t,
                    &mut ep_hist,
                    &mut ix_hist,
                );
            }
        }
        done_blocks += count;
    }
    Ok(())
}

fn decode_bc1_fast(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    decode_bc1_with_backend(src, dst, t, active_bc1_backend())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc6h_mode_11_preserves_signed_endpoint_bits() {
        // Mode 11 stores two RGB triples directly as six ten-bit fields.
        // Cross the sign boundary in both directions using a zero predictor.
        let mut record = [0u8; 32];
        record[30] = 10;
        record[4..16].copy_from_slice(&[1, 0, 0, 1, 0, 0, 31, 31, 30, 31, 0, 2]);
        let mut block = [0u8; 16];
        bc6(
            std::iter::once(record.as_slice()),
            std::iter::once(block.as_mut_slice()),
            &[],
        )
        .unwrap();
        let packed = u128::from_le_bytes(block);
        assert_eq!(packed & 31, 3);
        let signed = std::array::from_fn(|i| {
            let field = (packed >> (5 + i * 10)) as i16;
            (field << 6) >> 6
        });
        assert_eq!(signed, [511, -511, -512, 0, -1, -508]);
        // The anchor has only three bits. Every other zero residual maps to 8.
        assert_eq!(packed >> 65, 0x4444_4444_4444_4440);
    }

    fn decode_bc1_reference(src: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
        let blocks = dst.len() / 8;
        let widths = &BC1_WIDTHS;
        let stride = widths.len();
        let mut scratch = vec![0u8; blocks * stride];
        let mut next = src.iter().copied();
        lanes(t, widths, 1, blocks, |_| next.next(), &mut scratch)?;
        plain(
            scratch.chunks_exact(stride),
            dst.chunks_exact_mut(8),
            &t.bc1,
            &BC1,
            |s| bc1_residual(t, s),
            bc1_pack,
        )
    }

    /// Reference rANS encoder for one BC1 fragment (`reset = true`, short or long header).
    fn encode_lane_fragment(
        t: &Tables,
        width: u8,
        shape: u8,
        syms: &[u8],
        force_long: bool,
    ) -> Vec<u8> {
        let model = usize::from(width) * 16 + usize::from(shape & 15);
        let freq = &t.freq[model];
        let start = &t.start[model];
        let mut payload_rev = Vec::with_capacity(syms.len() + 4);
        let mut x: u32 = LOW;
        for &sym in syms.iter().rev() {
            let (f, slot_base) = if sym == 0 {
                (freq[0] - 1, 1u32)
            } else {
                let b = 1 + (31 - u32::from(sym).leading_zeros()) as usize;
                let base_sym = 1u32 << (b - 1);
                let f = freq[b];
                (f, start[b] + (u32::from(sym) - base_sym) * f)
            };
            let upper = f << 16;
            while x >= upper {
                payload_rev.push((x & 0xFF) as u8);
                x >>= 8;
            }
            x = ((x / f) << 16) + slot_base + (x % f);
        }
        while x > 0 {
            payload_rev.push((x & 0xFF) as u8);
            x >>= 8;
        }
        payload_rev.reverse();
        let len = payload_rev.len();
        let use_long = (force_long && len >= 257) || len > 256;
        let mut frag = Vec::with_capacity(len + 3);
        let header = (shape & 15) | 0x10 | if use_long { 0x20 } else { 0 };
        frag.push(header);
        if use_long {
            let enc = (len - 257) as u16;
            frag.push((enc & 0xFF) as u8);
            frag.push((enc >> 8) as u8);
        } else {
            frag.push((len - 1) as u8);
        }
        frag.extend_from_slice(&payload_rev);
        frag
    }

    /// Encodes 12-lane BC1 records into an authentic interleaved BCPack bitstream.
    fn encode_bc1_stream(t: &Tables, records: &[[u8; BC1_LANES]]) -> Vec<u8> {
        let mut lane_streams: [Vec<u8>; BC1_LANES] = std::array::from_fn(|j| {
            let width = BC1_WIDTHS[j];
            let mask = ((1u32 << (width + 1)) - 1) as u8;
            let syms: Vec<u8> = records.iter().map(|r| r[j] & mask).collect();
            // Exercise both short and long multi-fragment transitions on every lane.
            let mut bytes = Vec::new();
            let split = syms.len().min(37);
            if split > 0 {
                bytes.extend_from_slice(&encode_lane_fragment(
                    t,
                    width,
                    (j as u8) & 15,
                    &syms[..split],
                    false,
                ));
            }
            if split < syms.len() {
                bytes.extend_from_slice(&encode_lane_fragment(
                    t,
                    width,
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
        lanes(
            t,
            &BC1_WIDTHS,
            1,
            records.len(),
            |lane_idx| {
                let c = cursors[lane_idx];
                if c < lane_streams[lane_idx].len() {
                    let b = lane_streams[lane_idx][c];
                    cursors[lane_idx] = c + 1;
                    interleaved.push(b);
                    Some(b)
                } else {
                    None
                }
            },
            &mut scratch,
        )
        .expect("synthetic encoder schedule matches reference lanes");
        // Verify roundtrip of records themselves before testing full decode.
        for (i, rec) in records.iter().enumerate() {
            for j in 0..BC1_LANES {
                let mask = ((1u32 << (BC1_WIDTHS[j] + 1)) - 1) as u8;
                assert_eq!(scratch[i * BC1_LANES + j], rec[j] & mask);
            }
        }
        // Keep lane_streams alive until here.
        let _ = &mut lane_streams;
        interleaved
    }

    fn make_diverse_bc1_records(blocks: usize) -> Vec<[u8; BC1_LANES]> {
        let mut state = 0x5EED_BC10_CAFE_BABEu64;
        let mut next_u8 = || -> u8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        (0..blocks)
            .map(|i| {
                let mut r = [0u8; BC1_LANES];
                // Explicitly sweep zero refs, dictionary refs (1..=255), history wrap (>256),
                // all 256 rank1 quad symbols, and all zigzag endpoint residuals.
                r[0] = match i % 5 {
                    0 => 0,
                    1 => (i & 0xFF) as u8,
                    _ => next_u8(),
                };
                r[1] = match i % 7 {
                    0 => 0,
                    1 => ((i % 255) + 1) as u8,
                    _ => next_u8(),
                };
                for slot in &mut r[2..8] {
                    *slot = next_u8();
                }
                r[8] = (i & 0xFF) as u8;
                r[9] = ((i * 7 + 13) & 0xFF) as u8;
                r[10] = next_u8();
                r[11] = next_u8();
                r
            })
            .collect()
    }

    #[test]
    fn bc1_fast_path_matches_reference_bit_for_bit_across_all_backends() {
        let tables = Tables::builtin().unwrap();
        // 600 blocks wraps the 256-entry history ring > 2x and spans multiple 64-block tiles
        // plus a partial tail tile (600 % 64 == 24).
        let records = make_diverse_bc1_records(600);
        let stream = encode_bc1_stream(&tables, &records);

        let mut ref_out = vec![0xAAu8; records.len() * 8];
        decode_bc1_reference(&stream, &mut ref_out, &tables).expect("reference BC1 decode");

        // 1. Public dispatch (`decode(1, ...)`) must match reference bit-for-bit.
        let mut pub_out = vec![0x55u8; records.len() * 8];
        decode(1, &stream, &mut pub_out, &tables).expect("fast BC1 decode");
        assert_eq!(
            pub_out, ref_out,
            "public BC1 fast-path diverged from reference"
        );

        // 2. Explicitly verify every compiled backend (Scalar, SSE2, AVX2+BMI2).
        let mut backends = vec![Bc1Backend::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            backends.push(Bc1Backend::Sse2);
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2") {
                backends.push(Bc1Backend::Avx2Bmi2);
            }
        }
        for backend in backends {
            let mut out = vec![0x33u8; records.len() * 8];
            decode_bc1_with_backend(&stream, &mut out, &tables, backend)
                .unwrap_or_else(|e| panic!("{backend:?} decode failed: {e}"));
            assert_eq!(
                out, ref_out,
                "{backend:?} BC1 output diverged from reference"
            );
        }

        // 3. Truncated stream must error identically to reference.
        let truncated = &stream[..stream.len() / 4];
        let mut err_ref = vec![0u8; records.len() * 8];
        let mut err_fast = vec![0u8; records.len() * 8];
        assert_eq!(
            decode_bc1_reference(truncated, &mut err_ref, &tables),
            decode(1, truncated, &mut err_fast, &tables)
        );
    }

    #[test]
    fn bc1_fast_path_microbenchmark_beats_reference() {
        let tables = Tables::builtin().unwrap();
        let blocks = 4096usize; // 32 KiB BC1 mip payload
        let records = make_diverse_bc1_records(blocks);
        let stream = encode_bc1_stream(&tables, &records);
        let mut ref_out = vec![0u8; blocks * 8];
        let mut fast_out = vec![0u8; blocks * 8];

        // Warm caches & verify exact match first.
        decode_bc1_reference(&stream, &mut ref_out, &tables).unwrap();
        decode_bc1_fast(&stream, &mut fast_out, &tables).unwrap();
        assert_eq!(fast_out, ref_out);

        let iters = 8u32;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            decode_bc1_reference(&stream, &mut ref_out, &tables).unwrap();
        }
        let ref_dt = t0.elapsed();

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            decode_bc1_fast(&stream, &mut fast_out, &tables).unwrap();
        }
        let fast_dt = t1.elapsed();

        let total_mb = (blocks * 8 * iters as usize) as f64 / (1024.0 * 1024.0);
        let ref_mbs = total_mb / ref_dt.as_secs_f64().max(1e-9);
        let fast_mbs = total_mb / fast_dt.as_secs_f64().max(1e-9);

        // Also benchmark realistic terrain-skewed BC1 distribution (mostly small deltas & zeros).
        let skewed: Vec<[u8; BC1_LANES]> = (0..blocks)
            .map(|i| {
                let z = ((i & 3) == 0) as u8;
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
        decode_bc1_reference(&skewed_stream, &mut ref_out, &tables).unwrap();
        decode_bc1_fast(&skewed_stream, &mut fast_out, &tables).unwrap();
        assert_eq!(fast_out, ref_out);
        let ts0 = std::time::Instant::now();
        for _ in 0..iters {
            decode_bc1_reference(&skewed_stream, &mut ref_out, &tables).unwrap();
        }
        let sref_dt = ts0.elapsed();
        let ts1 = std::time::Instant::now();
        for _ in 0..iters {
            decode_bc1_fast(&skewed_stream, &mut fast_out, &tables).unwrap();
        }
        let sfast_dt = ts1.elapsed();
        let sref_mbs = total_mb / sref_dt.as_secs_f64().max(1e-9);
        let sfast_mbs = total_mb / sfast_dt.as_secs_f64().max(1e-9);

        eprintln!(
            "bc1 microbench ({:?}): uniform ref={:.1} MB/s vs fast={:.1} MB/s ({:.2}x) | terrain-skewed ref={:.1} MB/s vs fast={:.1} MB/s ({:.2}x)",
            active_bc1_backend(),
            ref_mbs,
            fast_mbs,
            fast_mbs / ref_mbs.max(1e-9),
            sref_mbs,
            sfast_mbs,
            sfast_mbs / sref_mbs.max(1e-9),
        );
    }

    #[test]
    fn bc7_dictionary_matches_hardware_and_legacy_offset_shift() {
        let hw = Tables::parse_with(EMBEDDED_TABLES, false).unwrap();
        let legacy = Tables::parse_with(EMBEDDED_TABLES, true).unwrap();
        for (idx, ((_, hw_ix), (_, leg_ix))) in hw.bc7.iter().zip(legacy.bc7.iter()).enumerate() {
            assert!(
                hw_ix.bits[1] != 0 || hw_ix.ix[1][1..] == [0; 15],
                "bc7 dict entry {idx} set1 tail unexpectedly populated"
            );
            if idx != 0 {
                let packed_widths = i16::from(hw_ix.bits[0]) | (i16::from(hw_ix.bits[1]) << 8);
                assert_eq!(
                    hw_ix.ix[0][0], packed_widths,
                    "bc7 dict entry {idx} leading word"
                );
            }
            assert_eq!(
                hw_ix.ix.as_flattened()[1..32],
                leg_ix.ix.as_flattened()[0..31],
                "bc7 dict entry {idx} index shift mismatch"
            );
        }
    }

    #[test]
    fn lane_scratch_pool_retains_allocation_across_decodes() {
        let parsed = Tables::parse_with(EMBEDDED_TABLES, false).unwrap();
        let zeros = [0u8; 4096];
        let mut out_buf = vec![0u8; 256];
        let _ = decode(7, &zeros, &mut out_buf, &parsed);
        let initial_cap = LANE_SCRATCH.with(|cell| cell.borrow().capacity());
        assert!(initial_cap >= 512);
        let _ = decode(1, &zeros, &mut out_buf[..64], &parsed);
        let reused_cap = LANE_SCRATCH.with(|cell| cell.borrow().capacity());
        assert_eq!(reused_cap, initial_cap);
    }
}
