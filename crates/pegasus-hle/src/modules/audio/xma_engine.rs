//! SHAPE context allocation, overlap-carry vault, lock-split XMA2 register protocol,
//! and real-time background XMA2 voice decoder thread.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, Ordering as MemOrder};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard};
use std::time::{Duration, Instant};

use pegasus_formats::xma;

use super::arena::{arena_alloc, arena_free, device_slice_mut};
use super::{E_INVALIDARG, HR_E_FAIL, HR_E_OUTOFMEMORY, HRESULT, S_OK, acquire_unpoisoned};

// ---------------------------------------------------------------------------
// SHAPE Context Array Allocation
// ---------------------------------------------------------------------------

/// Packed descriptor for SHAPE hardware context allocations (`ACP_HAL_SHAPE_CONTEXTS`).
#[repr(C, packed)]
pub struct ShapeContexts {
    pub(super) counts: [u32; 6],
    pub(super) arrays: [*mut c_void; 6],
    pub(super) apu: [u32; 6],
}

/// Byte stride per SHAPE context category: SRC, EQ/Comp, Filter/Vol, DMA, XMA, PCM.
const SHAPE_STRIDES: [usize; 6] = [32, 256, 256, 16, 64, 256];
pub(super) const SHAPE_XMA_SLOT: usize = 4;

static SHAPE_ARRAYS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

pub extern "system" fn AcpHalAllocateShapeContexts(contexts: *mut ShapeContexts) -> HRESULT {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut held = acquire_unpoisoned(&SHAPE_ARRAYS);
    if held.is_some() {
        return HR_E_FAIL;
    }
    // SAFETY: packed struct field read via unaligned pointer.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    let mut host_ptrs: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut dev_addrs = [0u32; 6];

    for kind in 0..6 {
        let count = counts[kind] as usize;
        if count == 0 {
            continue;
        }
        let bytes = count.saturating_mul(SHAPE_STRIDES[kind]);
        match arena_alloc(bytes, 256, false) {
            Ok((ptr, dev)) => {
                host_ptrs[kind] = ptr.cast();
                dev_addrs[kind] = dev;
            }
            Err(err) => {
                for &p in &host_ptrs {
                    if !p.is_null() {
                        arena_free(p.cast());
                    }
                }
                drop(held);
                err.log_warning();
                return HR_E_OUTOFMEMORY;
            }
        }
    }

    // SAFETY: write back packed arrays and device addresses unaligned.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(host_ptrs);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(dev_addrs);
    }
    *held = Some(host_ptrs.map(|p| p as usize));

    let mut engine = XMA_ENGINE.write().unwrap_or_else(|e| e.into_inner());
    engine.base_addr = host_ptrs[SHAPE_XMA_SLOT] as usize;
    engine.slots = (0..counts[SHAPE_XMA_SLOT])
        .map(|_| XmaSlot::default())
        .collect();
    S_OK
}

pub extern "system" fn AcpHalReleaseShapeContexts() -> HRESULT {
    let Some(ptrs) = acquire_unpoisoned(&SHAPE_ARRAYS).take() else {
        return HR_E_FAIL;
    };
    *XMA_ENGINE.write().unwrap_or_else(|e| e.into_inner()) = XmaEngine::EMPTY;
    reset_carry_vault();
    for addr in ptrs {
        if addr != 0 {
            arena_free(addr as *mut u8);
        }
    }
    S_OK
}

// ---------------------------------------------------------------------------
// Chained XMA Context Overlap-Carry Vault
// ---------------------------------------------------------------------------

pub(super) const OVERLAP_TAG: [u8; 4] = *b"PGXO";
pub(super) const OVERLAP_TOKEN_BYTES: usize = 16;
pub(super) const MAX_CARRY_ENTRIES: usize = 1024;

pub(super) struct CarryVault {
    next_token: u64,
    pub(super) stored: BTreeMap<u64, xma::Carry>,
}

pub(super) static CARRY_VAULT: Mutex<CarryVault> = Mutex::new(CarryVault {
    next_token: 1,
    stored: BTreeMap::new(),
});

pub(super) fn reset_carry_vault() {
    acquire_unpoisoned(&CARRY_VAULT).stored.clear();
}

fn decode_carry_token(buf: &[u8], expected_ch: usize) -> Option<u64> {
    if buf.len() < OVERLAP_TOKEN_BYTES {
        return None;
    }
    if buf[..4] != OVERLAP_TAG || usize::from(buf[4]) != expected_ch {
        return None;
    }
    let id_arr: [u8; 8] = buf[8..16].try_into().ok()?;
    Some(u64::from_le_bytes(id_arr))
}

pub(super) fn stash_overlap_state(regs: RegSnapshot, decoder: &xma::Decoder) -> bool {
    let ovl_addr = regs.overlap_addr();
    if ovl_addr == 0 {
        return false;
    }
    let Some(slot_bytes) = device_slice_mut(ovl_addr, OVERLAP_TOKEN_BYTES) else {
        return false;
    };
    let ch = decoder.channels();
    let mut vault = acquire_unpoisoned(&CARRY_VAULT);
    if let Some(old_id) = decode_carry_token(slot_bytes, ch) {
        vault.stored.remove(&old_id);
    }
    let token_id = vault.next_token;
    vault.next_token = vault.next_token.wrapping_add(1).max(1);
    vault.stored.insert(token_id, decoder.carry());
    while vault.stored.len() > MAX_CARRY_ENTRIES {
        vault.stored.pop_first();
    }
    slot_bytes[..4].copy_from_slice(&OVERLAP_TAG);
    slot_bytes[4] = ch as u8;
    slot_bytes[5..8].fill(0);
    slot_bytes[8..16].copy_from_slice(&token_id.to_le_bytes());
    true
}

pub(super) fn claim_overlap_state(
    regs: RegSnapshot,
    channels: usize,
    rate_hz: u32,
) -> Option<xma::Decoder> {
    let ovl_addr = regs.overlap_addr();
    if ovl_addr == 0 {
        return None;
    }
    let slot_bytes = device_slice_mut(ovl_addr, OVERLAP_TOKEN_BYTES)?;
    let token_id = decode_carry_token(slot_bytes, channels)?;
    slot_bytes[..4].fill(0);
    let carry = acquire_unpoisoned(&CARRY_VAULT).stored.remove(&token_id)?;
    let mut dec = xma::Decoder::new(channels, rate_hz);
    dec.resume(&carry).then_some(dec)
}

// ---------------------------------------------------------------------------
// XMA2 Hardware Context Register Map & Lock-Split Concurrency
// ---------------------------------------------------------------------------

pub(super) const CMD_ENABLE_XMA: u32 = 5;
const CMD_ENABLE_XMAS: u32 = 6;
pub(super) const CMD_DISABLE_XMA: u32 = 7;
const CMD_DISABLE_XMAS: u32 = 8;
pub(super) const CMD_ADVANCE_XMA_READ: u32 = 18;

pub(super) const RING_BLOCK_BYTES: usize = 256;
pub(super) const RING_BLOCK_SAMPLES: usize = RING_BLOCK_BYTES / 2;
pub(super) const XMA_ERR_INPUT_INVALID: u32 = 4;

const SLOT_IDLE: u8 = 0;
pub(super) const SLOT_ACTIVE: u8 = 1;
const SLOT_STARVED: u8 = 2;

#[derive(Clone, Copy)]
pub(super) struct HwContextPtr(pub(super) *mut u32);

impl HwContextPtr {
    #[inline]
    pub(super) fn load_word(self, idx: usize) -> u32 {
        // SAFETY: points to a live 16-word SHAPE XMA context shared with the title.
        unsafe { self.0.add(idx).read_volatile() }
    }

    #[inline]
    pub(super) fn store_word(self, idx: usize, val: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(idx).write_volatile(val) }
    }

    #[inline]
    pub(super) fn load_bits(self, idx: usize, shift: u32, width: u32) -> u32 {
        (self.load_word(idx) >> shift) & ((1u32 << width) - 1)
    }

    #[inline]
    pub(super) fn merge_bits(self, idx: usize, shift: u32, width: u32, val: u32) {
        let mask = ((1u32 << width) - 1) << shift;
        let cur = self.load_word(idx);
        self.store_word(idx, (cur & !mask) | ((val << shift) & mask));
    }

    pub(super) fn snapshot_under_lock(self, _guard: &MutexGuard<'_, MixerStats>) -> RegSnapshot {
        RegSnapshot(std::array::from_fn(|w| self.load_word(w)))
    }
}

#[derive(Clone, Copy)]
pub(super) struct RegSnapshot(pub(super) [u32; 16]);

impl RegSnapshot {
    #[inline]
    pub(super) fn word(&self, idx: usize) -> u32 {
        self.0[idx]
    }

    #[inline]
    pub(super) fn bits(&self, idx: usize, shift: u32, width: u32) -> u32 {
        (self.0[idx] >> shift) & ((1u32 << width) - 1)
    }

    #[inline]
    fn set_local_bits(&mut self, idx: usize, shift: u32, width: u32, val: u32) {
        let mask = ((1u32 << width) - 1) << shift;
        self.0[idx] = (self.0[idx] & !mask) | ((val << shift) & mask);
    }

    #[inline]
    pub(super) fn input_packets(&self, buf_idx: u32) -> u32 {
        if buf_idx == 0 {
            self.bits(0, 0, 12)
        } else {
            self.bits(1, 0, 12)
        }
    }

    #[inline]
    fn input_addr(&self, buf_idx: u32) -> u32 {
        if buf_idx == 0 {
            self.word(5)
        } else {
            self.word(6)
        }
    }

    #[inline]
    fn loop_count(&self) -> u32 {
        self.bits(0, 12, 8)
    }

    #[inline]
    pub(super) fn valid_input_mask(&self) -> u32 {
        self.bits(0, 20, 2)
    }

    #[inline]
    fn ring_blocks(&self) -> u32 {
        self.bits(0, 22, 5)
    }

    #[inline]
    pub(super) fn write_block(&self) -> u32 {
        self.bits(0, 27, 5)
    }

    #[inline]
    pub(super) fn loop_end_subframe(&self) -> usize {
        self.bits(1, 12, 2) as usize
    }

    #[inline]
    pub(super) fn loop_skip_subframes(&self) -> usize {
        self.bits(1, 17, 3) as usize
    }

    #[inline]
    pub(super) fn initial_skip_subframes(&self) -> usize {
        self.bits(1, 24, 3) as usize
    }

    #[inline]
    pub(super) fn sample_rate_hz(&self) -> u32 {
        const TABLE: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
        TABLE[self.bits(1, 27, 2) as usize]
    }

    #[inline]
    pub(super) fn channel_count(&self) -> usize {
        1 + self.bits(1, 29, 1) as usize
    }

    #[inline]
    pub(super) fn is_writable(&self) -> bool {
        self.bits(1, 31, 1) != 0
    }

    #[inline]
    fn read_bit(&self) -> u32 {
        self.bits(2, 0, 26)
    }

    #[inline]
    pub(super) fn error_status(&self) -> u32 {
        self.bits(2, 26, 5)
    }

    #[inline]
    fn loop_start_bit(&self) -> usize {
        self.bits(3, 0, 26) as usize
    }

    #[inline]
    fn loop_end_bit(&self) -> usize {
        self.bits(4, 0, 26) as usize
    }

    #[inline]
    pub(super) fn current_input(&self) -> u32 {
        self.bits(4, 31, 1)
    }

    #[inline]
    fn ring_base_addr(&self) -> u32 {
        self.word(7)
    }

    #[inline]
    fn overlap_addr(&self) -> u32 {
        self.word(8)
    }
}

pub(super) struct SyncedRegs<'a> {
    hw: HwContextPtr,
    snap: RegSnapshot,
    reg_lock: &'a Mutex<MixerStats>,
}

impl<'a> SyncedRegs<'a> {
    pub(super) fn open(hw: HwContextPtr, reg_lock: &'a Mutex<MixerStats>) -> Self {
        let snap = hw.snapshot_under_lock(&acquire_unpoisoned(reg_lock));
        Self { hw, snap, reg_lock }
    }

    #[inline]
    pub(super) fn snap(&self) -> RegSnapshot {
        self.snap
    }

    pub(super) fn write_bits(&mut self, word: usize, shift: u32, width: u32, val: u32) {
        self.snap.set_local_bits(word, shift, width, val);
        let _guard = acquire_unpoisoned(self.reg_lock);
        self.hw.merge_bits(word, shift, width, val);
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct MixerStats {
    pub(super) blocks_read: usize,
    read_ops: u32,
    partial_ops: u32,
}

pub(super) struct VoiceTelemetry {
    started_at: Instant,
    pub(super) emitted_frames: usize,
    pub(super) decoded_frames: u32,
    failed_frames: u32,
    pub(super) peak_sample: i16,
    exhausted_ms: Option<u128>,
}

pub(super) struct VoiceState {
    pub(super) decoder: Option<xma::Decoder>,
    pub(super) pcm_queue: VecDeque<i16>,
    frame_pcm: Vec<i16>,
    frame_bytes: Vec<u8>,
    pending_skip_frames: usize,
    pub(super) exhausted: bool,
    pub(super) stats: VoiceTelemetry,
}

impl VoiceState {
    pub(super) fn new(
        decoder: Option<xma::Decoder>,
        channels: usize,
        initial_skip_frames: usize,
    ) -> Self {
        Self {
            decoder,
            pcm_queue: VecDeque::with_capacity(xma::FRAME_SAMPLES * channels),
            frame_pcm: Vec::with_capacity(xma::FRAME_SAMPLES * channels),
            frame_bytes: Vec::with_capacity(xma::PACKET_BYTES),
            pending_skip_frames: initial_skip_frames,
            exhausted: false,
            stats: VoiceTelemetry {
                started_at: Instant::now(),
                emitted_frames: 0,
                decoded_frames: 0,
                failed_frames: 0,
                peak_sample: 0,
                exhausted_ms: None,
            },
        }
    }
}

/// Lock-split per-context state (lock order: always `voice_lock` before `reg_lock`).
#[derive(Default)]
pub(super) struct XmaSlot {
    pub(super) voice_lock: Mutex<Option<VoiceState>>,
    pub(super) reg_lock: Mutex<MixerStats>,
    pub(super) slot_state: AtomicU8,
}

pub(super) struct XmaEngine {
    pub(super) base_addr: usize,
    pub(super) slots: Vec<XmaSlot>,
}

impl XmaEngine {
    const EMPTY: Self = Self {
        base_addr: 0,
        slots: Vec::new(),
    };

    #[inline]
    pub(super) fn context_ptr(&self, idx: u32) -> Option<HwContextPtr> {
        let i = idx as usize;
        (i < self.slots.len() && self.base_addr != 0)
            .then(|| HwContextPtr((self.base_addr + i * SHAPE_STRIDES[SHAPE_XMA_SLOT]) as *mut u32))
    }

    fn enable_voice(&self, idx: u32) {
        let Some(hw) = self.context_ptr(idx) else {
            return;
        };
        let slot = &self.slots[idx as usize];
        let mut voice_guard = acquire_unpoisoned(&slot.voice_lock);
        let snap = {
            let mut mixer = acquire_unpoisoned(&slot.reg_lock);
            hw.merge_bits(2, 26, 6, 0);
            *mixer = MixerStats::default();
            hw.snapshot_under_lock(&mixer)
        };

        tracing::debug!(
            idx,
            words = ?snap.0[..10].iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>(),
            "audio: enabled XMA voice"
        );
        #[cfg(feature = "diagnostics")]
        maybe_dump_xma_stream(idx, snap);

        let ch = snap.channel_count();
        let resumed = claim_overlap_state(snap, ch, snap.sample_rate_hz());
        if resumed.is_some() {
            tracing::debug!(idx, "audio: resumed XMA voice from overlap carry");
        }
        let skip_frames = snap.initial_skip_subframes() * xma::SUBFRAME_SAMPLES;
        *voice_guard = Some(VoiceState::new(resumed, ch, skip_frames));
        slot.slot_state.store(SLOT_ACTIVE, MemOrder::Release);
        drop(voice_guard);
        notify_xma_worker();
    }

    fn disable_voice(&self, idx: u32) {
        let Some(hw) = self.context_ptr(idx) else {
            return;
        };
        let slot = &self.slots[idx as usize];
        let (removed, mixer, snap) = {
            let mut voice_guard = acquire_unpoisoned(&slot.voice_lock);
            let reg_guard = acquire_unpoisoned(&slot.reg_lock);
            slot.slot_state.store(SLOT_IDLE, MemOrder::Release);
            (
                voice_guard.take(),
                *reg_guard,
                hw.snapshot_under_lock(&reg_guard),
            )
        };
        let Some(voice) = removed else {
            return;
        };
        let s = &voice.stats;
        tracing::debug!(
            idx,
            ms = s.started_at.elapsed().as_millis(),
            produced = s.emitted_frames,
            consumed = mixer.blocks_read * RING_BLOCK_SAMPLES / snap.channel_count(),
            read_ops = mixer.read_ops,
            partial_ops = mixer.partial_ops,
            frames = s.decoded_frames,
            bad_frames = s.failed_frames,
            peak = s.peak_sample,
            exhausted_ms = ?s.exhausted_ms,
            read_bit = snap.read_bit(),
            input0_bits = snap.input_packets(0) * (xma::PACKET_BYTES as u32) * 8,
            "audio: disabled XMA voice"
        );
    }

    pub(super) fn advance_read_cursor(&self, idx: u32, delta_blocks: u32) {
        let Some(hw) = self.context_ptr(idx) else {
            return;
        };
        let slot = &self.slots[idx as usize];
        let mut mixer = acquire_unpoisoned(&slot.reg_lock);
        let ring_len = hw.load_bits(0, 22, 5).max(1);
        let cur_read = hw.load_bits(9, 0, 5);
        let next_read = (cur_read + (delta_blocks % ring_len)) % ring_len;
        hw.merge_bits(9, 0, 5, next_read);
        if delta_blocks > 0 {
            hw.merge_bits(1, 31, 1, 1);
        }
        mixer.blocks_read += delta_blocks as usize;
        mixer.read_ops = mixer.read_ops.wrapping_add(1);
        mixer.partial_ops = mixer
            .partial_ops
            .wrapping_add(u32::from(delta_blocks < ring_len));
        drop(mixer);
        notify_xma_worker();
    }

    pub(super) fn service_all_voices(&self, queue: &mut Vec<u32>) {
        if self.base_addr == 0 || self.slots.is_empty() {
            return;
        }
        let started = Instant::now();
        queue.clear();
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.slot_state.load(MemOrder::Acquire) != SLOT_IDLE {
                queue.push(idx as u32);
            }
        }
        let mut serviced_voices = 0u32;
        let mut first_round = true;
        while !queue.is_empty() {
            queue.retain(|&idx| {
                let Some(hw) = self.context_ptr(idx) else {
                    return false;
                };
                let slot = &self.slots[idx as usize];
                let state = slot.slot_state.load(MemOrder::Acquire);
                if state == SLOT_IDLE {
                    return false;
                }
                if state == SLOT_STARVED {
                    let guard = acquire_unpoisoned(&slot.reg_lock);
                    let refilled = hw.load_bits(0, 20, 2) != 0;
                    drop(guard);
                    if !refilled {
                        return false;
                    }
                }
                let mut voice_guard = acquire_unpoisoned(&slot.voice_lock);
                let Some(voice) = voice_guard.as_mut() else {
                    return false;
                };
                if first_round {
                    serviced_voices += 1;
                }
                let more_work = emit_single_ring_block(hw, voice, &slot.reg_lock);
                let next_state = if voice.exhausted && voice.pcm_queue.is_empty() {
                    SLOT_STARVED
                } else {
                    SLOT_ACTIVE
                };
                slot.slot_state.store(next_state, MemOrder::Release);
                more_work
            });
            first_round = false;
        }

        let elapsed = started.elapsed();
        if elapsed.as_millis() >= 4 {
            tracing::debug!(
                voices = serviced_voices,
                ms = elapsed.as_millis(),
                "audio: slow XMA round-robin pass"
            );
        }
    }
}

static XMA_ENGINE: RwLock<XmaEngine> = RwLock::new(XmaEngine::EMPTY);

pub(super) fn read_xma_engine() -> RwLockReadGuard<'static, XmaEngine> {
    XMA_ENGINE.read().unwrap_or_else(|e| e.into_inner())
}

fn write_samples_le(dst_pairs: &mut [[u8; 2]], samples: &[i16], peak: &mut i16) {
    let mut hi = *peak;
    for (out, &s) in dst_pairs.iter_mut().zip(samples.iter()) {
        hi = hi.max(s.saturating_abs());
        *out = s.to_le_bytes();
    }
    *peak = hi;
}

pub(super) fn publish_ring_write(
    hw: HwContextPtr,
    ring_blocks: u32,
    next_write: u32,
    reg_lock: &Mutex<MixerStats>,
) {
    let _guard = acquire_unpoisoned(reg_lock);
    hw.merge_bits(0, 27, 5, next_write);
    let live_read = hw.load_bits(9, 0, 5) % ring_blocks;
    if next_write == live_read {
        hw.merge_bits(1, 31, 1, 0);
    }
}

pub(super) fn emit_single_ring_block(
    hw: HwContextPtr,
    voice: &mut VoiceState,
    reg_lock: &Mutex<MixerStats>,
) -> bool {
    let mut regs = SyncedRegs::open(hw, reg_lock);
    let ring_blocks = regs.snap().ring_blocks();
    if ring_blocks == 0 || !regs.snap().is_writable() {
        return false;
    }

    for _ in 0..8 {
        if voice.pcm_queue.len() >= RING_BLOCK_SAMPLES || !decode_one_xma_frame(&mut regs, voice) {
            break;
        }
    }

    if voice.pcm_queue.is_empty()
        || (voice.pcm_queue.len() < RING_BLOCK_SAMPLES && !voice.exhausted)
    {
        return false;
    }

    let write_blk = regs.snap().write_block() % ring_blocks;
    let dst_dev_addr =
        regs.snap().ring_base_addr() as usize + (write_blk as usize) * RING_BLOCK_BYTES;
    let Some(ring_slot) = device_slice_mut(dst_dev_addr as u32, RING_BLOCK_BYTES) else {
        return false;
    };

    let take = voice.pcm_queue.len().min(RING_BLOCK_SAMPLES);
    let (front, back) = voice.pcm_queue.as_slices();
    let n_front = take.min(front.len());
    let n_back = take - n_front;
    let pairs = ring_slot.as_chunks_mut::<2>().0;

    write_samples_le(
        &mut pairs[..n_front],
        &front[..n_front],
        &mut voice.stats.peak_sample,
    );
    if n_back > 0 {
        write_samples_le(
            &mut pairs[n_front..take],
            &back[..n_back],
            &mut voice.stats.peak_sample,
        );
    }
    if take < RING_BLOCK_SAMPLES {
        pairs[take..].fill([0, 0]);
    }
    voice.pcm_queue.drain(..take);
    voice.stats.emitted_frames += RING_BLOCK_SAMPLES / regs.snap().channel_count();

    publish_ring_write(hw, ring_blocks, (write_blk + 1) % ring_blocks, reg_lock);
    true
}

pub(super) fn decode_one_xma_frame(regs: &mut SyncedRegs<'_>, voice: &mut VoiceState) -> bool {
    let valid_mask = regs.snap().valid_input_mask();
    if voice.exhausted {
        if valid_mask == 0 {
            return false;
        }
        voice.exhausted = false;
        if regs.snap().error_status() == XMA_ERR_INPUT_INVALID {
            regs.write_bits(2, 26, 6, 0);
        }
    }

    let ch = regs.snap().channel_count();
    let mut active_buf = regs.snap().current_input();
    if (valid_mask & (1 << active_buf)) == 0 {
        let alt_buf = 1 - active_buf;
        if (valid_mask & (1 << alt_buf)) == 0 {
            if let Some(dec) = &mut voice.decoder
                && !stash_overlap_state(regs.snap(), dec)
            {
                voice.frame_pcm.clear();
                dec.flush(&mut voice.frame_pcm);
                voice.pcm_queue.extend(&voice.frame_pcm);
            }
            voice.exhausted = true;
            voice.stats.exhausted_ms = Some(voice.stats.started_at.elapsed().as_millis());
            regs.write_bits(2, 26, 5, XMA_ERR_INPUT_INVALID);
            regs.write_bits(2, 31, 1, 1);
            return !voice.pcm_queue.is_empty();
        }
        active_buf = alt_buf;
        regs.write_bits(4, 31, 1, active_buf);
        regs.write_bits(2, 0, 26, 0);
    }

    let base_addr = regs.snap().input_addr(active_buf) & !0x7FF;
    let pkt_count = regs.snap().input_packets(active_buf) as usize;
    let Some(stream_bytes) = device_slice_mut(base_addr, pkt_count * xma::PACKET_BYTES) else {
        regs.write_bits(0, 20 + active_buf, 1, 0);
        return true;
    };

    let mut bit_cursor = regs.snap().read_bit() as usize;
    if bit_cursor < 32 {
        bit_cursor = 32 + xma::packet(stream_bytes, 0).map_or(0, |p| p.first_frame_bit as usize);
    }

    let Some(meta) = xma::read_frame_into(stream_bytes, bit_cursor, &mut voice.frame_bytes) else {
        regs.write_bits(0, 20 + active_buf, 1, 0);
        return true;
    };

    let rate = regs.snap().sample_rate_hz();
    let dec = voice
        .decoder
        .get_or_insert_with(|| xma::Decoder::new(ch, rate));
    voice.frame_pcm.clear();
    voice.stats.decoded_frames += 1;
    if let Err(err) = dec.decode(&voice.frame_bytes, meta.bits, &mut voice.frame_pcm) {
        voice.stats.failed_frames += 1;
        if voice.stats.failed_frames <= 2 {
            let preview = voice.frame_bytes.len().min(8);
            tracing::debug!(
                bit_cursor,
                bits = meta.bits,
                head = ?&voice.frame_bytes[..preview],
                %err,
                "audio: XMA frame decode failed"
            );
        }
    }

    let mut next_bit = meta.next.unwrap_or(0);
    let loops_left = regs.snap().loop_count();
    let loop_end = regs.snap().loop_end_bit();
    let hit_loop_end = loop_end != 0
        && (meta.start == loop_end
            || (meta.start < loop_end && meta.next.is_none_or(|n| loop_end < n)));
    let take_loop = loops_left > 0 && hit_loop_end;

    if take_loop {
        let keep_samples = (regs.snap().loop_end_subframe() + 1) * xma::SUBFRAME_SAMPLES * ch;
        voice.frame_pcm.truncate(keep_samples);
        next_bit = regs.snap().loop_start_bit();
        if loops_left != 255 {
            regs.write_bits(0, 12, 8, loops_left - 1);
        }
    }

    let skip_samples = (voice.pending_skip_frames * ch).min(voice.frame_pcm.len());
    voice.pending_skip_frames -= skip_samples / ch;
    voice.pcm_queue.extend(&voice.frame_pcm[skip_samples..]);

    if take_loop {
        voice.pending_skip_frames = regs.snap().loop_skip_subframes() * xma::SUBFRAME_SAMPLES;
    }
    if next_bit == 0 {
        regs.write_bits(0, 20 + active_buf, 1, 0);
    }
    regs.write_bits(2, 0, 26, next_bit as u32);
    true
}

#[cfg(feature = "diagnostics")]
fn maybe_dump_xma_stream(idx: u32, snap: RegSnapshot) {
    static DUMPED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(dir) = pegasus_core::env::var_os("PEGASUS_XMA_DUMP") else {
        return;
    };
    let seq = DUMPED.fetch_add(1, MemOrder::Relaxed);
    if seq >= 32 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let _ = std::fs::create_dir_all(&dir);
    let ctx_bytes: Vec<u8> = (0..16).flat_map(|w| snap.word(w).to_le_bytes()).collect();
    let input_slice = device_slice_mut(
        snap.input_addr(0) & !0x7FF,
        snap.input_packets(0) as usize * xma::PACKET_BYTES,
    );
    let _ = std::fs::write(dir.join(format!("{seq:02}-{idx}.ctx")), ctx_bytes);
    let _ = std::fs::write(
        dir.join(format!("{seq:02}-{idx}.xma")),
        input_slice.unwrap_or_default(),
    );
}

#[cfg(feature = "diagnostics")]
pub(super) fn maybe_log_voice_positions(engine: &XmaEngine) {
    static LAST_EMIT: Mutex<Option<Instant>> = Mutex::new(None);
    let Some(period_ms) = super::voice_log_interval_ms() else {
        return;
    };
    {
        let mut last = acquire_unpoisoned(&LAST_EMIT);
        if last.is_some_and(|t| t.elapsed().as_millis() < period_ms) {
            return;
        }
        last.replace(Instant::now());
    }
    for (idx, slot) in engine.slots.iter().enumerate() {
        if slot.slot_state.load(MemOrder::Acquire) == SLOT_IDLE {
            continue;
        }
        let Some(hw) = engine.context_ptr(idx as u32) else {
            continue;
        };
        let voice_guard = acquire_unpoisoned(&slot.voice_lock);
        let Some(voice) = voice_guard.as_ref() else {
            continue;
        };
        let (mixer, snap) = {
            let guard = acquire_unpoisoned(&slot.reg_lock);
            (*guard, hw.snapshot_under_lock(&guard))
        };
        let taken = mixer.blocks_read * RING_BLOCK_SAMPLES / snap.channel_count();
        tracing::info!(
            idx,
            ms = voice.stats.started_at.elapsed().as_millis(),
            produced = voice.stats.emitted_frames,
            taken,
            read_bit = snap.read_bit(),
            exhausted = voice.exhausted,
            "audio: XMA voice telemetry"
        );
    }
}

// ---------------------------------------------------------------------------
// Lock-Free Wake Protocol & Real-Time XMA Worker Thread
// ---------------------------------------------------------------------------

const WAKE_RUNNING: u8 = 0;
const WAKE_NOTIFIED: u8 = 1;
const WAKE_PARKED: u8 = 2;

fn notify_xma_worker() {
    static WORKER: OnceLock<std::thread::Thread> = OnceLock::new();
    static SIGNAL: AtomicU8 = AtomicU8::new(WAKE_RUNNING);

    let thread = WORKER.get_or_init(|| {
        let prio_override = pegasus_core::env::var("PEGASUS_XMA_PRIORITY")
            .ok()
            .and_then(|raw| raw.trim().parse::<i32>().ok())
            .map(|p| p.clamp(-2, 15));
        if let Some(prio) = prio_override {
            tracing::info!(
                prio,
                "audio: XMA worker thread priority override active (PEGASUS_XMA_PRIORITY)"
            );
        }
        std::thread::Builder::new()
            .name("pegasus-xma-worker".into())
            .spawn(move || {
                let _rt = crate::audio_rt::AudioRtGuard::enter("pegasus-xma-worker", prio_override);
                let mut active_indices = Vec::new();
                loop {
                    SIGNAL.store(WAKE_RUNNING, MemOrder::SeqCst);
                    let engine = read_xma_engine();
                    #[cfg(feature = "diagnostics")]
                    maybe_log_voice_positions(&engine);
                    engine.service_all_voices(&mut active_indices);
                    drop(engine);

                    let parked = SIGNAL.compare_exchange(
                        WAKE_RUNNING,
                        WAKE_PARKED,
                        MemOrder::SeqCst,
                        MemOrder::Acquire,
                    );
                    if parked.is_ok() {
                        std::thread::park_timeout(Duration::from_millis(2));
                        let _ = SIGNAL.compare_exchange(
                            WAKE_PARKED,
                            WAKE_RUNNING,
                            MemOrder::AcqRel,
                            MemOrder::Relaxed,
                        );
                    }
                }
            })
            .map_or_else(|_| std::thread::current(), |h| h.thread().clone())
    });

    if SIGNAL.swap(WAKE_NOTIFIED, MemOrder::SeqCst) == WAKE_PARKED {
        thread.unpark();
    }
}

pub(super) fn dispatch_xma_cmd(cmd: u32, read_arg: impl Fn(usize) -> Option<u32>) -> bool {
    let engine = read_xma_engine();
    match cmd {
        CMD_ENABLE_XMA => engine.enable_voice(read_arg(0).unwrap_or(u32::MAX)),
        CMD_DISABLE_XMA => engine.disable_voice(read_arg(0).unwrap_or(u32::MAX)),
        CMD_ENABLE_XMAS | CMD_DISABLE_XMAS => {
            let total = engine.slots.len() as u32;
            for idx in 0..total {
                let mask_word = read_arg((idx as usize) >> 5).unwrap_or(0);
                if (mask_word & (1u32 << (idx & 31))) != 0 {
                    if cmd == CMD_ENABLE_XMAS {
                        engine.enable_voice(idx);
                    } else {
                        engine.disable_voice(idx);
                    }
                }
            }
        }
        CMD_ADVANCE_XMA_READ => {
            engine.advance_read_cursor(read_arg(0).unwrap_or(u32::MAX), read_arg(1).unwrap_or(0));
        }
        _ => return false,
    }
    true
}
