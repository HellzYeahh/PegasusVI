//! Unit tests covering APU arena, SHAPE contexts, lock-split XMA engine,
//! IAcpHal vtable/inbox behavior, and `acphal.h`/`apu.h` ABI struct layouts.

use core::ptr::{null, null_mut};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::AtomicU8;
use std::sync::{Arc, Barrier, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use pegasus_formats::xma;

use super::acp::{ACP_VTABLE, AcpVtable, CMD_REGISTER_MESSAGES, MSG_COMMAND_COMPLETED, Message};
use super::arena::{APU_ARENA, APU_E_ALREADY_ALLOCATED, device_to_host, parse_env_opt_in};
#[cfg(feature = "diagnostics")]
use super::xma_engine::maybe_log_voice_positions;
use super::xma_engine::{
    CARRY_VAULT, CMD_ADVANCE_XMA_READ, CMD_DISABLE_XMA, CMD_ENABLE_XMA, HwContextPtr,
    MAX_CARRY_ENTRIES, MixerStats, OVERLAP_TAG, OVERLAP_TOKEN_BYTES, RING_BLOCK_BYTES,
    RING_BLOCK_SAMPLES, RegSnapshot, SHAPE_XMA_SLOT, SLOT_ACTIVE, SyncedRegs, VoiceState,
    XMA_ERR_INPUT_INVALID, XmaEngine, XmaSlot, claim_overlap_state, decode_one_xma_frame,
    emit_single_ring_block, publish_ring_write, read_xma_engine, reset_carry_vault,
    stash_overlap_state,
};
use super::*;

static GLOBAL_AUDIO_LOCK: Mutex<()> = Mutex::new(());

fn make_silent_xma_packets() -> Vec<u8> {
    let mut raw = vec![0xFFu8; 2 * xma::PACKET_BYTES];
    let mut emit = |bit_pos: usize, value: u32, width: usize| {
        for k in 0..width {
            let p = bit_pos + k;
            let bit = ((value >> (width - 1 - k)) & 1) as u8;
            raw[p >> 3] = (raw[p >> 3] & !(0x80 >> (p & 7))) | (bit << (7 - (p & 7)));
        }
    };
    for pkt in 0..2 {
        let base = pkt * xma::PACKET_BYTES * 8;
        emit(base, 3 << 26, 32);
        for frame_idx in 0..3 {
            let at = base + 32 + frame_idx * 31;
            emit(at, 31, 15);
            emit(at + 15, 0b10, 2);
            emit(at + 17, 0, 14);
        }
    }
    raw
}

fn alloc_apu_slab(bytes: u32, align: u32, flags: u32) -> (*mut c_void, u32) {
    let (mut host, mut dev) = (null_mut(), 0u32);
    assert_eq!(ApuAlloc(&mut host, &mut dev, bytes, align, flags), S_OK);
    (host, dev)
}

fn alloc_shape(counts: [u32; 6]) -> ShapeContexts {
    let mut desc = ShapeContexts {
        apu: [0; 6],
        arrays: [null_mut(); 6],
        counts,
    };
    assert_eq!(AcpHalAllocateShapeContexts(&mut desc), S_OK);
    desc
}

fn release_shape() {
    let code = AcpHalReleaseShapeContexts();
    assert_eq!(code, S_OK);
}

fn empty_msg() -> Message {
    Message {
        data: [0; 16],
        usec: 0,
        dropped: 0,
        kind: 0,
    }
}

struct AcpSession {
    ptr: *mut Acp,
    vt: &'static AcpVtable,
}

impl AcpSession {
    fn open(cmd_cap: u32, msg_cap: u32) -> Self {
        let mut raw = null_mut();
        let code = AcpHalCreate(&mut raw);
        assert_eq!(code, S_OK);
        // SAFETY: handle returned by `AcpHalCreate`.
        let vt = unsafe { (*raw).vtable };
        assert_eq!((vt.connect)(raw, cmd_cap, msg_cap), S_OK);
        Self { ptr: raw, vt }
    }

    fn submit_words(&self, cmd: u32, id: u64, words: &[u32], notify: u32) {
        let data = if words.is_empty() {
            null()
        } else {
            words.as_ptr().cast()
        };
        let code = (self.vt.submit)(self.ptr, cmd, id, u32::MAX, data, notify);
        assert_eq!(code, S_OK);
    }

    fn pop(&self, dst: &mut Message) -> bool {
        (self.vt.pop_message)(self.ptr, dst)
    }

    fn pending(&self) -> u32 {
        (self.vt.message_count)(self.ptr)
    }

    fn disconnect(&self) -> HRESULT {
        (self.vt.disconnect)(self.ptr)
    }
}

impl Drop for AcpSession {
    fn drop(&mut self) {
        (self.vt.release)(self.ptr);
    }
}

fn make_queued_voice(pcm: VecDeque<i16>, exhausted: bool) -> VoiceState {
    let mut v = VoiceState::new(None, 1, 0);
    v.pcm_queue = pcm;
    v.exhausted = exhausted;
    v
}

fn snapshot_global_slot(idx: u32) -> RegSnapshot {
    let eng = read_xma_engine();
    let guard = acquire_unpoisoned(&eng.slots[idx as usize].reg_lock);
    eng.context_ptr(idx).unwrap().snapshot_under_lock(&guard)
}

fn patch_global_slot_bits(idx: u32, word: usize, shift: u32, width: u32, val: u32) {
    let eng = read_xma_engine();
    let _guard = acquire_unpoisoned(&eng.slots[idx as usize].reg_lock);
    eng.context_ptr(idx)
        .unwrap()
        .merge_bits(word, shift, width, val);
}

fn make_overlap_regs(ovl_dev: u32) -> RegSnapshot {
    let mut regs = [0u32; 16];
    regs[1] = 3 << 27;
    regs[8] = ovl_dev;
    RegSnapshot(regs)
}

/// Verifies opt-in environment flag parsing for `PEGASUS_AUDIO_LOCK`.
#[test]
fn env_opt_in_flag_parsing_handles_defaults_and_overrides() {
    for off in [
        None,
        Some(""),
        Some("0"),
        Some(" off "),
        Some("False"),
        Some("FALSE"),
    ] {
        assert!(!parse_env_opt_in(off), "expected false for {off:?}");
    }
    for on in [Some("1"), Some("on"), Some("TRUE"), Some(" yes ")] {
        assert!(parse_env_opt_in(on), "expected true for {on:?}");
    }
}

/// Verifies `IAcpHal` vtable contains 8 distinct defensive `E_NOTIMPL` slots.
#[test]
fn acp_vtable_exposes_distinct_notimpl_stubs_past_known_methods() {
    assert!(size_of::<AcpVtable>() >= 14 * size_of::<usize>());
    let raw_table = std::ptr::from_ref(&ACP_VTABLE).cast::<*const ()>();
    let mut unique = Vec::new();
    for slot in 6..14 {
        // SAFETY: `AcpVtable` is `#[repr(C)]` with 14 function pointers.
        let fn_ptr = unsafe { raw_table.add(slot).read() };
        assert!(!fn_ptr.is_null(), "slot {slot}");
        assert!(!unique.contains(&fn_ptr), "duplicate stub at slot {slot}");
        unique.push(fn_ptr);
        type StubFn = extern "system" fn(*mut Acp) -> HRESULT;
        // SAFETY: spare slots match `StubFn`.
        let stub: StubFn = unsafe { std::mem::transmute(fn_ptr) };
        assert_eq!(stub(null_mut()), E_NOTIMPL);
    }
}

/// Verifies bidirectional host/device address mapping across block interiors.
#[test]
fn apu_arena_maps_every_interior_byte_of_allocated_slab() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let (ptr_a, dev_a) = alloc_apu_slab(0x100, 128, 1);
    assert!(dev_a != 0 && dev_a.is_multiple_of(128));
    let interior = ptr_a.cast::<u8>().wrapping_add(0x40).cast_const().cast();
    assert_eq!(ApuMapVirtualAddress(interior), dev_a + 0x40);
    assert!(ApuIsVirtualAddressValid(ptr_a, 128));
    assert_eq!(
        device_to_host(dev_a + 4),
        Some(ptr_a.cast::<u8>().wrapping_add(4))
    );
    ApuFree(ptr_a);
    assert_eq!(ApuMapVirtualAddress(ptr_a), 0);

    let (mut bad_ptr, mut bad_dev) = (null_mut(), 0u32);
    assert_eq!(
        ApuAlloc(&mut bad_ptr, &mut bad_dev, 0x100, 6, 1),
        E_INVALIDARG
    );
}

/// Verifies freed APU device address ranges coalesce and get reused.
#[test]
fn apu_arena_coalesces_and_reuses_freed_device_ranges() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let (slab_a, dev_a) = alloc_apu_slab(0x1000, 0x1000, 1);
    let (slab_b, dev_b) = alloc_apu_slab(0x1000, 0x1000, 1);
    ApuFree(slab_a);
    let (slab_c, dev_c) = alloc_apu_slab(0x800, 0x800, 1);
    let freed_remainder = acquire_unpoisoned(&APU_ARENA)
        .free_spans
        .iter()
        .any(|s| s.start <= dev_a + 0x800 && dev_a + 0x1000 <= s.end);
    assert!(freed_remainder || dev_c == dev_a);

    let mapped_b = ApuMapApuAddress(dev_b + 8);
    let expected_b = slab_b.cast::<u8>().wrapping_add(8).cast();
    assert_eq!(mapped_b, expected_b);
    let null_mapped = ApuMapApuAddress(0);
    assert!(null_mapped.is_null());
    assert_eq!(ApuCreateHeap(64 << 20, 0), APU_E_ALREADY_ALLOCATED);
    ApuFree(slab_b);
    ApuFree(slab_c);
}

/// Verifies `ApuHeapGetState` tracks cached vs non-cached pools and validates flags.
#[test]
fn apu_heap_state_reports_per_pool_totals_and_validates_args() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let (nc_ptr, _) = alloc_apu_slab(100, 64, 2);
    let mut st = ApuHeapState::default();
    assert_eq!(ApuHeapGetState(&mut st, 2), S_OK);
    assert!(st.allocation_count >= 1 && st.allocated_bytes >= 100);
    assert_eq!(ApuHeapGetState(&mut st, 3), E_INVALIDARG);
    assert_eq!(ApuHeapGetState(null_mut(), 1), E_INVALIDARG);
    assert_eq!(size_of::<ApuHeapState>(), 0x14);
    ApuFree(nc_ptr);
}

/// Stress-tests concurrent worker decoding and mixer read cursor advances.
#[test]
fn concurrent_worker_decoding_and_mixer_advances_stay_lock_split_safe() {
    const STEPS: usize = 1000;
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);

    let (in_mem, in_dev) = alloc_apu_slab(0x1000, 0x800, 1);
    let packets = make_silent_xma_packets();
    // SAFETY: 4 KiB slab holds 2 packets.
    unsafe { std::ptr::copy_nonoverlapping(packets.as_ptr(), in_mem.cast(), packets.len()) };
    let (ring_mem, ring_dev) = alloc_apu_slab(4 * RING_BLOCK_BYTES as u32, 256, 2);

    let mut ctx_regs = [0u32; 16];
    let engine = Arc::new(XmaEngine {
        base_addr: ctx_regs.as_mut_ptr() as usize,
        slots: vec![XmaSlot {
            voice_lock: Mutex::new(Some(make_queued_voice(VecDeque::new(), false))),
            reg_lock: Mutex::new(MixerStats::default()),
            slot_state: AtomicU8::new(SLOT_ACTIVE),
        }],
    });
    let hw = engine.context_ptr(0).unwrap();
    hw.store_word(0, 2 | (20 << 12) | (1 << 20) | (4 << 22));
    hw.store_word(1, (1 << 31) | (3 << 27));
    hw.store_word(2, 32);
    hw.store_word(3, 32);
    hw.store_word(4, 63);
    hw.store_word(5, in_dev);
    hw.store_word(7, ring_dev);

    let barrier = Arc::new(Barrier::new(2));
    let eng_w = Arc::clone(&engine);
    let bar_w = Arc::clone(&barrier);
    let decode_thread = thread::spawn(move || {
        bar_w.wait();
        let mut active = Vec::new();
        for _ in 0..STEPS {
            eng_w.service_all_voices(&mut active);
            #[cfg(feature = "diagnostics")]
            maybe_log_voice_positions(&eng_w);
            thread::yield_now();
        }
    });
    barrier.wait();
    for _ in 0..STEPS {
        engine.advance_read_cursor(0, 1);
        thread::yield_now();
    }
    decode_thread.join().unwrap();

    assert_eq!(
        acquire_unpoisoned(&engine.slots[0].reg_lock).blocks_read,
        STEPS
    );
    assert!(
        acquire_unpoisoned(&engine.slots[0].voice_lock)
            .as_ref()
            .unwrap()
            .stats
            .decoded_frames
            > 0
    );
    ApuFree(in_mem);
    ApuFree(ring_mem);
}

/// Verifies `SyncedRegs` writes only modified bitfields so concurrent mixer updates survive.
#[test]
fn synced_regs_merges_only_changed_bitfields_preserving_live_mixer_updates() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let mut ctx_regs = [0u32; 16];
    let engine = XmaEngine {
        base_addr: ctx_regs.as_mut_ptr() as usize,
        slots: vec![XmaSlot::default()],
    };
    let hw = engine.context_ptr(0).unwrap();
    hw.store_word(0, 2 | (1 << 20) | (4 << 22) | (3 << 27));
    hw.store_word(
        1,
        3 | (2 << 12) | (5 << 17) | (2 << 24) | (3 << 27) | (1 << 29),
    );

    let mut synced = SyncedRegs::open(hw, &engine.slots[0].reg_lock);
    engine.advance_read_cursor(0, 1);
    {
        let _lk = acquire_unpoisoned(&engine.slots[0].reg_lock);
        hw.merge_bits(0, 0, 12, 9);
        hw.merge_bits(0, 27, 5, 2);
    }
    synced.write_bits(0, 20, 1, 0);

    let merged = hw.snapshot_under_lock(&acquire_unpoisoned(&engine.slots[0].reg_lock));
    assert_eq!(synced.snap().channel_count(), 2);
    assert_eq!(synced.snap().sample_rate_hz(), 48_000);
    assert_eq!(synced.snap().input_packets(1), 3);
    assert_eq!(synced.snap().loop_end_subframe(), 2);
    assert_eq!(synced.snap().loop_skip_subframes(), 5);
    assert_eq!(synced.snap().initial_skip_subframes(), 2);
    assert!(!synced.snap().is_writable());
    assert!(merged.is_writable());
    assert_eq!(merged.bits(9, 0, 5), 1);
    assert_eq!(merged.valid_input_mask(), 0);
    assert_eq!(merged.input_packets(0), 9);
    assert_eq!(merged.write_block(), 2);
}

/// Verifies `publish_ring_write` inspects live read cursor before clearing writable bit.
#[test]
fn publish_ring_write_checks_live_read_cursor_and_never_drops_free_space() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let mut ctx_regs = [0u32; 16];
    let engine = XmaEngine {
        base_addr: ctx_regs.as_mut_ptr() as usize,
        slots: vec![XmaSlot::default()],
    };
    let hw = engine.context_ptr(0).unwrap();
    hw.store_word(0, (4 << 22) | (3 << 27));
    hw.store_word(1, 1 << 31);
    let reg_lk = &engine.slots[0].reg_lock;

    let snap = SyncedRegs::open(hw, reg_lk);
    assert_eq!(snap.snap().bits(9, 0, 5), 0);

    engine.advance_read_cursor(0, 1);
    publish_ring_write(hw, 4, 0, reg_lk);
    let after_one = hw.snapshot_under_lock(&acquire_unpoisoned(reg_lk));
    assert_eq!(
        (
            after_one.write_block(),
            after_one.bits(9, 0, 5),
            after_one.is_writable()
        ),
        (0, 1, true)
    );

    engine.advance_read_cursor(0, 3);
    publish_ring_write(hw, 4, 0, reg_lk);
    assert!(
        !hw.snapshot_under_lock(&acquire_unpoisoned(reg_lk))
            .is_writable()
    );
}

/// Verifies mixer `advance_read_cursor` never blocks behind `voice_lock`.
#[test]
fn mixer_advance_read_does_not_contend_on_voice_lock() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let mut ctx_regs = [0u32; 16];
    let engine = Arc::new(XmaEngine {
        base_addr: ctx_regs.as_mut_ptr() as usize,
        slots: vec![XmaSlot::default()],
    });
    let hw = engine.context_ptr(0).unwrap();
    hw.store_word(0, 4 << 22);

    let held = acquire_unpoisoned(&engine.slots[0].voice_lock);
    let eng_m = Arc::clone(&engine);
    let (tx, rx) = mpsc::channel();
    let mixer_thread = thread::spawn(move || {
        eng_m.advance_read_cursor(0, 1);
        tx.send(()).unwrap();
    });
    let completed = rx.recv_timeout(Duration::from_secs(5)).is_ok();
    drop(held);
    mixer_thread.join().unwrap();

    assert!(completed, "advance_read stalled behind voice_lock");
    assert_eq!(hw.load_bits(9, 0, 5), 1);
    assert_eq!(hw.load_bits(1, 31, 1), 1);
    assert_eq!(acquire_unpoisoned(&engine.slots[0].reg_lock).blocks_read, 1);
}

/// Verifies round-robin pass emits at most one 256-byte block per channel turn.
#[test]
fn round_robin_pass_emits_single_block_per_voice_turn() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let mut two_ctxs = [0u32; 32];
    let full_pcm = || std::iter::repeat_n(0i16, 4 * RING_BLOCK_SAMPLES).collect();
    let engine = Arc::new(XmaEngine {
        base_addr: two_ctxs.as_mut_ptr() as usize,
        slots: (0..2)
            .map(|_| XmaSlot {
                voice_lock: Mutex::new(Some(make_queued_voice(full_pcm(), true))),
                reg_lock: Mutex::new(MixerStats::default()),
                slot_state: AtomicU8::new(SLOT_ACTIVE),
            })
            .collect(),
    });
    let mut ring_allocs = Vec::new();
    for ch in 0..2u32 {
        let (ptr, dev) = alloc_apu_slab(4 * RING_BLOCK_BYTES as u32, 256, 2);
        ring_allocs.push(ptr);
        let hw = engine.context_ptr(ch).unwrap();
        hw.store_word(0, 4 << 22);
        hw.store_word(1, 1 << 31);
        hw.store_word(7, dev);
    }

    let block_ch1 = acquire_unpoisoned(&engine.slots[1].voice_lock);
    let eng_w = Arc::clone(&engine);
    let sched_thread = thread::spawn(move || eng_w.service_all_voices(&mut Vec::new()));
    let deadline = Instant::now() + Duration::from_secs(5);
    let pause = Duration::from_micros(1000);
    let first_turn_emitted = loop {
        let val = engine.slots[0]
            .voice_lock
            .try_lock()
            .ok()
            .and_then(|g| g.as_ref().map(|v| v.stats.emitted_frames));
        if val.is_some_and(|n| n > 0) || Instant::now() >= deadline {
            break val;
        }
        thread::sleep(pause);
    };
    drop(block_ch1);
    sched_thread.join().unwrap();
    for ptr in ring_allocs {
        ApuFree(ptr);
    }
    assert_eq!(first_turn_emitted, Some(RING_BLOCK_SAMPLES));
}

fn run_wrapped_ring_case(
    init_write: u32,
    init_read: u32,
    ring_alloc_len: u32,
) -> (RegSnapshot, Vec<u8>, bool) {
    let req = alloc_shape([0, 0, 0, 0, 4, 0]);
    let hw = HwContextPtr(req.arrays[SHAPE_XMA_SLOT].cast::<u32>().wrapping_add(16));

    let (in_mem, in_dev) = alloc_apu_slab(0x1000, 0x800, 1);
    let stream = make_silent_xma_packets();
    // SAFETY: 4 KiB slab holds 2 packets.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), in_mem.cast(), stream.len()) };
    let (out_mem, out_dev) = alloc_apu_slab(ring_alloc_len, 0x100, 2);
    // SAFETY: freshly allocated output + optional guard region.
    unsafe {
        out_mem
            .cast::<u8>()
            .write_bytes(0x55, ring_alloc_len as usize)
    };

    hw.store_word(
        0,
        2 | (255 << 12) | (1 << 20) | (4 << 22) | (init_write << 27),
    );
    hw.store_word(1, (1 << 31) | (3 << 27));
    hw.store_word(2, 32);
    hw.store_word(3, 32);
    hw.store_word(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
    hw.store_word(5, in_dev);
    hw.store_word(7, out_dev);
    hw.store_word(9, init_read);

    let session = AcpSession::open(0x1000, 0x1000);
    session.submit_words(CMD_ENABLE_XMA, 0xF1, &[1], 0);

    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        read_xma_engine().service_all_voices(&mut Vec::new());
        let _ = tx.send(());
    });
    let finished = rx.recv_timeout(Duration::from_secs(5)).is_ok();
    if !finished {
        patch_global_slot_bits(1, 1, 31, 1, 0);
        assert!(rx.recv_timeout(Duration::from_secs(5)).is_ok());
    }

    let snap = snapshot_global_slot(1);
    // SAFETY: output slab still allocated.
    let bytes =
        unsafe { std::slice::from_raw_parts(out_mem.cast::<u8>(), ring_alloc_len as usize) }
            .to_vec();

    session.submit_words(CMD_DISABLE_XMA, 0xF2, &[1], 0);
    drop(session);
    ApuFree(in_mem);
    ApuFree(out_mem);
    release_shape();
    (snap, bytes, finished)
}

/// Verifies read block index past ring length (`6 % 4 == 2`) terminates pass cleanly.
#[test]
fn out_of_range_read_block_index_wraps_within_ring() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let (snap, bytes, finished) = run_wrapped_ring_case(0, 6, 0x400);
    assert!(finished, "round-robin pass hung on wrapped read index");
    assert_eq!((snap.write_block(), snap.is_writable()), (2, false));
    assert!(bytes[..0x200].iter().all(|&b| b == 0));
    assert!(bytes[0x200..].iter().all(|&b| b == 0x55));
}

/// Verifies write block index past ring length (`6 % 4 == 2`) never writes past ring end.
#[test]
fn out_of_range_write_block_index_wraps_without_touching_guard_bytes() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let (snap, bytes, finished) = run_wrapped_ring_case(6, 1, 0x800);
    assert!(finished, "round-robin pass hung on wrapped write index");
    assert_eq!((snap.write_block(), snap.is_writable()), (1, false));
    assert!(bytes[0x400..].iter().all(|&b| b == 0x55));
    for blk in [0usize, 2, 3] {
        assert!(
            bytes[blk * 0x100..(blk + 1) * 0x100]
                .iter()
                .all(|&b| b == 0)
        );
    }
    assert!(bytes[0x100..0x200].iter().all(|&b| b == 0x55));
}

/// Verifies end-to-end XMA decode, exhaustion flush, `u32::MAX` advance wrap, and live refill.
#[test]
fn xma_context_decodes_exhausts_handles_u32_max_advance_and_refills() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let req = alloc_shape([0, 0, 0, 0, 4, 0]);
    let hw = HwContextPtr(req.arrays[SHAPE_XMA_SLOT].cast::<u32>().wrapping_add(16));

    let (in_mem, in_dev) = alloc_apu_slab(0x1000, 0x800, 1);
    let stream = make_silent_xma_packets();
    // SAFETY: 4 KiB slab holds 2 packets.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), in_mem.cast(), stream.len()) };
    let (out_mem, out_dev) = alloc_apu_slab(0x400, 0x100, 2);
    // SAFETY: 1 KiB ring slab.
    unsafe { out_mem.cast::<u8>().write_bytes(0x55, 0x400) };

    hw.store_word(0, 2 | (1 << 20) | (4 << 22));
    hw.store_word(1, (1 << 31) | (3 << 27));
    hw.store_word(2, 32);
    hw.store_word(5, in_dev);
    hw.store_word(7, out_dev);

    let session = AcpSession::open(0x1000, 0x1000);
    session.submit_words(CMD_ENABLE_XMA, 0xF1, &[1], 0);
    read_xma_engine().service_all_voices(&mut Vec::new());
    let first_snap = snapshot_global_slot(1);
    assert_eq!(
        (first_snap.write_block(), first_snap.is_writable()),
        (0, false)
    );
    // SAFETY: 1 KiB ring slab still live.
    let ring_bytes = unsafe { std::slice::from_raw_parts(out_mem.cast::<u8>(), 0x400) };
    assert!(ring_bytes.iter().all(|&byte| byte == 0));

    for _step in 0usize..20 {
        session.submit_words(CMD_ADVANCE_XMA_READ, 0xF2, &[1, 4], 0);
        read_xma_engine().service_all_voices(&mut Vec::new());
        let s = snapshot_global_slot(1);
        if s.bits(2, 31, 1) == 1 && s.is_writable() {
            break;
        }
    }
    let produced_of = || {
        let eng = read_xma_engine();
        acquire_unpoisoned(&eng.slots[1].voice_lock)
            .as_ref()
            .map(|v| v.stats.emitted_frames)
    };
    assert_eq!(produced_of(), Some(26 * RING_BLOCK_SAMPLES));
    let done_snap = snapshot_global_slot(1);
    assert_eq!(done_snap.valid_input_mask(), 0);
    assert_eq!(done_snap.error_status(), XMA_ERR_INPUT_INVALID);

    patch_global_slot_bits(1, 9, 0, 5, 3);
    session.submit_words(CMD_ADVANCE_XMA_READ, 0xF3, &[1, u32::MAX], 0);
    assert_eq!(snapshot_global_slot(1).bits(9, 0, 5), 2);

    {
        let eng = read_xma_engine();
        let _lk = acquire_unpoisoned(&eng.slots[1].reg_lock);
        let ch = eng.context_ptr(1).unwrap();
        ch.store_word(6, in_dev);
        ch.merge_bits(1, 0, 12, 2);
        ch.merge_bits(0, 21, 1, 1);
    }
    read_xma_engine().service_all_voices(&mut Vec::new());
    assert!(produced_of().unwrap() > 26 * RING_BLOCK_SAMPLES);
    let refilled = snapshot_global_slot(1);
    assert_eq!(refilled.current_input(), 1);
    assert_eq!(refilled.bits(2, 26, 6), 0);

    session.submit_words(CMD_DISABLE_XMA, 0xF4, &[1], 0);
    assert_eq!(produced_of(), None);
    drop(session);
    ApuFree(in_mem);
    ApuFree(out_mem);
    release_shape();
}

/// Verifies overlap carry tickets transfer across shared and copied overlap buffers.
#[test]
fn overlap_carry_tickets_transfer_across_shared_and_copied_buffers() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let (in_mem, in_dev) = alloc_apu_slab(0x1000, 0x800, 1);
    let stream = make_silent_xma_packets();
    // SAFETY: 4 KiB slab holds 2 packets.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), in_mem.cast(), stream.len()) };
    let (ovl_mem, ovl_dev) = alloc_apu_slab(0x100, 0x80, 2);
    // SAFETY: 256-byte overlap slab.
    unsafe { ovl_mem.cast::<u8>().write_bytes(0x55, 0x100) };

    let mut ctx_regs = [0u32; 16];
    let hw = HwContextPtr(ctx_regs.as_mut_ptr());
    hw.store_word(0, 2 | (1 << 20) | (4 << 22));
    hw.store_word(1, (1 << 31) | (3 << 27));
    hw.store_word(2, 32);
    hw.store_word(5, in_dev);
    hw.store_word(8, ovl_dev);

    let mut voice = make_queued_voice(VecDeque::new(), false);
    let reg_lk = Mutex::new(MixerStats::default());
    let mut regs = SyncedRegs::open(hw, &reg_lk);
    for _turn in 0usize..32 {
        if !decode_one_xma_frame(&mut regs, &mut voice) || voice.exhausted {
            break;
        }
    }
    assert!(voice.exhausted);
    assert_eq!(voice.pcm_queue.len(), 6 * xma::FRAME_SAMPLES);

    // SAFETY: 256-byte overlap slab live.
    let stamped = unsafe { std::slice::from_raw_parts(ovl_mem.cast::<u8>(), 0x100) }.to_vec();
    assert_eq!((&stamped[..4], stamped[4]), (&OVERLAP_TAG[..], 1));
    assert!(stamped[OVERLAP_TOKEN_BYTES..].iter().all(|&b| b == 0x55));

    let next_regs = make_overlap_regs(ovl_dev);
    assert!(claim_overlap_state(next_regs, 1, 48_000).is_some());
    assert!(claim_overlap_state(next_regs, 1, 48_000).is_none());

    assert!(stash_overlap_state(
        regs.snap(),
        voice.decoder.as_ref().unwrap()
    ));
    assert!(claim_overlap_state(next_regs, 2, 48_000).is_none());

    let (dup_mem, dup_dev) = alloc_apu_slab(0x100, 0x80, 2);
    // SAFETY: both buffers are 256 bytes.
    unsafe { std::ptr::copy_nonoverlapping(ovl_mem.cast::<u8>(), dup_mem.cast::<u8>(), 0x100) };
    assert!(claim_overlap_state(make_overlap_regs(dup_dev), 1, 48_000).is_some());

    ApuFree(in_mem);
    ApuFree(ovl_mem);
    ApuFree(dup_mem);
}

/// Verifies bounded carry vault evicts oldest entry and fails closed on stale token.
#[test]
fn overlap_carry_vault_evicts_oldest_and_fails_closed() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let (old_mem, old_dev) = alloc_apu_slab(0x100, 0x80, 2);
    let (new_mem, new_dev) = alloc_apu_slab(0x100, 0x80, 2);
    reset_carry_vault();

    let dec = xma::Decoder::new(1, 48_000);
    let old_regs = make_overlap_regs(old_dev);
    let new_regs = make_overlap_regs(new_dev);
    assert!(stash_overlap_state(old_regs, &dec));
    for _ in 0..MAX_CARRY_ENTRIES {
        // SAFETY: clear token so each store creates a fresh vault entry.
        unsafe { new_mem.cast::<u8>().write_bytes(0, OVERLAP_TOKEN_BYTES) };
        assert!(stash_overlap_state(new_regs, &dec));
    }
    assert_eq!(
        acquire_unpoisoned(&CARRY_VAULT).stored.len(),
        MAX_CARRY_ENTRIES
    );
    assert!(claim_overlap_state(old_regs, 1, 48_000).is_none());
    // SAFETY: overlap slab live.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(old_mem.cast::<u8>(), 4) },
        [0; 4]
    );
    assert!(claim_overlap_state(new_regs, 1, 48_000).is_some());
    assert!(claim_overlap_state(new_regs, 1, 48_000).is_none());
    reset_carry_vault();
    ApuFree(old_mem);
    ApuFree(new_mem);
}

/// Verifies releasing SHAPE contexts clears all cached overlap carries.
#[test]
fn releasing_shape_contexts_clears_carry_vault() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let _req = alloc_shape([0, 0, 0, 0, 2, 0]);
    let (buf_mem, buf_dev) = alloc_apu_slab(0x100, 0x80, 2);
    let regs = make_overlap_regs(buf_dev);
    assert!(stash_overlap_state(regs, &xma::Decoder::new(1, 48_000)));
    assert!(!acquire_unpoisoned(&CARRY_VAULT).stored.is_empty());

    release_shape();
    assert!(acquire_unpoisoned(&CARRY_VAULT).stored.is_empty());
    assert!(claim_overlap_state(regs, 1, 48_000).is_none());
    ApuFree(buf_mem);
}

/// Verifies loop end subframe truncation and loop start subframe skip apply cleanly.
#[test]
fn loop_truncation_and_loop_start_skip_apply_to_their_own_frames() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let (in_mem, in_dev) = alloc_apu_slab(0x1000, 0x800, 1);
    let stream = make_silent_xma_packets();
    // SAFETY: 4 KiB slab holds 2 packets.
    unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), in_mem.cast(), stream.len()) };

    let (f0, f1, f2) = (32u32, 63u32, 94u32);
    let mut ctx_regs = [0u32; 16];
    let hw = HwContextPtr(ctx_regs.as_mut_ptr());
    hw.store_word(0, 2 | (1 << 12) | (1 << 20) | (4 << 22));
    hw.store_word(1, (1 << 31) | (3 << 27) | (1 << 12) | (2 << 17));
    hw.store_word(2, f0);
    hw.store_word(3, f0);
    hw.store_word(4, f1);
    hw.store_word(5, in_dev);

    let mut voice = make_queued_voice(VecDeque::new(), false);
    let reg_lk = Mutex::new(MixerStats::default());
    let mut regs = SyncedRegs::open(hw, &reg_lk);
    let mut step = |want_next: u32| -> usize {
        let before = voice.pcm_queue.len();
        assert!(decode_one_xma_frame(&mut regs, &mut voice));
        assert_eq!(hw.load_bits(2, 0, 26), want_next);
        voice.pcm_queue.len() - before
    };

    let sf = xma::SUBFRAME_SAMPLES;
    assert_eq!(step(f1), 4 * sf);
    assert_eq!(step(f0), 2 * sf);
    assert_eq!(hw.load_bits(0, 12, 8), 0);
    assert_eq!(step(f1), 2 * sf);
    assert_eq!(step(f2), 4 * sf);
    ApuFree(in_mem);
}

/// Verifies bounded ACP message queue tracks dropped count across overflow.
#[test]
fn acp_message_queue_counts_drops_on_overflow() {
    let session = AcpSession::open(16, 2);
    session.submit_words(CMD_REGISTER_MESSAGES, 0, &[MSG_COMMAND_COMPLETED], 0);
    for id in 1..=4u64 {
        session.submit_words(12, id, &[], 0);
    }
    assert_eq!(session.pending(), 2);
    let mut msg = empty_msg();
    assert!(session.pop(&mut msg));
    assert!(session.pop(&mut msg));
    session.submit_words(12, 5, &[], 0);
    assert!(session.pop(&mut msg));
    assert_eq!({ msg.dropped }, 2);
}

/// Verifies FMOD-style SHAPE allocation, ACP connect/register/notify/disconnect sequence.
#[test]
fn fmod_startup_and_notification_word_flow() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let shape = alloc_shape([512, 0, 0, 1024, 512, 0]);
    assert_eq!(size_of::<ShapeContexts>(), 96);
    let ptrs = shape.arrays;
    assert!(!ptrs[0].is_null() && ptrs[1].is_null() && !ptrs[3].is_null() && !ptrs[4].is_null());
    // SAFETY: 512 SRC contexts of 32 bytes each.
    unsafe { ptrs[0].cast::<u8>().write_bytes(0, 512 * 32) };

    let (notify_mem, notify_dev) = alloc_apu_slab(16, 16, 1);
    let session = AcpSession::open(0x804, 0x804);
    session.submit_words(CMD_REGISTER_MESSAGES, 1, &[0xFE], notify_dev);
    // SAFETY: notification word written volatile by `acp_submit`.
    assert_eq!(unsafe { notify_mem.cast::<u32>().read_volatile() }, 1);

    let mut msg = empty_msg();
    assert!(session.pop(&mut msg));
    assert_eq!({ (msg.kind, msg.dropped) }, (MSG_COMMAND_COMPLETED, 0));
    assert_eq!(u64::from_le_bytes(msg.data[4..12].try_into().unwrap()), 1);
    assert!(!session.pop(&mut msg));
    assert_eq!(session.disconnect(), S_OK);
    assert_eq!(session.pending(), 1);
    drop(session);
    ApuFree(notify_mem);
    release_shape();
}

/// Verifies wrapped `VecDeque` PCM slices serialize little-endian and record peak sample.
#[test]
fn wrapped_pcm_deque_serializes_le_and_records_peak_magnitude() {
    let _guard = acquire_unpoisoned(&GLOBAL_AUDIO_LOCK);
    let (ring_mem, ring_dev) = alloc_apu_slab(0x400, 0x100, 2);
    let mut ctx_regs = [0u32; 16];
    let hw = HwContextPtr(ctx_regs.as_mut_ptr());
    hw.store_word(0, 2 << 22);
    hw.store_word(1, (1 << 31) | (3 << 27));
    hw.store_word(7, ring_dev);
    hw.store_word(9, 1);

    let mut q = VecDeque::with_capacity(RING_BLOCK_SAMPLES + 16);
    let pad = q.capacity() - 32;
    q.extend(std::iter::repeat_n(0i16, pad));
    for i in 0..16i16 {
        q.push_back((i - 64) * 10);
    }
    q.drain(..pad);
    for i in 16..(RING_BLOCK_SAMPLES as i16) {
        q.push_back((i - 64) * 10);
    }
    let (a, b) = q.as_slices();
    assert!(!a.is_empty() && !b.is_empty());

    let mut voice = make_queued_voice(q, true);
    let reg_lk = Mutex::new(MixerStats::default());
    assert!(emit_single_ring_block(hw, &mut voice, &reg_lk));
    assert_eq!((voice.pcm_queue.len(), voice.stats.peak_sample), (0, 640));

    // SAFETY: ring slab is live.
    let written = unsafe { std::slice::from_raw_parts(ring_mem.cast::<u8>(), RING_BLOCK_BYTES) };
    for (i, pair) in written.as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(i16::from_le_bytes(*pair), ((i as i16) - 64) * 10);
    }
    ApuFree(ring_mem);
}

/// Verifies `acphal.h` and `apu.h` console ABI struct layouts.
#[test]
fn verify_console_audio_struct_layouts() {
    assert_layout!(ShapeContexts, 0x60, { counts: 0, arrays: 24, apu: 72 });
    assert_layout!(Message, 0x1C, { kind: 0, dropped: 4, usec: 8, data: 12 });
    assert_layout!(
        ApuHeapState,
        0x14,
        {
            free_bytes: 0,
            allocated_bytes: 4,
            lost_bytes: 8,
            largest_free_bytes: 12,
            allocation_count: 16,
        }
    );
}
