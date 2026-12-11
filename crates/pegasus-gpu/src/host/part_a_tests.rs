//! Pins for the parts of the host that run without a card: state masks,
//! the background-work switch, the sweep gate, the spare-chunk keeper, the
//! container reuse rule, the copy-queue counters and the list counters.
//! Written against the code before its move out of `host.rs`; the expected
//! values must not change with the move.

use std::sync::Mutex;
use std::sync::atomic::Ordering;

use super::*;

/// The counters below are process-wide; tests that read them take this.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn console_state_bits_are_masked_off() {
    assert_eq!(pc_state(0), 0);
    assert_eq!(pc_state(u32::MAX), 0x01ff_ffff);
    assert_eq!(pc_state(0x0200_0000), 0);
    assert_eq!(pc_state(0x8000_0040), 0x40);
    assert_eq!(pc_state(0x0100_0000), 0x0100_0000);
}

#[test]
fn texture_states_drop_buffer_only_bits() {
    assert_eq!(texture_state(u32::MAX), 0x01ff_ffff & !0x303);
    for buffer_only in [0x1, 0x2, 0x100, 0x200] {
        assert_eq!(texture_state(buffer_only), 0, "{buffer_only:#x}");
        assert_eq!(texture_state(buffer_only | 0x40), 0x40, "{buffer_only:#x}");
    }
    for kept in [0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x400, 0x800, 0x1000] {
        assert_eq!(texture_state(kept), kept, "{kept:#x}");
    }
    assert_eq!(texture_state(0xfe00_0004), 0x4);
}

#[test]
fn background_switch_falls_back_to_the_vendor_for_unknown_words() {
    for odd in ["yes", "3", "no", "cache", "-1"] {
        assert_eq!(resolve_d3d_bg_opt(Some(odd), true), (true, false), "{odd}");
        assert_eq!(
            resolve_d3d_bg_opt(Some(odd), false),
            (false, false),
            "{odd}"
        );
    }
    assert_eq!(resolve_d3d_bg_opt(Some("  "), true), (true, false));
    assert_eq!(resolve_d3d_bg_opt(Some("NoCache"), false), (true, true));
}

#[test]
fn sweep_gate_waits_out_the_settle_time_only_when_behind() {
    for now in [0, 5, 1_000_000] {
        assert!(should_sweep_before_submit(false, now, now));
        assert!(should_sweep_before_submit(false, now, 0));
    }
    assert!(!should_sweep_before_submit(true, 0, 0));
    assert!(!should_sweep_before_submit(true, 7 + SWEEP_SETTLE_MS, 7));
    assert!(should_sweep_before_submit(true, 8 + SWEEP_SETTLE_MS, 7));
    // A clock behind the last sweep (a racing writer) does not sweep.
    assert!(!should_sweep_before_submit(true, 3, 9));
}

#[test]
fn spare_hands_back_the_last_thing_given_of_that_size() {
    let mut spare = Spare::<u32>::new();
    assert_eq!(spare.take(64), None);
    assert_eq!(spare.give(1, 64, 1000), None);
    assert_eq!(spare.give(2, 128, 1000), None);
    assert_eq!(spare.give(3, 64, 1000), None);
    assert_eq!(spare.bytes, 256);
    assert_eq!(spare.take(64), Some(3));
    assert_eq!(spare.bytes, 192);
    assert_eq!(spare.take(32), None);
    assert_eq!(spare.take(64), Some(1));
    assert_eq!(spare.take(64), None);
    assert_eq!(spare.take(128), Some(2));
    assert_eq!(spare.bytes, 0);
    assert!(spare.kept.is_empty());
}

#[test]
fn spare_keeps_up_to_its_most_and_returns_the_rest() {
    let mut spare = Spare::<u32>::new();
    assert_eq!(spare.give(1, 600, 1000), None);
    // Exactly at the most is kept; one byte past is not.
    assert_eq!(spare.give(2, 400, 1000), None);
    assert_eq!(spare.bytes, 1000);
    assert_eq!(spare.give(3, 1, 1000), Some(3));
    assert_eq!(spare.bytes, 1000);
    assert_eq!(spare.give(4, 2000, 1000), Some(4));
    // The order of what is kept is the order given.
    let order: Vec<u32> = spare.kept.iter().map(|&(t, _)| t).collect();
    assert_eq!(order, [1, 2]);
    assert_eq!(spare.take(600), Some(1));
    let order: Vec<u32> = spare.kept.iter().map(|&(t, _)| t).collect();
    assert_eq!(order, [2]);
}

#[test]
fn scratch_and_target_sizes() {
    assert_eq!(TARGET_SLOTS, 8);
    assert_eq!(SCRATCH_CHUNK, 4 << 20);
    assert_eq!(SCRATCH_FIRST, 256 << 10);
    assert_eq!(SPARE_MOST, 128 << 20);
    assert_eq!(SCRATCH_ON_CARD.len(), 2);
    assert_eq!(PREPARING.len(), 2);
    assert_eq!(MADE.len(), 6);
    assert_eq!(ALIVE.len(), 8);
    assert_eq!(LISTS.len(), 4);
}

#[test]
fn reuse_keeps_small_capacity_and_drops_large() {
    let limit = KEEP_BYTES / size_of::<u64>();
    let mut small: Vec<u64> = Vec::with_capacity(16);
    small.extend([1, 2, 3]);
    let kept = small.capacity();
    small.clear_keeping_room();
    assert!(small.is_empty());
    assert_eq!(small.capacity(), kept);
    // At the bound exactly, the capacity is kept.
    let mut edge: Vec<u64> = Vec::with_capacity(limit);
    if edge.capacity() == limit {
        edge.push(1);
        edge.clear_keeping_room();
        assert_eq!(edge.capacity(), limit);
    }
    let mut large: Vec<u64> = Vec::with_capacity(limit + 1);
    large.push(9);
    large.clear_keeping_room();
    assert!(large.is_empty());
    assert_eq!(large.capacity(), 0);

    let mut map: FastMap<u64, u64> = FastMap::default();
    map.insert(1, 2);
    let cap = map.capacity();
    map.clear_keeping_room();
    assert!(map.is_empty());
    assert_eq!(map.capacity(), cap);
    let mut big: FastMap<u64, u64> = FastMap::default();
    big.reserve(KEEP_BYTES / 16 + 1);
    big.insert(1, 2);
    big.clear_keeping_room();
    assert!(big.is_empty());
    assert_eq!(big.capacity(), 0);

    let mut set: FastSet<u64> = FastSet::default();
    set.insert(4);
    let cap = set.capacity();
    set.clear_keeping_room();
    assert!(set.is_empty());
    assert_eq!(set.capacity(), cap);
    let mut big_set: FastSet<u64> = FastSet::default();
    big_set.reserve(KEEP_BYTES / 8 + 1);
    big_set.insert(4);
    big_set.clear_keeping_room();
    assert!(big_set.is_empty());
    assert_eq!(big_set.capacity(), 0);

    // A std map with the default hasher is reused the same way.
    let mut std_map: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    std_map.reserve(KEEP_BYTES / 8 + 1);
    std_map.clear_keeping_room();
    assert_eq!(std_map.capacity(), 0);
}

#[test]
fn copy_classes_index_their_counter_pairs() {
    assert_eq!(SendKind::HeapFeed as usize, 0);
    assert_eq!(SendKind::Object as usize, 1);
    assert_eq!(SendKind::TakenBuffer as usize, 2);
    assert_eq!(SendKind::Pieces as usize, 3);
    assert_eq!(COPY_CLASSES, 4);
    assert_eq!(COPY_LIST_COUNT, 8);
    assert_eq!(COPY_SIGNAL_COUNT, 9);
    assert_eq!(COPY_COUNTS.len(), 10);
    assert_eq!(COPY_WAITS.len(), 2);
}

#[test]
fn copy_line_takes_and_clears_its_counters() {
    let _serial = serial();
    for (i, c) in COPY_COUNTS.iter().enumerate() {
        c.store(i as u64 + 1, Ordering::Relaxed);
    }
    COPY_WAITS[0].store(3, Ordering::Relaxed);
    COPY_WAITS[1].store(1, Ordering::Relaxed);
    copy_line(2.0);
    assert!(COPY_COUNTS.iter().all(|c| c.load(Ordering::Relaxed) == 0));
    assert!(COPY_WAITS.iter().all(|c| c.load(Ordering::Relaxed) == 0));
    // Nothing to say: stays quiet and leaves everything at zero.
    copy_line(1.0);
    assert!(COPY_COUNTS.iter().all(|c| c.load(Ordering::Relaxed) == 0));
    // The waits alone are enough to be taken.
    COPY_WAITS[1].store(4, Ordering::Relaxed);
    copy_line(1.0);
    assert_eq!(COPY_WAITS[1].load(Ordering::Relaxed), 0);
}

#[test]
fn counted_lists_count_alive_and_never_reset() {
    let _serial = serial();
    let alive = ALIVE[0].load(Ordering::Relaxed);
    let fresh = LISTS[3].load(Ordering::Relaxed);
    let a = Counted::new();
    let later = Counted::new();
    assert_eq!(ALIVE[0].load(Ordering::Relaxed), alive + 2);
    assert_eq!(LISTS[3].load(Ordering::Relaxed), fresh + 2);
    a.used();
    a.used();
    assert_eq!(LISTS[3].load(Ordering::Relaxed), fresh + 1);
    drop(a);
    assert_eq!(ALIVE[0].load(Ordering::Relaxed), alive + 1);
    assert_eq!(LISTS[3].load(Ordering::Relaxed), fresh + 1);
    // Dropped before its first reset: no longer counted as fresh.
    drop(later);
    assert_eq!(ALIVE[0].load(Ordering::Relaxed), alive);
    assert_eq!(LISTS[3].load(Ordering::Relaxed), fresh);
}

#[test]
fn private_memory_is_read() {
    assert!(resident_private_bytes() > 0);
    #[cfg(feature = "diagnostics")]
    assert!(commit_bytes() > 0);
}

#[test]
fn every_read_shares_one_class() {
    assert_eq!(TEXTURE_READ, 0xe0);
}

#[test]
fn single_state_bits_classify_as_written_or_read() {
    // What each legacy state bit alone is noted as: itself when it writes
    // the texture, the shared read class otherwise.
    const BY_BIT: [u32; 32] = [
        0xe0, 0xe0, 0x4, 0x8, 0x10, 0xe0, 0xe0, 0xe0, 0x100, 0xe0, 0x400, 0xe0, 0x1000, 0xe0, 0xe0,
        0xe0, 0xe0, 0x2_0000, 0xe0, 0x8_0000, 0xe0, 0xe0, 0x40_0000, 0x80_0000, 0xe0, 0xe0, 0xe0,
        0xe0, 0xe0, 0xe0, 0xe0, 0xe0,
    ];
    for (bit, &class) in BY_BIT.iter().enumerate() {
        assert_eq!(use_class(1 << bit), class, "bit {bit}");
    }
    assert_eq!(use_class(0), 0xe0);
    assert_eq!(use_class(TEXTURE_READ), 0xe0);
    assert_eq!(use_class(0x40 | 0x80 | 0x800), 0xe0);
    // A state that both writes and reads is kept whole.
    assert_eq!(use_class(0x8 | 0x40), 0x48);
    assert_eq!(use_class(0x10 | 0x20), 0x30);
    assert_eq!(use_class(0x800 | 0x1000), 0x1800);
    assert_eq!(use_class(u32::MAX), u32::MAX);
    assert_eq!(use_class(0x01ff_ffff), 0x01ff_ffff);
}

#[test]
fn use_classes_over_every_host_state() {
    // Every state `pc_state` lets through: any write bit keeps the state.
    const WRITES: u32 =
        0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x40_0000 | 0x80_0000;
    for state in 0..1u32 << 25 {
        let want = if state & WRITES != 0 { state } else { 0xe0 };
        assert_eq!(use_class(state), want, "{state:#x}");
    }
}

#[test]
fn texture_flags_strip_the_states_they_forbid() {
    // The bits dropped for each combination of the four flags that matter
    // (render target 0x1, depth 0x2, unordered access 0x4, shader resource
    // denied 0x8), as `legal_for(flags, u32::MAX)` leaves them.
    const DROPPED: [u32; 16] = [
        0x3c, 0x38, 0x0c, 0x08, 0x34, 0x30, 0x04, 0x00, 0xfc, 0xf8, 0xcc, 0xc8, 0xf4, 0xf0, 0xc4,
        0xc0,
    ];
    for (flags, &dropped) in DROPPED.iter().enumerate() {
        let flags = flags as u32;
        assert_eq!(legal_for(flags, u32::MAX), !dropped, "flags {flags:#x}");
        // Flag bits above the four are ignored.
        for high in [0x10, 0x20, 0x40, 0x80, 0x100, 0x8000_0000, 0xffff_fff0] {
            assert_eq!(
                legal_for(flags | high, u32::MAX),
                !dropped,
                "flags {:#x}",
                flags | high
            );
        }
        // Bit by bit: a state keeps exactly its bits that are not dropped.
        assert_eq!(legal_for(flags, 0), 0);
        for bit in 0..32 {
            let state = 1u32 << bit;
            assert_eq!(
                legal_for(flags, state),
                state & !dropped,
                "flags {flags:#x} bit {bit}"
            );
        }
        for state in [0x48, 0xe0, 0x3c, 0x0123_4567, 0x01ff_ffff, 0xdead_beef] {
            assert_eq!(
                legal_for(flags, state),
                state & !dropped,
                "flags {flags:#x} {state:#x}"
            );
        }
    }
    // A depth target that also allows unordered access keeps both.
    assert_eq!(legal_for(0x2 | 0x4, 0x8 | 0x10), 0x18);
    // The texture-state and class chain `draw.rs` asks for.
    assert_eq!(use_class(legal_for(0x1, texture_state(0x4 | 0x40))), 0x44);
    assert_eq!(use_class(legal_for(0x0, texture_state(0x4 | 0x40))), 0xe0);
    assert_eq!(use_class(legal_for(0x8, texture_state(0x40 | 0x80))), 0xe0);
}

#[test]
fn a_transition_borrows_its_resource_for_every_subresource() {
    static STAND_IN: u64 = 0;
    let raw = std::ptr::from_ref(&STAND_IN)
        .cast_mut()
        .cast::<std::ffi::c_void>();
    // SAFETY: a stand-in pointer that is never called through and never
    // released (the wrapper is not dropped).
    let resource = std::mem::ManuallyDrop::new(unsafe {
        <ID3D12Resource as windows::core::Interface>::from_raw(raw)
    });
    let barrier = transition(
        &resource,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    assert_eq!(barrier.Type, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION);
    assert_eq!(barrier.Flags, D3D12_RESOURCE_BARRIER_FLAG_NONE);
    // SAFETY: a transition barrier fills the transition member.
    let inner = unsafe { &barrier.Anonymous.Transition };
    assert_eq!(inner.Subresource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
    assert_eq!(inner.Subresource, 0xffff_ffff);
    assert_eq!(inner.StateBefore, D3D12_RESOURCE_STATE_COPY_DEST);
    assert_eq!(inner.StateAfter, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    let held = inner
        .pResource
        .as_ref()
        .map(windows::core::Interface::as_raw);
    assert_eq!(held, Some(raw));
}

#[test]
fn timing_and_keeping_constants() {
    assert_eq!(KEEP_BYTES, 256 << 10);
    assert_eq!(SWEEP_SETTLE_MS, 5000);
    assert_eq!(CARD_PASSES.len(), 3);
    #[cfg(not(feature = "aftermath"))]
    assert!(!aftermath_wanted());
    #[cfg(feature = "diagnostics")]
    assert_eq!(timing_run(), timing());
}

#[test]
fn step_sources_keep_their_order() {
    let order = [
        StepSource::RegionCopy,
        StepSource::WholeCopy,
        StepSource::TableFill,
        StepSource::RootFill,
        StepSource::UploadFill,
        StepSource::FootprintFill,
    ];
    for (i, from) in order.iter().enumerate() {
        assert_eq!(*from as usize, i, "{from:?}");
    }
    #[cfg(feature = "diagnostics")]
    {
        assert_eq!(StepSource::N, 6);
        assert_eq!(StepSource::ALL, order);
        let names = order.map(StepSource::label);
        assert_eq!(
            names,
            [
                "title buffer-region copies",
                "title whole-buffer copies",
                "fills for table constant views",
                "fills for root constant views not on 256 bytes",
                "fills of upload blocks",
                "fills of texture copy footprints",
            ]
        );
    }
}
