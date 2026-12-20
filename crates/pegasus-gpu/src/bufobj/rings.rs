//! Diagnostics for the title's write-locked ring buffers.
//!
//! Tracks the title's long-lived write-locked ring buffers (which remain locked
//! while render threads record and submit command lists) by sampling the
//! calling thread's title TLS flags and frame counters (`RingInputs`) on lock
//! open and on first command-list use under an open lock.

use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

use crate::{
    bufobj::BufferObject,
    wcheap::RingInputs,
    writers::{self, CHAIN_DEPTH},
};

static RING_WATCH_CFG: OnceLock<RingInputs> = OnceLock::new();

/// Installs the title TLS and counter offsets used by watched-ring diagnostics.
pub(crate) fn watch(cfg: RingInputs) {
    tracing::debug!(
        tls_slot = ?cfg.tls_slot,
        flags_off = format_args!("{:#x}", cfg.flags_offset),
        flags_mask = format_args!("{:#x}", cfg.flags_bits),
        live_ctr = format_args!("{:#x}", cfg.live_tick_at),
        snap_ctr = format_args!("{:#x}", cfg.snapshot_tick_at),
        "bufobj::rings: configured watched-ring TLS & counter probe"
    );
    let _ = RING_WATCH_CFG.set(cfg);
}

/// Checks whether instruction pointer `rip` belongs to the title executable image.
pub(crate) fn in_title(rip: u64) -> Option<bool> {
    let cfg = RING_WATCH_CFG.get()?;
    static TITLE_MOD_BASE: OnceLock<usize> = OnceLock::new();
    let title_mod = *TITLE_MOD_BASE.get_or_init(|| crate::writers::module_of(cfg.live_tick_at));
    if title_mod == 0 {
        return None;
    }
    Some(rip != 0 && crate::writers::module_of(rip as usize) == title_mod)
}

/// Formats a captured return-address chain with context if the nearest frame lies outside the title.
pub(crate) fn chain_label(frames: &[u64; CHAIN_DEPTH]) -> String {
    match frames[0] {
        0 => String::from("(no external frame)"),
        nearest if in_title(nearest) == Some(false) => {
            format!("(non-title caller) {}", writers::chain_text(frames))
        }
        _ => writers::chain_text(frames),
    }
}

#[derive(Default, Clone, Copy, Hash, PartialEq, Eq)]
struct ThreadRingProbe {
    tls_flags: Option<u8>,
    live_count: Option<u32>,
    snap_count: Option<u32>,
}

fn read_unaligned_opt<T: Copy>(va: usize) -> Option<T> {
    if va == 0 {
        return None;
    }
    // SAFETY: `va` points to a live title global, TLS block, or ring struct field.
    Some(unsafe { (va as *const T).read_unaligned() })
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
fn read_teb_tls_array() -> usize {
    let ptr: usize;
    // SAFETY: reads `TEB.ThreadLocalStoragePointer` at `gs:[0x58]` on Windows x86-64.
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
    ptr
}

#[cfg(not(all(target_arch = "x86_64", not(miri))))]
fn read_teb_tls_array() -> usize {
    0
}

fn sample_thread_probe() -> ThreadRingProbe {
    let Some(cfg) = RING_WATCH_CFG.get() else {
        return ThreadRingProbe::default();
    };
    let tls_flags = cfg.tls_slot.and_then(|slot| {
        let arr = read_teb_tls_array();
        if arr == 0 {
            return None;
        }
        let block_ptr = read_unaligned_opt::<usize>(arr + 8 * slot as usize)?;
        if block_ptr == 0 {
            return None;
        }
        read_unaligned_opt::<u8>(block_ptr + cfg.flags_offset).map(|raw| raw & cfg.flags_bits)
    });
    let live_count = read_unaligned_opt::<u32>(cfg.live_tick_at);
    let snap_count =
        read_unaligned_opt::<usize>(cfg.snapshot_tick_at).and_then(read_unaligned_opt::<u32>);
    ThreadRingProbe {
        tls_flags,
        live_count,
        snap_count,
    }
}

fn fmt_flags(tls_bits: Option<u8>) -> String {
    tls_bits.map_or_else(|| String::from("no-tls"), |bits| format!("flags={bits:#x}"))
}

fn fmt_opt_u32(val: Option<u32>) -> String {
    val.map_or_else(|| "?".to_owned(), |v| v.to_string())
}

fn fmt_ring_counter(counter: Option<u64>) -> String {
    counter.map_or_else(
        || "?".to_owned(),
        |raw| format!("{}@f{}", raw as u32, raw >> 32),
    )
}

#[derive(Clone, Copy)]
struct MemberOpenSnapshot {
    probe: ThreadRingProbe,
    ring_counter: u64,
}

struct TrackedRing {
    global_rva: usize,
    ring_ptr: usize,
    member_addrs: [usize; 3],
    member_count: u8,
    last_opens: [Option<MemberOpenSnapshot>; 3],
}

type OpenHistKey = (usize, Option<u8>, bool);
type UseHistKey = (usize, Option<Option<u8>>, Option<u8>, bool);

// The rings, the open counts and the use counts each have their own lock,
// and no call holds two: an open updates its ring and then its count, a use
// finds its ring and then counts.
static TRACKED_RINGS: Mutex<Vec<TrackedRing>> = Mutex::new(Vec::new());
static OPEN_COUNTS: Mutex<Option<HashMap<OpenHistKey, u64>>> = Mutex::new(None);
static USE_COUNTS: Mutex<Option<HashMap<UseHistKey, u64>>> = Mutex::new(None);
const SAMPLE_LOG_CAP: u64 = 4;

/// Adds one to `key`'s count in `table` and gives the new count.
fn count_one<K: std::hash::Hash + Eq>(table: &Mutex<Option<HashMap<K, u64>>>, key: K) -> u64 {
    let mut counts = table.lock().unwrap_or_else(|p| p.into_inner());
    let ctr = counts
        .get_or_insert_with(HashMap::new)
        .entry(key)
        .or_insert(0);
    *ctr += 1;
    *ctr
}

/// Records an open write lock on a watched ring buffer.
pub(crate) fn opened(
    global_rva: usize,
    ring_ptr: usize,
    member_idx: Option<u8>,
    member_addrs: [usize; 3],
    member_count: u8,
    ring_counter: u64,
) {
    let probe = sample_thread_probe();
    let counters_equal = probe.live_count.is_some() && probe.live_count == probe.snap_count;

    {
        let mut rings = TRACKED_RINGS.lock().unwrap_or_else(|p| p.into_inner());
        let entry = match rings.iter().position(|r| r.global_rva == global_rva) {
            Some(at) => &mut rings[at],
            None => {
                rings.push(TrackedRing {
                    global_rva,
                    ring_ptr,
                    member_addrs,
                    member_count,
                    last_opens: [None; 3],
                });
                rings.last_mut().expect("just pushed")
            }
        };
        if entry.member_addrs != member_addrs {
            entry.last_opens = [None; 3];
        }
        entry.ring_ptr = ring_ptr;
        entry.member_addrs = member_addrs;
        entry.member_count = member_count;
        // A member index past the three slots panics, as it always has;
        // the hooks pass one below the ring's count.
        if let Some(idx) = member_idx {
            entry.last_opens[usize::from(idx)] = Some(MemberOpenSnapshot {
                probe,
                ring_counter,
            });
        }
    }
    let seen_count = count_one(&OPEN_COUNTS, (global_rva, probe.tls_flags, counters_equal));

    if seen_count <= SAMPLE_LOG_CAP {
        let stack = writers::caller_chain();
        let mem_addr = member_idx.map_or(0, |m| member_addrs[usize::from(m)]);
        tracing::debug!(
            ring = format_args!("title+{global_rva:#x}"),
            member = ?member_idx,
            member_va = format_args!("{mem_addr:#x}"),
            thread = fmt_flags(probe.tls_flags),
            live = fmt_opt_u32(probe.live_count),
            snap = fmt_opt_u32(probe.snap_count),
            counter = fmt_ring_counter(Some(ring_counter)),
            caller = chain_label(&stack),
            "bufobj::rings: watched ring write-lock opened (first {SAMPLE_LOG_CAP} per key)"
        );
    }
}

/// Records the first command-list read of `object` while its write lock is still open.
pub(crate) fn used(member: &BufferObject, addr: u64, wanted: u64, granted: u64, user: &str) {
    let matched = {
        let tracked = TRACKED_RINGS.lock().unwrap_or_else(|p| p.into_inner());
        tracked.iter().find_map(|r| {
            // A count past the three slots panics here, as it always has.
            r.member_addrs[..usize::from(r.member_count)]
                .iter()
                .position(|&each| each == member.base)
                .map(|idx| (r.global_rva, r.ring_ptr, idx, r.last_opens[idx]))
        })
    };
    let Some((global_rva, ring_ptr, member_idx, open_snap)) = matched else {
        return;
    };

    let probe = sample_thread_probe();
    let stack = writers::title_chain_within::<48>();
    let from_title = in_title(stack[0]).unwrap_or(false);

    let key = (
        global_rva,
        open_snap.map(|s| s.probe.tls_flags),
        probe.tls_flags,
        from_title,
    );
    let seen_count = count_one(&USE_COUNTS, key);

    if seen_count > SAMPLE_LOG_CAP {
        return;
    }

    let cur_counter = read_unaligned_opt::<u64>(ring_ptr + 0x20);
    let obj_base = member.base as u64;
    let obj_len = member.bytes as u64;
    tracing::debug!(
        ring = format_args!("title+{global_rva:#x}"),
        member = member_idx,
        open_thread =
            open_snap.map_or_else(|| "unseen".to_owned(), |s| fmt_flags(s.probe.tls_flags)),
        open_live = fmt_opt_u32(open_snap.and_then(|s| s.probe.live_count)),
        open_snap = fmt_opt_u32(open_snap.and_then(|s| s.probe.snap_count)),
        open_ctr = fmt_ring_counter(open_snap.map(|s| s.ring_counter)),
        use_thread = fmt_flags(probe.tls_flags),
        use_live = fmt_opt_u32(probe.live_count),
        use_snap = fmt_opt_u32(probe.snap_count),
        cur_ctr = fmt_ring_counter(cur_counter),
        va = format_args!("{addr:#x}"),
        asked = wanted,
        kept = granted,
        who = user,
        base = format_args!("{obj_base:#x}"),
        len = obj_len,
        off = addr.wrapping_sub(obj_base),
        overflow = addr + wanted > obj_base + obj_len,
        caller = chain_label(&stack),
        "bufobj::rings: command list used watched ring member under open lock"
    );
}

fn histogram<K: Copy + Ord>(counts: &Mutex<Option<HashMap<K, u64>>>) -> Vec<(K, u64)> {
    let mut rows: Vec<_> = counts
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .flatten()
        .map(|(&key, &n)| (key, n))
        .collect();
    // Counts have been copied. Writers can proceed while we order and render them.
    rows.sort_unstable_by_key(|&(key, _)| key);
    rows
}

/// Emits cumulative watched-ring open and open-use histograms.
pub(crate) fn ring_report() {
    use crate::hostmem::report_list;
    use std::fmt::Write as _;
    let opens = report_list(
        histogram(&OPEN_COUNTS),
        ", ",
        "none",
        |out, ((rva, flags, eq), n)| {
            let same = if eq { " [live==snap]" } else { "" };
            write!(out, "title+{rva:#x} {}{same} x{n}", fmt_flags(flags))
        },
    );
    let uses = report_list(
        histogram(&USE_COUNTS),
        ", ",
        "none",
        |out, ((rva, open_f, use_f, is_title), n)| {
            let open = open_f.map_or_else(|| "unseen".to_owned(), fmt_flags);
            let origin = if is_title { "" } else { " [non-title]" };
            write!(
                out,
                "title+{rva:#x} open={open} use={}{origin} x{n}",
                fmt_flags(use_f)
            )
        },
    );

    tracing::debug!("  bufobj::rings: opens=[{}] | open-uses=[{}]", opens, uses,);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bufobj::ObjectHeap;

    #[test]
    fn histogram_is_ordered_and_independent_of_later_increments() {
        let counts = Mutex::new(None);
        assert!(histogram::<OpenHistKey>(&counts).is_empty());
        let a = (1, None, false);
        let b = (1, Some(0), true);
        for key in [b, a, b] {
            count_one(&counts, key);
        }
        let snapshot = histogram(&counts);
        std::thread::scope(|s| {
            s.spawn(|| count_one(&counts, a));
            assert_eq!(snapshot, [(a, 1), (b, 2)]);
        });
        assert_eq!(histogram(&counts), [(a, 2), (b, 2)]);
    }

    fn panics(work: impl FnOnce()) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).is_err()
    }

    /// As the old code (read, not run: it needs the diagnostics build): a
    /// member index past the three slots, or a member count past three,
    /// indexes out of bounds and panics. The hooks never pass either.
    #[test]
    fn a_member_or_count_past_three_slots_panics_as_before() {
        let member = BufferObject::track(
            0x7000_1000,
            0x100,
            0,
            0,
            ObjectHeap::WriteCombined,
            false,
            false,
        );
        let addrs = [member.base, 0x7000_2000, 0x7000_3000];
        // The ring object: its counter at +0x20 is read when a use is said.
        let ring = vec![0u64; 8];
        let ring_at = ring.as_ptr() as usize;
        assert!(!panics(|| opened(
            0x5a5a_0001,
            ring_at,
            Some(2),
            addrs,
            3,
            0
        )));
        assert!(panics(|| opened(
            0x5a5a_0002,
            ring_at,
            Some(3),
            addrs,
            3,
            0
        )));
        assert!(!panics(|| used(&member, member.base as u64, 4, 4, "test")));
        // The same ring, now said to have four members.
        assert!(!panics(|| opened(0x5a5a_0001, ring_at, None, addrs, 4, 0)));
        assert!(panics(|| used(&member, member.base as u64, 4, 4, "test")));
    }
}
