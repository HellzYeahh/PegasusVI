//! Diagnostics: the title bytes of the ring members the GPU owns should
//! only change at their events. The CPU writes them only inside write
//! locks (the instance rings, the rings of `gbuf_ring_create_rw_uav3_q`) or
//! never after the creation (the shallow-water rings), and shader writes
//! stay on the card. So a hash taken at the creation and at every write
//! lock's close holds until the next event. Once a frame, every member
//! with no write window open is hashed again; a different hash is a CPU
//! write we never saw, reported once per creation chain.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::window::windows;
use super::{BookEntry, registry};

/// What the check counted.
struct Counted {
    /// Members hashed again (per frame).
    again: AtomicU64,
    /// Bytes read for hashes (per frame).
    read: AtomicU64,
    /// Members whose bytes moved with no event, since the start.
    moved: AtomicU64,
    /// Hashes that could not be taken, since the start.
    unreadable: AtomicU64,
}

static COUNTED: Counted = Counted {
    again: AtomicU64::new(0),
    read: AtomicU64::new(0),
    moved: AtomicU64::new(0),
    unreadable: AtomicU64::new(0),
};

/// A taken ring member, the only buffers this check follows.
fn watched(buf: &BookEntry) -> bool {
    buf.gpu_owned && buf.in_ring
}

/// The events a hash belongs to: write locks opened plus closed.
fn events(buf: &BookEntry) -> u64 {
    buf.write_lock_count + buf.close_uploads_sent
}

/// A hash of the title's `[at, at + bytes)` as it is now, or `None` when
/// some page of it cannot be read.
fn hash_title(at: usize, bytes: usize) -> Option<u64> {
    let mut copy = vec![0u8; bytes];
    if !crate::host::read_title(at as *const u8, &mut copy) {
        return None;
    }
    COUNTED.read.fetch_add(bytes as u64, Relaxed);
    Some(crate::bufobj::check::hash(&copy))
}

/// Whether an open write window shares a byte with the member.
fn window_open(at: usize, bytes: usize) -> bool {
    windows().bytes_in(at, at + bytes) > 0
}

/// The member at `at` holds the bytes its latest event left: hash them
/// and keep the hash with that event count.
pub(super) fn hash_now(at: usize) {
    let found = registry()
        .get(&at)
        .filter(|buf| watched(buf))
        .map(|buf| (buf.bytes, events(buf)));
    let Some((bytes, at_events)) = found else {
        return;
    };
    let hash = hash_title(at, bytes);
    if hash.is_none() {
        COUNTED.unreadable.fetch_add(1, Relaxed);
    }
    if let Some(buf) = registry().get_mut(&at) {
        buf.last_hash = Some((at_events, hash));
    }
}

/// Once a frame (`crate::bufobj::check::rehash_unlocked`): every watched member with
/// a kept hash and no open window is hashed again and compared. A window
/// opening, or another event, while it is read leaves it unjudged.
pub(crate) fn rehash_closed() {
    // (memory, bytes, events at the hash, the hash)
    let due: Vec<(usize, usize, u64, u64)> = registry()
        .iter()
        .filter(|(_, buf)| watched(buf))
        .filter_map(|(&at, buf)| match buf.last_hash {
            Some((at_events, Some(kept))) => Some((at, buf.bytes, at_events, kept)),
            _ => None,
        })
        .collect();
    for (at, bytes, at_events, kept) in due {
        if window_open(at, bytes) {
            continue;
        }
        let hash = hash_title(at, bytes);
        COUNTED.again.fetch_add(1, Relaxed);
        let unchanged_events = registry()
            .get(&at)
            .is_some_and(|buf| events(buf) == at_events);
        if !unchanged_events || window_open(at, bytes) {
            continue;
        }
        if hash.is_some_and(|hash| hash != kept) {
            moved(at);
        }
    }
}

/// The member at `at` changed with no event: counted, reported once per
/// creation chain, and hashed afresh.
fn moved(at: usize) {
    const TEXT: &str = concat!(
        "write-combined heap: a ring member the GPU owns changed in title memory ",
        "with no event of the title's ",
        "(a CPU write with no lock; said once per creation chain; counted)",
    );
    static REPORTED: Mutex<Vec<[u64; crate::writers::CHAIN_DEPTH]>> = Mutex::new(Vec::new());
    COUNTED.moved.fetch_add(1, Relaxed);
    let found = registry()
        .get(&at)
        .map(|buf| (buf.bytes, buf.bind_flags, buf.creator));
    let Some((bytes, flags, chain)) = found else {
        return;
    };
    hash_now(at);
    let new_chain = {
        let mut reported = REPORTED
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let known = reported.iter().any(|c| *c == chain);
        if !known {
            reported.push(chain);
        }
        !known
    };
    if !new_chain {
        return;
    }
    let made_by = crate::writers::chain_text(&chain);
    tracing::warn!(
        address = format_args!("{at:#x}"),
        size = bytes,
        bind = format_args!("{flags:#x}"),
        created_by = made_by,
        "{TEXT}"
    );
}

/// The check's line, printed with the taken buffers' lines.
pub(super) fn line(frame_count: f64) {
    // The per-frame counters reset only when the line is printed: the
    // arguments are evaluated by the macro, after its level check.
    tracing::debug!(
        "  write-combined heap, taken ring members checked per frame: {again:.1} hashed again \
         ({mb:.2} MB read for hashes in all); since the start {moved} whose title bytes changed \
         with no event (expected 0), {unreadable} hashes not taken (bytes not readable)",
        again = COUNTED.again.swap(0, Relaxed) as f64 / frame_count,
        mb = COUNTED.read.swap(0, Relaxed) as f64 / 1e6 / frame_count,
        moved = COUNTED.moved.load(Relaxed),
        unreadable = COUNTED.unreadable.load(Relaxed),
    );
}
