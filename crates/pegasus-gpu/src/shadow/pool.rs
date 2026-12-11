//! Snapshot buffers kept for reuse. Their pages are already touched, so a
//! reused buffer costs no page faults. A size window on reuse keeps a small
//! copy from taking the big buffer kept for the large heap (one run ended
//! with eight 174 MB buffers, 1.4 GB, that way).

use std::sync::Mutex;

/// Most bytes kept in all, and the largest single buffer kept.
pub(super) const SNAPSHOT_POOL_KEPT: usize = 64 << 20;

/// Most buffers kept.
const MOST_KEPT: usize = 8;

/// The kept buffers, largest first.
pub(super) static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes: the smallest kept one with
/// room for `n` and at most four times that (1 MiB at least), else a new
/// one.
pub(super) fn pooled(n: usize) -> Vec<u8> {
    let ceiling = (1 << 20).max(n.saturating_mul(4));
    let mut kept = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let mut best: Option<usize> = None;
    for (i, buffer) in kept.iter().enumerate() {
        let room = buffer.capacity();
        let fits = room >= n && room <= ceiling;
        if fits && best.is_none_or(|b| room < kept[b].capacity()) {
            best = Some(i);
        }
    }
    let mut buffer = best.map_or_else(|| Vec::with_capacity(n), |i| kept.swap_remove(i));
    buffer.clear();
    buffer
}

/// Returns a snapshot buffer. Empty buffers and buffers over
/// [`SNAPSHOT_POOL_KEPT`] are dropped. Of the buffers then held, only the
/// [`MOST_KEPT`] largest are considered, and they are kept largest first
/// while the total stays within [`SNAPSHOT_POOL_KEPT`]. Whatever is let go
/// is freed after the lock is released.
pub(super) fn give_back(buffer: Vec<u8>) {
    let room = buffer.capacity();
    if room == 0 || room > SNAPSHOT_POOL_KEPT {
        return;
    }
    let mut evicted = Vec::new();
    {
        let mut kept = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut all = std::mem::take(&mut *kept);
        all.push(buffer);
        all.sort_by_key(|b| std::cmp::Reverse(b.capacity()));
        let mut budget = SNAPSHOT_POOL_KEPT;
        for (rank, candidate) in all.into_iter().enumerate() {
            if rank < MOST_KEPT && candidate.capacity() <= budget {
                budget -= candidate.capacity();
                kept.push(candidate);
            } else {
                evicted.push(candidate);
            }
        }
    }
    drop(evicted);
}
