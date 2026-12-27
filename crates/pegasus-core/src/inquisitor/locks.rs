//! Lock-free lock-owner and contention registry.
//!
//! Instrument mutex / SRWLock acquisitions with:
//! ```ignore
//! let _wait = inquisitor::lock_wait_begin("HOST_SUBMIT_LOCK");
//! let guard = mutex.lock();
//! drop(_wait);
//! let _hold = inquisitor::lock_acquired("HOST_SUBMIT_LOCK");
//! ```
//! When Thread A stalls waiting on `"HOST_SUBMIT_LOCK"`, the 2 ms Watchdog
//! immediately resolves the exact owner TID B, owner hold duration, owner source
//! `file:line`, and walks BOTH Thread A's and Owner Thread B's live stacks!

use std::marker::PhantomData;
use std::panic::Location;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};

use super::config::is_enabled;
use super::{current_tid, qpc_now, qpc_to_ms};

const MAX_TRACKED_LOCKS: usize = 64;
const LOCK_MASK: usize = MAX_TRACKED_LOCKS - 1;
const MAX_TRACKED_WAITERS: usize = 64;

const STATE_EMPTY: u8 = 0;
const STATE_INIT: u8 = 1;
const STATE_READY: u8 = 2;

const SLOT_INACTIVE: u8 = u8::MAX;

/// Snapshot of an active lock contention pair (`waiter_tid` waiting on `owner_tid`).
#[derive(Debug, Clone, PartialEq)]
pub struct LockContentionInfo {
    pub lock_name: String,
    pub waiter_tid: u32,
    pub wait_ms: f32,
    pub waiter_location: String,
    pub owner_tid: Option<u32>,
    pub owner_hold_ms: f32,
    pub owner_location: Option<String>,
}

/// Snapshot of an actively held lock.
#[derive(Debug, Clone, PartialEq)]
pub struct LockHoldInfo {
    pub lock_name: String,
    pub owner_tid: u32,
    pub hold_ms: f32,
    pub owner_location: String,
}

struct LockHoldSlot {
    /// Immutable name-slot state (`0 = Empty`, `1 = Claiming`, `2 = Ready`).
    name_state: AtomicU8,
    name_ptr: AtomicUsize,
    name_len: AtomicUsize,
    /// Per-slot seqlock protecting owner/timestamp/location updates.
    seq: AtomicU64,
    owner_tid: AtomicU32,
    reentry: AtomicU32,
    acquire_qpc: AtomicU64,
    file_ptr: AtomicUsize,
    file_len: AtomicUsize,
    line: AtomicU32,
}

impl LockHoldSlot {
    const fn empty() -> Self {
        Self {
            name_state: AtomicU8::new(STATE_EMPTY),
            name_ptr: AtomicUsize::new(0),
            name_len: AtomicUsize::new(0),
            seq: AtomicU64::new(0),
            owner_tid: AtomicU32::new(0),
            reentry: AtomicU32::new(0),
            acquire_qpc: AtomicU64::new(0),
            file_ptr: AtomicUsize::new(0),
            file_len: AtomicUsize::new(0),
            line: AtomicU32::new(0),
        }
    }

    fn lock_name(&self) -> Option<&'static str> {
        if self.name_state.load(Ordering::Acquire) != STATE_READY {
            return None;
        }
        let ptr = self.name_ptr.load(Ordering::Relaxed);
        let len = self.name_len.load(Ordering::Relaxed);
        reconstruct_static_str(ptr, len)
    }

    fn read_hold(&self, now_qpc: u64) -> Option<LockHoldInfo> {
        let name = self.lock_name()?;
        for _ in 0..6 {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let owner_tid = self.owner_tid.load(Ordering::Relaxed);
            if owner_tid == 0 {
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Acquire) == s1 {
                    return None;
                }
                continue;
            }
            let acquire_qpc = self.acquire_qpc.load(Ordering::Relaxed);
            let file_ptr = self.file_ptr.load(Ordering::Relaxed);
            let file_len = self.file_len.load(Ordering::Relaxed);
            let line = self.line.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                let file = reconstruct_static_str(file_ptr, file_len).unwrap_or("<unknown>");
                return Some(LockHoldInfo {
                    lock_name: name.to_string(),
                    owner_tid,
                    hold_ms: qpc_to_ms(now_qpc.saturating_sub(acquire_qpc)),
                    owner_location: format!("{file}:{line}"),
                });
            }
        }
        None
    }
}

struct LockWaitSlot {
    /// `0 = Free`, `1 = Claimed`.
    claimed: AtomicU8,
    seq: AtomicU64,
    waiter_tid: AtomicU32,
    lock_name_ptr: AtomicUsize,
    lock_name_len: AtomicUsize,
    wait_start_qpc: AtomicU64,
    file_ptr: AtomicUsize,
    file_len: AtomicUsize,
    line: AtomicU32,
}

impl LockWaitSlot {
    const fn empty() -> Self {
        Self {
            claimed: AtomicU8::new(0),
            seq: AtomicU64::new(0),
            waiter_tid: AtomicU32::new(0),
            lock_name_ptr: AtomicUsize::new(0),
            lock_name_len: AtomicUsize::new(0),
            wait_start_qpc: AtomicU64::new(0),
            file_ptr: AtomicUsize::new(0),
            file_len: AtomicUsize::new(0),
            line: AtomicU32::new(0),
        }
    }

    fn read_waiter(&self, now_qpc: u64) -> Option<(&'static str, u32, f32, String)> {
        if self.claimed.load(Ordering::Acquire) == 0 {
            return None;
        }
        for _ in 0..6 {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let tid = self.waiter_tid.load(Ordering::Relaxed);
            if tid == 0 {
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Acquire) == s1 {
                    return None;
                }
                continue;
            }
            let name_ptr = self.lock_name_ptr.load(Ordering::Relaxed);
            let name_len = self.lock_name_len.load(Ordering::Relaxed);
            let wait_start = self.wait_start_qpc.load(Ordering::Relaxed);
            let file_ptr = self.file_ptr.load(Ordering::Relaxed);
            let file_len = self.file_len.load(Ordering::Relaxed);
            let line = self.line.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                let lock_name = reconstruct_static_str(name_ptr, name_len)?;
                let file = reconstruct_static_str(file_ptr, file_len).unwrap_or("<unknown>");
                let wait_ms = qpc_to_ms(now_qpc.saturating_sub(wait_start));
                return Some((lock_name, tid, wait_ms, format!("{file}:{line}")));
            }
        }
        None
    }
}

static LOCK_HOLDS: [LockHoldSlot; MAX_TRACKED_LOCKS] =
    [const { LockHoldSlot::empty() }; MAX_TRACKED_LOCKS];
static LOCK_WAITERS: [LockWaitSlot; MAX_TRACKED_WAITERS] =
    [const { LockWaitSlot::empty() }; MAX_TRACKED_WAITERS];

#[inline]
fn hash_lock_name(name: &str) -> usize {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in name.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    (h as usize) & LOCK_MASK
}

#[inline]
fn reconstruct_static_str(ptr: usize, len: usize) -> Option<&'static str> {
    if ptr == 0 || len == 0 {
        return None;
    }
    // SAFETY: `ptr` and `len` originate exclusively from `&'static str` values
    // published under Acquire/Release or seqlock verification.
    let bytes = unsafe { core::slice::from_raw_parts(ptr as *const u8, len) };
    core::str::from_utf8(bytes).ok()
}

/// Finds or allocates the permanent slot index for `lock_name` (open-addressed).
fn resolve_lock_slot(lock_name: &'static str) -> Option<usize> {
    let start = hash_lock_name(lock_name);
    for probe in 0..MAX_TRACKED_LOCKS {
        let idx = (start + probe) & LOCK_MASK;
        let slot = &LOCK_HOLDS[idx];
        match slot.name_state.load(Ordering::Acquire) {
            STATE_READY => {
                if slot.lock_name() == Some(lock_name) {
                    return Some(idx);
                }
            }
            STATE_EMPTY => {
                if slot
                    .name_state
                    .compare_exchange(STATE_EMPTY, STATE_INIT, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    slot.name_ptr
                        .store(lock_name.as_ptr() as usize, Ordering::Relaxed);
                    slot.name_len.store(lock_name.len(), Ordering::Relaxed);
                    slot.name_state.store(STATE_READY, Ordering::Release);
                    return Some(idx);
                }
                // Another thread won initialization on this slot; wait briefly and re-check.
                for _ in 0..64 {
                    if slot.name_state.load(Ordering::Acquire) == STATE_READY {
                        if slot.lock_name() == Some(lock_name) {
                            return Some(idx);
                        }
                        break;
                    }
                    core::hint::spin_loop();
                }
            }
            _ => {
                // `STATE_INIT` in progress by another thread.
                for _ in 0..64 {
                    if slot.name_state.load(Ordering::Acquire) == STATE_READY {
                        if slot.lock_name() == Some(lock_name) {
                            return Some(idx);
                        }
                        break;
                    }
                    core::hint::spin_loop();
                }
            }
        }
    }
    None
}

/// RAII guard marking that the current thread is waiting to acquire `lock_name`.
pub struct LockWaitGuard {
    slot_idx: u8,
    _not_send: PhantomData<*mut ()>,
}

impl LockWaitGuard {
    #[inline(always)]
    const fn inactive() -> Self {
        Self {
            slot_idx: SLOT_INACTIVE,
            _not_send: PhantomData,
        }
    }
}

/// Records that the current thread is blocked waiting to acquire `lock_name`.
///
/// Automatically captures the caller's exact `file:line` via `#[track_caller]`.
/// Zero-overhead when `!inquisitor::is_enabled()`.
#[inline]
#[track_caller]
pub fn lock_wait_begin(lock_name: &'static str) -> LockWaitGuard {
    if !is_enabled() {
        return LockWaitGuard::inactive();
    }
    lock_wait_begin_slow(lock_name, Location::caller())
}

#[cold]
#[inline(never)]
fn lock_wait_begin_slow(lock_name: &'static str, loc: &'static Location<'static>) -> LockWaitGuard {
    let tid = current_tid();
    let now = qpc_now();
    let start = (tid as usize) % MAX_TRACKED_WAITERS;
    for probe in 0..MAX_TRACKED_WAITERS {
        let idx = (start + probe) % MAX_TRACKED_WAITERS;
        let slot = &LOCK_WAITERS[idx];
        if slot
            .claimed
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            let s = slot.seq.load(Ordering::Relaxed);
            slot.seq.store(s.wrapping_add(1), Ordering::Release);
            slot.waiter_tid.store(tid, Ordering::Relaxed);
            slot.lock_name_ptr
                .store(lock_name.as_ptr() as usize, Ordering::Relaxed);
            slot.lock_name_len.store(lock_name.len(), Ordering::Relaxed);
            slot.wait_start_qpc.store(now, Ordering::Relaxed);
            slot.file_ptr
                .store(loc.file().as_ptr() as usize, Ordering::Relaxed);
            slot.file_len.store(loc.file().len(), Ordering::Relaxed);
            slot.line.store(loc.line(), Ordering::Relaxed);
            slot.seq.store(s.wrapping_add(2), Ordering::Release);
            return LockWaitGuard {
                slot_idx: idx as u8,
                _not_send: PhantomData,
            };
        }
    }
    LockWaitGuard::inactive()
}

impl Drop for LockWaitGuard {
    #[inline]
    fn drop(&mut self) {
        if self.slot_idx == SLOT_INACTIVE {
            return;
        }
        let slot = &LOCK_WAITERS[self.slot_idx as usize];
        let s = slot.seq.load(Ordering::Relaxed);
        slot.seq.store(s.wrapping_add(1), Ordering::Release);
        slot.waiter_tid.store(0, Ordering::Relaxed);
        slot.seq.store(s.wrapping_add(2), Ordering::Release);
        slot.claimed.store(0, Ordering::Release);
    }
}

/// RAII guard marking that the current thread currently holds `lock_name`.
pub struct LockHoldGuard {
    slot_idx: u8,
    owner_tid: u32,
    _not_send: PhantomData<*mut ()>,
}

impl LockHoldGuard {
    #[inline(always)]
    const fn inactive() -> Self {
        Self {
            slot_idx: SLOT_INACTIVE,
            owner_tid: 0,
            _not_send: PhantomData,
        }
    }
}

/// Records that the current thread now owns `lock_name`.
///
/// Automatically captures the caller's exact `file:line` via `#[track_caller]`.
/// Zero-overhead when `!inquisitor::is_enabled()`.
#[inline]
#[track_caller]
pub fn lock_acquired(lock_name: &'static str) -> LockHoldGuard {
    if !is_enabled() {
        return LockHoldGuard::inactive();
    }
    lock_acquired_slow(lock_name, Location::caller())
}

#[cold]
#[inline(never)]
fn lock_acquired_slow(lock_name: &'static str, loc: &'static Location<'static>) -> LockHoldGuard {
    let Some(idx) = resolve_lock_slot(lock_name) else {
        return LockHoldGuard::inactive();
    };
    let tid = current_tid();
    let now = qpc_now();
    let slot = &LOCK_HOLDS[idx];
    let s = slot.seq.load(Ordering::Relaxed);
    slot.seq.store(s.wrapping_add(1), Ordering::Release);
    let prev_owner = slot.owner_tid.load(Ordering::Relaxed);
    if prev_owner == tid {
        let depth = slot.reentry.load(Ordering::Relaxed);
        slot.reentry
            .store(depth.saturating_add(1), Ordering::Relaxed);
    } else {
        slot.owner_tid.store(tid, Ordering::Relaxed);
        slot.reentry.store(1, Ordering::Relaxed);
        slot.acquire_qpc.store(now, Ordering::Relaxed);
        slot.file_ptr
            .store(loc.file().as_ptr() as usize, Ordering::Relaxed);
        slot.file_len.store(loc.file().len(), Ordering::Relaxed);
        slot.line.store(loc.line(), Ordering::Relaxed);
    }
    slot.seq.store(s.wrapping_add(2), Ordering::Release);
    LockHoldGuard {
        slot_idx: idx as u8,
        owner_tid: tid,
        _not_send: PhantomData,
    }
}

impl Drop for LockHoldGuard {
    #[inline]
    fn drop(&mut self) {
        if self.slot_idx == SLOT_INACTIVE {
            return;
        }
        let slot = &LOCK_HOLDS[self.slot_idx as usize];
        if slot.owner_tid.load(Ordering::Acquire) == self.owner_tid {
            let s = slot.seq.load(Ordering::Relaxed);
            slot.seq.store(s.wrapping_add(1), Ordering::Release);
            let depth = slot.reentry.load(Ordering::Relaxed);
            if depth > 1 {
                slot.reentry.store(depth - 1, Ordering::Relaxed);
            } else {
                slot.reentry.store(0, Ordering::Relaxed);
                slot.owner_tid.store(0, Ordering::Relaxed);
            }
            slot.seq.store(s.wrapping_add(2), Ordering::Release);
        }
    }
}

/// Returns all currently active lock waiters paired with the exact current lock owner
/// (if tracked) at `now_qpc`.
pub fn snapshot_lock_contention(now_qpc: u64) -> Vec<LockContentionInfo> {
    let mut holds = Vec::new();
    for slot in &LOCK_HOLDS {
        if let Some(info) = slot.read_hold(now_qpc) {
            holds.push(info);
        }
    }
    let mut out = Vec::new();
    for slot in &LOCK_WAITERS {
        if let Some((lock_name, waiter_tid, wait_ms, waiter_location)) = slot.read_waiter(now_qpc) {
            let owner = holds.iter().find(|h| h.lock_name == lock_name);
            out.push(LockContentionInfo {
                lock_name: lock_name.to_string(),
                waiter_tid,
                wait_ms,
                waiter_location,
                owner_tid: owner.map(|o| o.owner_tid),
                owner_hold_ms: owner.map_or(0.0, |o| o.hold_ms),
                owner_location: owner.map(|o| o.owner_location.clone()),
            });
        }
    }
    out.sort_by(|a, b| b.wait_ms.total_cmp(&a.wait_ms));
    out
}

/// Returns all currently held tracked locks at `now_qpc`.
pub fn snapshot_active_holds(now_qpc: u64) -> Vec<LockHoldInfo> {
    let mut out = Vec::new();
    for slot in &LOCK_HOLDS {
        if let Some(info) = slot.read_hold(now_qpc) {
            out.push(info);
        }
    }
    out.sort_by(|a, b| b.hold_ms.total_cmp(&a.hold_ms));
    out
}

/// Finds active lock contention where `tid` is the blocked waiter.
pub fn find_contention_for_waiter(tid: u32, now_qpc: u64) -> Option<LockContentionInfo> {
    snapshot_lock_contention(now_qpc)
        .into_iter()
        .find(|c| c.waiter_tid == tid)
}

#[cfg(test)]
pub(crate) fn reset_locks_for_tests() {
    for slot in &LOCK_WAITERS {
        slot.waiter_tid.store(0, Ordering::SeqCst);
        slot.claimed.store(0, Ordering::SeqCst);
        slot.seq.store(0, Ordering::SeqCst);
    }
    for slot in &LOCK_HOLDS {
        slot.owner_tid.store(0, Ordering::SeqCst);
        slot.reentry.store(0, Ordering::SeqCst);
        slot.acquire_qpc.store(0, Ordering::SeqCst);
        slot.name_state.store(STATE_EMPTY, Ordering::SeqCst);
        slot.name_ptr.store(0, Ordering::SeqCst);
        slot.name_len.store(0, Ordering::SeqCst);
        slot.seq.store(0, Ordering::SeqCst);
    }
}
