//! Registry of title buffer objects that the CPU writes and the GPU only reads.
//!
//! Tracks write-combined (`ObjectHeap::WriteCombined`) and coherent (`ObjectHeap::Coherent`)
//! title buffer objects that carry neither GPU-write bind flags (`0x80`,
//! `0x104`, `0x108`) nor CPU-readback flag (memory flag bit `0x10`).
//!
//! Such objects live as VRAM-resident upload-driven copies (`crate::shadow`):
//! initial bytes upload lazily on first GPU use, subsequent updates upload on
//! `tex_unlock` (write-lock close) or at submission if bound while write-locked,
//! completely bypassing kernel `GetWriteWatch`, snapshotting, and CPU copyback.
//! Any unexpected GPU write, copy destination, read lock, or layer write cleanly
//! transitions the object out of the class (`BufferObject::leave`) back to mirrored
//! shadow tracking and invalidates staged descriptors over its span.
//!
//! # Lock-Free Fast Rejection
//! Because the majority of shadow lookups target the graphics heap, alias pool,
//! or streaming arena (outside WC/coherent), [`ObjectDirectory`] maintains a
//! cache-line-aligned seqlock [`EnvelopeSnapshot`] recording per-heap `[min, max)`
//! address bounds. Readers reject out-of-bounds queries with zero locks and zero
//! atomic RMWs.

use std::collections::BTreeMap;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering},
};

#[cfg(feature = "diagnostics")]
pub(crate) mod rings;
#[cfg(feature = "diagnostics")]
pub(crate) mod seen;

/// Which title heap a registered buffer object lives in. The value doubles as
/// the index into the per-heap counters and bounds below.
#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
#[repr(u8)]
pub(crate) enum ObjectHeap {
    WriteCombined,
    Coherent,
}

/// Why a buffer creation was not taken into the class. The value indexes
/// `OUT_WORDS` and the exclusion counters.
#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
#[repr(u8)]
pub(crate) enum LeftOut {
    GpuWrite,
    ReadbackFlag,
    OutsideHeaps,
    Over,
    Api,
    ReadbackObject,
}

const OUT_COUNT: usize = 6;

#[cfg(feature = "diagnostics")]
const OUT_WORDS: [&str; OUT_COUNT] = [
    "gpu-write bind flag",
    "cpu-readback flag",
    "outside WC/coherent heaps",
    "overlaps live owner",
    "API resource created",
    "dedicated readback object",
];

/// Why a registered object was sent back to mirrored shadow tracking. The
/// value indexes `LEAVE_LABELS` and the demotion counters; `BufferObject` stores it
/// plus one so that zero can mean "still in the class".
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
#[repr(u8)]
pub(crate) enum Demotion {
    ReadLock,
    ShaderWrites,
    CopyTarget,
    MemoryLayerWrite,
}

impl Demotion {
    #[cfg(feature = "diagnostics")]
    const ALL: [Demotion; LEAVE_COUNT] = [
        Demotion::ReadLock,
        Demotion::ShaderWrites,
        Demotion::CopyTarget,
        Demotion::MemoryLayerWrite,
    ];

    /// The non-zero code kept in `BufferObject::demoted_reason`.
    fn code(self) -> u8 {
        self as u8 + 1
    }

    /// Inverse of [`Demotion::code`]; `None` for the "still in class" code.
    #[cfg(feature = "diagnostics")]
    fn from_code(code: u8) -> Option<Demotion> {
        code.checked_sub(1)
            .and_then(|i| Demotion::ALL.get(usize::from(i)).copied())
    }
}

const LEAVE_COUNT: usize = 4;

#[cfg(feature = "diagnostics")]
const LEAVE_LABELS: [&str; LEAVE_COUNT] = [
    "read lock",
    "shader UAV write",
    "copy destination",
    "layer memory write",
];

/// Tracked CPU-write / GPU-read buffer object span and lock state.
pub(crate) struct BufferObject {
    pub(crate) base: usize,
    pub(crate) bytes: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    bind_flags: u16,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    memory_flags: u16,
    home: ObjectHeap,
    /// `0` while in the upload-only class, otherwise [`Demotion::code`].
    demoted_reason: AtomicU8,
    /// Count of currently open CPU write locks.
    active_write_locks: AtomicU32,
    /// Monotonic generation bumped on every lock/upload transition.
    event_epoch: AtomicU64,
    registered_by_api: bool,
    is_borrowed: bool,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    copy_materialized: AtomicBool,
    #[cfg(feature = "diagnostics")]
    creator_chain: [u64; crate::writers::CHAIN_DEPTH],
    #[cfg(feature = "diagnostics")]
    audit_hash: std::sync::Mutex<Option<(u64, Option<u64>)>>,
}

impl BufferObject {
    /// Constructs a tracked buffer object spanning `[start, start + len)`.
    pub(crate) fn track(
        base: usize,
        size: usize,
        bind_bits: u16,
        memory: u16,
        home: ObjectHeap,
        from_api: bool,
        lent: bool,
    ) -> Arc<Self> {
        let object = BufferObject {
            base,
            bytes: size,
            bind_flags: bind_bits,
            memory_flags: memory,
            home,
            registered_by_api: from_api,
            is_borrowed: lent,
            demoted_reason: AtomicU8::new(0),
            active_write_locks: AtomicU32::new(0),
            event_epoch: AtomicU64::new(0),
            copy_materialized: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            creator_chain: crate::writers::caller_chain(),
            #[cfg(feature = "diagnostics")]
            audit_hash: std::sync::Mutex::new(None),
        };
        Arc::new(object)
    }

    /// One past the last byte of the object.
    #[inline]
    fn end(&self) -> usize {
        self.base.saturating_add(self.bytes)
    }

    #[inline]
    pub(crate) fn still_in_class(&self) -> bool {
        self.demoted_reason.load(Ordering::Relaxed) == 0
    }

    #[inline]
    pub(crate) fn write_locked(&self) -> bool {
        self.active_write_locks.load(Ordering::Relaxed) > 0
    }

    /// Demotes this object out of the upload-only class on first transition and
    /// invalidates staged views covering `[start, start + len)`.
    pub(crate) fn leave(&self, cause: Demotion) {
        // Only the first demotion counts; later reasons are ignored.
        let won = self
            .demoted_reason
            .compare_exchange(0, cause.code(), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok();
        if !won {
            return;
        }
        METRICS.left_by[cause as usize].fetch_add(1, Ordering::Relaxed);
        crate::descriptor::stage::changed(self.base as u64, (self.base + self.bytes) as u64);
        #[cfg(feature = "diagnostics")]
        self.log_demotion_once(cause);
    }

    /// Logs a demotion once for every (reason, creating call chain) pair.
    #[cfg(feature = "diagnostics")]
    fn log_demotion_once(&self, why: Demotion) {
        type Key = (Demotion, [u64; crate::writers::CHAIN_DEPTH]);
        static ALREADY: std::sync::Mutex<Vec<Key>> = std::sync::Mutex::new(Vec::new());
        let fresh = {
            let mut list = ALREADY.lock().unwrap_or_else(|poison| poison.into_inner());
            let key = (why, self.creator_chain);
            let fresh = !list.contains(&key);
            if fresh {
                list.push(key);
            }
            fresh
        };
        if !fresh {
            return;
        }
        tracing::warn!(
            va = format_args!("{:#x}", self.base),
            len = self.bytes,
            bind = format_args!("{:#x}", self.bind_flags),
            mem_flags = format_args!("{:#x}", self.memory_flags),
            heap = ?self.home,
            used = self.copy_materialized.load(Ordering::Relaxed),
            creator = crate::writers::chain_text(&self.creator_chain),
            reason = LEAVE_LABELS[why as usize],
            "bufobj: demoted buffer object to mirrored shadow mode (once per reason+chain)"
        );
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn demotion_words(&self) -> Option<&'static str> {
        let why = Demotion::from_code(self.demoted_reason.load(Ordering::Relaxed))?;
        Some(LEAVE_LABELS[why as usize])
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn writer_chain(&self) -> [u64; crate::writers::CHAIN_DEPTH] {
        self.creator_chain
    }

    #[inline]
    pub(crate) fn note_first_use(&self) {
        self.copy_materialized.store(true, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HeapEnvelope {
    live_count: usize,
    lo: usize,
    hi: usize,
}

impl HeapEnvelope {
    const EMPTY: HeapEnvelope = HeapEnvelope {
        live_count: 0,
        lo: usize::MAX,
        hi: 0,
    };

    #[inline]
    fn contains_key(self, addr: usize) -> bool {
        self.live_count > 0 && addr >= self.lo && addr <= self.hi
    }

    #[inline]
    fn contains_byte(self, addr: usize) -> bool {
        self.live_count > 0 && addr >= self.lo && addr < self.hi
    }

    #[inline]
    fn contains_span(self, start: usize, end: usize) -> bool {
        self.live_count > 0 && start >= self.lo && start < self.hi && end <= self.hi
    }

    #[inline]
    fn intersects(self, start: usize, end: usize) -> bool {
        self.live_count > 0 && self.lo < end && start < self.hi
    }
}

/// True when an entry starts at `key` and its borrowed flag is `want_borrowed`.
fn has_entry(map: &DirectoryMap, key: usize, want_borrowed: bool) -> bool {
    matches!(map.by_start.get(&key), Some(o) if o.is_borrowed == want_borrowed)
}

fn overlapping_objects<'a>(
    entries: &'a BTreeMap<usize, Arc<BufferObject>>,
    start: usize,
    end: usize,
) -> impl Iterator<Item = &'a Arc<BufferObject>> {
    entries
        .range(..end)
        .rev()
        .take_while(move |&(_, obj)| obj.base.saturating_add(obj.bytes) > start)
        .map(|(_, obj)| obj)
}

struct DirectoryMap {
    by_start: BTreeMap<usize, Arc<BufferObject>>,
    envelopes: [HeapEnvelope; 2],
    #[cfg(test)]
    rescan_count: usize,
}

impl DirectoryMap {
    const fn empty() -> Self {
        Self {
            by_start: BTreeMap::new(),
            envelopes: [HeapEnvelope::EMPTY; 2],
            #[cfg(test)]
            rescan_count: 0,
        }
    }

    #[inline]
    fn include_in_envelope(&mut self, added: &BufferObject) {
        let bounds = &mut self.envelopes[added.home as usize];
        bounds.live_count += 1;
        bounds.lo = bounds.lo.min(added.base);
        bounds.hi = bounds.hi.max(added.end());
    }

    /// Takes removed objects out of the per-heap bounds. A heap's low or high
    /// bound is only searched for again when a removed object sat exactly on it.
    fn update_envelopes_after_removals(&mut self, removed: &[Arc<BufferObject>]) {
        // Per heap: (low bound stale, high bound stale).
        let mut stale = [(false, false); 2];
        for dropped in removed {
            let slot = dropped.home as usize;
            let bounds = &mut self.envelopes[slot];
            bounds.live_count -= 1;
            if bounds.live_count == 0 {
                *bounds = HeapEnvelope::EMPTY;
                stale[slot] = (false, false);
                continue;
            }
            stale[slot].0 |= dropped.base == bounds.lo;
            stale[slot].1 |= dropped.end() == bounds.hi;
        }
        for (slot, home) in [ObjectHeap::WriteCombined, ObjectHeap::Coherent]
            .into_iter()
            .enumerate()
        {
            if self.envelopes[slot].live_count == 0 {
                continue;
            }
            let (low_stale, high_stale) = stale[slot];
            if low_stale {
                #[cfg(test)]
                {
                    self.rescan_count += 1;
                }
                let first = self.by_start.values().find(|o| o.home == home);
                self.envelopes[slot].lo = first.map_or(usize::MAX, |o| o.base);
            }
            if high_stale {
                #[cfg(test)]
                {
                    self.rescan_count += 1;
                }
                let last = self.by_start.values().rev().find(|o| o.home == home);
                self.envelopes[slot].hi = last.map_or(0, |o| o.end());
            }
        }
    }

    /// Removes every entry whose key is in `keys` and fixes the bounds.
    fn take_keys(&mut self, keys: Vec<usize>) -> Vec<Arc<BufferObject>> {
        let taken: Vec<Arc<BufferObject>> = keys
            .into_iter()
            .filter_map(|key| self.by_start.remove(&key))
            .collect();
        if !taken.is_empty() {
            self.update_envelopes_after_removals(&taken);
        }
        taken
    }

    /// Inserts `fresh`, dropping every other entry it overlaps. Returns the
    /// dropped entries and whether the map changed at all.
    fn upsert_replacing(&mut self, fresh: &Arc<BufferObject>) -> (Vec<Arc<BufferObject>>, bool) {
        let clashing: Vec<usize> = overlapping_objects(&self.by_start, fresh.base, fresh.end())
            .filter(|other| !Arc::ptr_eq(other, fresh))
            .map(|other| other.base)
            .collect();
        let evicted = self.take_keys(clashing);
        let changed = match self.by_start.insert(fresh.base, Arc::clone(fresh)) {
            Some(same) if Arc::ptr_eq(&same, fresh) => !evicted.is_empty(),
            replaced => {
                if let Some(older) = replaced {
                    self.update_envelopes_after_removals(std::slice::from_ref(&older));
                }
                self.include_in_envelope(fresh);
                true
            }
        };
        (evicted, changed)
    }

    fn insert_disjoint(&mut self, fresh: &Arc<BufferObject>) -> bool {
        let clash = overlapping_objects(&self.by_start, fresh.base, fresh.end()).next();
        if clash.is_some() {
            return false;
        }
        self.by_start.insert(fresh.base, Arc::clone(fresh));
        self.include_in_envelope(fresh);
        true
    }

    fn remove_exact(&mut self, key: usize, want_borrowed: bool) -> Option<Arc<BufferObject>> {
        if !has_entry(self, key, want_borrowed) {
            return None;
        }
        let removed = self.by_start.remove(&key)?;
        self.update_envelopes_after_removals(std::slice::from_ref(&removed));
        Some(removed)
    }

    fn evict_overlapping(&mut self, from: usize, to: usize) -> Vec<Arc<BufferObject>> {
        let keys: Vec<usize> = overlapping_objects(&self.by_start, from, to)
            .map(|hit| hit.base)
            .collect();
        self.take_keys(keys)
    }
}

/// Cache-line-aligned seqlock publishing per-heap `[lo, hi)` envelopes for lock-free fast rejection.
#[repr(align(64))]
struct EnvelopeSeqlock {
    version: AtomicU64,
    fields: [[AtomicUsize; 3]; 2],
}

impl EnvelopeSeqlock {
    const fn empty() -> Self {
        Self {
            version: AtomicU64::new(0),
            fields: [
                [
                    AtomicUsize::new(0),
                    AtomicUsize::new(usize::MAX),
                    AtomicUsize::new(0),
                ],
                [
                    AtomicUsize::new(0),
                    AtomicUsize::new(usize::MAX),
                    AtomicUsize::new(0),
                ],
            ],
        }
    }

    fn publish(&self, envelopes: [HeapEnvelope; 2]) {
        let v0 = self.version.load(Ordering::Relaxed);
        debug_assert_eq!(v0 & 1, 0);
        self.version.store(v0.wrapping_add(1), Ordering::Relaxed);
        core::sync::atomic::fence(Ordering::Release);
        for (slot, env) in self.fields.iter().zip(envelopes) {
            slot[0].store(env.live_count, Ordering::Relaxed);
            slot[1].store(env.lo, Ordering::Relaxed);
            slot[2].store(env.hi, Ordering::Relaxed);
        }
        self.version.store(v0.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    fn try_load(&self) -> Option<[HeapEnvelope; 2]> {
        let v1 = self.version.load(Ordering::Acquire);
        if (v1 & 1) != 0 {
            return None;
        }
        let load_env = |idx: usize| HeapEnvelope {
            live_count: self.fields[idx][0].load(Ordering::Acquire),
            lo: self.fields[idx][1].load(Ordering::Acquire),
            hi: self.fields[idx][2].load(Ordering::Acquire),
        };
        let snap = [load_env(0), load_env(1)];
        core::sync::atomic::fence(Ordering::Acquire);
        if self.version.load(Ordering::Acquire) != v1 {
            return None;
        }
        Some(snap)
    }
}

struct ObjectDirectory {
    map: RwLock<DirectoryMap>,
    envelope: EnvelopeSeqlock,
}

impl ObjectDirectory {
    const fn new() -> Self {
        Self {
            map: RwLock::new(DirectoryMap::empty()),
            envelope: EnvelopeSeqlock::empty(),
        }
    }

    fn read_map(&self) -> std::sync::RwLockReadGuard<'_, DirectoryMap> {
        self.map.read().unwrap_or_else(|p| p.into_inner())
    }

    fn write_map(&self) -> std::sync::RwLockWriteGuard<'_, DirectoryMap> {
        self.map.write().unwrap_or_else(|p| p.into_inner())
    }

    #[inline]
    fn maybe_key(&self, start: usize) -> bool {
        match self.envelope.try_load() {
            Some([wc, coh]) => wc.contains_key(start) || coh.contains_key(start),
            None => true,
        }
    }

    #[inline]
    fn maybe_byte(&self, addr: usize) -> bool {
        match self.envelope.try_load() {
            Some([wc, coh]) => wc.contains_byte(addr) || coh.contains_byte(addr),
            None => true,
        }
    }

    #[inline]
    fn maybe_contained(&self, start: usize, end: usize) -> bool {
        match self.envelope.try_load() {
            Some([wc, coh]) => wc.contains_span(start, end) || coh.contains_span(start, end),
            None => true,
        }
    }

    #[inline]
    fn maybe_intersects(&self, start: usize, end: usize) -> bool {
        match self.envelope.try_load() {
            Some([wc, coh]) => wc.intersects(start, end) || coh.intersects(start, end),
            None => true,
        }
    }

    fn insert_replacing(&self, obj: &Arc<BufferObject>) -> Vec<Arc<BufferObject>> {
        let mut guard = self.write_map();
        let (evicted, mutated) = guard.upsert_replacing(obj);
        if mutated {
            self.envelope.publish(guard.envelopes);
        }
        evicted
    }

    fn insert_borrowed(&self, obj: &Arc<BufferObject>) -> bool {
        let mut guard = self.write_map();
        if !guard.insert_disjoint(obj) {
            return false;
        }
        self.envelope.publish(guard.envelopes);
        true
    }

    fn evict_over(&self, start: usize, len: usize) -> Vec<Arc<BufferObject>> {
        if len == 0 {
            return Vec::new();
        }
        let end = start.saturating_add(len);
        if !self.maybe_intersects(start, end) {
            return Vec::new();
        }
        if overlapping_objects(&self.read_map().by_start, start, end)
            .next()
            .is_none()
        {
            return Vec::new();
        }
        let mut guard = self.write_map();
        let evicted = guard.evict_overlapping(start, end);
        if !evicted.is_empty() {
            self.envelope.publish(guard.envelopes);
        }
        evicted
    }

    fn remove(&self, key: usize, want_borrowed: bool) -> Option<Arc<BufferObject>> {
        if !self.maybe_key(key) {
            return None;
        }
        // Check under the read lock first so misses never take the write lock.
        if !has_entry(&self.read_map(), key, want_borrowed) {
            return None;
        }
        let mut map = self.write_map();
        let removed = map.remove_exact(key, want_borrowed)?;
        self.envelope.publish(map.envelopes);
        Some(removed)
    }

    #[inline]
    fn meets(&self, from: usize, size: usize) -> bool {
        let to = from.saturating_add(size.max(1));
        if !self.maybe_intersects(from, to) {
            return false;
        }
        overlapping_objects(&self.read_map().by_start, from, to)
            .next()
            .is_some()
    }

    #[inline]
    fn at(&self, key: usize) -> Option<Arc<BufferObject>> {
        if !self.maybe_key(key) {
            return None;
        }
        self.read_map().by_start.get(&key).cloned()
    }

    /// The entry with the greatest start at or below `addr`, if any.
    fn last_at_or_below(map: &DirectoryMap, addr: usize) -> Option<&Arc<BufferObject>> {
        map.by_start
            .range(..=addr)
            .next_back()
            .map(|(_, found)| found)
    }

    #[inline]
    fn holding(&self, addr: usize) -> Option<Arc<BufferObject>> {
        if !self.maybe_byte(addr) {
            return None;
        }
        let map = self.read_map();
        Self::last_at_or_below(&map, addr)
            .filter(|o| addr < o.end())
            .cloned()
    }

    #[inline]
    fn in_one(&self, from: usize, size: usize) -> bool {
        let to = from.saturating_add(size.max(1));
        if !self.maybe_contained(from, to) {
            return false;
        }
        let map = self.read_map();
        Self::last_at_or_below(&map, from)
            .is_some_and(|o| from < o.end() && to <= o.end() && o.still_in_class())
    }

    fn demote_over(&self, at: usize, len: usize, reason: Demotion) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        if !self.maybe_intersects(at, end) {
            return;
        }
        let mut first_hit: Option<Arc<BufferObject>> = None;
        let mut extra_hits: Vec<Arc<BufferObject>> = Vec::new();
        {
            let guard = self.read_map();
            for obj in overlapping_objects(&guard.by_start, at, end).filter(|o| o.still_in_class())
            {
                if first_hit.is_none() {
                    first_hit = Some(Arc::clone(obj));
                } else {
                    extra_hits.push(Arc::clone(obj));
                }
            }
        }
        if let Some(obj) = first_hit {
            obj.leave(reason);
            for other in extra_hits {
                other.leave(reason);
            }
        }
    }
}

static DIRECTORY: ObjectDirectory = ObjectDirectory::new();
static ANY_REGISTERED: AtomicBool = AtomicBool::new(false);
static WRITE_LOCK_GENERATION: AtomicU64 = AtomicU64::new(0);

// Several counters are only drained by the diagnostics report.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct BufObjMetrics {
    created_count: [AtomicU64; 2],
    created_bytes: [AtomicU64; 2],
    reg_by_api: AtomicU64,
    reg_at_return: AtomicU64,
    excluded_by: [AtomicU64; OUT_COUNT],
    released_owned: AtomicU64,
    stale_evicted: AtomicU64,
    first_uploads: AtomicU64,
    first_upload_bytes: AtomicU64,
    close_uploads: AtomicU64,
    close_upload_bytes: AtomicU64,
    closes_before_use: AtomicU64,
    closes_unseen_lock: AtomicU64,
    locks_opened: AtomicU64,
    left_by: [AtomicU64; LEAVE_COUNT],
    uses_under_open_lock: AtomicU64,
    submitted_under_open_lock: AtomicU64,
    misses_by: [AtomicU64; MISS_COUNT],
    upload_oom: AtomicU64,
    staging_arenas: AtomicU64,
    staging_arena_bytes: AtomicU64,
    staging_standalone: AtomicU64,
    staging_standalone_bytes: AtomicU64,
    audit_checks: AtomicU64,
    audit_bytes: AtomicU64,
    audit_changed: AtomicU64,
    audit_unreadable: AtomicU64,
    overlaid_registrations: AtomicU64,
    directory_writes_ignored: AtomicU64,
    submit_uploads: AtomicU64,
    submit_upload_bytes: AtomicU64,
    borrowed_created: [AtomicU64; 2],
    borrowed_bytes: [AtomicU64; 2],
    borrowed_excluded: [AtomicU64; OUT_COUNT],
    borrowed_released: AtomicU64,
}

impl BufObjMetrics {
    const fn zero() -> Self {
        Self {
            created_count: [const { AtomicU64::new(0) }; 2],
            created_bytes: [const { AtomicU64::new(0) }; 2],
            reg_by_api: AtomicU64::new(0),
            reg_at_return: AtomicU64::new(0),
            excluded_by: [const { AtomicU64::new(0) }; OUT_COUNT],
            released_owned: AtomicU64::new(0),
            stale_evicted: AtomicU64::new(0),
            first_uploads: AtomicU64::new(0),
            first_upload_bytes: AtomicU64::new(0),
            close_uploads: AtomicU64::new(0),
            close_upload_bytes: AtomicU64::new(0),
            closes_before_use: AtomicU64::new(0),
            closes_unseen_lock: AtomicU64::new(0),
            locks_opened: AtomicU64::new(0),
            left_by: [const { AtomicU64::new(0) }; LEAVE_COUNT],
            uses_under_open_lock: AtomicU64::new(0),
            submitted_under_open_lock: AtomicU64::new(0),
            misses_by: [const { AtomicU64::new(0) }; MISS_COUNT],
            upload_oom: AtomicU64::new(0),
            staging_arenas: AtomicU64::new(0),
            staging_arena_bytes: AtomicU64::new(0),
            staging_standalone: AtomicU64::new(0),
            staging_standalone_bytes: AtomicU64::new(0),
            audit_checks: AtomicU64::new(0),
            audit_bytes: AtomicU64::new(0),
            audit_changed: AtomicU64::new(0),
            audit_unreadable: AtomicU64::new(0),
            overlaid_registrations: AtomicU64::new(0),
            directory_writes_ignored: AtomicU64::new(0),
            submit_uploads: AtomicU64::new(0),
            submit_upload_bytes: AtomicU64::new(0),
            borrowed_created: [const { AtomicU64::new(0) }; 2],
            borrowed_bytes: [const { AtomicU64::new(0) }; 2],
            borrowed_excluded: [const { AtomicU64::new(0) }; OUT_COUNT],
            borrowed_released: AtomicU64::new(0),
        }
    }
}

static METRICS: BufObjMetrics = BufObjMetrics::zero();

/// Returns `true` once at least one upload-only buffer object has been registered.
#[inline]
pub(crate) fn any_registered() -> bool {
    ANY_REGISTERED.load(Ordering::Relaxed)
}

/// Logs an unexpected overlapping buffer registration atop a registered upload-only object.
pub(crate) fn registered_over(base: usize, size: usize) {
    if METRICS
        .overlaid_registrations
        .fetch_add(1, Ordering::Relaxed)
        == 0
    {
        tracing::warn!(
            va = format_args!("{base:#x}"),
            len = size,
            "bufobj: overlapping buffer registered atop upload-only object (logged once)"
        );
    }
}

/// Evaluates whether a newly allocated `[start, start + len)` buffer qualifies for
/// the upload-only class (`ObjectHeap::WriteCombined` or `ObjectHeap::Coherent`) or returns its exclusion reason.
pub(crate) fn decide(
    bind_bits: u16,
    memory: u16,
    base: usize,
    size: usize,
) -> Result<ObjectHeap, LeftOut> {
    // Bind bit 0x80 and the two exact bind values 0x104 / 0x108 let the GPU write.
    let gpu_writable = bind_bits & 0x80 != 0 || matches!(bind_bits, 0x104 | 0x108);
    // Bit 4 of the memory flags (bit 1 of the GPU kind field) asks for CPU readback.
    let cpu_reads_back = memory & 0x10 != 0;
    match (gpu_writable, cpu_reads_back) {
        (true, _) => Err(LeftOut::GpuWrite),
        (false, true) => Err(LeftOut::ReadbackFlag),
        (false, false) if crate::regions::in_wc_heap(base, size) => Ok(ObjectHeap::WriteCombined),
        (false, false) if crate::regions::in_coherent(base, size) => Ok(ObjectHeap::Coherent),
        (false, false) => Err(LeftOut::OutsideHeaps),
    }
}

pub(crate) fn left_out(reason: LeftOut) {
    METRICS.excluded_by[reason as usize].fetch_add(1, Ordering::Relaxed);
}

/// Registers an owned upload-only buffer object, evicting any stale overlapping entries.
pub(crate) fn created(fresh: &Arc<BufferObject>) -> Vec<Arc<BufferObject>> {
    let stale = DIRECTORY.insert_replacing(fresh);
    ANY_REGISTERED.store(true, Ordering::Release);
    let slot = fresh.home as usize;
    METRICS.created_count[slot].fetch_add(1, Ordering::Relaxed);
    METRICS.created_bytes[slot].fetch_add(fresh.bytes as u64, Ordering::Relaxed);
    let how = if fresh.registered_by_api {
        &METRICS.reg_by_api
    } else {
        &METRICS.reg_at_return
    };
    how.fetch_add(1, Ordering::Relaxed);
    count_stale(&stale);
    #[cfg(feature = "diagnostics")]
    if !fresh.copy_materialized.load(Ordering::Relaxed) {
        check::now(fresh);
    }
    stale
}

fn count_stale(stale: &[Arc<BufferObject>]) {
    if !stale.is_empty() {
        METRICS
            .stale_evicted
            .fetch_add(stale.len() as u64, Ordering::Relaxed);
    }
}

/// Evicts stale objects overlapped by a fresh non-class allocation at `[start, start + len)`.
pub(crate) fn allocated_over(base: usize, size: usize) -> Vec<Arc<BufferObject>> {
    let stale = DIRECTORY.evict_over(base, size);
    count_stale(&stale);
    stale
}

#[inline]
pub(crate) fn meets(base: usize, size: usize) -> bool {
    DIRECTORY.meets(base, size)
}

/// Registers a borrowed-memory upload-only object if no live entry overlaps its span.
pub(crate) fn created_borrowed(fresh: &Arc<BufferObject>) -> bool {
    if !DIRECTORY.insert_borrowed(fresh) {
        return false;
    }
    ANY_REGISTERED.store(true, Ordering::Release);
    let slot = fresh.home as usize;
    METRICS.borrowed_created[slot].fetch_add(1, Ordering::Relaxed);
    METRICS.borrowed_bytes[slot].fetch_add(fresh.bytes as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    check::now(fresh);
    true
}

pub(crate) fn borrowed_out(reason: LeftOut) {
    METRICS.borrowed_excluded[reason as usize].fetch_add(1, Ordering::Relaxed);
}

/// Drops the entry at `base` when its borrowed flag is `lent`, counting it in `counter`.
fn release_counted(base: usize, lent: bool, counter: &AtomicU64) -> Option<Arc<BufferObject>> {
    DIRECTORY.remove(base, lent).inspect(|_| {
        counter.fetch_add(1, Ordering::Relaxed);
    })
}

pub(crate) fn released(base: usize) -> Option<Arc<BufferObject>> {
    release_counted(base, false, &METRICS.released_owned)
}

pub(crate) fn released_borrowed(base: usize) -> Option<Arc<BufferObject>> {
    release_counted(base, true, &METRICS.borrowed_released)
}

#[inline]
pub(crate) fn at(base: usize) -> Option<Arc<BufferObject>> {
    DIRECTORY.at(base)
}

#[inline]
pub(crate) fn holding(addr: usize) -> Option<Arc<BufferObject>> {
    DIRECTORY.holding(addr)
}

#[inline]
pub(crate) fn in_one(from: usize, size: usize) -> bool {
    DIRECTORY.in_one(from, size)
}

#[inline]
pub(crate) fn leave_over(from: usize, size: usize, why: Demotion) {
    DIRECTORY.demote_over(from, size, why);
}

#[inline]
pub(crate) fn layer_writes(from: usize, size: usize) {
    leave_over(from, size, Demotion::MemoryLayerWrite);
}

#[inline]
pub(crate) fn destination(from: usize, size: usize) {
    leave_over(from, size, Demotion::CopyTarget);
}

/// Records opening a CPU write lock on `object`, advancing the global open-lock epoch.
pub(crate) fn lock_opened(locked: &BufferObject) {
    locked.active_write_locks.fetch_add(1, Ordering::Relaxed);
    WRITE_LOCK_GENERATION.fetch_add(1, Ordering::Release);
    locked.event_epoch.fetch_add(1, Ordering::Relaxed);
    METRICS.locks_opened.fetch_add(1, Ordering::Relaxed);
}

/// Reads the monotonic write-lock open epoch used by descriptor-table caching (`draw::Seen`).
pub(crate) fn lock_epoch() -> u64 {
    WRITE_LOCK_GENERATION.load(Ordering::Acquire)
}

/// Decrements `object`'s active write-lock depth, returning `true` if a matching open was seen.
pub(crate) fn lock_closing(locked: &BufferObject) -> bool {
    // Count down without ever going below zero: a close with no open on
    // record leaves the depth at zero and is counted as unseen.
    let matched = locked
        .active_write_locks
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |depth| {
            depth.checked_sub(1)
        })
        .is_ok();
    locked.event_epoch.fetch_add(1, Ordering::Relaxed);
    if !matched {
        METRICS.closes_unseen_lock.fetch_add(1, Ordering::Relaxed);
    }
    matched
}

/// Action taken when a write lock closes on an upload-only buffer object.
#[derive(Clone, Copy)]
pub(crate) enum LockClose {
    SentUp,
    NotYetUsed,
}

pub(crate) fn closed(unlocked: &BufferObject, outcome: LockClose) {
    if let LockClose::NotYetUsed = outcome {
        METRICS.closes_before_use.fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        check::now(unlocked);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _unused = unlocked;
}

/// Trigger that caused an upload of `object`'s bytes from title memory to VRAM.
#[derive(Clone, Copy)]
pub(crate) enum UploadTrigger {
    First,
    Close,
}

/// Adds one event and its byte count to a pair of counters.
fn tally(events: &AtomicU64, bytes: &AtomicU64, amount: u64) {
    events.fetch_add(1, Ordering::Relaxed);
    bytes.fetch_add(amount, Ordering::Relaxed);
}

pub(crate) fn sent(uploaded: &BufferObject, trigger: UploadTrigger, payload: &[u8]) {
    let amount = payload.len() as u64;
    let (events, bytes) = match trigger {
        UploadTrigger::First => (&METRICS.first_uploads, &METRICS.first_upload_bytes),
        UploadTrigger::Close => (&METRICS.close_uploads, &METRICS.close_upload_bytes),
    };
    tally(events, bytes, amount);
    #[cfg(feature = "diagnostics")]
    check::sent(uploaded, payload);
    #[cfg(not(feature = "diagnostics"))]
    let _unused = uploaded;
}

pub(crate) fn by_address_store_declared() {
    METRICS
        .directory_writes_ignored
        .fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn lock_event(touched: &BufferObject) {
    touched.event_epoch.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn sent_at_submission(amount: u64) {
    tally(
        &METRICS.submit_uploads,
        &METRICS.submit_upload_bytes,
        amount,
    );
}

pub(crate) fn upload_memory_lacking() {
    METRICS.upload_oom.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn upload_memory(is_arena: bool, amount: u64) {
    if is_arena {
        tally(
            &METRICS.staging_arenas,
            &METRICS.staging_arena_bytes,
            amount,
        );
    } else {
        tally(
            &METRICS.staging_standalone,
            &METRICS.staging_standalone_bytes,
            amount,
        );
    }
}

/// Classification of a lookup inside WC/coherent heaps that missed all registered objects.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum LookupMiss {
    /// Value 0: the lookup started inside an object but ran past its end.
    Crossing,
    /// Value 1: no object holds the address.
    Unknown,
}

const MISS_COUNT: usize = 2;

#[cfg(feature = "diagnostics")]
const MISS_LABELS: [&str; MISS_COUNT] = ["crosses buffer end", "unknown address"];

#[cfg(feature = "diagnostics")]
static CALLSITE_MISSES: std::sync::Mutex<
    Vec<(&'static std::panic::Location<'static>, [u64; MISS_COUNT])>,
> = std::sync::Mutex::new(Vec::new());

#[cfg(feature = "diagnostics")]
pub(crate) fn counts_miss(addr: usize) -> bool {
    [crate::regions::in_wc_heap, crate::regions::in_coherent]
        .iter()
        .any(|inside| inside(addr, 0))
}

#[cfg(feature = "diagnostics")]
pub(crate) fn missed(
    addr: usize,
    size: usize,
    caller: &'static std::panic::Location<'static>,
    kind: LookupMiss,
) {
    let slot = kind as usize;
    METRICS.misses_by[slot].fetch_add(1, Ordering::Relaxed);
    seen::missed(addr, addr.saturating_add(size.max(1)));

    let first_of_kind = {
        let mut sites = CALLSITE_MISSES
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let known = sites
            .iter()
            .position(|(site, _)| std::ptr::eq(*site, caller));
        if known.is_none() {
            sites.push((caller, [0u64; MISS_COUNT]));
        }
        let row = known.unwrap_or(sites.len().wrapping_sub(1));
        let tally = &mut sites[row].1[slot];
        *tally += 1;
        *tally == 1
    };
    if first_of_kind {
        tracing::debug!(
            va = format_args!("{addr:#x}"),
            len = size,
            site = %caller,
            region = crate::regions::describe(crate::regions::base_of(addr)),
            kind = MISS_LABELS[slot],
            "bufobj: lookup miss inside WC/coherent heap (once per callsite+kind)"
        );
    }
}

/// Per object: how often it was used, and submitted, while a write lock was open.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct OpenLockUsage {
    size: usize,
    bind_flags: u16,
    creator: [u64; crate::writers::CHAIN_DEPTH],
    lists: u64,
    submits: u64,
}

#[cfg(feature = "diagnostics")]
type UsageRows = BTreeMap<usize, OpenLockUsage>;

#[cfg(feature = "diagnostics")]
static OPEN_LOCK_TABLE: std::sync::Mutex<UsageRows> = std::sync::Mutex::new(UsageRows::new());

/// Keep only the highest-ranked references while walking the address-ordered table.
/// Equal counts retain address order. Only the selected creator chains are copied.
#[cfg(feature = "diagnostics")]
fn open_snapshot(table: &std::sync::Mutex<UsageRows>) -> Vec<(usize, OpenLockUsage)> {
    const LIMIT: usize = 10;
    let mut top: Vec<(usize, &OpenLockUsage)> = Vec::new();
    let rows = table.lock().unwrap_or_else(|p| p.into_inner());
    for (&va, row) in rows.iter() {
        let pos =
            top.partition_point(|(_, prev)| (prev.submits, prev.lists) >= (row.submits, row.lists));
        if pos < LIMIT {
            if top.len() == LIMIT {
                top.pop();
            }
            top.insert(pos, (va, row));
        }
    }
    top.into_iter().map(|(va, row)| (va, *row)).collect()
}

/// Runs `update` on the usage row of `locked`, creating the row on first use.
#[cfg(feature = "diagnostics")]
fn with_usage_row<R>(locked: &BufferObject, update: impl FnOnce(&mut OpenLockUsage) -> R) -> R {
    let mut rows = OPEN_LOCK_TABLE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let row = rows.entry(locked.base).or_insert_with(|| OpenLockUsage {
        size: locked.bytes,
        bind_flags: locked.bind_flags,
        creator: locked.creator_chain,
        lists: 0,
        submits: 0,
    });
    update(row)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn used_open(locked: &BufferObject) {
    METRICS.uses_under_open_lock.fetch_add(1, Ordering::Relaxed);
    with_usage_row(locked, |row| row.lists += 1);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn submitting(referenced: Vec<Arc<BufferObject>>) {
    let still_locked = referenced
        .iter()
        .filter(|o| o.write_locked() && o.still_in_class());
    for locked in still_locked {
        METRICS
            .submitted_under_open_lock
            .fetch_add(1, Ordering::Relaxed);
        let first_time = with_usage_row(locked, |row| {
            row.submits += 1;
            row.submits == 1
        });
        if first_time {
            tracing::debug!(
                va = format_args!("{:#x}", locked.base),
                len = locked.bytes,
                bind = format_args!("{:#x}", locked.bind_flags),
                creator = crate::writers::chain_text(&locked.creator_chain),
                "bufobj: command list submitted while referenced buffer object still write-locked"
            );
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) mod check {
    use std::cell::RefCell;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};

    use super::{BufferObject, DIRECTORY, METRICS};

    const SWEEP_BYTE_BUDGET: usize = 16 << 20;

    /// First eight bytes of the BLAKE3 digest, little endian.
    pub(crate) fn hash(data: &[u8]) -> u64 {
        let full = blake3::hash(data);
        let (first, _) = full.as_bytes().split_at(8);
        u64::from_le_bytes(first.try_into().expect("digest has 32 bytes"))
    }

    thread_local! {
        static AUDIT_COPY: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    fn hash_title_bytes(obj: &BufferObject) -> Option<u64> {
        AUDIT_COPY.with_borrow_mut(|bytes| {
            bytes.clear();
            bytes.resize(obj.bytes, 0);
            crate::finals::announce_reader(crate::finals::TitleReader::PromiseCheck);
            crate::host::read_title(obj.base as *const u8, bytes).then(|| {
                METRICS
                    .audit_bytes
                    .fetch_add(obj.bytes as u64, Ordering::Relaxed);
                hash(bytes)
            })
        })
    }

    pub(crate) fn now(obj: &BufferObject) {
        let epoch = obj.event_epoch.load(Ordering::Relaxed);
        let digest = hash_title_bytes(obj);
        if digest.is_none() {
            METRICS.audit_unreadable.fetch_add(1, Ordering::Relaxed);
        }
        *obj.audit_hash.lock().unwrap_or_else(|p| p.into_inner()) = Some((epoch, digest));
    }

    pub(crate) fn sent(obj: &BufferObject, bytes: &[u8]) {
        let epoch = obj.event_epoch.load(Ordering::Relaxed);
        *obj.audit_hash.lock().unwrap_or_else(|p| p.into_inner()) =
            Some((epoch, Some(hash(bytes))));
    }

    static SWEEP_STATE: Mutex<(usize, u64)> = Mutex::new((0, u64::MAX));

    /// Incrementally re-hashes up to `16 MiB` per frame of unlocked upload-only objects
    /// to detect unlocked CPU mutations.
    pub(crate) fn rehash_unlocked() {
        let cur_frame = crate::frame::frame_index();
        let start_addr = {
            let mut st = SWEEP_STATE.lock().unwrap_or_else(|p| p.into_inner());
            if st.1 == cur_frame {
                return;
            }
            st.1 = cur_frame;
            st.0
        };
        crate::wcheap::check::rehash_closed();

        let mut batch: Vec<Arc<BufferObject>> = Vec::new();
        let mut scanned_bytes = 0usize;
        let mut resume_addr = 0usize;
        {
            let map = DIRECTORY.read_map();
            let iter = map
                .by_start
                .range(start_addr..)
                .chain(map.by_start.range(..start_addr));
            for (&addr, obj) in iter {
                if scanned_bytes >= SWEEP_BYTE_BUDGET {
                    resume_addr = addr;
                    break;
                }
                if !obj.still_in_class() || obj.write_locked() {
                    continue;
                }
                scanned_bytes += obj.bytes;
                batch.push(Arc::clone(obj));
            }
        }
        SWEEP_STATE.lock().unwrap_or_else(|p| p.into_inner()).0 = resume_addr;

        for obj in batch {
            let epoch_before = obj.event_epoch.load(Ordering::Relaxed);
            let stored = *obj.audit_hash.lock().unwrap_or_else(|p| p.into_inner());
            let Some((stored_epoch, Some(expected_hash))) = stored else {
                continue;
            };
            if stored_epoch != epoch_before || obj.write_locked() {
                continue;
            }
            let current_hash = hash_title_bytes(&obj);
            METRICS.audit_checks.fetch_add(1, Ordering::Relaxed);
            if obj.event_epoch.load(Ordering::Relaxed) != epoch_before
                || obj.write_locked()
                || !obj.still_in_class()
            {
                continue;
            }
            if let Some(actual) = current_hash {
                if actual != expected_hash {
                    record_silent_mutation(&obj);
                }
            }
        }
    }

    fn record_silent_mutation(obj: &BufferObject) {
        METRICS.audit_changed.fetch_add(1, Ordering::Relaxed);
        static LOGGED_CHAINS: Mutex<Vec<[u64; crate::writers::CHAIN_DEPTH]>> =
            Mutex::new(Vec::new());
        let first_seen = {
            let mut list = LOGGED_CHAINS.lock().unwrap_or_else(|p| p.into_inner());
            if list.contains(&obj.creator_chain) {
                false
            } else {
                list.push(obj.creator_chain);
                true
            }
        };
        now(obj);
        if first_seen {
            tracing::warn!(
                va = format_args!("{:#x}", obj.base),
                len = obj.bytes,
                bind = format_args!("{:#x}", obj.bind_flags),
                mem_flags = format_args!("{:#x}", obj.memory_flags),
                heap = ?obj.home,
                creator = crate::writers::chain_text(&obj.creator_chain),
                "bufobj::check: detected unlocked CPU write outside lock/unlock hooks"
            );
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    use crate::hostmem::report_list;
    use std::fmt::Write as _;
    use std::sync::Mutex;

    fn snapshot_counters() -> Vec<u64> {
        let mut out = Vec::with_capacity(48);
        out.push(METRICS.created_count[0].load(Ordering::Relaxed));
        out.push(METRICS.created_count[1].load(Ordering::Relaxed));
        out.push(METRICS.created_bytes[0].load(Ordering::Relaxed));
        out.push(METRICS.created_bytes[1].load(Ordering::Relaxed));
        out.push(METRICS.reg_by_api.load(Ordering::Relaxed));
        out.push(METRICS.reg_at_return.load(Ordering::Relaxed));
        for c in &METRICS.excluded_by {
            out.push(c.load(Ordering::Relaxed));
        }
        out.push(METRICS.released_owned.load(Ordering::Relaxed));
        out.push(METRICS.stale_evicted.load(Ordering::Relaxed));
        out.push(METRICS.first_uploads.load(Ordering::Relaxed));
        out.push(METRICS.first_upload_bytes.load(Ordering::Relaxed));
        out.push(METRICS.close_uploads.load(Ordering::Relaxed));
        out.push(METRICS.close_upload_bytes.load(Ordering::Relaxed));
        out.push(METRICS.closes_before_use.load(Ordering::Relaxed));
        out.push(METRICS.closes_unseen_lock.load(Ordering::Relaxed));
        out.push(METRICS.locks_opened.load(Ordering::Relaxed));
        for c in &METRICS.left_by {
            out.push(c.load(Ordering::Relaxed));
        }
        out.push(METRICS.uses_under_open_lock.load(Ordering::Relaxed));
        out.push(METRICS.submitted_under_open_lock.load(Ordering::Relaxed));
        for c in &METRICS.misses_by {
            out.push(c.load(Ordering::Relaxed));
        }
        out.push(METRICS.upload_oom.load(Ordering::Relaxed));
        out.push(METRICS.staging_arenas.load(Ordering::Relaxed));
        out.push(METRICS.staging_arena_bytes.load(Ordering::Relaxed));
        out.push(METRICS.staging_standalone.load(Ordering::Relaxed));
        out.push(METRICS.staging_standalone_bytes.load(Ordering::Relaxed));
        out.push(METRICS.audit_checks.load(Ordering::Relaxed));
        out.push(METRICS.audit_bytes.load(Ordering::Relaxed));
        out.push(METRICS.audit_changed.load(Ordering::Relaxed));
        out.push(METRICS.audit_unreadable.load(Ordering::Relaxed));
        out.push(METRICS.overlaid_registrations.load(Ordering::Relaxed));
        out.push(METRICS.directory_writes_ignored.load(Ordering::Relaxed));
        out.push(METRICS.submit_uploads.load(Ordering::Relaxed));
        out.push(METRICS.submit_upload_bytes.load(Ordering::Relaxed));
        out.push(METRICS.borrowed_created[0].load(Ordering::Relaxed));
        out.push(METRICS.borrowed_created[1].load(Ordering::Relaxed));
        out.push(METRICS.borrowed_bytes[0].load(Ordering::Relaxed));
        out.push(METRICS.borrowed_bytes[1].load(Ordering::Relaxed));
        for c in &METRICS.borrowed_excluded {
            out.push(c.load(Ordering::Relaxed));
        }
        out.push(METRICS.borrowed_released.load(Ordering::Relaxed));
        out
    }

    static PREV_SNAP: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let cur = snapshot_counters();
    let delta: Vec<u64> = {
        let mut prev = PREV_SNAP.lock().unwrap_or_else(|p| p.into_inner());
        if prev.len() != cur.len() {
            prev.resize(cur.len(), 0);
        }
        let diff: Vec<u64> = cur
            .iter()
            .zip(prev.iter())
            .map(|(&a, &b)| a.saturating_sub(b))
            .collect();
        *prev = cur.clone();
        diff
    };

    // Where each counter sits in `cur` and `delta`: the order of the pushes
    // in `snapshot_counters`, spelled out once so the lines below name
    // counters instead of counting positions.
    const AT_CREATED: usize = 0;
    const AT_CREATED_BYTES: usize = AT_CREATED + 2;
    const AT_BY_API: usize = AT_CREATED_BYTES + 2;
    const AT_RETURNED: usize = AT_BY_API + 1;
    const AT_OUT: usize = AT_RETURNED + 1;
    const AT_RELEASED: usize = AT_OUT + OUT_COUNT;
    const AT_STALE: usize = AT_RELEASED + 1;
    const AT_FIRST_USES: usize = AT_STALE + 1;
    const AT_FIRST_BYTES: usize = AT_FIRST_USES + 1;
    const AT_CLOSES: usize = AT_FIRST_BYTES + 1;
    const AT_CLOSE_BYTES: usize = AT_CLOSES + 1;
    const AT_CLOSES_BEFORE_USE: usize = AT_CLOSE_BYTES + 1;
    const AT_CLOSES_UNSEEN: usize = AT_CLOSES_BEFORE_USE + 1;
    const AT_LOCKS: usize = AT_CLOSES_UNSEEN + 1;
    const AT_LEFT: usize = AT_LOCKS + 1;
    const AT_USES_OPEN: usize = AT_LEFT + LEAVE_COUNT;
    const AT_SUBMITTED_OPEN: usize = AT_USES_OPEN + 1;
    const AT_MISS: usize = AT_SUBMITTED_OPEN + 1;
    const AT_NO_UPLOAD: usize = AT_MISS + MISS_COUNT;
    const AT_ARENAS: usize = AT_NO_UPLOAD + 1;
    const AT_ARENA_BYTES: usize = AT_ARENAS + 1;
    const AT_OWN_UPLOADS: usize = AT_ARENA_BYTES + 1;
    const AT_OWN_UPLOAD_BYTES: usize = AT_OWN_UPLOADS + 1;
    const AT_CHECKS: usize = AT_OWN_UPLOAD_BYTES + 1;
    const AT_CHECK_BYTES: usize = AT_CHECKS + 1;
    const AT_CHANGED: usize = AT_CHECK_BYTES + 1;
    const AT_UNREADABLE: usize = AT_CHANGED + 1;
    const AT_OVERLAID: usize = AT_UNREADABLE + 1;
    const AT_DIR_WRITES: usize = AT_OVERLAID + 1;
    const AT_SUBMIT_SENT: usize = AT_DIR_WRITES + 1;
    const AT_SUBMIT_SENT_BYTES: usize = AT_SUBMIT_SENT + 1;
    const AT_BORROWED_IN: usize = AT_SUBMIT_SENT_BYTES + 1;
    const AT_BORROWED_IN_BYTES: usize = AT_BORROWED_IN + 2;
    const AT_BORROWED_OUT: usize = AT_BORROWED_IN_BYTES + 2;
    const AT_BORROWED_RELEASED: usize = AT_BORROWED_OUT + OUT_COUNT;
    const AT_PUSHED: usize = AT_BORROWED_RELEASED + 1;
    debug_assert_eq!(cur.len(), AT_PUSHED, "bufobj report: counter layout");

    let rate = |i: usize| delta[i] as f64 / frame_count;
    let mb_rate = |i: usize| delta[i] as f64 / (1e6 * frame_count);
    // One `label=rate/f (total=n)` entry per counter of a group.
    let by_label = |labels: &[&str], first: usize| -> String {
        report_list(labels.iter().enumerate(), ", ", "", |out, (k, label)| {
            write!(
                out,
                "{label}={:.2} (total={})",
                rate(first + k),
                cur[first + k]
            )
        })
    };
    let wc = ObjectHeap::WriteCombined as usize;
    let coh = ObjectHeap::Coherent as usize;

    let (active_n, active_b, demoted_n, demoted_b, used_n, borrowed_n, borrowed_b) = {
        let map = DIRECTORY.read_map();
        let mut acc = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        for obj in map.by_start.values() {
            if obj.still_in_class() {
                acc.0 += 1;
                acc.1 += obj.bytes as u64;
                acc.4 += u64::from(obj.copy_materialized.load(Ordering::Relaxed));
            } else {
                acc.2 += 1;
                acc.3 += obj.bytes as u64;
            }
            if obj.is_borrowed {
                acc.5 += 1;
                acc.6 += obj.bytes as u64;
            }
        }
        acc
    };

    let [copies, copy_total] = crate::shadow::object_copy_totals();
    tracing::debug!(
        "  bufobj: live={active_n} ({:.1}MB, used={used_n}, copies={copies}/{:.1}MB VRAM), demoted={demoted_n} ({:.1}MB) | created/f: wc={:.1} ({:.2}MB), coh={:.1} ({:.2}MB), api={:.1}, ret={:.1}, rel={:.1} | left out/f: {} | stale={}, overlaid={}",
        active_b as f64 / 1e6,
        copy_total as f64 / 1e6,
        demoted_b as f64 / 1e6,
        rate(AT_CREATED + wc),
        mb_rate(AT_CREATED_BYTES + wc),
        rate(AT_CREATED + coh),
        mb_rate(AT_CREATED_BYTES + coh),
        rate(AT_BY_API),
        rate(AT_RETURNED),
        rate(AT_RELEASED),
        by_label(&OUT_WORDS, AT_OUT),
        cur[AT_STALE],
        cur[AT_OVERLAID],
    );
    tracing::debug!(
        "  bufobj borrowed: live={borrowed_n} ({:.3}MB) | created/f wc={:.2} ({:.3}MB), coh={:.2} ({:.3}MB), total={} | left out/f: {} | rel={:.2} (total={})",
        borrowed_b as f64 / 1e6,
        rate(AT_BORROWED_IN + wc),
        mb_rate(AT_BORROWED_IN_BYTES + wc),
        rate(AT_BORROWED_IN + coh),
        mb_rate(AT_BORROWED_IN_BYTES + coh),
        cur[AT_BORROWED_IN] + cur[AT_BORROWED_IN + 1],
        by_label(&OUT_WORDS, AT_BORROWED_OUT),
        rate(AT_BORROWED_RELEASED),
        cur[AT_BORROWED_RELEASED],
    );
    tracing::debug!(
        "  bufobj uploads/f: first={:.1} ({:.2}MB), unlock={:.1} ({:.2}MB), at-submit={:.1} ({:.2}MB), pre-use-close={:.1}, locks={:.1}, unseen-close={:.1}, oom={:.1} | staging arenas={:.2} ({:.2}MB), standalone={:.2} ({:.2}MB) | totals: first={}, unlock={}",
        rate(AT_FIRST_USES),
        mb_rate(AT_FIRST_BYTES),
        rate(AT_CLOSES),
        mb_rate(AT_CLOSE_BYTES),
        rate(AT_SUBMIT_SENT),
        mb_rate(AT_SUBMIT_SENT_BYTES),
        rate(AT_CLOSES_BEFORE_USE),
        rate(AT_LOCKS),
        rate(AT_CLOSES_UNSEEN),
        rate(AT_NO_UPLOAD),
        rate(AT_ARENAS),
        mb_rate(AT_ARENA_BYTES),
        rate(AT_OWN_UPLOADS),
        mb_rate(AT_OWN_UPLOAD_BYTES),
        cur[AT_FIRST_USES],
        cur[AT_CLOSES],
    );
    tracing::debug!(
        "  bufobj demotions/f: {} | dir-writes-ignored={:.1} (total={})",
        by_label(&LEAVE_LABELS, AT_LEFT),
        rate(AT_DIR_WRITES),
        cur[AT_DIR_WRITES],
    );
    const TOP_SITES: usize = 12;
    let sites_text = {
        let mut sites = CALLSITE_MISSES
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone();
        sites.sort_by_key(|(_, per_kind)| std::cmp::Reverse(per_kind.iter().sum::<u64>()));
        report_list(
            sites.into_iter().take(TOP_SITES),
            ", ",
            "none",
            |out, (site, per_kind)| write!(out, "{site} {}/{}", per_kind[0], per_kind[1]),
        )
    };
    tracing::debug!(
        "  bufobj misses/f: {} | top-sites: {}",
        by_label(&MISS_LABELS, AT_MISS),
        sites_text,
    );
    seen::creation_report();
    let open_top = report_list(
        open_snapshot(&OPEN_LOCK_TABLE),
        "; ",
        "none",
        |out, (va, row)| {
            write!(
                out,
                "{va:#x} ({}B bind={:#x}): rec={}, sub_open={}, by {}",
                row.size,
                row.bind_flags,
                row.lists,
                row.submits,
                crate::writers::chain_text(&row.creator)
            )
        },
    );
    tracing::debug!(
        "  bufobj open-lock uses/f={:.2} (total={}, submitted_open={}) | top: {}",
        rate(AT_USES_OPEN),
        cur[AT_USES_OPEN],
        cur[AT_SUBMITTED_OPEN],
        open_top,
    );
    rings::ring_report();
    tracing::debug!(
        "  bufobj audit/f: checked={:.0} ({:.1}MB) | silent_writes={}, unreadable={}",
        rate(AT_CHECKS),
        mb_rate(AT_CHECK_BYTES),
        cur[AT_CHANGED],
        cur[AT_UNREADABLE],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::Barrier, thread};

    #[cfg(feature = "diagnostics")]
    #[test]
    fn open_snapshot_preserves_ties_and_releases_the_table() {
        let table = std::sync::Mutex::new(UsageRows::new());
        assert!(open_snapshot(&table).is_empty());
        for va in 0..14 {
            table.lock().unwrap().insert(
                va,
                OpenLockUsage {
                    size: va,
                    bind_flags: 0,
                    creator: [va as u64; crate::writers::CHAIN_DEPTH],
                    lists: u64::from(va == 12),
                    submits: u64::from(va == 13),
                },
            );
        }
        let snapshot = open_snapshot(&table);
        thread::scope(|s| {
            s.spawn(|| table.try_lock().unwrap().clear());
            let order: Vec<_> = snapshot
                .iter()
                .map(|(va, row)| {
                    assert_eq!(row.creator[0], *va as u64);
                    *va
                })
                .collect();
            assert_eq!(order, [13, 12, 0, 1, 2, 3, 4, 5, 6, 7]);
        });
        assert!(open_snapshot(&table).is_empty());
    }

    const WC: ObjectHeap = ObjectHeap::WriteCombined;
    const COH: ObjectHeap = ObjectHeap::Coherent;

    fn owned(base: usize, size: usize, home: ObjectHeap) -> Arc<BufferObject> {
        BufferObject::track(base, size, 0, 0, home, false, false)
    }

    fn lent(base: usize, size: usize, home: ObjectHeap) -> Arc<BufferObject> {
        BufferObject::track(base, size, 0, 0, home, false, true)
    }

    /// Plain model of the directory: a sorted map scanned without any bounds.
    type Model = BTreeMap<usize, Arc<BufferObject>>;

    fn model_below(model: &Model, addr: usize) -> Option<&Arc<BufferObject>> {
        model.range(..=addr).next_back().map(|(_, o)| o)
    }

    /// Compares every query of `dir` with the model at a fixed set of probes,
    /// then compares the published per-heap bounds with bounds worked out by hand.
    fn agrees(dir: &ObjectDirectory, model: &Model) {
        const PROBES: [[usize; 2]; 17] = [
            [0x1000, 0x100],
            [0x2000, 0],
            [0x2000, 0x1000],
            [0x2800, 0x800],
            [0x2800, 0x801],
            [0x3000, 0x1000],
            [0x4000, 0x1000],
            [0x4500, 0x800],
            [0x6000, 0x1000],
            [0x6800, 0x1000],
            [0x7000, 0x400],
            [0x7000, 0x1000],
            [0x8000, 0x1000],
            [0x9000, 0x1000],
            [0x9500, 0x200],
            [0x7200, 0x100],
            [0x2fff, 1],
        ];
        for [addr, size] in PROBES {
            let to = addr.saturating_add(size.max(1));
            let want_at = model.get(&addr).map(Arc::as_ptr);
            let below = model_below(model, addr);
            let want_holding = below.filter(|o| addr < o.end()).map(Arc::as_ptr);
            let want_in_one =
                below.is_some_and(|o| addr < o.end() && to <= o.end() && o.still_in_class());
            let want_meets = overlapping_objects(model, addr, to).next().is_some();

            assert_eq!(
                dir.at(addr).as_ref().map(Arc::as_ptr),
                want_at,
                "at {addr:#x}"
            );
            assert_eq!(
                dir.holding(addr).as_ref().map(Arc::as_ptr),
                want_holding,
                "holding {addr:#x}"
            );
            assert_eq!(
                dir.in_one(addr, size),
                want_in_one,
                "in_one {addr:#x}+{size:#x}"
            );
            assert_eq!(
                dir.meets(addr, size),
                want_meets,
                "meets {addr:#x}+{size:#x}"
            );
        }
        let map = dir.read_map();
        for home in [WC, COH] {
            let mine: Vec<&Arc<BufferObject>> = model.values().filter(|o| o.home == home).collect();
            let want = HeapEnvelope {
                live_count: mine.len(),
                lo: mine.iter().map(|o| o.base).min().unwrap_or(usize::MAX),
                hi: mine.iter().map(|o| o.end()).max().unwrap_or(0),
            };
            assert_eq!(map.envelopes[home as usize], want, "bounds of {home:?}");
        }
    }

    #[test]
    fn directory_queries_and_bounds_follow_a_plain_model() {
        let dir = ObjectDirectory::new();
        let mut model = Model::new();

        // Empty directory: nothing to remove or evict.
        agrees(&dir, &model);
        assert!(dir.remove(0x2000, false).is_none());
        assert!(dir.evict_over(0x2000, 0x1000).is_empty());

        // Two WC objects (one borrowed) and two coherent ones, with a gap
        // [0x4000, 0x6000) between the heaps.
        let wc_owned = owned(0x2000, 0x1000, WC);
        let wc_lent = lent(0x3000, 0x1000, WC);
        let coh_low = owned(0x6000, 0x1000, COH);
        let coh_high = owned(0x8000, 0x1000, COH);

        assert!(dir.insert_replacing(&wc_owned).is_empty());
        model.insert(wc_owned.base, Arc::clone(&wc_owned));
        // The same Arc twice must not be counted twice.
        assert!(dir.insert_replacing(&wc_owned).is_empty());
        agrees(&dir, &model);

        // A borrowed insert is refused when it overlaps and taken when disjoint.
        assert!(!dir.insert_borrowed(&lent(0x2800, 0x1000, WC)));
        assert!(!dir.insert_borrowed(&lent(0x2800, 0x800, WC)));
        assert!(dir.insert_borrowed(&wc_lent));
        model.insert(wc_lent.base, Arc::clone(&wc_lent));

        assert!(dir.insert_replacing(&coh_low).is_empty());
        assert!(dir.insert_replacing(&coh_high).is_empty());
        model.insert(coh_low.base, Arc::clone(&coh_low));
        model.insert(coh_high.base, Arc::clone(&coh_high));
        agrees(&dir, &model);

        // The gap between the heaps is turned away by the bounds alone.
        assert!(!dir.maybe_intersects(0x4000, 0x5000));
        assert!(!dir.maybe_intersects(0x4000, 0x5fff));
        assert!(!dir.maybe_byte(0x4500));
        assert!(!dir.maybe_byte(0x4800));
        assert!(!dir.maybe_key(0x4500));
        assert!(!dir.maybe_key(0x4800));
        assert!(!dir.maybe_contained(0x4000, 0x5000));

        // The borrowed flag must match for a removal to happen.
        assert!(dir.remove(wc_lent.base, false).is_none());
        assert!(dir.remove(wc_owned.base, true).is_none());
        assert!(dir.remove(wc_lent.base, true).is_some());
        model.remove(&wc_lent.base);
        agrees(&dir, &model);

        // A zero-length WC object replaced at the same start by a coherent one
        // keeps both heaps' bounds exact.
        let empty = owned(0x7000, 0, WC);
        assert!(dir.insert_replacing(&empty).is_empty());
        model.insert(empty.base, Arc::clone(&empty));
        agrees(&dir, &model);
        assert!(dir.at(0x7000).is_some());
        let swapped = owned(0x7000, 0x400, COH);
        assert!(dir.insert_replacing(&swapped).is_empty());
        model.insert(swapped.base, Arc::clone(&swapped));
        agrees(&dir, &model);

        // Demotion over a span marks every object in it and keeps the entries.
        dir.demote_over(0x6000, 0x2500, Demotion::CopyTarget);
        for demoted in [&coh_low, &swapped, &coh_high] {
            assert!(!demoted.still_in_class());
        }
        assert!(wc_owned.still_in_class());
        agrees(&dir, &model);

        // Eviction over the same span drops all three and recomputes the bounds.
        assert_eq!(dir.evict_over(0x6000, 0x2500).len(), 3);
        for gone in [&coh_low, &swapped, &coh_high] {
            model.remove(&gone.base);
        }
        agrees(&dir, &model);

        // Removing the last WC object empties the WC bounds.
        assert!(dir.remove(wc_owned.base, false).is_some());
        model.remove(&wc_owned.base);
        agrees(&dir, &model);
    }

    #[test]
    fn lookups_stay_right_while_another_thread_registers_and_releases() {
        const READER_THREADS: usize = 4;
        const STEPS: usize = 2_000;
        let dir = ObjectDirectory::new();
        dir.insert_replacing(&owned(0x1000_0000, 0x10_0000, WC));
        dir.insert_replacing(&owned(0x6000_0000, 0x10_0000, COH));

        let writer_done = AtomicBool::new(false);
        let go = Barrier::new(READER_THREADS + 1);
        thread::scope(|threads| {
            for reader in 0..READER_THREADS {
                let (dir, writer_done, go) = (&dir, &writer_done, &go);
                threads.spawn(move || {
                    go.wait();
                    let mut round = 0usize;
                    while round < 64 || !writer_done.load(Ordering::Acquire) {
                        // The two fixed objects never disappear.
                        assert!(dir.in_one(0x1000_1000, 0x1000));
                        assert!(dir.in_one(0x6000_1000, 0x1000));
                        assert!(dir.meets(0x1000_0000, 0x100));
                        // Nothing lives between the heaps or above both.
                        assert!(!dir.meets(0x4000_0000, 0x1000));
                        assert!(!dir.in_one(0x4000_0000, 0x1000));
                        assert!(dir.holding(0x9000_0000).is_none());
                        // Releasing an address nobody registered finds nothing.
                        let nobody = 0x4000_0000 + ((round + reader) & 0xff) * 0x100;
                        assert!(dir.remove(nobody, false).is_none());
                        round += 1;
                    }
                });
            }
            threads.spawn(|| {
                go.wait();
                for step in 0..STEPS {
                    let base = 0x2000_0000 + (step % 32) * 0x1_0000;
                    if dir.remove(base, false).is_none() {
                        dir.insert_replacing(&owned(base, 0x4000, WC));
                    }
                }
                writer_done.store(true, Ordering::Release);
            });
        });
    }

    #[test]
    fn edge_churn_on_both_heaps_keeps_fixed_objects_and_rescans_rarely() {
        const READER_THREADS: usize = 4;
        const STEPS: usize = 1_500;
        let dir = ObjectDirectory::new();
        // Interior objects that stay for the whole run.
        dir.insert_replacing(&owned(0x2000_0000, 0x10_0000, WC));
        dir.insert_replacing(&owned(0x6000_0000, 0x10_0000, COH));

        let writer_done = AtomicBool::new(false);
        let go = Barrier::new(READER_THREADS + 1);
        thread::scope(|threads| {
            for _ in 0..READER_THREADS {
                threads.spawn(|| {
                    go.wait();
                    let mut round = 0u32;
                    while round < 64 || !writer_done.load(Ordering::Acquire) {
                        assert!(dir.in_one(0x2000_1000, 0x2000));
                        assert!(dir.in_one(0x6000_1000, 0x2000));
                        // Any snapshot that is accepted covers both fixed objects.
                        if let Some([wc, coh]) = dir.envelope.try_load() {
                            assert!(wc.live_count >= 1);
                            assert!(wc.lo <= 0x2000_0000 && wc.hi >= 0x2010_0000);
                            assert!(coh.live_count >= 1);
                            assert!(coh.lo <= 0x6000_0000 && coh.hi >= 0x6010_0000);
                        }
                        assert!(!dir.in_one(0x0100_0000, 0x1000));
                        assert!(!dir.in_one(0x9000_0000, 0x1000));
                        assert!(!dir.meets(0x4500_0000, 0x1000));
                        round += 1;
                    }
                });
            }
            threads.spawn(|| {
                go.wait();
                for step in 0..STEPS {
                    // Objects that become the lowest and highest of each heap
                    // and go away again at once.
                    let edges = [
                        owned(0x1000_0000, 0x1_0000, WC),
                        owned(0x3000_0000, 0x1_0000, WC),
                        owned(0x5000_0000, 0x1_0000, COH),
                        owned(0x7000_0000, 0x1_0000, COH),
                    ];
                    for edge in &edges {
                        dir.insert_replacing(edge);
                    }
                    for edge in &edges {
                        assert!(dir.remove(edge.base, false).is_some());
                    }
                    // Smaller edge objects at moving addresses.
                    let shift = (step & 7) * 0x1000;
                    let low_wc = owned(0x1000_0000 + shift, 0x800, WC);
                    let high_coh = owned(0x7000_0000 + shift, 0x800, COH);
                    dir.insert_replacing(&low_wc);
                    dir.insert_replacing(&high_coh);
                    assert!(dir.remove(low_wc.base, false).is_some());
                    assert!(dir.remove(high_coh.base, false).is_some());

                    // A WC object next to a coherent one, both dropped together,
                    // either by one replacing registration or by an allocation.
                    dir.insert_replacing(&owned(0x3f00_0000, 0x1_0000, WC));
                    dir.insert_replacing(&owned(0x3f01_0000, 0x1_0000, COH));
                    if step % 2 == 0 {
                        let wide = owned(0x3f00_0000, 0x2_0000, WC);
                        assert_eq!(dir.insert_replacing(&wide).len(), 2);
                        assert!(dir.remove(wide.base, false).is_some());
                    } else {
                        assert_eq!(dir.evict_over(0x3f00_0000, 0x2_0000).len(), 2);
                    }
                }
                writer_done.store(true, Ordering::Release);
            });
        });

        let [wc, coh] = dir.envelope.try_load().expect("no publish is in flight");
        assert_eq!(
            wc,
            HeapEnvelope {
                live_count: 1,
                lo: 0x2000_0000,
                hi: 0x2010_0000
            }
        );
        assert_eq!(
            coh,
            HeapEnvelope {
                live_count: 1,
                lo: 0x6000_0000,
                hi: 0x6010_0000
            }
        );

        // Bound rescans under mixed churn: 256 objects per heap, 2,000 random
        // registrations and releases.
        let busy = ObjectDirectory::new();
        for slot in 0..256usize {
            busy.insert_replacing(&owned(0x2_0000_0000 + slot * 0x2_0000, 0x1_0000, WC));
            busy.insert_replacing(&owned(0x6_0000_0000 + slot * 0x2_0000, 0x1_0000, COH));
        }
        assert_eq!(busy.read_map().rescan_count, 0, "inserts never rescan");
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        const CHANGES: usize = 2_000;
        for _ in 0..CHANGES {
            let slot = (random() % 256) as usize;
            let home = if random() & 1 == 0 { WC } else { COH };
            let first = if home == WC {
                0x2_0000_0000
            } else {
                0x6_0000_0000
            };
            let base = first + slot * 0x2_0000;
            if busy.remove(base, false).is_none() {
                busy.insert_replacing(&owned(base, 0x1_0000, home));
            }
        }
        let rescans = busy.read_map().rescan_count;
        // About 2 in 256 removals sit on a bound; allow under 2% of all changes.
        assert!(
            rescans * 50 < CHANGES,
            "{rescans} rescans in {CHANGES} changes"
        );
    }

    /// Publishes generation `g` with every field derived from it, so a reader
    /// can tell a mixed snapshot from a whole one.
    fn generation(g: usize, coh_extra: usize, coh_base: usize) -> [HeapEnvelope; 2] {
        [
            HeapEnvelope {
                live_count: g,
                lo: g << 12,
                hi: (g << 12) + 0x1000,
            },
            HeapEnvelope {
                live_count: g + coh_extra,
                lo: coh_base.wrapping_add(g << 12),
                hi: coh_base.wrapping_add(0x1000).wrapping_add(g << 12),
            },
        ]
    }

    fn seqlock_litmus(coh_extra: usize, coh_base: usize, last: usize) {
        let lock = EnvelopeSeqlock::empty();
        lock.publish(generation(1, coh_extra, coh_base));
        assert!(lock.try_load().is_some());

        // While the version is odd a write is in flight and nothing is returned.
        let settled = lock.version.load(Ordering::Acquire);
        assert_eq!(settled % 2, 0);
        lock.version.store(settled + 1, Ordering::Release);
        assert!(lock.try_load().is_none());
        lock.version.store(settled, Ordering::Release);
        let [wc, coh] = lock.try_load().expect("even version gives a snapshot");
        assert_eq!((wc.live_count, coh.live_count), (1, 1 + coh_extra));

        // Readers racing a writer only ever see whole generations, in order.
        let writer_done = AtomicBool::new(false);
        let go = Barrier::new(5);
        thread::scope(|threads| {
            let readers: Vec<_> = (0..4)
                .map(|_| {
                    threads.spawn(|| {
                        go.wait();
                        let mut whole = 0u64;
                        let mut newest = 0usize;
                        while whole == 0 || !writer_done.load(Ordering::Acquire) {
                            let Some(seen) = lock.try_load() else {
                                continue;
                            };
                            let g = seen[0].live_count;
                            assert!(g >= newest, "generation went back: {g} < {newest}");
                            assert_eq!(seen, generation(g, coh_extra, coh_base), "mixed at {g}");
                            newest = g;
                            whole += 1;
                        }
                        whole
                    })
                })
                .collect();
            threads.spawn(|| {
                go.wait();
                for g in 2..=last {
                    lock.publish(generation(g, coh_extra, coh_base));
                }
                writer_done.store(true, Ordering::Release);
            });
            for reader in readers {
                assert!(reader.join().unwrap() > 0);
            }
        });
    }

    #[test]
    fn seqlock_readers_never_see_a_torn_generation() {
        seqlock_litmus(1, 0x8000_0000, 10_000);
        seqlock_litmus(3, 0x4000_0000, 6_000);
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_directory_against_plain_rwlock_map() {
        use std::time::Instant;

        let dir = ObjectDirectory::new();
        let plain: RwLock<Model> = RwLock::new(Model::new());
        for slot in 0..256usize {
            for (first, home) in [(0x2_0000_0000usize, WC), (0x6_0000_0000, COH)] {
                let object = owned(first + slot * 0x20_0000, 0x10_0000, home);
                dir.insert_replacing(&object);
                plain.write().unwrap().insert(object.base, object);
            }
        }

        // Probes outside both heaps, like most graphics-heap and streaming lookups.
        let far_probes: [[usize; 2]; 4] = [
            [0x1_1000_0000, 0x1000],
            [0x4_2000_0000, 0x4000],
            [0x8_3000_0000, 0x1000],
            [0x9_4000_0000, 0x2000],
        ];
        const THREADS: usize = 8;
        const ROUNDS: usize = 1_000_000;
        let time = |probe: &(dyn Fn(usize, usize) -> bool + Sync)| {
            let begun = Instant::now();
            thread::scope(|threads| {
                for _ in 0..THREADS {
                    threads.spawn(|| {
                        let found: usize = (0..ROUNDS)
                            .map(|i| {
                                let [addr, size] = far_probes[i % 4];
                                usize::from(probe(addr, size))
                            })
                            .sum();
                        std::hint::black_box(found);
                    });
                }
            });
            begun.elapsed().as_secs_f64() * 1e3
        };
        let locked_ms = time(&|addr, size| {
            let map = plain.read().unwrap();
            overlapping_objects(&map, addr, addr.saturating_add(size))
                .next()
                .is_some()
        });
        let directory_ms = time(&|addr, size| dir.meets(addr, size));
        eprintln!(
            "{THREADS} threads x {ROUNDS} probes: RwLock map {locked_ms:.2} ms, directory \
             {directory_ms:.2} ms, {:.2}x",
            locked_ms / directory_ms
        );
    }

    /// The report names each counter by its place in the list
    /// `snapshot_counters` builds; it checks that the list has exactly the
    /// places it names, so a counter added to one side only fails here.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn the_report_reads_the_whole_counter_list() {
        report(1.0);
        report(2.0);
    }
}
