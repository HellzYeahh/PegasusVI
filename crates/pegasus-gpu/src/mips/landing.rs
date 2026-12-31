//! Transient buffers: where the storage queue writes a handle's reads, and
//! how their arrival is tracked.
//!
//! A read of a handle gets a zeroed heap buffer of its size
//! ([`read_into`]). The storage queue cuts it into requests that finish on
//! several workers in any order; each says what it covered ([`landed`]).
//! The buffer is complete when every byte is covered: a byte two requests
//! bring counts once (and is logged), so sizes merely adding up never
//! completes a buffer early. The complete buffer is detiled on the thread
//! that brought its last bytes, and its change moves on.
//!
//! The heap memory is reference counted. The buffer holds it until it is
//! complete; each storage request that writes into it holds it from its
//! enqueue ([`destination`]) to its end. So a request never writes freed
//! memory, and no new buffer can start at an address a request still names.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex};

use super::detile::{Read, Target, Wants, detile_read, layout_from};
use super::report::{Doubt, Tally, doubt, tally};
use super::stock::{Check, compare, kept_check};
use super::{HyperionCheckPair, Layer, RangeKind, changes, is_handle, with_layer};

/// Minimum pooled buffer size (4 KiB, `1 << 12`).
const POOL_MIN_SHIFT: u32 = 12;
/// Maximum pooled buffer size (16 MiB, `1 << 24`); larger reads allocate/drop directly.
const POOL_MAX_SHIFT: u32 = 24;
const POOL_BUCKETS: usize = (POOL_MAX_SHIFT - POOL_MIN_SHIFT + 1) as usize;
const POOL_MAX_BUFFER: usize = 1 << POOL_MAX_SHIFT;
/// Pool byte caps: 32 MiB on standard systems, 8 MiB on `< 10 GiB` low-VRAM systems.
const POOL_CAP_NORMAL: usize = 32 << 20;
const POOL_CAP_LOW_VRAM: usize = 8 << 20;

#[inline]
fn pool_cap_bytes() -> usize {
    if crate::low_vram::is_active() {
        POOL_CAP_LOW_VRAM
    } else {
        POOL_CAP_NORMAL
    }
}

/// Maps requested `len` to `(bucket_index, allocation_capacity)` when pool-eligible.
#[inline]
fn pool_bucket(len: usize) -> Option<(usize, usize)> {
    if len == 0 || len > POOL_MAX_BUFFER {
        return None;
    }
    let cap = len.max(1 << POOL_MIN_SHIFT).next_power_of_two();
    let idx = (cap.trailing_zeros() - POOL_MIN_SHIFT) as usize;
    Some((idx, cap))
}

struct ReadBufferPool {
    buckets: [Vec<Box<[u8]>>; POOL_BUCKETS],
    cached_bytes: usize,
}

impl ReadBufferPool {
    const fn new() -> Self {
        Self {
            buckets: [const { Vec::new() }; POOL_BUCKETS],
            cached_bytes: 0,
        }
    }

    fn take(&mut self, bucket: usize) -> Option<Box<[u8]>> {
        let buf = self.buckets[bucket].pop()?;
        self.cached_bytes = self.cached_bytes.saturating_sub(buf.len());
        Some(buf)
    }

    fn give_back(&mut self, bucket: usize, buf: Box<[u8]>, cap_limit: usize) -> bool {
        let bytes = buf.len();
        if bytes > cap_limit {
            return false;
        }
        // Evict largest cached buffers first if needed to fit the hot working size.
        while self.cached_bytes.saturating_add(bytes) > cap_limit {
            let Some(evicted) = self.evict_one(bucket) else {
                return false;
            };
            drop(evicted);
        }
        self.cached_bytes += bytes;
        self.buckets[bucket].push(buf);
        true
    }

    fn evict_one(&mut self, avoid_bucket: usize) -> Option<Box<[u8]>> {
        for idx in (0..POOL_BUCKETS).rev() {
            if idx != avoid_bucket
                && let Some(buf) = self.buckets[idx].pop()
            {
                self.cached_bytes = self.cached_bytes.saturating_sub(buf.len());
                return Some(buf);
            }
        }
        if let Some(buf) = self.buckets[avoid_bucket].pop() {
            self.cached_bytes = self.cached_bytes.saturating_sub(buf.len());
            return Some(buf);
        }
        None
    }
}

static READ_POOL: Mutex<ReadBufferPool> = Mutex::new(ReadBufferPool::new());
static POOL_CACHED_BYTES: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static POOL_HITS: AtomicU64 = AtomicU64::new(0);

/// Heap bytes shared by a buffer and the requests writing into it.
/// Pooled by power-of-two capacity class to eliminate per-mip `VirtualAlloc`/
/// `VirtualFree` and page-fault churn while streaming at high speed.
pub(super) struct HeapBytes {
    ptr: *mut u8,
    /// Logical read length exposed to `Coverage` and detiling (`<= cap`).
    len: usize,
    /// Backing allocation capacity returned to [`READ_POOL`] on drop.
    cap: usize,
}

// SAFETY: plain heap memory; each storage request writes its own bytes and
// the detiling reads them only after all have landed.
unsafe impl Send for HeapBytes {}
unsafe impl Sync for HeapBytes {}

impl HeapBytes {
    fn acquire(len: usize) -> Arc<HeapBytes> {
        let (boxed, cap) = if let Some((bucket, bucket_cap)) = pool_bucket(len) {
            let reused = if POOL_CACHED_BYTES.load(Acquire) >= bucket_cap {
                let mut pool = READ_POOL.lock().unwrap_or_else(|e| e.into_inner());
                let got = pool.take(bucket);
                POOL_CACHED_BYTES.store(pool.cached_bytes, Release);
                got
            } else {
                None
            };
            match reused {
                Some(buf) => {
                    #[cfg(test)]
                    let buf = {
                        let mut buf = buf;
                        POOL_HITS.fetch_add(1, Relaxed);
                        // Synthetic unit tests land claims without writing bytes into `ptr`.
                        buf[..len].fill(0);
                        buf
                    };
                    (buf, bucket_cap)
                }
                None => (vec![0u8; bucket_cap].into_boxed_slice(), bucket_cap),
            }
        } else {
            (vec![0u8; len].into_boxed_slice(), len)
        };
        Arc::new(HeapBytes {
            len,
            cap,
            ptr: Box::into_raw(boxed).cast(),
        })
    }

    pub(super) fn size(&self) -> usize {
        self.len
    }

    /// # Safety
    /// Every byte has landed, so only a request repeating bytes already
    /// landed (logged as [`Doubt::OffBuffer`]) can still write here.
    unsafe fn contents(&self) -> &[u8] {
        // SAFETY: `self.len <= self.cap`, backing slice alive with `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for HeapBytes {
    fn drop(&mut self) {
        let whole = std::ptr::slice_from_raw_parts_mut(self.ptr, self.cap);
        // SAFETY: reconstructed with the exact `self.cap` allocation length from `acquire`.
        let boxed = unsafe { Box::from_raw(whole) };
        if let Some((bucket, bucket_cap)) = pool_bucket(self.cap)
            && bucket_cap == self.cap
        {
            let cap_limit = pool_cap_bytes();
            let mut pool = READ_POOL.lock().unwrap_or_else(|e| e.into_inner());
            let kept = pool.give_back(bucket, boxed, cap_limit);
            POOL_CACHED_BYTES.store(pool.cached_bytes, Release);
            let _ = kept;
        }
    }
}

/// A storage request's claim on a transient buffer, from its enqueue to its
/// end: the memory, and the bytes `[offset, offset + len)` it writes.
pub struct BufferClaim {
    scratch: Arc<HeapBytes>,
    pub(super) offset: usize,
    pub(super) len: usize,
}

/// Where a storage request's bytes go.
pub enum ReadTarget {
    /// Title memory: nothing of this module's.
    TitleMemory,
    /// Into a transient buffer, kept alive until the request ends.
    Buffer(BufferClaim),
    /// On a handle value, or straddling a buffer's edge: nothing is written
    /// (counted, logged once).
    Declined,
}

/// Disjoint covered spans of a buffer, start to end, with touching spans
/// merged, and the bytes they cover.
#[derive(Default)]
pub(super) struct Coverage {
    pub(super) covered_runs: BTreeMap<usize, usize>,
    pub(super) bytes: usize,
}

impl Coverage {
    /// Covers `[from, to)`: the bytes newly covered, and whether it overlapped
    /// bytes covered before.
    pub(super) fn add(&mut self, from: usize, to: usize) -> (usize, bool) {
        let mut merged = (from, to);
        let mut overlapped = false;
        let mut absorbed = 0;
        loop {
            let near = self
                .covered_runs
                .range(..=merged.1)
                .next_back()
                .map(|(&a, &b)| (a, b));
            let Some((a, b)) = near.filter(|&(_, b)| b >= merged.0) else {
                break;
            };
            self.covered_runs.remove(&a);
            overlapped |= a < to && b > from;
            absorbed += b - a;
            merged = (merged.0.min(a), merged.1.max(b));
        }
        self.covered_runs.insert(merged.0, merged.1);
        let fresh = merged.1 - merged.0 - absorbed;
        self.bytes += fresh;
        (fresh, overlapped)
    }
}

/// Verification probe for a stock read issued solely under `PEGASUS_HYPERION_CHECK=1`.
struct HyperionProbe {
    pair: Arc<Mutex<HyperionCheckPair>>,
    levels: (u32, u32),
    first: u32,
    form: Arc<crate::texevents::LevelShape>,
    texture: Arc<crate::texevents::RegistryTexture>,
    key: [u32; 14],
    was_shifted: bool,
}

/// A transient buffer.
pub(super) struct Pending {
    owner_handle: u64,
    /// The change it serves; `None` drops its bytes (no such handle, or no
    /// change waiting).
    serves: Option<u64>,
    /// Its offset in the range's image (from the memory field's value).
    image_at: u64,
    pub(super) scratch: Arc<HeapBytes>,
    coverage: Coverage,
    any_failed: bool,
    /// Set for a read made only to compare with a stored texture.
    probe: Option<Box<Check>>,
    /// Set for a read made only to compare with a Hyperion `.pgtx` load.
    hyperion_probe: Option<Box<HyperionProbe>>,
}

/// Buffers that exist; while 0, [`destination`] never takes the lock.
static OPEN_BUFFERS: AtomicU64 = AtomicU64::new(0);

/// Counts a read made of nothing.
pub fn not_read(skipped: u64) {
    tally(Tally::ReadsSaved, 1);
    tally(Tally::ReadBytesSaved, skipped);
    super::stock::note_read_saved(skipped);
}

/// Memory for one read of `handle`'s waiting change: `len` bytes standing
/// for the image from `offset` (relative to the memory field's value). The
/// title issues its read to this address. Never null; for a handle unknown
/// or without a change waiting, the bytes are dropped once they land.
pub fn read_into(id: u64, from: u64, count: u64) -> *mut u8 {
    let (handle, offset, len) = (id, from, count);
    if count == 0 {
        return std::ptr::NonNull::dangling().as_ptr();
    }
    tally(Tally::Reads, 1);
    tally(Tally::ReadBytes, len);
    with_layer(|layer| {
        let (change, check, hyperion_probe) = claim(layer, handle, offset, len);
        let scratch = HeapBytes::acquire(len as usize);
        let ptr = scratch.ptr;
        let pending = Pending {
            owner_handle: handle,
            serves: change,
            image_at: offset,
            scratch,
            coverage: Coverage::default(),
            any_failed: false,
            probe: check,
            hyperion_probe,
        };
        layer.pending.insert(ptr as usize, pending);
        OPEN_BUFFERS.fetch_add(1, Relaxed);
        ptr
    })
}

/// Which change a new read serves, or the comparison it is for.
fn claim(
    layer: &mut Layer,
    handle: u64,
    offset: u64,
    len: u64,
) -> (Option<u64>, Option<Box<Check>>, Option<Box<HyperionProbe>>) {
    let held = match layer.mip(handle) {
        Ok(found) => found,
        Err(reason) => {
            doubt(reason, || {
                format!("read_into({handle:#x}, {offset:#x}, {len:#x})")
            });
            return (None, None, None);
        }
    };
    let size = held.range.size;
    if offset.saturating_add(len) > size {
        doubt(Doubt::Misplaced, || {
            format!(
                "read {offset:#x}+{len:#x} of handle {handle:#x} overruns its {size:#x}-byte range"
            )
        });
    }
    let (key, kind, shifted) = (held.key, held.range.kind, held.range.starts_at_first);
    let Some(change) = held.open_changes.back_mut().filter(|c| !c.all_asked) else {
        doubt(Doubt::NoChange, || {
            format!("read_into({handle:#x}, {offset:#x}, {len:#x}) with nothing waiting")
        });
        return (None, None, None);
    };
    if change.is_hyperion() {
        let probe = match (
            crate::hyperion_dstorage::check_mode(),
            change.hyperion_check_pair(),
            change.texture.clone(),
        ) {
            (true, Some(pair), Some((shape, hosted))) => Some(Box::new(HyperionProbe {
                pair,
                levels: change.brings,
                first: change.first,
                form: shape,
                texture: hosted,
                key,
                was_shifted: shifted,
            })),
            _ => None,
        };
        return (None, None, probe);
    }
    if !change.found() {
        change.outstanding += 1;
        return (Some(change.number), None, None);
    }
    // Answered from the store: read only to compare, and the change does
    // not wait for it.
    let check = match (kept_check(), change.name, change.texture.clone()) {
        (true, Some(name), Some((shape, hosted))) => Some(Box::new(Check {
            expected: change.stored_hashes(),
            levels: change.brings,
            first: change.first,
            form: shape,
            texture: hosted,
            name,
            key,
            kind,
            was_shifted: shifted,
        })),
        _ => {
            doubt(Doubt::KeptRead, || {
                format!(
                    "read_into({handle:#x}, {offset:#x}, {len:#x}) for a change the store answered"
                )
            });
            None
        }
    };
    (None, check, None)
}

/// Where the storage queue should write `[at, at + len)`, asked at enqueue
/// and carried with the request to its end (`pegasus_hle` dstorage). From
/// here on the request holds the buffer's memory.
pub fn destination(start: usize, count: usize) -> ReadTarget {
    let (at, len) = (start, count);
    match (is_handle(at as u64), OPEN_BUFFERS.load(Relaxed)) {
        (true, _) => refuse(|| format!("a read aimed at {at:#x}+{len:#x}, which is a handle")),
        (false, 0) => ReadTarget::TitleMemory,
        (false, _) => among_buffers(at, len),
    }
}

/// Logs why a destination was refused, and refuses it.
fn refuse(why: impl FnOnce() -> String) -> ReadTarget {
    doubt(Doubt::OffBuffer, why);
    ReadTarget::Declined
}

fn among_buffers(at: usize, len: usize) -> ReadTarget {
    let stop = at.saturating_add(len);
    let answer = with_layer(|layer| {
        let holding = layer
            .pending
            .range(..=at)
            .next_back()
            .filter(|(start, p)| *start + p.scratch.size() > at);
        let entering = layer
            .pending
            .range(at..stop)
            .find(|(start, _)| **start > at);
        match (holding, entering) {
            (None, None) => Some(ReadTarget::TitleMemory),
            (Some((&start, p)), None) if stop <= start + p.scratch.size() => {
                Some(ReadTarget::Buffer(BufferClaim {
                    scratch: p.scratch.clone(),
                    offset: at - start,
                    len,
                }))
            }
            _ => None,
        }
    });
    answer.unwrap_or_else(|| {
        refuse(|| format!("a read into {at:#x}+{len:#x} crosses the edge of a mip buffer"))
    })
}

/// What a completed buffer goes on to do.
enum Next {
    /// Detile for its change.
    Fill {
        change: u64,
        target: (
            Arc<crate::texevents::LevelShape>,
            Arc<crate::texevents::RegistryTexture>,
        ),
        levels: (u32, u32),
        level0: bool,
        image: Option<(u32, Option<pegasus_formats::texture::Layout>)>,
        origin: (RangeKind, bool),
    },
    /// Detile only to compare with the stored texture.
    Compare(
        Box<Check>,
        Option<(u32, Option<pegasus_formats::texture::Layout>)>,
    ),
    /// Detile only to compare with a Hyperion `.pgtx` load (`PEGASUS_HYPERION_CHECK=1`).
    CompareHyperion(
        Box<HyperionProbe>,
        Option<(u32, Option<pegasus_formats::texture::Layout>)>,
    ),
}

/// A storage request into `into` ended, well or not (`pegasus_hle`
/// dstorage, on its worker, before it writes the request's status). If it
/// wrote into a transient buffer and that buffer is now complete, the
/// buffer is detiled here, its upload queued, and any change this lets
/// finish is finished. The request's claim on the memory ends on return.
pub fn landed(request: ReadTarget, succeeded: bool) {
    let ReadTarget::Buffer(claim) = request else {
        return;
    };
    if claim.len != 0 {
        settle_claim(&claim, succeeded);
    }
}

fn settle_claim(claim: &BufferClaim, ok: bool) {
    let Some((buffer, next)) = with_layer(|layer| arrive(layer, claim, ok)) else {
        return;
    };
    let owner = buffer.owner_handle;
    let image = |given: Option<(u32, Option<pegasus_formats::texture::Layout>)>| match given? {
        (first, Some(layout)) => Some((layout, first)),
        (first, None) => {
            doubt(Doubt::Misplaced, || {
                format!(
                    "no console layout for handle {owner:#x}'s description started at level {first}; using the full one"
                )
            });
            None
        }
    };
    // SAFETY: the buffer is complete.
    let bytes = unsafe { buffer.scratch.contents() };
    match next {
        Next::Compare(check, given) => {
            let image = image(given);
            let read = Read {
                offset: buffer.image_at,
                bytes,
                image: image.as_ref(),
            };
            let to = Target {
                shape: &check.form,
                hosted: &check.texture,
                levels: check.levels,
            };
            let made = detile_read(
                to,
                read,
                Wants {
                    level0: false,
                    hashes: true,
                    bytes_to: Tally::DetiledBytes,
                },
            );
            // Nothing is uploaded: the stored texture stays as it is.
            compare(&check, owner, &made.hashes);
        }
        Next::CompareHyperion(probe, given) => {
            let image = image(given);
            let read = Read {
                offset: buffer.image_at,
                bytes,
                image: image.as_ref(),
            };
            let to = Target {
                shape: &probe.form,
                hosted: &probe.texture,
                levels: probe.levels,
            };
            let made = detile_read(
                to,
                read,
                Wants {
                    level0: false,
                    hashes: true,
                    bytes_to: Tally::DetiledBytes,
                },
            );
            let mut pair = probe.pair.lock().unwrap_or_else(|e| e.into_inner());
            pair.record_stock(owner, &made.hashes);
        }
        Next::Fill {
            change,
            target,
            levels,
            level0,
            image: given,
            origin,
        } => {
            let image = image(given);
            let read = Read {
                offset: buffer.image_at,
                bytes,
                image: image.as_ref(),
            };
            let to = Target {
                shape: &target.0,
                hosted: &target.1,
                levels,
            };
            let made = detile_read(
                to,
                read,
                Wants {
                    level0,
                    hashes: kept_check(),
                    bytes_to: Tally::DetiledBytes,
                },
            );
            if made.misplaced {
                let layout = target.0.layout();
                let (at, size) = (buffer.image_at, buffer.scratch.size());
                doubt(Doubt::Misplaced, || {
                    format!(
                        "read {at:#x}+{size:#x} of handle {owner:#x} does not hold all of levels {}..{} where the layout \
                         has them (image {:#x}, slice {:#x} x {}, {:?}, thick {}, {} samples); the cut levels are skipped",
                        levels.0,
                        levels.1,
                        layout.size,
                        layout.slice_size,
                        layout.slices,
                        layout.desc.dimension,
                        layout.thick,
                        layout.desc.samples,
                    )
                });
            }
            // The buffer's own claim on the memory ends here; a request that
            // still holds it keeps it alive.
            drop(buffer);
            with_layer(|layer| changes::filled(layer, owner, change, &target.0, made, origin));
        }
    }
}

/// Books the bytes `hold` brought. When that completes its buffer, the
/// buffer leaves the map and comes back with what it should do next.
fn arrive(layer: &mut Layer, hold: &BufferClaim, ok: bool) -> Option<(Pending, Next)> {
    // While `hold` lives, no other buffer can start at this address.
    let start = hold.scratch.ptr as usize;
    let (offset, len) = (hold.offset, hold.len);
    let Some(p) = layer.pending.get_mut(&start) else {
        doubt(Doubt::OffBuffer, || {
            format!(
                "a {len:#x}-byte request at {offset:#x} of buffer {start:#x} arrived after the buffer was complete"
            )
        });
        return None;
    };
    let size = p.scratch.size();
    let owner = p.owner_handle;
    if offset + len > size {
        doubt(Doubt::OffBuffer, || {
            format!(
                "a {len:#x}-byte request at {offset:#x} overruns handle {owner:#x}'s {size:#x}-byte buffer"
            )
        });
        return None;
    }
    let (_, overlapped) = p.coverage.add(offset, offset + len);
    p.any_failed |= !ok;
    if overlapped {
        doubt(Doubt::OffBuffer, || {
            format!(
                "a {len:#x}-byte request at {offset:#x} of handle {owner:#x}'s {size:#x}-byte buffer repeats bytes \
                 already there (overlapping requests); counted once"
            )
        });
    }
    if p.coverage.bytes < size {
        return None;
    }
    let mut buffer = layer.pending.remove(&start)?;
    OPEN_BUFFERS.fetch_sub(1, Relaxed);
    if buffer.any_failed {
        doubt(Doubt::Unlanded, || {
            format!("a read for handle {owner:#x} failed; its levels are skipped")
        });
    }
    if let Some(check) = buffer.probe.take() {
        // Compared whether or not the handle still lives.
        if buffer.any_failed {
            return None;
        }
        let given = (check.was_shifted && check.first > 0)
            .then(|| (check.first, layout_from(&check.key, check.first)));
        return Some((buffer, Next::Compare(check, given)));
    }
    if let Some(probe) = buffer.hyperion_probe.take() {
        if buffer.any_failed {
            return None;
        }
        let given = (probe.was_shifted && probe.first > 0)
            .then(|| (probe.first, layout_from(&probe.key, probe.first)));
        return Some((buffer, Next::CompareHyperion(probe, given)));
    }
    let held = layer.table.get(owner).ok()?;
    let number = buffer.serves?;
    let level0 = held.range.cpu_reads_level0;
    let origin = (held.range.kind, held.range.starts_at_first);
    let shifted = held.range.starts_at_first;
    let key = held.key;
    let change = held.open_changes.iter_mut().find(|c| c.number == number)?;
    match (change.texture.clone(), buffer.any_failed) {
        (Some(target), false) => {
            let given = (shifted && change.first > 0)
                .then(|| (change.first, layout_from(&key, change.first)));
            Some((
                buffer,
                Next::Fill {
                    change: number,
                    target,
                    levels: change.brings,
                    level0,
                    image: given,
                    origin,
                },
            ))
        }
        _ => {
            // Nothing to detile; the change goes on without these bytes.
            change.outstanding -= 1;
            let _ = changes::settle(&mut layer.store, &mut layer.given_up, owner, held);
            None
        }
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn read_buffer_pool_reuses_power_of_two_buckets_and_enforces_cap() {
        let mut pool = ReadBufferPool::new();
        assert_eq!(pool_bucket(0), None);
        assert_eq!(pool_bucket(1), Some((0, 4096)));
        assert_eq!(pool_bucket(4096), Some((0, 4096)));
        assert_eq!(pool_bucket(4097), Some((1, 8192)));
        assert_eq!(
            pool_bucket(POOL_MAX_BUFFER),
            Some((POOL_BUCKETS - 1, POOL_MAX_BUFFER))
        );
        assert_eq!(pool_bucket(POOL_MAX_BUFFER + 1), None);

        let (b0, cap0) = pool_bucket(60_000).unwrap();
        assert_eq!(cap0, 65_536);
        let buf = vec![0xABu8; cap0].into_boxed_slice();
        let raw = buf.as_ptr() as usize;
        assert!(pool.give_back(b0, buf, 128 << 10));
        assert_eq!(pool.cached_bytes, 65_536);

        let reused = pool.take(b0).expect("reused from pool");
        assert_eq!(reused.as_ptr() as usize, raw);
        assert_eq!(pool.cached_bytes, 0);

        // Cap eviction: storing a 128 KiB buffer evicts an older 64 KiB buffer when cap == 128 KiB.
        assert!(pool.give_back(b0, reused, 128 << 10));
        let (b1, cap1) = pool_bucket(128 << 10).unwrap();
        assert!(pool.give_back(b1, vec![0u8; cap1].into_boxed_slice(), 128 << 10));
        assert_eq!(pool.cached_bytes, 128 << 10);
        assert!(pool.take(b0).is_none());
        assert!(pool.take(b1).is_some());
    }

    #[test]
    fn heap_bytes_pool_concurrent_acquire_drop_and_reuse() {
        let before_hits = POOL_HITS.load(Relaxed);
        let first = HeapBytes::acquire(20_000);
        assert_eq!(first.size(), 20_000);
        assert_eq!(first.cap, 32_768);
        drop(first);

        let second = HeapBytes::acquire(24_000);
        assert_eq!(second.size(), 24_000);
        assert_eq!(second.cap, 32_768);
        assert!(POOL_HITS.load(Relaxed) > before_hits);
        drop(second);

        // Concurrent multi-threaded acquire/drop stress across varying mip sizes.
        std::thread::scope(|s| {
            for t in 0..4usize {
                s.spawn(move || {
                    for round in 0..100usize {
                        let len = 4096 + ((round + t * 17) % 8) * 16_384;
                        let buf = HeapBytes::acquire(len);
                        assert_eq!(buf.size(), len);
                        // SAFETY: unique owner in this test; verify valid writable bounds.
                        unsafe {
                            *buf.ptr = (round & 0xFF) as u8;
                            *buf.ptr.add(len - 1) = 0x5A;
                        }
                        drop(buf);
                    }
                });
            }
        });
        assert!(POOL_CACHED_BYTES.load(Acquire) <= pool_cap_bytes());
    }
}
