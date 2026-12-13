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
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

use super::detile::{Read, Target, Wants, detile_read, layout_from};
use super::report::{Doubt, Tally, doubt, tally};
use super::stock::{Check, compare, kept_check};
use super::{Layer, RangeKind, changes, is_handle, with_layer};

/// Heap bytes shared by a buffer and the requests writing into it.
pub(super) struct HeapBytes {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: plain heap memory; each storage request writes its own bytes and
// the detiling reads them only after all have landed.
unsafe impl Send for HeapBytes {}
unsafe impl Sync for HeapBytes {}

impl HeapBytes {
    fn zeroed(len: usize) -> Arc<HeapBytes> {
        let boxed: Box<[u8]> = vec![0; len].into_boxed_slice();
        Arc::new(HeapBytes {
            len,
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
        // SAFETY: the allocation from `zeroed`, alive with `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for HeapBytes {
    fn drop(&mut self) {
        let whole = std::ptr::slice_from_raw_parts_mut(self.ptr, self.len);
        // SAFETY: the box made in `zeroed`; this is its only release.
        drop(unsafe { Box::from_raw(whole) });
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
        let (change, check) = claim(layer, handle, offset, len);
        let scratch = HeapBytes::zeroed(len as usize);
        let ptr = scratch.ptr;
        let pending = Pending {
            owner_handle: handle,
            serves: change,
            image_at: offset,
            scratch,
            coverage: Coverage::default(),
            any_failed: false,
            probe: check,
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
) -> (Option<u64>, Option<Box<Check>>) {
    let held = match layer.mip(handle) {
        Ok(found) => found,
        Err(reason) => {
            doubt(reason, || {
                format!("read_into({handle:#x}, {offset:#x}, {len:#x})")
            });
            return (None, None);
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
        return (None, None);
    };
    if !change.found() {
        change.outstanding += 1;
        return (Some(change.number), None);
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
    (None, check)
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
            changes::settle(&mut layer.store, owner, held);
            None
        }
    }
}
