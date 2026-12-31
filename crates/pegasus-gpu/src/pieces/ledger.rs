//! The table of pieces and of the buffers they lie in, kept under one lock
//! ([`super::LEDGER`]).

use std::collections::{BTreeMap, VecDeque};
use std::ops::RangeInclusive;
use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATE_COMMON, ID3D12Resource};

use super::gaps::{Gaps, open_run};
use super::tally::{count, warn_once};
use super::{CHUNK, Kind, LARGE, LARGE_UNITS, PAD, SPLIT, UNIT, range_len, slot_start, slots};
use crate::shadow::Shadow;
use crate::sparse::{self, ChunkHold, Purpose, Reserved};

/// System bytes covered by one entry of the index by system memory.
pub(super) const BLOCK: usize = 1 << 16;

/// The index blocks that system bytes `[low, high)` touch (at least the one
/// holding `low`).
pub(super) fn blocks(low: usize, high: usize) -> RangeInclusive<usize> {
    low / BLOCK..=(high.max(low + 1) - 1) / BLOCK
}

/// One piece: where it lies, the system bytes it was made from, and the
/// buffer object it belongs to.
pub(super) struct Record {
    /// Number of the making, so bytes queued for an earlier piece at the
    /// same address are not copied into this one.
    pub(super) making: u64,
    pub(super) slot: u32,
    /// Offset in its buffer and size, both on [`UNIT`].
    pub(super) offset: u64,
    pub(super) size: u64,
    /// The system copy: its address and the bytes the buffer object uses.
    pub(super) source: usize,
    pub(super) source_len: usize,
    pub(super) owner: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) bind: u16,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) kind: Kind,
    /// A shader was declared to write it: its bytes on the card are no longer
    /// the system copy's.
    pub(super) gpu_owned: bool,
    /// True once whole 4 KiB pages of `source` have been reclaimed via `uma_reclaim`.
    pub(super) ddr5_reclaimed: bool,
    /// Submission fence that uploads this piece's bytes to GPU VRAM (`0` while still queued).
    pub(super) upload_mark: u64,
    /// Set once `pieces::filled` rewrites this piece's CPU buffer (permanently disqualifies
    /// dynamic/rewritten vertex copies from guest page trimming).
    pub(super) dirty_refilled: bool,
    /// Fast sampled BLAKE3 content digest computed from `[source, source + source_len)` during
    /// `pieces::make` while bytes are hot in L1/L2 cache (used by `rt::vault` without re-reading
    /// DDR5 after reclamation).
    pub(super) content_hash: u64,
    /// In a reserved buffer, the chunks it keeps mapped.
    pub(super) chunks: Option<ChunkHold>,
    /// A bind was answered from it since its last fill (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(super) looked_up: bool,
}

/// Whether `record`'s system bytes touch `[low, high)`; an empty copy
/// counts as one byte.
fn touches(record: &Record, low: usize, high: usize) -> bool {
    record.source < high && low < record.source + record.source_len.max(1)
}

/// A buffer on the card that pieces lie in.
pub(super) struct Store {
    pub(super) resource: ID3D12Resource,
    /// How many slots of the range it covers.
    pub(super) span: u32,
    /// A large buffer's free units; `None` for a piece's own buffer.
    pub(super) gaps: Option<Gaps>,
    /// A large buffer made as a reserved one: memory follows its pieces.
    pub(super) reserved: Option<Arc<Reserved>>,
}

/// Space given back, waiting until the card can no longer read it.
pub(super) enum Waiting {
    /// Units of a large buffer, and the chunks the piece kept mapped.
    Units {
        slot: u32,
        first: u32,
        count: u32,
        chunks: Option<ChunkHold>,
    },
    /// A piece's own buffer, all its slots.
    Whole(u32),
}

/// Taken out of the table when space comes free, dropped after its lock
/// (a buffer's last release, or a span's unmapping, is a driver call).
#[allow(dead_code)]
pub(super) enum Retired {
    Chunks(ChunkHold),
    Store(Store),
}

// SAFETY: the D3D12 objects inside are free-threaded and the span only
// counts its chunks; nothing else is held.
unsafe impl Send for Retired {}

#[derive(Default)]
pub(super) struct Ledger {
    /// Buffers by their first slot.
    pub(super) stores: BTreeMap<u32, Store>,
    /// Per slot of the range: whether a buffer covers it.
    pub(super) occupied: Vec<bool>,
    /// Live pieces by address.
    pub(super) live: BTreeMap<u64, Record>,
    /// Per [`BLOCK`] of system memory: the live pieces whose system copy
    /// touches it (system copies may overlap one another).
    pub(super) by_block: crate::host::FastMap<usize, Vec<u64>>,
    /// Each buffer object's piece.
    pub(super) by_owner: crate::host::FastMap<usize, u64>,
    /// Space given back, with the submission count started at that moment.
    pub(super) waiting: VecDeque<(u64, Waiting)>,
    /// Copies queued for the next submission.
    pub(super) queued: super::Uploads,
    /// Monotonic queue sequence counter ordering `shared`, `dedicated`, and `direct_dma` writes.
    pub(super) upload_seq: u64,
    /// `(piece_address, making)` pairs whose initial upload copies sit in `queued` and await
    /// fence stamping when `pieces::take()` submits them.
    pub(super) queued_pieces: Vec<(u64, u64)>,
    /// Disjoint dirty spans, keyed by live piece address and first title byte.
    pub(super) refills: BTreeMap<(u64, usize), super::Refill>,
    pub(super) retry_cursor: (u64, usize),
    /// GPU-fence-verified guest CPU page trim queue for immutable placed/vertex shadows.
    pub(super) pending_trim: crate::uma_reclaim::FenceGatedReclaimQueue,
    pub(super) staging: Option<super::upload_memory::Shared>,
    pub(super) makings: u64,
}

// SAFETY: the D3D12 objects are free-threaded; the upload mapping (`staging`) is
// only mutated and sliced under `&mut Ledger` (`ledger_write()`), and shared
// `&Ledger` readers (`ledger_read()`) never dereference `staging.mapped`.
unsafe impl Send for Ledger {}
// SAFETY: see above; every field touched via `&Ledger` is immutable under the
// `RwLock` read guard and contains only free-threaded / plain-data types.
unsafe impl Sync for Ledger {}

impl Ledger {
    /// The live piece that holds `address`: its start and the piece. A piece
    /// is at least one unit long for this test.
    pub(super) fn holding(&self, address: u64) -> Option<(u64, &Record)> {
        let (&start, piece) = self.live.range(..=address).next_back()?;
        (address < start + piece.size.max(UNIT)).then_some((start, piece))
    }

    /// Addresses of the live pieces whose system bytes touch `[low, high)`,
    /// ascending, each once.
    pub(super) fn touching(&self, low: usize, high: usize) -> Vec<u64> {
        let mut hits = Vec::new();
        for block in blocks(low, high) {
            if let Some(listed) = self.by_block.get(&block) {
                let live = listed.iter().copied().filter(|start| {
                    let record = self.live.get(start);
                    record.is_some_and(|r| touches(r, low, high))
                });
                hits.extend(live);
            }
        }
        hits.sort_unstable();
        hits.dedup();
        hits
    }

    /// Records a new piece at `address` and indexes it.
    pub(super) fn insert(&mut self, address: u64, piece: Record) {
        for block in blocks(piece.source, piece.source + piece.source_len.max(1)) {
            self.by_block.entry(block).or_default().push(address);
        }
        self.by_owner.insert(piece.owner, address);
        self.live.insert(address, piece);
    }

    /// Publishes the soonest submission count anything waits for.
    fn publish_wait(&self) {
        let soonest = self.waiting.front().map_or(u64::MAX, |w| w.0);
        super::SOONEST_WAIT.store(soonest, std::sync::atomic::Ordering::Release);
    }

    /// Publishes the soonest GPU upload fence any pending guest page trim waits for.
    pub(super) fn publish_trim_wait(&self) {
        let soonest = self.pending_trim.soonest_ready_fence();
        super::SOONEST_TRIM_FENCE.store(soonest, std::sync::atomic::Ordering::Release);
    }

    pub(super) fn stamp_piece(&mut self, addr: u64, making: u64, fence: u64) {
        if let Some(p) = self.live.get_mut(&addr)
            && p.making == making
            && p.upload_mark == 0
        {
            p.upload_mark = fence;
        }
    }

    /// Stamps all queued unsubmitted pieces and pending trims with `upload_fence`.
    pub(super) fn stamp_submitted_uploads(&mut self, upload_fence: u64) {
        while let Some((addr, making)) = self.queued_pieces.pop() {
            self.stamp_piece(addr, making, upload_fence);
        }
        self.pending_trim.stamp_unsubmitted(upload_fence);
        self.publish_trim_wait();
    }

    /// Drains all guest page trim entries whose GPU upload fence has provably completed
    /// (`completed_fence >= ready_fence`), re-validating every piece against live state
    /// and returning `(placed_page_runs, static_vertex_page_runs)` to discard unlocked.
    pub(super) fn drain_verified_trims(
        &mut self,
        completed_fence: u64,
    ) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        use crate::uma_reclaim::{AssetClass, whole_page_runs};

        let ready = self.pending_trim.drain_ready(completed_fence);
        self.publish_trim_wait();
        if ready.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let mut placed_verified: Vec<(u64, usize, usize)> = Vec::new();
        let mut placed_spans: Vec<(usize, usize)> = Vec::new();
        let mut vertex_verified: Vec<(u64, usize, usize)> = Vec::new();
        let mut vertex_spans: Vec<(usize, usize)> = Vec::new();

        for entry in ready {
            let Some(end) = entry.base.checked_add(entry.len) else {
                continue;
            };
            let still_safe = self.live.get(&entry.id).is_some_and(|p| {
                p.making == entry.generation
                    && p.source == entry.base
                    && p.source_len == entry.len
                    && !p.gpu_owned
                    && !p.dirty_refilled
                    && !p.ddr5_reclaimed
                    && (p.bind & 0x20) == 0
                    && (p.bind & 4) == 0
            });
            if !still_safe {
                continue;
            }
            // A bulk queue stamp is only a wakeup. Another piece may have
            // triggered it while this generation was still awaiting a copy.
            let mark = self.live[&entry.id].upload_mark;
            if mark == 0 || mark.saturating_add(entry.settle_submissions) > completed_fence {
                let candidate = crate::uma_reclaim::FenceVerifiedCandidate {
                    candidate: crate::uma_reclaim::ReclaimCandidate {
                        base: entry.base,
                        len: entry.len,
                        class: entry.class,
                        writable: false,
                        shadow_fed: false,
                        cpu_read_needed: false,
                        window_evictable: false,
                    },
                    upload_fence: mark,
                    settle_submissions: entry.settle_submissions,
                    dirty: false,
                    dynamic: false,
                    readback: false,
                };
                self.pending_trim
                    .enqueue(entry.id, entry.generation, candidate);
                continue;
            }
            match entry.class {
                AssetClass::PlacedGeometry => {
                    placed_verified.push((entry.id, entry.base, end));
                    placed_spans.push((entry.base, end));
                }
                AssetClass::StaticVertexBuffer => {
                    vertex_verified.push((entry.id, entry.base, end));
                    vertex_spans.push((entry.base, end));
                }
                _ => {}
            }
        }

        self.publish_trim_wait();
        let placed_pages = whole_page_runs(placed_spans);
        for (piece_addr, at, end) in placed_verified {
            if placed_pages.iter().any(|&(pf, pl)| at < pl && end > pf)
                && let Some(p) = self.live.get_mut(&piece_addr)
            {
                p.ddr5_reclaimed = true;
            }
        }

        let vertex_pages = whole_page_runs(vertex_spans);
        for (piece_addr, at, end) in vertex_verified {
            if vertex_pages.iter().any(|&(pf, pl)| at < pl && end > pf)
                && let Some(p) = self.live.get_mut(&piece_addr)
            {
                p.ddr5_reclaimed = true;
            }
        }

        (placed_pages, vertex_pages)
    }

    /// Frees what waited for submissions that have now finished. What must
    /// be dropped is returned, to be dropped once the lock is let go.
    pub(super) fn reclaim(&mut self) -> Vec<Retired> {
        let done = crate::host::submission_marks().1;
        let mut to_drop: Vec<Retired> = Vec::new();
        while let Some(&(started, _)) = self.waiting.front() {
            if started > done {
                break;
            }
            let Some((_, what)) = self.waiting.pop_front() else {
                break;
            };
            count!(settled, 1);
            match what {
                Waiting::Units {
                    slot,
                    first,
                    count,
                    chunks,
                } => {
                    if let Some(gaps) = self.stores.get_mut(&slot).and_then(|s| s.gaps.as_mut()) {
                        gaps.restore(first, count);
                    }
                    to_drop.extend(chunks.map(Retired::Chunks));
                }
                Waiting::Whole(slot) => {
                    let Some(store) = self.stores.remove(&slot) else {
                        continue;
                    };
                    let start = slot_start(slot);
                    self.occupied[slot as usize..(slot + store.span) as usize].fill(false);
                    // Staged views over its addresses stop answering.
                    super::slots::cover(
                        slot,
                        store.span,
                        None,
                        start,
                        start + u64::from(store.span) * LARGE,
                    );
                    // Lists not yet run may still hold the host copy, which
                    // keeps the buffer alive past this drop.
                    to_drop.push(Retired::Store(store));
                }
            }
        }
        self.publish_wait();
        to_drop
    }

    /// Makes a buffer covering `span` slots, `size` bytes, and points its
    /// slots at a host copy of it; a `large` one starts with all its units
    /// free. `None`, said once and counted, when no run of slots is open or
    /// the card has no memory for it.
    fn open_store(&mut self, span: u32, size: u64, large: bool) -> Option<u32> {
        if self.occupied.is_empty() {
            self.occupied = vec![false; slots(range_len())];
        }
        let Some(slot) = open_run(&self.occupied, span) else {
            count!(no_slot, 1);
            warn_once(
                &super::tally::SAID_FULL,
                "pieces: the address range is full; buffers made from now on are served from title memory (said once; counted)",
            );
            return None;
        };
        let host = crate::host::host()?;
        // A large buffer is a reserved one where the host supports it (see
        // the module comment), starting in the common state like a
        // committed one.
        let reserved = if large {
            let made = Reserved::make(size, CHUNK, D3D12_RESOURCE_STATE_COMMON, Purpose::Geometry);
            if made.is_none() {
                sparse::whole(Purpose::Geometry);
            }
            made
        } else {
            None
        };
        let buffer = if let Some(sparse) = &reserved {
            crate::host::note_buffer(
                "pieces of streamed geometry (reserved)",
                sparse.buffer(),
                size,
            );
            Some(sparse.buffer().clone())
        } else {
            host.uav_buffer(crate::hostmem::HostPool::Geometry, size)
        };
        let Some(buffer) = buffer else {
            count!(no_store, 1);
            warn_once(
                &super::tally::SAID_NO_MEMORY,
                "pieces: the card has no memory for another buffer of pieces; buffers made from now on are served from title memory (said once; counted)",
            );
            return None;
        };
        let start = slot_start(slot);
        crate::host::name(&buffer, || {
            let what = if large { "shared" } else { "one piece's own" };
            format!("pieces buffer at {start:#x}, {size:#x} bytes, {what}")
        });
        let shadow = Arc::new(Shadow::pieces(buffer.clone(), start, size));
        self.occupied[slot as usize..(slot + span) as usize].fill(true);
        super::slots::cover(
            slot,
            span,
            Some(shadow),
            start,
            start + u64::from(span) * LARGE,
        );
        self.stores.insert(
            slot,
            Store {
                resource: buffer,
                span,
                gaps: large.then(|| Gaps::spanning(LARGE_UNITS)),
                reserved,
            },
        );
        if !large {
            count!(own_opened, 1);
        } else {
            count!(large_opened, 1);
        }
        Some(slot)
    }

    /// Finds room for a piece of `size` bytes (on [`UNIT`]): its slot, its
    /// offset there, and the chunks it keeps mapped in a reserved buffer. A
    /// piece over [`SPLIT`] gets a buffer of its own. `None` where nothing
    /// could be made, or (counted with no memory) where a chunk it needs
    /// could not be mapped.
    pub(super) fn room_for(&mut self, size: u64) -> Option<(u32, u64, Option<ChunkHold>)> {
        if size > SPLIT {
            let bytes = (size + PAD).next_multiple_of(1 << 16);
            let first_slot = self.open_store(bytes.div_ceil(LARGE) as u32, bytes, false)?;
            return Some((first_slot, 0, None));
        }
        let units = (size / UNIT) as u32;
        let existing = self.stores.iter_mut().find_map(|(&slot, store)| {
            let first_unit = store.gaps.as_mut()?.claim(units)?;
            Some((slot, first_unit))
        });
        let (slot, first_unit) = match existing {
            Some(found) => found,
            None => {
                let slot = self.open_store(1, LARGE, true)?;
                let gaps = self.stores.get_mut(&slot)?.gaps.as_mut()?;
                (slot, gaps.claim(units)?)
            }
        };
        let offset = u64::from(first_unit) * UNIT;
        let store = self.stores.get_mut(&slot)?;
        let Some(sparse) = &store.reserved else {
            return Some((slot, offset, None));
        };
        match sparse.span(offset, size) {
            Some(chunks) => Some((slot, offset, Some(chunks))),
            None => {
                if let Some(gaps) = store.gaps.as_mut() {
                    gaps.restore(first_unit, units);
                }
                count!(no_store, 1);
                None
            }
        }
    }

    /// Ends the piece at `address`. Its space waits until the submissions
    /// started by now have finished, and the staged views the title made of
    /// it are dropped (`crate::descriptor::stage::entries_left`).
    pub(super) fn remove(&mut self, address: u64) {
        let Some(piece) = self.live.remove(&address) else {
            return;
        };
        self.cancel_refills(address);
        let _ = self.pending_trim.invalidate_id(address);
        let _ = self.pending_trim.invalidate_range(
            piece.source,
            piece.source.saturating_add(piece.source_len.max(1)),
        );
        self.publish_trim_wait();
        crate::descriptor::stage::entries_left(address, address + piece.size.max(1));
        for block in blocks(piece.source, piece.source + piece.source_len.max(1)) {
            if let Some(listed) = self.by_block.get_mut(&block) {
                listed.retain(|&a| a != address);
                if listed.is_empty() {
                    self.by_block.remove(&block);
                }
            }
        }
        if self.by_owner.get(&piece.owner) == Some(&address) {
            self.by_owner.remove(&piece.owner);
        }
        let (started, _) = crate::host::submission_marks();
        let own_buffer = self
            .stores
            .get(&piece.slot)
            .is_some_and(|s| s.gaps.is_none());
        let what = if own_buffer {
            Waiting::Whole(piece.slot)
        } else {
            Waiting::Units {
                slot: piece.slot,
                first: (piece.offset / UNIT) as u32,
                count: (piece.size / UNIT) as u32,
                chunks: piece.chunks,
            }
        };
        self.waiting.push_back((started, what));
        self.publish_wait();
    }
}
