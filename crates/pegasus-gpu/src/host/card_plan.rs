//! What a submission does for host copies kept in the card's own memory
//! (`crate::shadow::cards`), and the bookkeeping of the fetch that runs
//! inside a flight.
//!
//! Before a submission's lists the copies' changed CPU bytes go up to the
//! card; after them a compare hashes each declared range against the hash
//! stored the last time and flags the 64 KiB pieces that changed; once the
//! card has run it all, the flagged pieces come down and are merged. With
//! the fetch inside flights ([`inflight_fetch`]) the compare's own list
//! also copies each flagged piece into a slot of a ring in the PC's memory,
//! so the landing can merge from there without another trip to the card.
//!
//! The ring is indexed by a 32-bit ticket counter the shader bumps. Slots
//! are a power of two, so `ticket % slots` stays continuous when the
//! counter wraps; a ticket gets a slot only while it is less than `slots`
//! ahead of the oldest ticket not yet landed ([`inflight_gets_slot`]).

use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandList, ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};
use windows::core::Interface;

use super::Prelude;
use crate::shadow::{CardSpan, Shadow};

/// A buffer in the PC's memory with its persistent mapping: the buffer,
/// the mapped address, and a size whose unit the field says.
type Mapped<N> = (ID3D12Resource, usize, N);

/// The layer's own lists and pipelines for host copies in the card's
/// memory. Made once (`Host::make_card_work`), then used under the
/// submission lock through [`CARD_WORK`].
pub(super) struct CardWork {
    /// Idle lists that send changed CPU bytes up before a submission. A
    /// plan borrows one and `Host::card_done` returns it once the
    /// submission has run, so several submissions in the air each have
    /// their own.
    pub(super) sync: Vec<Prelude>,
    /// Idle lists for the compare after a submission, one pool per host
    /// queue (graphics, compute).
    pub(super) check: [Vec<Prelude>; 2],
    /// The list that brings flagged pieces down after a compare ran.
    pub(super) fetch: Prelude,
    /// The compare's root signature and pipeline (`CARD_COMPARE_WIDE`).
    pub(super) root: ID3D12RootSignature,
    pub(super) pso: ID3D12PipelineState,
    /// The compare's results, one dword per piece (non-zero: it changed);
    /// the size is in bytes.
    pub(super) differs: Mapped<u64>,
    /// Where pieces fetched the ordinary way land; the size is in bytes.
    pub(super) fetched: Option<Mapped<u64>>,
    /// Dwords of `differs` handed to plans whose results are still unread.
    pub(super) taken: u32,
    /// Plans handed out and not yet returned through `Host::card_done`.
    pub(super) out: u32,
    /// The fetch inside flights, when [`inflight_fetch`] is on and its
    /// pipeline could be made.
    pub(super) inflight: Option<CardInflight>,
}

/// The pieces of the fetch inside flights (`CARD_FETCH`).
pub(super) struct CardInflight {
    pub(super) root: ID3D12RootSignature,
    pub(super) pso: ID3D12PipelineState,
    /// Dword 0: the ticket counter. Then, for every dword of
    /// `CardWork::differs`, the ticket its piece drew, or [`INFLIGHT_NONE`].
    /// The size is in bytes.
    pub(super) table: Mapped<u64>,
    /// The ring of slots of [`INFLIGHT_SLOT`] bytes; the size is the number
    /// of slots.
    pub(super) fetched: Mapped<u32>,
    /// The oldest ticket that may still be in the air: every one before it
    /// belongs to a landed flight, so its slot is free. The landing thread
    /// raises it ([`inflight_tickets_landed`]); a compare recorded with an
    /// older value only hands out fewer slots.
    pub(super) landed: u32,
    /// Pieces an ordinary fetch already brought into the CPU side: copy,
    /// offsets `[from, to)`, and the newest send of changed bytes that was
    /// surely on the queue ahead of that fetch. A flight sent no later than
    /// that ran before the fetch, so its own slot holds older bytes than
    /// the CPU side and is not merged there. An entry goes once every
    /// flight sent up to it has landed.
    pub(super) brought: Vec<(Arc<Shadow>, usize, usize, u64)>,
}

// SAFETY: free-threaded D3D12 objects and mappings that stay valid; only
// touched with the submission lock held.
unsafe impl Send for CardWork {}

/// The card-memory work, once made.
pub(super) static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// One declared range of a host copy in the card's memory within a
/// submission's plan.
pub(super) struct CardRange {
    pub(super) shadow: Arc<Shadow>,
    /// The range as the title declared it, in title addresses (counted in
    /// the statistics only).
    pub(super) declared: (usize, usize),
    pub(super) span: CardSpan,
    /// Where the range's first piece sits among the compare's result
    /// dwords.
    pub(super) at: u32,
    /// False: not compared, every piece is fetched.
    pub(super) compared: bool,
}

/// The card-memory part of one submission.
pub(super) struct CardPlan {
    /// The host queue the submission went to.
    pub(super) queue: usize,
    pub(super) ranges: Vec<CardRange>,
    /// The compare's list, sent behind the submission's lists.
    pub(super) compare_list: Option<ID3D12CommandList>,
    /// Copies whose card side was refreshed for this submission, kept
    /// alive until it has run.
    pub(super) _synced: Vec<Arc<Shadow>>,
    /// The layer's lists this plan borrowed, flagged true for a compare
    /// list; `Host::card_done` returns them to their pools.
    pub(super) lists: Vec<(bool, Prelude)>,
    /// With [`sending_ahead`](super::sending_ahead): the number of this plan's send of changed bytes in
    /// the queue's order (`QUEUE_ORDER`). Without it, 0.
    pub(super) sent_as: u64,
    /// The compare's list fetches its flagged pieces itself: every
    /// compared range carries the fetch.
    pub(super) fetches_itself: bool,
    /// The landed mark the fetch shader was given, which decides which of
    /// its tickets drew a slot.
    pub(super) landed_mark: u32,
}

impl CardPlan {
    /// Returns the raw `ID3D12CommandAllocator` pointer backing `compare_list`, or `0` if none.
    #[inline]
    pub(super) fn compare_allocator(&self) -> usize {
        self.lists
            .iter()
            .rev()
            .find(|(is_check, _)| *is_check)
            .map_or(0, |(_, (alloc, _))| alloc.as_raw() as usize)
    }
}

/// A piece as the compare cuts copies: 64 KiB of title memory.
const PIECE: u64 = 0x1_0000;

/// The most slots the ring may have: the shader addresses slots with
/// 32-bit byte offsets.
const MOST_SLOTS: u64 = 1 << 15;

/// Whether compares fetch their flagged pieces into the ring themselves.
/// On whenever submissions go out without a wait ([`sending_ahead`](super::sending_ahead)).
pub(super) fn inflight_fetch() -> bool {
    super::sending_ahead()
}

/// The bytes asked for the ring ([`inflight_slots`] slots). A flight whose
/// flagged pieces find no free slot lands the ordinary way.
pub(super) const INFLIGHT_FETCH_BYTES: u64 = 64 * 1024 * 1024;

/// One slot of the ring: a whole piece plus one extra 16-byte step, for a
/// copy that does not start on 16 bytes within its piece (the compare
/// widens each piece to 16 bytes at both ends).
pub(crate) const INFLIGHT_SLOT: u64 = PIECE + 16;

/// How many slots a ring of `bytes` gets: one per piece, rounded down to a
/// power of two and kept within 1 and [`MOST_SLOTS`]. A power of two
/// divides 2^32, so the slot of a ticket moves on by one when the counter
/// wraps (with 1,023 slots it would jump, and two live tickets could land
/// in one slot). The ring itself is that many [`INFLIGHT_SLOT`]s.
pub(crate) fn inflight_slots(bytes: u64) -> u32 {
    let pieces = (bytes / PIECE).clamp(1, MOST_SLOTS);
    1 << pieces.ilog2()
}

/// The table entry of a piece the compare did not flag.
pub(crate) const INFLIGHT_NONE: u32 = u32::MAX;

/// Where piece `i` of `span` begins inside its slot, as an offset into the
/// copy: the piece's lower edge as the compare hashes it, moved down to a
/// multiple of 16 (before the declared range clips it). What
/// `Shadow::card_piece` reports for that piece starts at or after this
/// and fits within one [`INFLIGHT_SLOT`].
pub(crate) fn inflight_piece_from(span: &CardSpan, i: u32) -> usize {
    let piece = span.first + i;
    let edge = (piece as usize * PIECE as usize).saturating_sub(span.skew as usize);
    edge - edge % 16
}

/// Whether ticket `k` draws a slot when every ticket before `floor` has
/// landed and the ring has `slots` slots (the slot is `k % slots`). The
/// tickets still in the air are `floor` or later, drawn in the order the
/// compares run, which is the line's (compares on the two host queues are
/// ordered by a wait, `meet`), and flights land in that order too; so
/// every two tickets holding a slot are fewer than `slots` apart and never
/// share it. The shader makes the same test.
pub(crate) fn inflight_gets_slot(k: u32, floor: u32, slots: u32) -> bool {
    let ahead = k.wrapping_sub(floor);
    ahead < slots
}

/// The landed mark after ticket `k` landed: one past `k` when that lies
/// ahead of `landed` in wrapping order, else `landed` unchanged. Live
/// tickets are always within 2^31 of the mark.
pub(crate) fn inflight_raise(landed: u32, k: u32) -> u32 {
    let next = k.wrapping_add(1);
    let gain = next.wrapping_sub(landed);
    if gain != 0 && gain < 1 << 31 {
        next
    } else {
        landed
    }
}

/// The send up to which notes of sends to card copies may be dropped
/// (`crate::shadow::relay_fetched`) after an ordinary fetch made with the
/// queue's count at `after`, for landed plans whose newest send is
/// `landed`.
///
/// Without the fetch inside flights every later merge comes from a later
/// fetch with a count of `after` or more, so everything up to `after` may
/// go. With it, a flight still in the air that was sent before this fetch
/// merges its own slot as "fetched just after its own send", which can be
/// below `after`; it still needs the notes of the sends in between, or it
/// would lay its older card bytes over title bytes that went up in them.
/// So only the landed plans' newest send is safe: every flight still to
/// land was sent after it, and every later ordinary fetch counts at least
/// that high.
pub(crate) fn fallback_fetched_mark(inflight: bool, after: u64, landed: Option<u64>) -> u64 {
    if !inflight {
        return after;
    }
    landed.map_or(0, |newest| newest.min(after))
}

/// After a landing merged `plans` (either way), with the fetch inside
/// flights: their tickets are landed and their slots free. Plans land in
/// the line's order and tickets are drawn in that order too (each
/// compare's list opens with a UAV barrier, and compares on the two host
/// queues are ordered by a wait), so every ticket of a plan still in the
/// air comes after these.
///
/// The counter is never reset; the mark moves in wrapping order
/// ([`inflight_raise`]) and the slot count divides 2^32. Known gap: ticket
/// 0xffff_ffff reads as [`INFLIGHT_NONE`], so a flagged piece that draws
/// it is not copied and its landing goes the ordinary way, once every 2^32
/// tickets.
pub(super) fn inflight_tickets_landed(plans: &[&CardPlan]) {
    let mut guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = guard.as_mut() else {
        return;
    };
    let entries = (work.differs.2 / 4) as usize;
    let Some(ring) = work.inflight.as_mut() else {
        return;
    };
    // SAFETY: the table's mapping, one counter dword then `entries`
    // entries; the fetches of these plans have run.
    let table = unsafe { std::slice::from_raw_parts((ring.table.1 as *const u32).add(1), entries) };
    let drawn = plans
        .iter()
        .filter(|plan| plan.fetches_itself)
        .flat_map(|plan| plan.ranges.iter().filter(|range| range.compared))
        .flat_map(|range| (0..range.span.pieces).map(move |piece| (range.at + piece) as usize));
    for entry in drawn {
        match table.get(entry) {
            Some(&ticket) if ticket != INFLIGHT_NONE => {
                ring.landed = inflight_raise(ring.landed, ticket)
            }
            _ => {}
        }
    }
    // What ordinary fetches brought up to these plans concerns no flight
    // still to land: all of them were sent later.
    if let Some(newest) = plans.iter().map(|plan| plan.sent_as).max() {
        ring.brought.retain(|entry| entry.3 > newest);
    }
}
