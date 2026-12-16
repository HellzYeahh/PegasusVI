//! The arena's bookkeeping: blocks and small pages handed out, free blocks, resting ones, and
//! the system commits and decommits that follow them. One [`Arena`] behind one lock, taken
//! after the title's pager lock and never before it.

use super::blocks::{FreeBlocks, order_for, round64k};
use super::slots::{PER_PAGE, SLOT, SmallPage, SmallPages, first_fit, run_bits};
use super::tally::{Tally, count};
use super::{PAGE, title::TitleLock};
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

/// Whether a storage read the layer serves, not finished, writes `[at, at + len)`
/// (`pegasus_hle` dstorage `destination_in_flight`).
static READ_QUESTION: OnceLock<fn(usize, usize) -> bool> = OnceLock::new();

pub(super) fn set_in_flight(question: fn(usize, usize) -> bool) {
    let _ = READ_QUESTION.set(question);
}

static THE_ARENA: Mutex<Option<Arena>> = Mutex::new(None);

/// The arena, locked; `None` inside before [`start`].
pub(super) fn lock() -> MutexGuard<'static, Option<Arena>> {
    THE_ARENA.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A fresh arena of `pages` pages at `base`, all free.
pub(super) fn start(base: usize, pages: u32) {
    *lock() = Some(Arena::new(base, pages));
}

/// For the frame line: the layer's own count of bytes handed out, and how many blocks rest.
pub(super) fn own_count_and_resting() -> (u64, usize) {
    lock().as_ref().map_or((0, 0), |arena| {
        (arena.handed_out, arena.waiting_on_reads.len())
    })
}

/// Which side a chunk serves: a resource map's virtual chunks are the CPU's, its physical
/// ones the GPU's.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum Side {
    Virtual,
    Physical,
}

impl Side {
    pub(super) fn of(physical: bool) -> Side {
        if physical {
            Side::Physical
        } else {
            Side::Virtual
        }
    }
}

/// A block handed out: `2^log2_pages` pages, its side, and how many of its first pages are
/// committed.
#[derive(Clone, Copy, Debug)]
struct Block {
    log2_pages: u8,
    side: Side,
    committed_pages: u32,
}

/// A block given back while a storage read still wrote into it: it keeps its committed pages
/// and stays out of the free lists until the read is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Resting {
    pub(super) first_page: u32,
    pub(super) log2_pages: u8,
    pub(super) committed_pages: u32,
}

/// Frees every resting block that `still_written` no longer holds back, through `free`; the
/// others stay, and the list keeps its allocation for later waits. The order of the list
/// changes (a freed entry's place is taken by the last one); nothing depends on it.
pub(super) fn release_landed(
    waiting: &mut Vec<Resting>,
    mut still_written: impl FnMut(Resting) -> bool,
    mut free: impl FnMut(Resting),
) {
    let mut next = 0;
    while let Some(&entry) = waiting.get(next) {
        if still_written(entry) {
            next += 1;
            continue;
        }
        waiting.swap_remove(next);
        free(entry);
    }
}

/// Asks whether a storage read still writes the block of `2^log2_pages` pages at `page` of the
/// arena at `base`. The question goes to the storage queue's index while the arena's lock is
/// held, so it is counted and timed.
fn read_lands_in(base: usize, page: u32, log2_pages: u8) -> bool {
    let Some(question) = READ_QUESTION.get() else {
        return false;
    };
    let asked_at = Instant::now();
    let answer = question(base + PAGE * page as usize, PAGE << log2_pages);
    count(Tally::ReadQuestions, 1);
    count(
        Tally::ReadQuestionNanos,
        asked_at.elapsed().as_nanos() as u64,
    );
    answer
}

/// Commits `pages` pages of the arena from `page` (free pages, none committed). False when the
/// system refuses, which refuses the hand-out.
fn commit(base: usize, page: u32, pages: u32) -> bool {
    let _zone = pegasus_tracy::zone_fine!("streamed memory: commit arena pages");
    let began = Instant::now();
    let first_byte = base + PAGE * page as usize;
    let bytes = PAGE * pages as usize;
    // SAFETY: pages of the arena's reservation, which belongs to the allocator.
    let result = unsafe { VirtualAlloc(first_byte as *const _, bytes, MEM_COMMIT, PAGE_READWRITE) };
    count(Tally::SystemNanos, began.elapsed().as_nanos() as u64);
    if result.is_null() {
        let why = std::io::Error::last_os_error();
        tracing::error!(
            first_byte = format_args!("{first_byte:#x}"),
            bytes = format_args!("{bytes:#x}"),
            error = why.to_string(),
            "streamed memory: the system would not commit arena pages, so the hand-out is refused"
        );
        return false;
    }
    count(Tally::Commits, 1);
    super::tally::committed(bytes as u64);
    true
}

/// Gives `pages` committed pages of the arena from `page` back to the system. When the system
/// refuses they stay committed (logged): a later commit of them finds them so, and the
/// committed count stays high by them.
fn decommit(base: usize, page: u32, pages: u32) {
    let _zone = pegasus_tracy::zone_fine!("streamed memory: decommit arena pages");
    let began = Instant::now();
    let first_byte = base + PAGE * page as usize;
    let bytes = PAGE * pages as usize;
    // SAFETY: arena pages nothing is handed out in and no storage read writes (see the
    // callers: a block given back with no read landing, or a resting one whose read is done).
    let freed = unsafe { VirtualFree(first_byte as *mut _, bytes, MEM_DECOMMIT) };
    count(Tally::SystemNanos, began.elapsed().as_nanos() as u64);
    if freed == 0 {
        let why = std::io::Error::last_os_error();
        tracing::error!(
            first_byte = format_args!("{first_byte:#x}"),
            bytes = format_args!("{bytes:#x}"),
            error = why.to_string(),
            "streamed memory: the system would not decommit arena pages, which stay committed"
        );
        return;
    }
    count(Tally::Decommits, 1);
    super::tally::decommitted(bytes as u64);
}

/// A block removed from live tracking whose OS `VirtualFree(MEM_DECOMMIT)` can run
/// off-lock before returning its buddy pages to `Arena::free`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PendingDecommit {
    base: usize,
    page: u32,
    log2_pages: u8,
    committed_pages: u32,
}

/// Runs deferred `VirtualFree(MEM_DECOMMIT)` calls completely off `TitleLock` and `THE_ARENA`,
/// then briefly acquires `THE_ARENA` alone (preserving lock order) to return freed blocks.
pub(super) fn finish_pending_decommits(batch: Vec<PendingDecommit>) {
    if batch.is_empty() {
        return;
    }
    for item in &batch {
        decommit(item.base, item.page, item.committed_pages);
    }
    let mut guard = lock();
    if let Some(arena) = guard.as_mut() {
        for item in batch {
            arena.free.give(item.page, usize::from(item.log2_pages));
        }
    }
}

pub(super) struct Arena {
    base: usize,
    pages: u32,
    free: FreeBlocks,
    /// Blocks handed out, by first page.
    live_blocks: BTreeMap<u32, Block>,
    small: SmallPages,
    waiting_on_reads: Vec<Resting>,
    /// Blocks removed from `live_blocks`/`small` awaiting off-lock `VirtualFree(MEM_DECOMMIT)`.
    pending_decommits: Vec<PendingDecommit>,
    /// Bytes handed out by the allocator's own count: each block's chunk rounded to 64 KiB,
    /// 64 KiB per small page.
    handed_out: u64,
}

impl Arena {
    fn new(base: usize, pages: u32) -> Arena {
        Arena {
            free: FreeBlocks::whole(pages),
            live_blocks: BTreeMap::new(),
            small: SmallPages::new(),
            waiting_on_reads: Vec::new(),
            pending_decommits: Vec::new(),
            handed_out: 0,
            base,
            pages,
        }
    }

    /// Takes queued off-lock decommits to execute after releasing both `THE_ARENA` and `TitleLock`.
    pub(super) fn take_pending_decommits(&mut self) -> Vec<PendingDecommit> {
        std::mem::take(&mut self.pending_decommits)
    }

    #[cfg(test)]
    pub(super) fn handed_out(&self) -> u64 {
        self.handed_out
    }

    #[cfg(test)]
    pub(super) fn resting_count(&self) -> usize {
        self.waiting_on_reads.len()
    }

    fn page_address(&self, page: u32) -> usize {
        self.base + PAGE * page as usize
    }

    /// The page `address` lies in, if it lies in the arena.
    fn page_at(&self, address: usize) -> Option<u32> {
        let page = (address.checked_sub(self.base)? / PAGE) as u32;
        if page < self.pages { Some(page) } else { None }
    }

    /// The page that starts exactly at `address`.
    fn page_starting_at(&self, address: usize) -> Option<u32> {
        self.page_at(address)
            .filter(|&page| self.page_address(page) == address)
    }

    /// A block nothing holds any more goes back: queued for off-lock decommit (staying out of
    /// `self.free` until `VirtualFree(MEM_DECOMMIT)` finishes), or while a storage read still
    /// writes into it, it waits in the resting list unchanged.
    fn let_go(&mut self, page: u32, log2_pages: u8, committed_pages: u32) {
        if read_lands_in(self.base, page, log2_pages) {
            self.waiting_on_reads.push(Resting {
                first_page: page,
                log2_pages,
                committed_pages,
            });
            count(Tally::Rested, 1);
            return;
        }
        self.pending_decommits.push(PendingDecommit {
            base: self.base,
            page,
            log2_pages,
            committed_pages,
        });
    }

    /// Frees resting blocks whose storage reads have landed before taking a new block so the
    /// buddy allocator always hands out the lowest free address that fits.
    fn free_landed(&mut self) {
        let arena_base = self.base;
        let free = &mut self.free;
        release_landed(
            &mut self.waiting_on_reads,
            |entry| read_lands_in(arena_base, entry.first_page, entry.log2_pages),
            |entry| {
                decommit(arena_base, entry.first_page, entry.committed_pages);
                free.give(entry.first_page, usize::from(entry.log2_pages));
            },
        );
    }

    /// Takes a free block of `2^log2_pages` pages and commits its first `pages` pages; on
    /// refusal the block goes straight back. Resting blocks whose reads landed are freed first.
    fn new_block(&mut self, log2_pages: usize, pages: u32) -> Option<u32> {
        self.free_landed();
        let Some(page) = self.free.take(log2_pages) else {
            count(Tally::NoRoom, 1);
            return None;
        };
        if !commit(self.base, page, pages) {
            self.free.give(page, log2_pages);
            count(Tally::NoRoom, 1);
            return None;
        }
        Some(page)
    }

    /// Hands out a block for a chunk of `bytes` (whole pages) on `side`, and counts them.
    pub(super) fn take_block(&mut self, bytes: u64, side: Side) -> Option<usize> {
        let log2_pages = order_for(bytes);
        let pages = (round64k(bytes) / PAGE as u64) as u32;
        let page = self.new_block(log2_pages, pages)?;
        let block = Block {
            log2_pages: log2_pages as u8,
            committed_pages: pages,
            side,
        };
        self.live_blocks.insert(page, block);
        self.handed_out += round64k(bytes);
        Some(self.page_address(page))
    }

    /// Takes back the block at `address` handed out on `side` for a chunk of `bytes`. False
    /// (reported, nothing changed) if no such block is live there.
    pub(super) fn give_block(
        &mut self,
        address: usize,
        bytes: u64,
        side: Side,
        what: &str,
    ) -> bool {
        let live = self
            .page_starting_at(address)
            .and_then(|page| Some((page, *self.live_blocks.get(&page)?)));
        let Some((page, block)) = live else {
            broken!(
                "{what}: no block was handed out at {address:#x} (for {bytes:#x} bytes); nothing \
                 goes back"
            );
            return false;
        };
        let span = PAGE << block.log2_pages;
        if block.side != side || span < round64k(bytes) as usize {
            broken!(
                "{what}: {address:#x} for {bytes:#x} bytes does not fit the block handed out \
                 there ({:?}, {span:#x} bytes); nothing goes back",
                block.side
            );
            return false;
        }
        self.live_blocks.remove(&page);
        self.let_go(page, block.log2_pages, block.committed_pages);
        self.handed_out = self.handed_out.saturating_sub(round64k(bytes));
        // Pieces of buffers in the block are released, and ray-tracing structures named in it
        // end.
        crate::pieces::released(address, span);
        crate::rt::released(address, span);
        true
    }

    /// Hands out `slots` slots (1 to 16) for `side` in the lowest small page that has them in
    /// a row, or in a new small page, which adds a page to the title's count unless the count
    /// stands at the budget.
    pub(super) fn take_slots(&mut self, title: &TitleLock, slots: u32, gpu: bool) -> Option<usize> {
        // A full page's worth never fits in a page already in use.
        let reuse = if slots < PER_PAGE {
            self.small.with_room(slots, gpu)
        } else {
            None
        };
        if let Some(page) = reuse {
            let Some(mut small) = self.small.get(page) else {
                unreachable!("only recorded small pages are filed by their free runs")
            };
            let Some(first) = first_fit(small.taken, slots) else {
                unreachable!("a small page is filed under a free run it has")
            };
            small.taken |= run_bits(slots) << first;
            self.small.put(page, small);
            return Some(self.page_address(page) + SLOT * first as usize);
        }
        if title.used() == title.budget() {
            count(Tally::OverBudget, 1);
            return None;
        }
        let page = self.new_block(0, 1)?;
        title.set_used(title.used() + PAGE as u64);
        self.handed_out += PAGE as u64;
        let fresh = SmallPage {
            taken: run_bits(slots),
            gpu,
        };
        self.small.put(page, fresh);
        count(Tally::NewSmallPages, 1);
        Some(self.page_address(page))
    }

    /// Takes back `slots` slots from `address` (the title's `xmem_pager_free_small`). A page
    /// handed out as a one-page block first becomes a small page with every slot taken. A small
    /// page left empty goes back and takes a page from the title's count.
    pub(super) fn give_slots(&mut self, title: &TitleLock, address: usize, slots: u32, what: &str) {
        let Some(page) = self.page_at(address) else {
            broken!("{what}: {address:#x} lies outside the arena; nothing goes back");
            return;
        };
        let first = ((address - self.page_address(page)) / SLOT) as u32;
        if slots == 0 || first + slots > PER_PAGE || !address.is_multiple_of(SLOT) {
            broken!(
                "{what}: {slots} slots from {address:#x} are not within one small page; nothing \
                 goes back"
            );
            return;
        }
        let mut small = match self.small.get(page) {
            Some(small) => small,
            None => match self.live_blocks.get(&page) {
                Some(block) if block.log2_pages == 0 => {
                    let made = SmallPage {
                        gpu: block.side == Side::Physical,
                        taken: u16::MAX,
                    };
                    self.live_blocks.remove(&page);
                    // Its page stays in both counts, now as a small page's.
                    self.small.put(page, made);
                    count(Tally::BlocksMadeSmall, 1);
                    made
                }
                _ => {
                    broken!(
                        "{what}: {slots} slots from {address:#x}, in a page that is not a small \
                         page; nothing goes back"
                    );
                    return;
                }
            },
        };
        let bits = run_bits(slots) << first;
        if small.taken & bits != bits {
            broken!(
                "{what}: {slots} slots from {address:#x}, not all of them handed out (page \
                 bitmap {:#06x}); nothing goes back",
                small.taken
            );
            return;
        }
        small.taken &= !bits;
        // Pieces of buffers in the slots are released, and ray-tracing structures named in them
        // end.
        let slot_bytes = SLOT * slots as usize;
        crate::pieces::released(address, slot_bytes);
        crate::rt::released(address, slot_bytes);
        if small.taken != 0 {
            self.small.put(page, small);
            return;
        }
        self.small.forget(page);
        self.let_go(page, 0, 1);
        title.set_used(title.used().wrapping_sub(PAGE as u64));
        self.handed_out = self.handed_out.saturating_sub(PAGE as u64);
        count(Tally::EmptiedSmallPages, 1);
        // The pager would unmap the page from both windows here.
        crate::texevents::unmapped(self.page_address(page), PAGE);
    }

    /// Trims the chunk of `bytes` at `address` to its first `kept` slots (the title's release
    /// of a map with a slot count): what lies past the kept slots goes back.
    pub(super) fn trim(&mut self, title: &TitleLock, address: usize, bytes: u64, kept: u16) {
        count(Tally::Trims, 1);
        // The title's own arithmetic: the kept slots' pages, and the pages of the chunk past
        // them (the chunk's size rounded up to slots, then down to pages).
        let kept_pages = round64k(u64::from(kept) * SLOT as u64);
        let chunk_pages = bytes.wrapping_add(SLOT as u64 - 1) & !(PAGE as u64 - 1);
        let past = chunk_pages.wrapping_sub(kept_pages);
        let past_kept = || address + SLOT * usize::from(kept);
        if bytes >= super::maps::BLOCK_FROM {
            let block = self
                .page_starting_at(address)
                .and_then(|page| self.live_blocks.get(&page).copied());
            let Some(block) = block else {
                broken!(
                    "a trim of {address:#x} ({bytes:#x} bytes), which is not a block; nothing \
                     goes back"
                );
                return;
            };
            if block.log2_pages != 0 || past != 0 {
                // The title trims only chunks of up to 64 KiB, which are one page.
                broken!(
                    "a trim of {address:#x} ({bytes:#x} bytes) to {kept} slots, a block of {} \
                     pages, which the title never makes; the chunk stays whole",
                    1u32 << block.log2_pages
                );
                return;
            }
            let in_last_page = u32::from(kept) % PER_PAGE;
            if in_last_page != 0 {
                self.give_slots(title, past_kept(), PER_PAGE - in_last_page, "a trim");
            }
            return;
        }
        // A chunk of slots: those past the kept ones go back. The title's own arithmetic would
        // also give back pages that are not there (for under 61441 bytes its page rounding of
        // the size is 0, of the kept slots not).
        if past != 0 {
            broken!(
                "a trim of the small chunk {address:#x} ({bytes:#x} bytes) to {kept} slots, which \
                 the title's release gets wrong; the slots past them go back"
            );
        }
        let slots = super::slots::slots_for(bytes);
        if u32::from(kept) < slots {
            self.give_slots(
                title,
                past_kept(),
                slots - u32::from(kept),
                "a trim of a small chunk",
            );
        }
    }
}
