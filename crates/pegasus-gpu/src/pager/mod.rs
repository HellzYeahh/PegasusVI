//! Streamed memory: the layer's own allocator, answering the title's stream pager.
//!
//! # What the title expects
//!
//! On the console the pager reserves two windows of address space, one the CPU sees and one
//! the GPU sees, and maps pool pages under them on a copy queue of its own as resources stream
//! in and out. The front end (`apps/pegasus`, the stream pager's hooks) replaces the pager's
//! entry points with [`install`], [`open`], [`alloc_map`] and [`free_map`]. There is one arena
//! instead of two windows: [`open`] receives a plain reservation of title memory (made the way
//! the runtime makes the title's other reservations, so `crate::regions` and `crate::watch` know
//! it) and the front end publishes it as both windows. Every address the title converts from
//! one window to the other therefore stays the same address, and its own windows are never
//! touched.
//!
//! # Pages
//!
//! Nothing is mapped on the card here. The arena's pages are committed with the system where
//! the pager would have mapped pool pages and decommitted where it would have unmapped them:
//! a block commits as many of its first pages as its chunk covers (rounded to 64 KiB, which is
//! all the pager maps of it), a small page commits its one page, and both decommit everything
//! when they go back (or, when a storage read still lands in them, once it has landed). So the
//! committed part of the arena is exactly what is handed out, and an access to memory already
//! given back faults, where on the console it would read the next owner's bytes. The layer's
//! own late reads of such memory go through `crate::safecopy`, which fails instead of
//! faulting: the rectangle expansion in `crate::draw` reading a streamed piece's vertices at
//! submission (zeroed and not drawn when the page is gone, the next owner's bytes when it was
//! handed out again), and `crate::host`'s read-backs, which land in a piece's buffer object
//! and not in the arena (`crate::pieces`).
//!
//! # Shapes of hand-out (as the pager makes them)
//!
//! - A chunk of 61442 bytes or more gets a block: a power of two of 64 KiB pages, aligned to
//!   its own size, from the buddy lists in `blocks`, at the lowest free address that fits.
//! - A smaller chunk gets a run of 4 KiB slots in a small page (16 slots in one 64 KiB page):
//!   the first run that fits, in the lowest page that has one. CPU chunks (a resource map's
//!   virtual chunks) and GPU chunks (its physical ones) never share a small page.
//! - A map released with a slot count (`small_pages`) trims its last virtual chunk to that
//!   many slots: the page holding them becomes a small page whose first slots stay handed out.
//!
//! # Budget
//!
//! `g_mem_stream_pool_used` is kept as the pager keeps it, under the title's own lock
//! (`g_xmem_pager_lock`, taken and given through the title's functions): a block adds its
//! chunk's 64 KiB-rounded size once the whole map has succeeded, a new small page adds 64 KiB
//! when it is made, an emptied small page takes 64 KiB back. A map whose estimate would pass
//! `g_mem_stream_pool_budget` is refused and sets `g_mem_stream_starved`; a new small page is
//! refused while the count equals the budget. The peak is raised after each map. The layer
//! keeps a count of its own beside the title's for the frame line. [`open`] may lower the
//! budgets first (see `budget`).
//!
//! # The card
//!
//! None of the arena lives on the card. A buffer in it is served by a piece of the layer's
//! buffers (`crate::pieces`), released when its memory comes back here, and the ray-tracing
//! structures named in that memory end with it (`crate::rt::released`). Mip levels are held
//! under handles (`crate::mips`), not arena ranges. A loaded texture's bytes go to the card
//! under a handle; the pages that held only them stay committed with their content given up
//! (`crate::streamed::placed`). Where the pager would unmap pages of the GPU window, the texture
//! events are told (`crate::texevents::unmapped`).
//!
//! # Reads still landing
//!
//! The pager counts a block's users so that a block released while a storage read still
//! writes into it is not handed out before the read's batch is polled. Here a block or emptied
//! small page that a read served by the layer still writes (the question [`install`] is given,
//! answered by the storage queue) waits in a resting list and is looked at again before each
//! later hand-out of a new page or block. The title's count drops at the release, as the
//! pager's does.
//!
//! # Checks
//!
//! A wrong hand-out would corrupt memory without a sound, so hand-outs come only from free
//! space (two live ones cannot overlap), and every release is matched against what is live
//! there (a block of that kind and size, or slots that are all handed out). One that does not
//! match changes nothing and is reported loudly (`tally::breach`).

/// Reports a broken invariant of the allocator (`tally::breach`) with a formatted message.
macro_rules! broken {
    ($($message:tt)*) => {
        $crate::pager::tally::breach(format_args!($($message)*))
    };
}

mod arena;
mod blocks;
mod budget;
mod maps;
mod slots;
mod tally;
mod title;

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub use maps::{alloc_map, free_map};
pub(crate) use tally::line;

/// The pager's page: a block's unit and a small page's size.
pub const PAGE: usize = 0x1_0000;

/// Addresses in the title's image of what the allocator shares with it, resolved by the front
/// end from the image's offsets.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    /// `g_xmem_pager_lock`, and the title's functions that take and give it (each called as
    /// `extern "system" fn(lock)`).
    pub lock_global: usize,
    pub lock_call: usize,
    pub unlock_call: usize,
    /// `g_mem_stream_pool_used` and `g_mem_stream_pool_budget` (u64 each),
    /// `g_mem_stream_starved` (one byte) and the peak of the used count (u64).
    pub bytes_used: usize,
    pub byte_budget: usize,
    pub starved_count: usize,
    pub peak_bytes: usize,
    /// `g_mem_stream_category_budgets`: one u64 per streaming category
    /// (`budget::CATEGORIES` of them).
    pub category_table: usize,
}

/// Where the arena lies: its base, the bytes of its whole pages, and the length of the
/// reservation behind it (which is what the title is told its windows measure). All zero until
/// [`open`].
static WINDOW_BASE: AtomicUsize = AtomicUsize::new(0);
static ARENA_BYTES: AtomicUsize = AtomicUsize::new(0);
static WINDOW_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Whether `[at, at + len)` overlaps the address range the title treats as streamed memory:
/// the whole reservation published as its windows, tested as the title tests an address
/// against them. False before [`open`]. `crate::rt` keeps every buffer that holds ray-tracing
/// structures out of this range, so no structure's card address can be mistaken for a title
/// address in a window.
pub(crate) fn meets_window(start: u64, bytes: u64) -> bool {
    let window = WINDOW_BYTES.load(Relaxed) as u64;
    if window == 0 {
        return false;
    }
    let first = WINDOW_BASE.load(Relaxed) as u64;
    let past = start.saturating_add(bytes.max(1));
    start < first + window && past > first
}

/// Whether all of `[at, at + len)` lies inside the arena's pages. False before [`open`].
pub(crate) fn in_arena(start: usize, bytes: usize) -> bool {
    let first = WINDOW_BASE.load(Relaxed);
    let arena = ARENA_BYTES.load(Relaxed);
    if arena == 0 || start < first {
        return false;
    }
    match start.checked_add(bytes) {
        Some(past) => past <= first + arena,
        None => false,
    }
}

/// Called by the front end once it has replaced the pager's entry points, before any title
/// code runs: `title` locates the title's lock and counters, `in_flight` answers whether a
/// storage read the layer serves still writes a range, and `budget` is the pool budget the
/// launch asked for (`None` to leave the choice to [`open`]).
pub fn install(addresses: Title, read_lands: fn(usize, usize) -> bool, asked: Option<u64>) {
    title::set(addresses);
    arena::set_in_flight(read_lands);
    budget::ask(asked.unwrap_or_default());
}

/// In place of `xmem_pager_init`: the arena `[first, first + reserved)` has been reserved, and every
/// hand-out from now on comes from its whole 64 KiB pages.
pub fn open(first: usize, reserved: usize) {
    let whole_pages = (reserved / PAGE) as u32;
    let arena_bytes = PAGE * whole_pages as usize;
    WINDOW_BYTES.store(reserved, Relaxed);
    WINDOW_BASE.store(first, Relaxed);
    ARENA_BYTES.store(arena_bytes, Relaxed);
    arena::start(first, whole_pages);
    budget::apply_budget(arena_bytes);
    tracing::debug!(
        first = format_args!("{first:#x}"),
        bytes = format_args!("{arena_bytes:#x}"),
        "streamed memory: both pager windows now point at this arena, and the layer's allocator \
         serves every hand-out from it"
    );
    // Ray-tracing buffers made before the range was known are checked against it (counted).
    crate::rt::window_opened(first as u64, reserved as u64);
}

/// The front end could not reserve an arena of `len` bytes: the pager's windows stay unset.
pub fn not_reserved(asked: usize) {
    tracing::error!(
        bytes = format_args!("{asked:#x}"),
        "streamed memory: no arena could be reserved, so the pager's windows are left unset"
    );
}

#[cfg(test)]
mod arithmetic_pins;
#[cfg(test)]
mod entry_pins;
