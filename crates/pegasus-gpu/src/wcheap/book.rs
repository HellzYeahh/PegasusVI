//! The registry of the heap's buffers: one entry per buffer the creation
//! hook saw allocated here, keyed by its memory. Filled in diagnostics
//! builds only; the diagnostics are its only readers (tests build it
//! too).

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

/// One buffer of the heap. Its counters start at zero and it has no hash
/// yet (`Default`).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Default)]
pub(crate) struct BookEntry {
    pub(crate) bytes: usize,
    pub(crate) bind_flags: u16,
    pub(crate) had_initial_data: bool,
    /// Write locks opened over it so far.
    pub(crate) write_lock_count: u64,
    /// Owned by the GPU since its creation.
    pub(crate) gpu_owned: bool,
    /// For a taken buffer: write locks closed, each of which sent the
    /// whole buffer up.
    pub(crate) close_uploads_sent: u64,
    /// Created inside `gbuf_ring_fill`.
    pub(crate) in_ring: bool,
    /// The title's call chain at the creation.
    #[cfg(feature = "diagnostics")]
    pub(crate) creator: [u64; crate::writers::CHAIN_DEPTH],
    /// For a taken ring member: the events (write locks opened plus
    /// closed) at the last hash, and the hash of its title bytes then
    /// (`None` inside when they could not be read; see `check`).
    #[cfg(feature = "diagnostics")]
    pub(crate) last_hash: Option<(u64, Option<u64>)>,
}

/// Entries never overlap.
static BOOK: Mutex<BTreeMap<usize, BookEntry>> = Mutex::new(BTreeMap::new());

/// Whether the creation hook has seen a buffer at all (diagnostics).
#[cfg(feature = "diagnostics")]
static SEEN_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The registry, locked. A panic while it was held does not poison it for
/// later readers.
pub(crate) fn registry() -> MutexGuard<'static, BTreeMap<usize, BookEntry>> {
    match BOOK.lock() {
        Ok(book) => book,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn seen_any() -> bool {
    SEEN_ANY.load(std::sync::atomic::Ordering::Relaxed)
}

/// The buffers in `map` that share at least a byte with `[from, to)`, in
/// address order. Only the entry just below `from` can reach into the
/// range from outside, since entries do not overlap.
pub(crate) fn meeting(
    map: &BTreeMap<usize, BookEntry>,
    from: usize,
    to: usize,
) -> impl Iterator<Item = (usize, &BookEntry)> {
    let reaching_in = map
        .range(..from)
        .rev()
        .next()
        .filter(|(at, buf)| **at + buf.bytes > from);
    let starting_in = map.range(from..to);
    reaching_in
        .into_iter()
        .chain(starting_in)
        .map(|(&at, buf)| (at, buf))
}

/// Diagnostics: a new buffer over `[memory, end)` replaces every entry it
/// touches. `make` runs with the registry locked.
#[cfg(feature = "diagnostics")]
pub(super) fn enter(memory: usize, end: usize, make: impl FnOnce() -> BookEntry) {
    let mut book = registry();
    let replaced: Vec<usize> = meeting(&book, memory, end).map(|(at, _)| at).collect();
    for at in replaced {
        book.remove(&at);
    }
    book.insert(memory, make());
    SEEN_ANY.store(true, std::sync::atomic::Ordering::Relaxed);
}
