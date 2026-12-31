//! Records in the title's descriptor slots: writing them, reading them
//! whole while other threads write, and what they name.
//!
//! A slot's record is read by threads other than the one writing it: the
//! title writes records on its threads (view creation, descriptor copies)
//! while recording threads make host slots from them at binds and the
//! submitting thread at its drain. A record is several words, and a read
//! that met a write half done would take the index of one record with the
//! generation of another: a lookup that misses, or names another view.
//!
//! So every write of a record the layer makes is counted in a stripe of
//! record addresses ([`writing`]): the low bits of the stripe's word count
//! the writes under way, the bits from [`STRIPE_DONE`] up the writes done.
//! A reader reads the stripe's word, the record and the word again, and
//! keeps what it read only if no write was under way and none finished in
//! between; else it reads again. The reader pays two loads and takes no
//! lock, writers count with no lock either, and each stripe is a line of
//! memory of its own, so writers of slots apart share none (slots in a row
//! fall in stripes in a row).
//!
//! The title's own stores into records are not counted: the pool's push of
//! a freed slot (`crate::slotfree`) stores one word, the free list's link,
//! over the tag, and the transient tables' fill (`descriptor_table_fill`)
//! copies each record as one 32-byte store. A reader takes a record's first
//! 16 bytes, which hold the tag, the index and the generation, as one
//! aligned 16-byte load ([`read_words`]), which the processors with AVX the
//! title needs carry out whole: against those stores it reads the record
//! before or after, never a mix.

use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{self, AtomicU64};
use std::time::Duration;

use super::View;
#[cfg(feature = "diagnostics")]
use super::shader_slot;
use super::table::{CONSTANT, KIND_SHIFT, view_at, words_for};

/// The first word of every view record of ours.
pub(super) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// One stripe's word, alone on its line of memory (128 bytes, so that the
/// adjacent-line prefetcher does not pair it with a neighbour either).
#[repr(C, align(128))]
struct Stripe(AtomicU64);

pub(super) const STRIPES: usize = 512;
static STRIPE_WORDS: [Stripe; STRIPES] = [const { Stripe(AtomicU64::new(0)) }; STRIPES];

/// A stripe word counts the writes under way below this and the writes
/// done in units of it.
pub(super) const STRIPE_DONE: u64 = 65_536;

/// Spins of [`read_record`] on a stripe with a write under way before it
/// yields: a descriptor store takes about 50 ns, and 256 pauses cover a
/// microsecond or two without dropping a recording thread into a timer
/// sleep of a millisecond or two.
pub(super) const READ_SPINS: u32 = 256;
/// Short `yield_now` backoff steps after [`READ_SPINS`] pauses and before
/// falling back to the 1 ms timer sleep [`READ_NAP`]. Covers a preempted
/// writer scheduled back onto a sibling core without incurring a millisecond
/// OS timer stall.
pub(super) const READ_YIELDS: u32 = 16;
/// How long a reader sleeps once its spins and yields are spent.
const READ_NAP: Duration = Duration::from_millis(1);

/// The stripe of the record at `handle`: by its 32-byte slot, with higher
/// address bits mixed in so that tables on a power-of-two stride do not all
/// fall in one stripe.
#[inline(always)]
pub(super) fn stripe(handle: u64) -> &'static AtomicU64 {
    let slot = handle >> 5;
    let mixed = (slot ^ handle >> 14) as usize % STRIPES;
    &STRIPE_WORDS[mixed].0
}

/// Held while the layer writes one record ([`writing`]); dropping it marks
/// the write finished.
pub(crate) struct WriteGuard(&'static AtomicU64);

impl Drop for WriteGuard {
    fn drop(&mut self) {
        // Release: the record's stores are visible before the stripe says
        // the write is over. One add takes the write off the "under way"
        // count and adds it to the "done" count.
        self.0.fetch_add(STRIPE_DONE - 1, Release);
    }
}

/// Announces that the layer is about to store the record at `at`; the
/// stores happen while the returned guard lives, and readers of the same
/// stripe retry until it is dropped. No lock is taken, so the holder must
/// not block on anything before dropping the guard.
pub(crate) fn writing(at: u64) -> WriteGuard {
    let word = stripe(at);
    word.fetch_add(1, Relaxed);
    // Make the "under way" count visible before any of the record's stores.
    atomic::fence(Release);
    WriteGuard(word)
}

/// Reads the first `N` words of the record at `at` (3 gives tag, index and
/// generation; 8 gives a view's full record), retrying until the words all
/// come from one write.
#[inline]
pub(crate) fn read_record<const N: usize>(at: u64) -> [u32; N] {
    #[cfg(test)]
    use super::seqlock_tests::{nap, pause, read_words, yield_step};
    #[cfg(not(test))]
    use std::hint::spin_loop as pause;
    #[cfg(not(test))]
    use std::thread::{sleep as nap, yield_now as yield_step};
    let word = stripe(at);
    let mut spins = READ_SPINS;
    let mut yields = READ_YIELDS;
    #[cfg(feature = "diagnostics")]
    let mut retried = false;
    loop {
        let seen = word.load(Acquire);
        if seen.is_multiple_of(STRIPE_DONE) {
            let snapshot = read_words::<N>(at);
            // Acquire fence: the record loads above finish before the stripe
            // word is checked again below.
            atomic::fence(Acquire);
            if word.load(Relaxed) == seen {
                #[cfg(feature = "diagnostics")]
                if retried {
                    RECORDS[RETRIED_READS].fetch_add(1, Relaxed);
                }
                return snapshot;
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            retried = true;
        }
        // A writer preempted at a lower priority needs a processor to finish
        // on: spin briefly for ~50 ns stores, yield across cores before
        // paying the 1 ms OS timer sleep.
        if spins > 0 {
            spins -= 1;
            pause();
            continue;
        }
        if yields > 0 {
            yields -= 1;
            yield_step();
            continue;
        }
        nap(READ_NAP);
    }
}

/// The first `N` words at `at`. On a 16-byte boundary (any slot of the
/// title's heaps) every 16 bytes are fetched with a single load.
#[inline]
pub(super) fn read_words<const N: usize>(at: u64) -> [u32; N] {
    // The crate builds for x86-64 only (see `drawstat::ticks`), so SSE
    // loads are always there.
    use core::arch::x86_64::__m128i;
    if !at.is_multiple_of(16) {
        // SAFETY: the handle is a descriptor slot the title passes back.
        return unsafe { (at as *const [u32; N]).read_unaligned() };
    }
    if N == 8 {
        // SAFETY: aligned and inside the 32-byte view descriptor slot. Each
        // volatile read compiles to a single 16-byte SSE load.
        let (lo, hi): ([u32; 4], [u32; 4]) = unsafe {
            let p = at as *const __m128i;
            (
                std::mem::transmute::<__m128i, [u32; 4]>(p.read_volatile()),
                std::mem::transmute::<__m128i, [u32; 4]>(p.add(1).read_volatile()),
            )
        };
        let words = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
        let mut out = [0u32; N];
        out.copy_from_slice(&words[..N]);
        return out;
    }
    if N == 3 {
        // SAFETY: aligned and inside a descriptor slot (at least 16 bytes).
        let lo: [u32; 4] = unsafe { std::mem::transmute((at as *const __m128i).read_volatile()) };
        let mut out = [0u32; N];
        out.copy_from_slice(&lo[..N]);
        return out;
    }
    let mut out = [0u32; N];
    for (n, quad) in out.chunks_mut(4).enumerate() {
        let from = at + 16 * n as u64;
        // SAFETY: aligned and inside the slot (at least 16 bytes, 32 for a
        // view's full record). The volatile read keeps it one 16-byte load.
        let lanes: [u32; 4] =
            unsafe { std::mem::transmute((from as *const __m128i).read_volatile()) };
        quad.copy_from_slice(&lanes[..quad.len()]);
    }
    out
}

/// Stores `view`'s record at `at`, then builds the host slot that mirrors
/// it.
pub(super) fn record(at: u64, view: View) {
    if write_record(at, view) {
        super::routes::mirror(at, super::host::MirrorCause::Write);
    }
}

/// Stores `view`'s record at `at` but leaves the host slot alone; returns
/// false when `at` is 0 (no slot).
pub(super) fn write_record(at: u64, view: View) -> bool {
    if at == 0 {
        return false;
    }
    // Sampler slots are 16 bytes. View slots are 32; the words after the
    // record hold nothing for a freshly written view, so they are zeroed.
    let sampler = matches!(view, View::Sampler(_) | View::ConsoleSampler(_));
    let [index, generation_word] = words_for(view);
    write_words(at, index, generation_word, (!sampler).then_some([0; 5]));
    true
}

/// Writes the record words of entry `i` of `generation` at `handle` (not
/// 0); in a view's slot (32 bytes) with the five words `carried` after them
/// ([`SlotRecord::carried_words`]).
pub(super) fn write_words(handle: u64, i: u32, generation: u32, carried: Option<[u32; 5]>) {
    let _counted = writing(handle);
    let Some(carried) = carried else {
        // SAFETY: the handle is a descriptor slot, at least 16 bytes.
        unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
        super::routes::invalidate_native_slot(handle);
        return;
    };
    let mut whole = [0u32; 8];
    whole[..3].copy_from_slice(&[VIEW_TAG, i, generation]);
    whole[3..].copy_from_slice(&carried);
    // SAFETY: a view's descriptor slot is 32 bytes long.
    unsafe { (handle as *mut [u32; 8]).write_unaligned(whole) };
    super::routes::invalidate_native_slot(handle);
}

/// A view's record as [`write_words`] left it in the 32-byte slot: `view_index`,
/// `generation_word`, and the five words that follow. Those five hold, for a
/// view of per-frame memory, the staging slot its host view was built in
/// when the title created the view; or the address and length of the
/// fed heap such a view reads (no host view made); or the entry of a
/// shader view of a placed texture or a mip handle (`stage::carry`): for a
/// bind to name without a lookup; zero for any other view. The title's
/// table fill copies a slot's 32 bytes whole (`descriptor_table_fill`) and
/// its device calls copy slots whole ([`super::copy_simple`]); bytes 12 to
/// 32 are the layer's alone.
#[derive(Clone, Copy)]
pub(crate) struct SlotRecord {
    pub(crate) view_index: u32,
    pub(crate) generation_word: u32,
    pub(crate) carried_words: [u32; 5],
}

/// The staged [`SlotRecord`] in 32 bytes of a slot read already (no second read
/// and stripe check when the caller has the eight words, as a draw has for
/// the title's transient tables); none for a constant buffer view's.
#[inline]
pub(crate) fn record_from_words(words: [u32; 8]) -> Option<SlotRecord> {
    let [tag, index, generation_word, carried @ ..] = words;
    let staged = tag == VIEW_TAG && generation_word >> KIND_SHIFT != CONSTANT;
    staged.then_some(SlotRecord {
        view_index: index,
        generation_word,
        carried_words: carried,
    })
}

/// The [`View`] in 32 bytes of a slot read already.
#[inline]
pub(crate) fn view_from_words(words: [u32; 8]) -> Option<View> {
    let [tag, i, generation, ..] = words;
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// The record at `handle` (a view heap's slot) if it names a view that is
/// no constant buffer view (those name host memory of the draw's own): what
/// a staged view is found by (`stage`).
pub(crate) fn staged_record(at: u64) -> Option<SlotRecord> {
    // A view's slot handed back by the title is 32 bytes, all of it read.
    record_from_words(read_record::<8>(at))
}

/// The tag, index and generation words of the record at `at`.
fn head(at: u64) -> (u32, u32, u32) {
    let [tag, index, generation_word] = read_record::<3>(at);
    (tag, index, generation_word)
}

/// The view recorded at `at`, if one is (and its resource lives).
pub(crate) fn view(at: u64) -> Option<View> {
    if at == 0 {
        return None;
    }
    match head(at) {
        (VIEW_TAG, index, generation_word) => view_at(index, generation_word),
        _ => None,
    }
}

/// The table entry the record at `at` points to, if any. Only views of a
/// resource object live in the table, and releasing the object ends them
/// ([`super::forget`]); a view stored whole has no resource object.
pub(crate) fn entry_at(at: u64) -> Option<u32> {
    if at == 0 {
        return None;
    }
    let (tag, index, generation_word) = head(at);
    let entry = tag == VIEW_TAG && generation_word >> KIND_SHIFT == 0;
    entry.then_some(index)
}

/// Diagnostics: the result of [`named`].
#[cfg(feature = "diagnostics")]
pub(crate) enum SlotHolds {
    /// Not a slot in any shader-visible view heap.
    NotInViewHeap,
    /// The slot holds something other than one of our records; this is its
    /// first word (0 between the title freeing the slot and its pool
    /// handing it out again, `crate::slotfree`).
    Foreign(u32),
    /// One of our records, but its view has ended (resource released).
    Freed,
    Live(View),
}

/// Diagnostics: what the record at `at` refers to, for code reading slot
/// numbers the title stored in its own data (`crate::tableslots`).
#[cfg(feature = "diagnostics")]
pub(crate) fn named(at: u64) -> SlotHolds {
    let in_view_heap = shader_slot(at).is_some_and(|(heap, _)| !heap.samplers());
    if in_view_heap {
        match head(at) {
            (VIEW_TAG, index, generation_word) => {
                view_at(index, generation_word).map_or(SlotHolds::Freed, SlotHolds::Live)
            }
            (tag, ..) => SlotHolds::Foreign(tag),
        }
    } else {
        SlotHolds::NotInViewHeap
    }
}

/// Diagnostics counters, reported per frame: record reads retried because
/// one of the layer's writes was under way in the stripe ([`read_record`]);
/// texture event records written (`write_event_record`) and how many of those
/// waited for their slot's making; linger ends turned down at the null step
/// because the slot had been held, shown or remade in the meantime
/// (`host::HostHeap::unmake_shown`); forced remakes (`remake`) and how many
/// of those stayed on what they showed.
#[cfg(feature = "diagnostics")]
pub(crate) static RECORDS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
#[cfg(feature = "diagnostics")]
pub(crate) const RETRIED_READS: usize = 0;
#[cfg(feature = "diagnostics")]
pub(crate) const EVENT_WRITES: usize = RETRIED_READS + 1;
#[cfg(feature = "diagnostics")]
pub(crate) const EVENT_WRITES_WAITED: usize = EVENT_WRITES + 1;
#[cfg(feature = "diagnostics")]
pub(crate) const LINGER_REFUSED: usize = EVENT_WRITES_WAITED + 1;
#[cfg(feature = "diagnostics")]
pub(crate) const REMADE: usize = LINGER_REFUSED + 1;
#[cfg(feature = "diagnostics")]
pub(crate) const REMADE_KEPT: usize = REMADE + 1;

/// Diagnostics: the report's line of [`RECORDS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn records_line(frame_count: f64) {
    let [retried, events, waited, refused, remade, kept] = RECORDS
        .each_ref()
        .map(|count| count.swap(0, Relaxed) as f64 / frame_count);
    tracing::debug!(
        "  view records per frame: {retried:.2} reads made again for a write under way; {events:.1} written for \
         texture events, {waited:.2} of them after waiting for a making of their slot; {refused:.2} linger ends refused \
         at the null (the slot held, shown or made again since); {remade:.1} slots made again whatever their record, \
         {kept:.2} of those left showing what they already showed"
    );
}

#[cfg(test)]
mod read_words_tests {
    use super::read_words;

    #[repr(C, align(32))]
    struct AlignedBuf([u32; 12]);

    #[test]
    fn read_words_specialized_8_and_3_match_aligned_and_unaligned_loads() {
        let buf = AlignedBuf([
            0x1111_0001,
            0x2222_0002,
            0x3333_0003,
            0x4444_0004,
            0x5555_0005,
            0x6666_0006,
            0x7777_0007,
            0x8888_0008,
            0x9999_0009,
            0xAAAA_000A,
            0xBBBB_000B,
            0xCCCC_000C,
        ]);
        let aligned = buf.0.as_ptr() as u64;
        assert_eq!(aligned % 16, 0);
        assert_eq!(read_words::<8>(aligned), buf.0[0..8]);
        assert_eq!(read_words::<3>(aligned), buf.0[0..3]);
        assert_eq!(read_words::<5>(aligned), buf.0[0..5]);

        let unaligned = unsafe { buf.0.as_ptr().add(1) } as u64;
        assert_ne!(unaligned % 16, 0);
        assert_eq!(read_words::<8>(unaligned), buf.0[1..9]);
        assert_eq!(read_words::<3>(unaligned), buf.0[1..4]);
        assert_eq!(read_words::<5>(unaligned), buf.0[1..6]);
    }
}
