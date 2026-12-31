//! What the pieces count, and the lines diagnostics builds print from it.
//! Release builds count nothing: [`count!`] expands to no work there.

#[cfg(feature = "diagnostics")]
use std::collections::BTreeMap;
#[cfg(feature = "diagnostics")]
use std::sync::Mutex;
use std::sync::Once;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

#[cfg(feature = "diagnostics")]
use super::{Kind, QUEUE_BYTES, Record, ledger_read, range_len};

/// Adds to one of the [`Tally`] counters (an array one indexed), in
/// diagnostics builds only.
macro_rules! count {
    ($field:ident $([$index:expr])?, $n:expr) => {{
        #[cfg(feature = "diagnostics")]
        $crate::pieces::tally::TALLY.$field$([$index])?.fetch_add(($n) as u64, std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(feature = "diagnostics"))]
        let _ = ($n, $($index)?);
    }};
}
pub(super) use count;

pub(super) static SAID_FULL: Once = Once::new();
pub(super) static SAID_NO_MEMORY: Once = Once::new();
pub(super) static SAID_NO_STAGING: Once = Once::new();
pub(super) static SAID_REFILL_DEFERRED: Once = Once::new();

/// Logs `text` as a warning the first time `once` is reached.
pub(super) fn warn_once(once: &'static Once, text: &'static str) {
    once.call_once(|| tracing::warn!("{}", text));
}

/// The counters, reset at each report line (all since the last line).
#[cfg(feature = "diagnostics")]
#[repr(C)]
pub(super) struct Tally {
    /// Pieces made, by [`Kind`]; their bytes; microseconds spent making.
    pub(super) made: [AtomicU64; 3],
    pub(super) made_bytes: AtomicU64,
    pub(super) made_micros: AtomicU64,
    /// Makings over system bytes a live piece already has, and the most
    /// such bytes per making.
    pub(super) overlapping: AtomicU64,
    pub(super) overlap_bytes: AtomicU64,
    /// Makings that got no piece; why: no open slots, no card memory.
    pub(super) refused: AtomicU64,
    pub(super) no_slot: AtomicU64,
    pub(super) no_store: AtomicU64,
    pub(super) large_opened: AtomicU64,
    pub(super) own_opened: AtomicU64,
    /// Pieces ended by the allocator taking memory back, by their object's
    /// end, by their object being made again; ends with no piece.
    pub(super) released: AtomicU64,
    pub(super) ended: AtomicU64,
    pub(super) ended_unmatched: AtomicU64,
    pub(super) remade: AtomicU64,
    /// Waiting space that came free.
    pub(super) settled: AtomicU64,
    /// Vertex copies' fills sent up again, their bytes, fills with no piece,
    /// and fills of a piece a bind was answered from.
    pub(super) fills: AtomicU64,
    pub(super) fill_bytes: AtomicU64,
    pub(super) fills_unmatched: AtomicU64,
    pub(super) refill_failures: AtomicU64,
    pub(super) refilled_after_bind: AtomicU64,
    /// Upload memory refused; system bytes that could not all be read;
    /// makings that waited for upload room, and waits that gave up.
    pub(super) no_staging: AtomicU64,
    pub(super) unreadable: AtomicU64,
    pub(super) waits: AtomicU64,
    pub(super) waits_given_up: AtomicU64,
    /// Our reads at a piece's address, by reader; of those, of pieces a
    /// shader writes; reads in the range with no piece.
    pub(super) reads: [AtomicU64; 6],
    pub(super) reads_of_gpu_owned: [AtomicU64; 6],
    pub(super) reads_unmatched: AtomicU64,
    /// Shader writes declared into pieces, by kind; their bytes; such writes
    /// in the range with no piece.
    pub(super) writes: [AtomicU64; 3],
    pub(super) write_bytes: AtomicU64,
    pub(super) writes_unmatched: AtomicU64,
    /// Our own writes at a piece's address, refused, by [`super::RefusedWrite`].
    pub(super) refusals: [AtomicU64; 3],
    /// Our writes into a live piece's system copy, by [`super::OwnWrite`].
    pub(super) ours: [AtomicU64; 2],
    pub(super) alias_unmatched: AtomicU64,
    pub(super) alias_past_end: AtomicU64,
    pub(super) header_outside: AtomicU64,
    pub(super) vertex_and_constant: AtomicU64,
    /// Copies sent up and their bytes.
    pub(super) sent: AtomicU64,
    pub(super) sent_bytes: AtomicU64,
    pub(super) copy_waits: AtomicU64,
    pub(super) rects_gone: AtomicU64,
}

// SAFETY: `Tally` holds only `AtomicU64`s, for which all zero bytes is the
// value 0.
#[cfg(feature = "diagnostics")]
pub(super) static TALLY: Tally = unsafe { std::mem::zeroed() };

#[cfg(feature = "diagnostics")]
impl Tally {
    /// Every counter as one slice: `Tally` is `repr(C)` and holds only
    /// `AtomicU64`s and arrays of them, so it has no padding.
    fn all(&self) -> &[AtomicU64] {
        let n = std::mem::size_of::<Tally>() / std::mem::size_of::<AtomicU64>();
        // SAFETY: see above; the slice covers exactly the struct's bytes.
        unsafe { std::slice::from_raw_parts(std::ptr::from_ref(self).cast::<AtomicU64>(), n) }
    }

    /// Moves every counter into a fresh `Tally` at once, leaving zeros.
    fn take(&self) -> Tally {
        // SAFETY: all zero bytes is a valid `Tally` (see `TALLY`).
        let taken: Tally = unsafe { std::mem::zeroed() };
        for (into, from) in taken.all().iter().zip(self.all()) {
            into.store(from.swap(0, Relaxed), Relaxed);
        }
        taken
    }
}

#[cfg(feature = "diagnostics")]
fn drain(counter: &AtomicU64) -> u64 {
    counter.swap(0, Relaxed)
}

/// Counts keyed by the place in our code that asked (a `&'static Location`
/// stored as its address; 0 marks a free entry). Lock-free: an entry is
/// claimed by compare-exchange; when all are taken, further places are not
/// counted.
#[cfg(feature = "diagnostics")]
pub(super) struct Callers([(AtomicUsize, AtomicU64); 32]);

#[cfg(feature = "diagnostics")]
impl Callers {
    const fn new() -> Callers {
        Callers([const { (AtomicUsize::new(0), AtomicU64::new(0)) }; 32])
    }

    pub(super) fn note(&self, place: &'static std::panic::Location<'static>, n: u64) {
        let key = std::ptr::from_ref(place) as usize;
        for (owner, tally) in &self.0 {
            let mine = match owner.load(Relaxed) {
                k if k == key => true,
                0 => match owner.compare_exchange(0, key, Relaxed, Relaxed) {
                    Ok(..) => true,
                    Err(now) => now == key,
                },
                _ => false,
            };
            if mine {
                tally.fetch_add(n, Relaxed);
                return;
            }
        }
    }

    /// Per frame since the last call: the total, and the eight busiest
    /// places as "place n".
    fn per_frame(&self, n_frames: f64) -> (f64, String) {
        let mut seen: Vec<(u64, String)> = Vec::new();
        for (owner, tally) in &self.0 {
            let key = owner.load(Relaxed);
            let n = tally.swap(0, Relaxed);
            if key != 0 && n > 0 {
                // SAFETY: a key is the address of the `&'static Location`
                // stored in `note`.
                let place = unsafe { &*(key as *const std::panic::Location<'static>) };
                seen.push((n, place.to_string()));
            }
        }
        seen.sort_by_key(|a| std::cmp::Reverse(a.0));
        let total = seen.iter().map(|s| s.0).sum::<u64>() as f64 / n_frames;
        seen.truncate(8);
        let top: Vec<String> = seen
            .iter()
            .map(|(n, place)| format!("{place} {:.1}", *n as f64 / n_frames))
            .collect();
        (total, top.join(", "))
    }
}

#[cfg(feature = "diagnostics")]
pub(super) static LOOKUPS: Callers = Callers::new();
#[cfg(feature = "diagnostics")]
pub(super) static ARENA_MISSES: Callers = Callers::new();
#[cfg(feature = "diagnostics")]
pub(super) static WRITERS: Callers = Callers::new();
/// Up to eight 64 KiB blocks of the arena reached with no piece behind them.
#[cfg(feature = "diagnostics")]
pub(super) static MISSED_BLOCKS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Pieces made, per bit of their bind flags.
#[cfg(feature = "diagnostics")]
static PER_BIND_BIT: [AtomicU64; 16] = [const { AtomicU64::new(0) }; u16::BITS as usize];
/// Shader writes declared, by the written piece's bind flags.
#[cfg(feature = "diagnostics")]
pub(super) static WRITTEN_BINDS: Mutex<BTreeMap<u16, u64>> = Mutex::new(BTreeMap::new());
/// Buffer classes outside the two known ones, logged once each.
#[cfg(feature = "diagnostics")]
static UNKNOWN_CLASSES: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the start: makings over a live piece's bytes, as
/// [same bytes / other bytes][old header intact / changed].
#[cfg(feature = "diagnostics")]
static OVERLAPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Descriptions of the first such makings.
#[cfg(feature = "diagnostics")]
static OVERLAP_NOTES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Diagnostics: buffer object `newcomer` is being made over bytes of the live
/// piece `old` at `address`. Its title never ended `old`'s object; whether
/// that object still exists is judged from its header: +0x18 still the
/// system copy, and (unless it is a constant buffer, whose +0x38 is a view
/// record) +0x38 still the piece's address. A changed header means a placed
/// object whose chunk was reused without an end. The first 24 are described
/// with the title's call chain.
#[cfg(feature = "diagnostics")]
#[allow(clippy::too_many_arguments)]
pub(super) fn overlap(
    address: u64,
    old: &Record,
    making: u64,
    newcomer: usize,
    class: usize,
    copy_at: usize,
    bytes: usize,
    flags: u16,
) {
    let read_u64 = |offset: usize| {
        let mut word = [0u8; 8];
        crate::host::read_title((old.owner + offset) as *const u8, &mut word)
            .then(|| u64::from_le_bytes(word))
    };
    let header_intact = read_u64(0x18) == Some(old.source as u64)
        && (old.bind & 4 != 0 || read_u64(0x38) == Some(address));
    let same_bytes = old.source == copy_at && old.source_len == bytes;
    OVERLAPS[usize::from(!same_bytes) * 2 + usize::from(!header_intact)].fetch_add(1, Relaxed);
    static DESCRIBED: AtomicU64 = AtomicU64::new(0);
    if DESCRIBED.fetch_add(1, Relaxed) >= 24 {
        return;
    }
    let Record {
        owner: object,
        kind,
        bind,
        source,
        source_len,
        ..
    } = old;
    let back = making.saturating_sub(old.making);
    let state = if header_intact { "intact" } else { "changed" };
    let earlier = format!(
        "earlier object {object:#x} ({kind:?}, bind {bind:#x}) over {source:#x}+{source_len:#x}, \
         {back} makings back, header {state}"
    );
    let callers = crate::writers::caller_chain();
    let text = format!(
        "{earlier}; new object {newcomer:#x} ({:?}, bind {flags:#x}) over {copy_at:#x}+{bytes:#x}; title chain {}",
        super::kind_of(class),
        crate::writers::chain_text(&callers),
    );
    let mut notes = OVERLAP_NOTES.lock().unwrap_or_else(|e| e.into_inner());
    notes.push(text);
}

/// Diagnostics: a piece was made with bind flags `flags`. Counted per bit; a
/// vertex or index buffer that also has the constant-buffer bit (its +0x38
/// is then a view record, which the rewritten loads would take for an
/// address) is logged once, and so is each unknown class.
#[cfg(feature = "diagnostics")]
pub(super) fn made_with(flags: u16, kind: Kind, class: usize) {
    for (bit, counter) in PER_BIND_BIT.iter().enumerate() {
        if (flags >> bit) & 1 == 1 {
            let _ = counter.fetch_add(1, Relaxed);
        }
    }
    if flags & 4 != 0 && flags & 3 != 0 {
        TALLY.vertex_and_constant.fetch_add(1, Relaxed);
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                flags = format_args!("{flags:#x}"),
                class = format_args!("{class:#x}"),
                "pieces: a vertex or index buffer with the constant-buffer bit got a piece; its +0x38 holds a view \
                 record, which the root view loads would read as an address (said once; counted)"
            )
        });
    }
    if matches!(kind, Kind::Other) {
        let mut known = UNKNOWN_CLASSES.lock().unwrap_or_else(|e| e.into_inner());
        if !known.contains(&class) {
            known.push(class);
            tracing::debug!(
                class = format_args!("{class:#x}"),
                flags = format_args!("{flags:#x}"),
                "pieces: a piece for a buffer class that is neither placed nor vertex (said once per class)"
            );
        }
    }
}

/// "name n.nn" per frame for each counter of a group.
#[cfg(feature = "diagnostics")]
fn group(names: &[&str], counters: &[AtomicU64], n_frames: f64) -> String {
    names
        .iter()
        .zip(counters)
        .map(|(name, c)| format!("{name} {:.2}", drain(c) as f64 / n_frames))
        .collect::<Vec<_>>()
        .join(" / ")
}

/// The per-frame lines of diagnostics builds, once the range is open.
#[cfg(feature = "diagnostics")]
pub(super) fn report(n_frames: f64) {
    if range_len() == 0 {
        return;
    }
    // All counters are taken together first, whether or not the lines below
    // are enabled, so each line covers one window.
    let taken = TALLY.take();
    let t = &taken;
    let rate = |c: &AtomicU64| drain(c) as f64 / n_frames;
    let megabytes = |c: &AtomicU64| drain(c) as f64 / 1e6 / n_frames;
    let mib = |b: u64| b as f64 / f64::from(1u32 << 20);

    struct Now {
        pieces: usize,
        bytes: u64,
        large: usize,
        own: usize,
        pending: usize,
        queued: u64,
        on_steps: [u64; 4],
    }
    // What the live pieces would keep mapped if memory came in steps of
    // each size (pieces are visited in address order).
    const MAP_STEPS: [u64; 4] = [1 << 16, 1 << 18, 1 << 20, 1 << 22];
    let now = ledger_read().as_ref().map(|l| {
        let mut on_steps = [0u64; 4];
        let mut covered_to = [0u64; 4];
        for (&address, piece) in &l.live {
            for (k, &step) in MAP_STEPS.iter().enumerate() {
                let from = (address / step).max(covered_to[k]);
                let to = (address + piece.size).div_ceil(step);
                if to > from {
                    on_steps[k] += (to - from) * step;
                    covered_to[k] = to;
                }
            }
        }
        Now {
            pieces: l.live.len(),
            bytes: l.live.values().map(|p| p.size).sum(),
            large: l.stores.values().filter(|s| s.gaps.is_some()).count(),
            own: l.stores.values().filter(|s| s.gaps.is_none()).count(),
            pending: l.waiting.len(),
            queued: 0,
            on_steps,
        }
    });
    // Read `QUEUE_BYTES` strictly after releasing `LEDGER` so the two locks never nest.
    let queued_now = *QUEUE_BYTES.lock().unwrap_or_else(|e| e.into_inner());
    let mut now = now.unwrap_or(Now {
        pieces: 0,
        bytes: 0,
        large: 0,
        own: 0,
        pending: 0,
        queued: 0,
        on_steps: [0; 4],
    });
    now.queued = queued_now;

    tracing::debug!(
        "  pieces/frame: made placed {:.2} vertex-copy {:.2} other {:.2} ({:.2} MB, {:.2} ms making); fills {:.2} \
         ({:.3} MB), fills without a piece {:.2}; copies up {:.2} ({:.2} MB); ended by allocator {:.2}, by object end \
         {:.2} (ends without a piece {:.2}), by remaking {:.2}; space freed after its submissions {:.2}; makings over \
         a live piece's bytes {:.2} ({:.3} MB); large buffers opened {:.3}, own buffers opened {:.3} | now {} pieces \
         ({} MB), {} large and {} own buffers, {} spaces waiting, {:.1} MB queued up | refused {} (no slot {}, no \
         memory {}), upload memory refused {}, short reads {}, refill failures {}, upload waits {:.2} (gave up after 1 s {:.2})",
        rate(&t.made[0]),
        rate(&t.made[1]),
        rate(&t.made[2]),
        megabytes(&t.made_bytes),
        drain(&t.made_micros) as f64 / 1e3 / n_frames,
        rate(&t.fills),
        megabytes(&t.fill_bytes),
        rate(&t.fills_unmatched),
        rate(&t.sent),
        megabytes(&t.sent_bytes),
        rate(&t.released),
        rate(&t.ended),
        rate(&t.ended_unmatched),
        rate(&t.remade),
        rate(&t.settled),
        rate(&t.overlapping),
        megabytes(&t.overlap_bytes),
        rate(&t.large_opened),
        rate(&t.own_opened),
        now.pieces,
        now.bytes >> 20,
        now.large,
        now.own,
        now.pending,
        now.queued as f64 / 1e6,
        drain(&t.refused),
        drain(&t.no_slot),
        drain(&t.no_store),
        drain(&t.no_staging),
        drain(&t.unreadable),
        drain(&t.refill_failures),
        rate(&t.waits),
        rate(&t.waits_given_up),
    );

    let sparse = crate::sparse::counts(crate::sparse::Purpose::Geometry);
    tracing::debug!(
        "  pieces, large buffers reserved with memory under their pieces only (tiled resources tier {}, needs 2): {} \
         buffers, {:.0} MB reserved, {:.1} MB mapped in {} chunks; per frame chunks mapped {:.2}, unmapped {:.2}, copy \
         queue waits for mappings {:.2}; since start: pieces refused for lack of chunk memory {} (expect 0), large \
         buffers committed whole {}; live pieces would map {:.0} MB in 64 KiB steps, {:.0} in 256 KiB, {:.0} in 1 MiB, \
         {:.0} in 4 MiB (own buffers included)",
        sparse.tiled_tier,
        sparse.live_buffers,
        mib(sparse.reserved_bytes),
        mib(sparse.held_bytes),
        sparse.mapped_chunks,
        sparse.chunk_maps as f64 / n_frames,
        sparse.chunk_unmaps as f64 / n_frames,
        rate(&t.copy_waits),
        sparse.refused_spans,
        sparse.whole_buffers,
        mib(now.on_steps[0]),
        mib(now.on_steps[1]),
        mib(now.on_steps[2]),
        mib(now.on_steps[3]),
    );

    let (lookups, lookup_places) = LOOKUPS.per_frame(n_frames);
    let (misses, miss_places) = ARENA_MISSES.per_frame(n_frames);
    let missed: Vec<u64> =
        std::mem::take(&mut *MISSED_BLOCKS.lock().unwrap_or_else(|e| e.into_inner()));
    let missed: Vec<String> = missed.iter().map(|b| format!("{:#x}", b << 16)).collect();
    tracing::debug!(
        "  pieces/frame: binds answered from pieces {lookups:.0} ({lookup_places}; a draw's memo or a staged view asks \
         once per bind); arena addresses with no piece, served as title memory {misses:.1} ({miss_places}; first \
         blocks {})",
        missed.join(", "),
    );

    let (writes, writer_places) = WRITERS.per_frame(n_frames);
    let binds: BTreeMap<u16, u64> =
        std::mem::take(&mut *WRITTEN_BINDS.lock().unwrap_or_else(|e| e.into_inner()));
    let binds: Vec<String> = binds
        .iter()
        .map(|(bind, n)| format!("{bind:#x} {:.2}", *n as f64 / n_frames))
        .collect();
    tracing::debug!(
        "  pieces/frame: shader writes declared into pieces {writes:.2} ({writer_places}; {:.2} MB), per kind {}, per \
         bind {}; into the range with no piece {:.2}",
        megabytes(&t.write_bytes),
        group(&super::KIND_NAMES, &t.writes, n_frames),
        binds.join(", "),
        rate(&t.writes_unmatched),
    );

    tracing::debug!(
        "  pieces/frame: our reads at piece addresses, served from the system copy: {}; of those, of pieces a shader \
         writes (card bytes differ): {}; in the range with no piece {:.2}; rectangles whose system copy was gone at \
         submission (skipped) {:.2}; our writes refused (expect 0): {}; our writes into a live piece's system copy \
         (expect 0): bottom-of-pipe {:.2}, title copies {:.2}",
        group(&super::READER_NAMES, &t.reads, n_frames),
        group(&super::READER_NAMES, &t.reads_of_gpu_owned, n_frames),
        rate(&t.reads_unmatched),
        rate(&t.rects_gone),
        group(&super::REFUSAL_NAMES, &t.refusals, n_frames),
        rate(&t.ours[0]),
        rate(&t.ours[1]),
    );

    let bits: Vec<String> = PER_BIND_BIT
        .iter()
        .enumerate()
        .filter_map(|(bit, counter)| {
            let n = counter.swap(0, Relaxed);
            let flag = 1u32 << bit;
            (n != 0).then(|| format!("{flag:#x} {:.2}", n as f64 / n_frames))
        })
        .collect();
    tracing::debug!(
        "  pieces/frame, assumptions about the title: pieces per bind bit {}; vertex or index with the constant bit \
         {:.2} (expect 0); vertex copies refilled after a bind was answered from them {:.2} (expect 0); ray-tracing \
         vertex headers outside the vertex buffer's piece {:.2}; compute graph sources with no piece {:.2}, asking \
         past their piece {:.2}",
        if bits.is_empty() {
            String::from("none")
        } else {
            bits.join(", ")
        },
        rate(&t.vertex_and_constant),
        rate(&t.refilled_after_bind),
        rate(&t.header_outside),
        rate(&t.alias_unmatched),
        rate(&t.alias_past_end),
    );

    let overlaps: [u64; 4] = std::array::from_fn(|k| OVERLAPS[k].load(Relaxed));
    if overlaps.iter().any(|&n| n > 0) {
        tracing::debug!(
            "  pieces since start, objects made over a live piece's bytes: same bytes with the earlier header intact \
             {}, changed {}; overlapping other bytes, intact {}, changed {}",
            overlaps[0],
            overlaps[1],
            overlaps[2],
            overlaps[3],
        );
        let notes = std::mem::take(&mut *OVERLAP_NOTES.lock().unwrap_or_else(|e| e.into_inner()));
        for note in &notes {
            tracing::debug!("  pieces, object made over a live piece's bytes: {note}");
        }
    }
}
