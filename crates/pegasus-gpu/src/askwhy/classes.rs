//! What the title's own events say about the bytes a unit asked about,
//! why a unit asked nothing, and the one reason of a unit that asked.
//!
//! Bytes in the write-combined heap are judged by the buffer the creation
//! hook registered there (`crate::wcheap`): never written by the CPU since
//! it was made, made with initial data only, or write-locked, and then by
//! what the lock and final-range tables hold over them. Bytes in a coherent
//! reservation are judged by the innermost creation seen holding them
//! (`crate::bufobj::seen`). Everything else is "elsewhere".

use std::collections::BTreeMap;

use crate::bufobj::LeftOut;
use crate::bufobj::seen::{CreationVerdict, Desc};
use crate::wcheap::BookEntry;

/// An event class, by its index below.
pub(super) type ClassIndex = usize;

/// Number of event classes. The index of each is fixed: the report prints
/// them in an order of its own ([`PRINT_ORDER`]).
pub(super) const CLASSES: usize = 17;

/// Write-combined heap, a buffer bound for GPU writes the CPU never wrote.
pub(super) const UNWRITTEN_GPU_BOUND: usize = 0;
/// Write-combined heap, a buffer the CPU never wrote.
pub(super) const UNWRITTEN: usize = 1;
/// Write-combined heap, a buffer filled only at its creation.
pub(super) const INITIAL_ONLY: usize = 2;
/// As [`INITIAL_ONLY`], but a write of ours ended the bytes since.
pub(super) const INITIAL_ENDED_BY_US: usize = 3;
/// Write-combined heap, inside a write lock still open.
pub(super) const IN_OPEN_LOCK: usize = 4;
/// Write-combined heap, write-locked before, now in a final range.
pub(super) const LOCKED_FINAL: usize = 5;
/// Write-combined heap, write-locked before, ended by a write of ours.
pub(super) const LOCKED_ENDED_BY_US: usize = 6;
/// Write-combined heap, write-locked before, none of the above.
pub(super) const LOCKED_REST: usize = 7;
/// Write-combined heap, under no buffer the creation hook registered.
pub(super) const NO_HEAP_BUFFER: usize = 8;
/// Neither in the write-combined heap nor in a coherent reservation.
pub(super) const ELSEWHERE: usize = 9;
/// Coherent heap, a buffer object still in its class.
pub(super) const COHERENT_OBJECT: usize = 10;
/// Coherent heap, a buffer object that left its class.
pub(super) const COHERENT_LEFT: usize = 11;
/// Coherent heap, a creation left out for its GPU-write bind.
pub(super) const COHERENT_GPU_BOUND: usize = 12;
/// Coherent heap, a creation left out for its readback mark.
pub(super) const COHERENT_READBACK_MARK: usize = 13;
/// Coherent heap, any other creation (textures and the rest).
pub(super) const COHERENT_OTHER: usize = 14;
/// Coherent heap, no creation seen over the bytes.
pub(super) const COHERENT_UNSEEN: usize = 15;
/// Coherent heap, a dedicated readback object.
pub(super) const COHERENT_READBACK_OBJECT: usize = 16;

/// Short names of the classes, by index, for the per-copy lists.
pub(super) const CLASS_NAMES: [&str; CLASSES] = [
    "WC buffer never CPU-written (GPU-write bind)",
    "WC buffer never CPU-written",
    "WC buffer with creation data only",
    "WC creation data since ended by our write",
    "WC open write lock",
    "WC final range",
    "WC write-locked since ended by our write",
    "WC write-locked rest",
    "WC heap outside every registered buffer",
    "outside the WC heap and coherent memory",
    "coherent buffer object in class",
    "coherent buffer object out of class",
    "coherent creation excluded for GPU-write bind",
    "coherent creation excluded for readback flag",
    "coherent creation of another kind",
    "coherent bytes under no seen creation",
    "coherent dedicated readback object",
];

/// The order the per-reservation class line prints its 17 values in.
pub(super) const PRINT_ORDER: [usize; CLASSES] = [
    UNWRITTEN_GPU_BOUND,
    UNWRITTEN,
    INITIAL_ONLY,
    INITIAL_ENDED_BY_US,
    IN_OPEN_LOCK,
    LOCKED_FINAL,
    LOCKED_ENDED_BY_US,
    LOCKED_REST,
    NO_HEAP_BUFFER,
    COHERENT_OBJECT,
    COHERENT_LEFT,
    COHERENT_GPU_BOUND,
    COHERENT_READBACK_MARK,
    COHERENT_READBACK_OBJECT,
    COHERENT_OTHER,
    COHERENT_UNSEEN,
    ELSEWHERE,
];

/// Why a unit asked the write watch nothing: the first that applies.
pub(super) type SilenceIndex = usize;
pub(super) const SILENCES: usize = 8;
pub(super) const SILENCE_NAMES: [&str; SILENCES] = [
    "card-owned copy",
    "exact-size path (copied in full)",
    "empty span after clamping",
    "unwatched memory (copied in full)",
    "all of it final",
    "all of it under shader writes",
    "final plus under shader writes",
    "no other cause",
];

/// The one reason of a unit that asked: the first group that holds every
/// byte asked about, else "mixed".
pub(super) const REASONS: usize = 6;
pub(super) const MIXED: usize = 5;
pub(super) const REASON_NAMES: [&str; REASONS] = [
    "all past the declared size",
    "all in buffers the CPU never wrote",
    "all ended by our own writes",
    "all outside any known buffer",
    "all within an open write lock",
    "mixed causes",
];
/// What a mixed unit's bytes include.
pub(super) const MIX_NAMES: [&str; REASONS] = [
    "past declared",
    "never CPU-written",
    "ended by ours",
    "unknown buffer",
    "open write lock",
    "rest",
];

/// What a piece of the write-combined heap lies in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum HeapPiece {
    /// No registered buffer.
    Gap,
    /// A buffer never write-locked and made without data, with the
    /// unordered-access bind.
    BlankGpuBound,
    /// The same without that bind.
    Blank,
    /// A buffer never write-locked, made with data.
    Seeded,
    /// A buffer write-locked at least once.
    Locked,
}

/// The unordered-access bind flag of a heap buffer.
const GPU_WRITE_BIND: u16 = 0x80;

impl HeapPiece {
    /// The kind of a registered buffer.
    pub(super) fn of(entry: &BookEntry) -> HeapPiece {
        if entry.write_lock_count != 0 {
            HeapPiece::Locked
        } else if entry.had_initial_data {
            HeapPiece::Seeded
        } else if entry.bind_flags & GPU_WRITE_BIND != 0 {
            HeapPiece::BlankGpuBound
        } else {
            HeapPiece::Blank
        }
    }

    /// Adds the `len` bytes of one piece to `into`, using what the tables
    /// say of the piece: its bytes in a final range, in an open window and
    /// ended by a write of ours (`crate::wcheap::states`). For a locked
    /// buffer the three are taken in the order open, final, ours, each at
    /// most what the earlier ones left.
    pub(super) fn add(
        self,
        len: u64,
        [in_final, in_open, by_us]: [u64; 3],
        into: &mut [u64; CLASSES],
    ) {
        match self {
            HeapPiece::Gap => into[NO_HEAP_BUFFER] += len,
            HeapPiece::BlankGpuBound => into[UNWRITTEN_GPU_BOUND] += len,
            HeapPiece::Blank => into[UNWRITTEN] += len,
            HeapPiece::Seeded => {
                let ended = by_us.min(len);
                into[INITIAL_ENDED_BY_US] += ended;
                into[INITIAL_ONLY] += len - ended;
            }
            HeapPiece::Locked => {
                let open = in_open.min(len);
                let fin = in_final.min(len - open);
                let ours = by_us.min(len - open - fin);
                into[IN_OPEN_LOCK] += open;
                into[LOCKED_FINAL] += fin;
                into[LOCKED_ENDED_BY_US] += ours;
                into[LOCKED_REST] += len - open - fin - ours;
            }
        }
    }
}

/// Cuts the write-combined parts `parts` (in order, apart) into pieces by
/// the registered buffers of `book`, each with its kind.
pub(super) fn heap_pieces(
    book: &BTreeMap<usize, BookEntry>,
    parts: &[(usize, usize)],
) -> (Vec<(usize, usize)>, Vec<HeapPiece>) {
    let mut cuts = Vec::new();
    let mut kinds = Vec::new();
    for &(lo, hi) in parts {
        let mut covered_to = lo;
        for (at, entry) in crate::wcheap::meeting(book, lo, hi) {
            let start = at.max(lo);
            let stop = (at + entry.bytes).min(hi);
            if start > covered_to {
                cuts.push((covered_to, start));
                kinds.push(HeapPiece::Gap);
            }
            cuts.push((start, stop));
            kinds.push(HeapPiece::of(entry));
            covered_to = stop;
        }
        if covered_to < hi {
            cuts.push((covered_to, hi));
            kinds.push(HeapPiece::Gap);
        }
    }
    (cuts, kinds)
}

/// The class of coherent bytes held by the creation `holder`.
/// `object_state(base, bytes)` says whether a buffer object of exactly
/// that place and size exists: `Some(true)` still in its class,
/// `Some(false)` out of it, `None` none.
pub(super) fn coherent_class(
    holder: Option<&Desc>,
    object_state: impl FnOnce(usize, usize) -> Option<bool>,
) -> ClassIndex {
    let Some(holder) = holder else {
        return COHERENT_UNSEEN;
    };
    match holder.outcome {
        CreationVerdict::InClass(_) => match object_state(holder.base, holder.bytes) {
            Some(true) => COHERENT_OBJECT,
            Some(false) => COHERENT_LEFT,
            None => COHERENT_OTHER,
        },
        CreationVerdict::Excluded(LeftOut::GpuWrite) => COHERENT_GPU_BOUND,
        CreationVerdict::Excluded(LeftOut::ReadbackFlag) => COHERENT_READBACK_MARK,
        CreationVerdict::Excluded(LeftOut::ReadbackObject) => COHERENT_READBACK_OBJECT,
        _ => COHERENT_OTHER,
    }
}

/// Whether the buffer object at `base` is `bytes` long, and if so whether
/// it is still in its class.
fn live_object_state(base: usize, bytes: usize) -> Option<bool> {
    crate::bufobj::at(base)
        .filter(|object| object.bytes == bytes)
        .map(|object| object.still_in_class())
}

/// Adds the bytes of `[lo, hi)` to `into` by class.
pub(super) fn classify(lo: usize, hi: usize, into: &mut [u64; CLASSES]) {
    let heap_parts = crate::regions::wc_heap_parts(lo, hi);
    let in_heap: usize = heap_parts.iter().map(|(a, b)| b - a).sum();
    let outside = (hi - lo - in_heap) as u64;
    if outside > 0 {
        let others = super::spans::Spans::joined([(lo, hi)])
            .without(&super::spans::Spans::joined(heap_parts.iter().copied()));
        let mut coherent_bytes = 0u64;
        for &(a, b) in others.ranges() {
            if !crate::regions::in_coherent(a, b - a) {
                continue;
            }
            for (p, q, holder) in crate::bufobj::seen::pieces(a, b) {
                let len = (q - p) as u64;
                into[coherent_class(holder.as_ref(), live_object_state)] += len;
                coherent_bytes += len;
            }
        }
        into[ELSEWHERE] += outside - coherent_bytes.min(outside);
    }
    if heap_parts.is_empty() {
        return;
    }
    // The registry is read under its lock; the lock and final tables are
    // asked after it is let go.
    let (cuts, kinds) = {
        let book = crate::wcheap::registry();
        heap_pieces(&book, &heap_parts)
    };
    let states = crate::wcheap::states(&cuts);
    for ((&(a, b), kind), [fin, open, ours]) in cuts.iter().zip(kinds).zip(states) {
        kind.add((b - a) as u64, [fin as u64, open as u64, ours as u64], into);
    }
}

/// Why a unit asked nothing, the first that applies. `owned` (the copy is
/// the card's) is the first test, so it is always asked.
pub(super) fn silence(
    owned: impl FnOnce() -> bool,
    exact: bool,
    empty: bool,
    whole_bytes: u64,
    final_bytes: u64,
    busy_bytes: u64,
) -> SilenceIndex {
    if owned() {
        0
    } else if exact {
        1
    } else if empty {
        2
    } else if whole_bytes > 0 {
        3
    } else {
        match (final_bytes > 0, busy_bytes > 0) {
            (true, true) => 6,
            (true, false) => 4,
            (false, true) => 5,
            (false, false) => 7,
        }
    }
}

/// The one reason of a unit that asked about `asked` bytes, and which of
/// the six groups hold any of them. `split` is the unit's asked bytes by
/// declared size (inside, size unknown, past it in a member, between
/// members); `classes` the same bytes by event class.
pub(super) fn reason(
    split: [u64; 4],
    classes: &[u64; CLASSES],
    asked: u64,
) -> (usize, [bool; REASONS]) {
    let groups = [
        split[2] + split[3],
        classes[UNWRITTEN_GPU_BOUND] + classes[UNWRITTEN],
        classes[INITIAL_ENDED_BY_US] + classes[LOCKED_ENDED_BY_US],
        classes[NO_HEAP_BUFFER] + classes[COHERENT_UNSEEN],
        classes[IN_OPEN_LOCK],
    ];
    let rest = asked.saturating_sub(groups[1] + groups[2] + groups[3] + groups[4]);
    let one = if asked == 0 {
        MIXED
    } else {
        groups.iter().position(|&g| g >= asked).unwrap_or(MIXED)
    };
    let held = [groups[0], groups[1], groups[2], groups[3], groups[4], rest].map(|g| g > 0);
    (one, held)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bufobj::ObjectHeap;

    fn entry(bytes: usize, bind: u16, seeded: bool, locks: u64) -> BookEntry {
        BookEntry {
            bytes,
            bind_flags: bind,
            had_initial_data: seeded,
            write_lock_count: locks,
            ..BookEntry::default()
        }
    }

    #[test]
    fn heap_buffer_kinds() {
        assert_eq!(
            HeapPiece::of(&entry(8, 0x80, false, 0)),
            HeapPiece::BlankGpuBound
        );
        assert_eq!(HeapPiece::of(&entry(8, 0x08, false, 0)), HeapPiece::Blank);
        assert_eq!(HeapPiece::of(&entry(8, 0x80, true, 0)), HeapPiece::Seeded);
        assert_eq!(HeapPiece::of(&entry(8, 0x80, true, 2)), HeapPiece::Locked);
        assert_eq!(HeapPiece::of(&entry(8, 0, false, 1)), HeapPiece::Locked);
    }

    #[test]
    fn locked_bytes_split_open_then_final_then_ours() {
        let mut into = [0u64; CLASSES];
        HeapPiece::Locked.add(100, [30, 50, 40], &mut into);
        assert_eq!(
            [
                into[IN_OPEN_LOCK],
                into[LOCKED_FINAL],
                into[LOCKED_ENDED_BY_US],
                into[LOCKED_REST]
            ],
            [50, 30, 20, 0]
        );
        let mut into = [0u64; CLASSES];
        HeapPiece::Locked.add(100, [10, 200, 5], &mut into);
        assert_eq!(
            [
                into[IN_OPEN_LOCK],
                into[LOCKED_FINAL],
                into[LOCKED_ENDED_BY_US],
                into[LOCKED_REST]
            ],
            [100, 0, 0, 0]
        );
        let mut into = [0u64; CLASSES];
        HeapPiece::Locked.add(100, [10, 20, 5], &mut into);
        assert_eq!(
            [
                into[IN_OPEN_LOCK],
                into[LOCKED_FINAL],
                into[LOCKED_ENDED_BY_US],
                into[LOCKED_REST]
            ],
            [20, 10, 5, 65]
        );
    }

    #[test]
    fn seeded_gap_and_blank_bytes() {
        let mut into = [0u64; CLASSES];
        HeapPiece::Seeded.add(64, [9, 9, 100], &mut into);
        HeapPiece::Seeded.add(64, [0, 0, 16], &mut into);
        HeapPiece::Gap.add(7, [1, 1, 1], &mut into);
        HeapPiece::Blank.add(5, [0; 3], &mut into);
        HeapPiece::BlankGpuBound.add(3, [0; 3], &mut into);
        assert_eq!(into[INITIAL_ENDED_BY_US], 80);
        assert_eq!(into[INITIAL_ONLY], 48);
        assert_eq!(into[NO_HEAP_BUFFER], 7);
        assert_eq!(into[UNWRITTEN], 5);
        assert_eq!(into[UNWRITTEN_GPU_BOUND], 3);
        assert_eq!(into.iter().sum::<u64>(), 64 + 64 + 7 + 5 + 3);
    }

    #[test]
    fn heap_parts_cut_by_registered_buffers() {
        let mut book = BTreeMap::new();
        book.insert(0x1000, entry(0x100, 0x80, false, 0));
        book.insert(0x1200, entry(0x100, 0, true, 0));
        book.insert(0x1400, entry(0x100, 0, false, 3));
        let (cuts, kinds) = heap_pieces(&book, &[(0x1080, 0x1280), (0x1380, 0x1500)]);
        assert_eq!(
            cuts,
            vec![
                (0x1080, 0x1100),
                (0x1100, 0x1200),
                (0x1200, 0x1280),
                (0x1380, 0x1400),
                (0x1400, 0x1500)
            ]
        );
        assert_eq!(
            kinds,
            vec![
                HeapPiece::BlankGpuBound,
                HeapPiece::Gap,
                HeapPiece::Seeded,
                HeapPiece::Gap,
                HeapPiece::Locked
            ]
        );
        let (cuts, kinds) = heap_pieces(&BTreeMap::new(), &[(5, 9)]);
        assert_eq!((cuts, kinds), (vec![(5, 9)], vec![HeapPiece::Gap]));
    }

    fn desc(outcome: CreationVerdict) -> Desc {
        Desc {
            base: 0x40,
            bytes: 0x20,
            loaned: false,
            outcome,
            flags: None,
            chain: [0; crate::writers::CHAIN_DEPTH],
        }
    }

    #[test]
    fn coherent_classes() {
        let in_class = desc(CreationVerdict::InClass(ObjectHeap::Coherent));
        assert_eq!(coherent_class(None, |_, _| Some(true)), COHERENT_UNSEEN);
        assert_eq!(
            coherent_class(Some(&in_class), |_, _| Some(true)),
            COHERENT_OBJECT
        );
        assert_eq!(
            coherent_class(Some(&in_class), |_, _| Some(false)),
            COHERENT_LEFT
        );
        assert_eq!(coherent_class(Some(&in_class), |_, _| None), COHERENT_OTHER);
        let asked = std::cell::Cell::new((0, 0));
        coherent_class(Some(&in_class), |b, n| {
            asked.set((b, n));
            None
        });
        assert_eq!(asked.get(), (0x40, 0x20));
        let out = |why| desc(CreationVerdict::Excluded(why));
        assert_eq!(
            coherent_class(Some(&out(LeftOut::GpuWrite)), |_, _| None),
            COHERENT_GPU_BOUND
        );
        assert_eq!(
            coherent_class(Some(&out(LeftOut::ReadbackFlag)), |_, _| None),
            COHERENT_READBACK_MARK
        );
        assert_eq!(
            coherent_class(Some(&out(LeftOut::ReadbackObject)), |_, _| None),
            COHERENT_READBACK_OBJECT
        );
        assert_eq!(
            coherent_class(Some(&out(LeftOut::Api)), |_, _| Some(true)),
            COHERENT_OTHER
        );
        assert_eq!(
            coherent_class(Some(&desc(CreationVerdict::TextureObject)), |_, _| Some(
                true
            )),
            COHERENT_OTHER
        );
        assert_eq!(
            coherent_class(Some(&desc(CreationVerdict::NotDecided)), |_, _| None),
            COHERENT_OTHER
        );
    }

    #[test]
    fn silence_takes_the_first_cause() {
        assert_eq!(silence(|| true, true, true, 1, 1, 1), 0);
        assert_eq!(silence(|| false, true, true, 1, 1, 1), 1);
        assert_eq!(silence(|| false, false, true, 1, 1, 1), 2);
        assert_eq!(silence(|| false, false, false, 1, 1, 1), 3);
        assert_eq!(silence(|| false, false, false, 0, 1, 1), 6);
        assert_eq!(silence(|| false, false, false, 0, 1, 0), 4);
        assert_eq!(silence(|| false, false, false, 0, 0, 1), 5);
        assert_eq!(silence(|| false, false, false, 0, 0, 0), 7);
        // The owner test comes first, so it is always asked.
        let asked = std::cell::Cell::new(false);
        silence(
            || {
                asked.set(true);
                false
            },
            true,
            false,
            0,
            0,
            0,
        );
        assert!(asked.get());
    }

    #[test]
    fn one_reason_or_mixed() {
        let mut classes = [0u64; CLASSES];
        // Past the declared size covers everything.
        assert_eq!(
            reason([0, 0, 60, 40], &classes, 100),
            (0, [true, false, false, false, false, true])
        );
        // Never written covers everything.
        classes[UNWRITTEN] = 70;
        classes[UNWRITTEN_GPU_BOUND] = 30;
        assert_eq!(
            reason([100, 0, 0, 0], &classes, 100),
            (1, [false, true, false, false, false, false])
        );
        // Both past the size and never written: the first wins.
        assert_eq!(reason([0, 0, 100, 0], &classes, 100).0, 0);
        // Ended by ours, unknown buffer, open lock.
        let mut c = [0u64; CLASSES];
        c[INITIAL_ENDED_BY_US] = 10;
        c[LOCKED_ENDED_BY_US] = 10;
        assert_eq!(reason([20, 0, 0, 0], &c, 20).0, 2);
        let mut c = [0u64; CLASSES];
        c[NO_HEAP_BUFFER] = 5;
        c[COHERENT_UNSEEN] = 5;
        assert_eq!(reason([10, 0, 0, 0], &c, 10).0, 3);
        let mut c = [0u64; CLASSES];
        c[IN_OPEN_LOCK] = 10;
        assert_eq!(reason([10, 0, 0, 0], &c, 10).0, 4);
        // Mixed: what each group holds.
        let mut c = [0u64; CLASSES];
        c[IN_OPEN_LOCK] = 10;
        c[UNWRITTEN] = 10;
        c[ELSEWHERE] = 30;
        assert_eq!(
            reason([40, 0, 5, 5], &c, 50),
            (5, [true, true, false, false, true, true])
        );
        // Ranges of no bytes: mixed, holding nothing.
        assert_eq!(reason([0; 4], &[0; CLASSES], 0), (5, [false; 6]));
    }

    #[test]
    fn print_order_names_every_class_once() {
        let mut seen = PRINT_ORDER.to_vec();
        seen.sort_unstable();
        assert_eq!(seen, (0..CLASSES).collect::<Vec<_>>());
        assert_eq!(
            PRINT_ORDER,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 14, 15, 9]
        );
    }
}
