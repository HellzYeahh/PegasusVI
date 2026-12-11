//! One unit: what the refresh did while it ran on this thread, and what it
//! comes to once it ends.

use std::cell::RefCell;
use std::sync::OnceLock;

use super::classes::{self, CLASSES};
use super::spans::Spans;
use super::tables::{Facts, TABLES};
use super::{Ask, Who};

/// Whether `PEGASUS_ASK_WHY=1` was set, read once. Off, every entry point
/// returns at this test.
#[inline]
pub(crate) fn on() -> bool {
    static SWITCH: OnceLock<bool> = OnceLock::new();
    *SWITCH.get_or_init(|| {
        let switched_on = pegasus_core::env::var_os("PEGASUS_ASK_WHY").is_some_and(|v| v == "1");
        if switched_on {
            tracing::debug!(
                "PEGASUS_ASK_WHY=1: each host-copy refresh is sorted by its asker, the bytes the asker \
                 declared and what the title's events say of the bytes it asked the write watch about \
                 (diagnostics only)"
            );
        }
        switched_on
    })
}

/// The path a unit took in `Batch::update`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnitPath {
    /// `Shadow::update`: may ask the write watch.
    ViaWatch,
    /// `Shadow::take_exact`: copies by size and never asks.
    TakenBySize,
}

/// What the running unit did, kept per thread between [`unit_opens`] and [`unit_closes`].
#[derive(Default)]
struct Tally {
    running: bool,
    /// The `[first, past)` ranges handed to the write watch.
    ranges: Vec<(usize, usize)>,
    micros: u64,
    /// Bytes copied as never copied before or reported written.
    said_bytes: u64,
    /// Bytes copied in full without asking (memory not watched).
    whole_bytes: u64,
    /// Bytes skipped because shaders may be writing them.
    busy_bytes: u64,
    /// Bytes inside final ranges.
    final_bytes: u64,
}

thread_local! {
    static TALLY: RefCell<Tally> = RefCell::new(Tally::default());
}

/// Applies `change` to this thread's tally if a unit is open.
fn note(change: impl FnOnce(&mut Tally)) {
    TALLY.with(|cell| {
        let mut tally = cell.borrow_mut();
        if tally.running {
            change(&mut tally);
        }
    });
}

/// A unit starts on this thread (`Batch::update`, when [`on`]).
pub(crate) fn unit_opens() {
    TALLY.with(|cell| {
        let mut tally = cell.borrow_mut();
        tally.ranges.clear();
        tally.micros = 0;
        tally.said_bytes = 0;
        tally.whole_bytes = 0;
        tally.busy_bytes = 0;
        tally.final_bytes = 0;
        tally.running = true;
    });
}

/// The unit asked the write watch about `[first, past)`, taking `micros`.
pub(crate) fn asked(first: usize, past: usize, micros: u64) {
    if on() {
        note(|t| {
            t.ranges.push((first, past));
            t.micros += micros;
        });
    }
}

/// The unit copied `bytes` never copied before or reported written.
pub(crate) fn said(len: usize) {
    if on() {
        note(|t| t.said_bytes += len as u64);
    }
}

/// The unit copied `bytes` in full without asking.
pub(crate) fn whole(len: usize) {
    if on() {
        note(|t| t.whole_bytes += len as u64);
    }
}

/// The unit skipped `bytes` that shaders may be writing.
pub(crate) fn busy(len: usize) {
    if on() {
        note(|t| t.busy_bytes += len as u64);
    }
}

/// The unit met `bytes` of final ranges.
pub(crate) fn finals(len: usize) {
    if on() {
        note(|t| t.final_bytes += len as u64);
    }
}

/// The asked bytes of a unit, weighed against its members.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Weighed {
    /// Asked bytes inside some member's declared size, in members without
    /// a size, past the declared size inside a member, and between
    /// members.
    pub(super) split: [u64; 4],
    pub(super) classes: [u64; CLASSES],
    pub(super) asked_bytes: u64,
    /// Bytes of the unit's span inside the declared sizes.
    pub(super) declared: u64,
    /// A member had no size.
    pub(super) sizeless: bool,
    pub(super) merged: bool,
    /// A member had another asker than the first.
    pub(super) mixed: bool,
}

/// Weighs the `ranges` a unit over `[lo, hi)` asked about against its
/// `members` (address, length, what was asked); `classify` adds a range's
/// bytes by event class.
pub(super) fn weigh(
    steps: &[(usize, usize, Ask)],
    lo: usize,
    hi: usize,
    asked_ranges: &[(usize, usize)],
    mut classify: impl FnMut(usize, usize, &mut [u64; CLASSES]),
) -> Weighed {
    let lead: Who = steps.first().map_or(Who::RootSrvSized, |m| m.2.origin);
    // The declared bytes of the steps with a size (cut at the address
    // space's end).
    let declared_spans = Spans::joined(
        steps
            .iter()
            .filter(|(_, _, ask)| ask.declared_bytes != u64::MAX)
            .map(|&(at, _, ask)| {
                let reach = usize::try_from(ask.declared_bytes).unwrap_or(usize::MAX);
                (at, at.saturating_add(reach))
            }),
    );
    // The bytes of the steps without one, less what a declared size holds.
    let sizeless_spans = Spans::joined(
        steps
            .iter()
            .filter(|(_, _, ask)| ask.declared_bytes == u64::MAX)
            .map(|&(at, len, _)| (at, at.saturating_add(len))),
    )
    .without(&declared_spans);
    // Every member's bytes and every declared byte.
    let covered = Spans::joined(
        steps
            .iter()
            .map(|&(at, len, _)| (at, at.saturating_add(len)))
            .chain(declared_spans.ranges().iter().copied()),
    );
    let mut by_size = [0u64; 4];
    let mut by_class = [0u64; CLASSES];
    let mut asked_total = 0u64;
    for &(a, b) in asked_ranges {
        let len = b.saturating_sub(a) as u64;
        asked_total += len;
        let inside = declared_spans.count_in(a, b);
        let no_size = sizeless_spans.count_in(a, b);
        let between = len - covered.count_in(a, b).min(len);
        by_size[0] += inside;
        by_size[1] += no_size;
        by_size[3] += between;
        by_size[2] += len.saturating_sub(inside + no_size + between);
        classify(a, b, &mut by_class);
    }
    Weighed {
        split: by_size,
        classes: by_class,
        asked_bytes: asked_total,
        declared: declared_spans.count_in(lo, hi),
        sizeless: steps.iter().any(|m| m.2.declared_bytes == u64::MAX),
        merged: steps.len() > 1,
        mixed: steps.iter().any(|m| m.2.origin != lead),
    }
}

/// A unit of `copy` over `[from, to)` ended (`Batch::update`); `members` are
/// the refresh steps it merged, in order. For [`UnitPath::ViaWatch`] the tally
/// [`unit_opens`] opened on this thread is closed and taken; [`UnitPath::TakenBySize`]
/// leaves it alone.
pub(crate) fn unit_closes(
    copy: &crate::shadow::Shadow,
    from: usize,
    to: usize,
    steps: &[(usize, usize, Ask)],
    unit: UnitPath,
) {
    let tally = match unit {
        UnitPath::ViaWatch => TALLY.with(|cell| {
            let mut tally = cell.borrow_mut();
            tally.running = false;
            std::mem::take(&mut *tally)
        }),
        UnitPath::TakenBySize => Tally::default(),
    };
    let (copy_start, copy_len) = copy.span();
    let lo = from.max(copy_start as usize);
    let hi = to.min(copy_start.saturating_add(copy_len) as usize);
    let Some(lead) = steps.first() else {
        return;
    };
    let base = crate::regions::base_of(lo);
    let weighed = weigh(steps, lo, hi, &tally.ranges, classes::classify);
    let asked = !tally.ranges.is_empty();
    let silence = (!asked).then(|| {
        classes::silence(
            || copy.owned(),
            unit == UnitPath::TakenBySize,
            lo >= hi,
            tally.whole_bytes,
            tally.final_bytes,
            tally.busy_bytes,
        )
    });
    let reason =
        asked.then(|| classes::reason(weighed.split, &weighed.classes, weighed.asked_bytes));
    let facts = Facts {
        who: lead.2.origin,
        base,
        id: copy.id(),
        span: (lo, hi),
        copy: (copy_start, copy_len, copy.window()),
        askings: tally.ranges.len() as u64,
        ask_us: tally.micros,
        said: tally.said_bytes,
        silence,
        reason,
        weighed,
    };
    let frame = crate::queue::presented();
    let mut guard = TABLES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard
        .get_or_insert_with(Default::default)
        .enter(frame, &facts, |first, past| {
            (
                crate::bufobj::seen::holding(first),
                crate::bufobj::seen::meeting(first, past, 0).1,
            )
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag(who: Who, declared: Option<u64>) -> Ask {
        Ask::new(who, declared)
    }

    /// Counts every asked byte as class 9 (elsewhere), with the calls seen.
    fn weigh_plain(
        steps: &[(usize, usize, Ask)],
        lo: usize,
        hi: usize,
        wanted: &[(usize, usize)],
    ) -> Weighed {
        let mut calls = Vec::new();
        let w = weigh(steps, lo, hi, wanted, |a, b, into| {
            calls.push((a, b));
            into[classes::ELSEWHERE] += (b - a) as u64;
        });
        assert_eq!(calls, wanted);
        w
    }

    #[test]
    fn asked_bytes_split_by_declared_size() {
        // A member at 0x100 of 0x100 bytes declaring 0x40; a sizeless one
        // at 0x300 of 0x80 bytes.
        let members = [
            (0x100, 0x100, tag(Who::RootCbv, Some(0x40))),
            (0x300, 0x80, tag(Who::RootSrv, None)),
        ];
        let w = weigh_plain(&members, 0x100, 0x380, &[(0x100, 0x200), (0x200, 0x380)]);
        // Inside: 0x40; size unknown: 0x80; between members: 0x100..0x300
        // past the first member is 0x100; past the declared inside the
        // member: 0xC0.
        assert_eq!(w.split, [0x40, 0x80, 0xC0, 0x100]);
        assert_eq!(w.asked_bytes, 0x280);
        assert_eq!(w.split.iter().sum::<u64>(), w.asked_bytes);
        assert_eq!(w.classes[classes::ELSEWHERE], 0x280);
        assert_eq!(w.declared, 0x40);
        assert!(w.sizeless && w.merged && w.mixed);
    }

    #[test]
    fn declared_size_reaching_past_its_member_counts_as_inside() {
        let members = [(0x1000, 0x10, tag(Who::Vertex, Some(0x100)))];
        let w = weigh_plain(&members, 0x1000, 0x1100, &[(0x1000, 0x1100)]);
        assert_eq!(w.split, [0x100, 0, 0, 0]);
        assert_eq!(w.declared, 0x100);
        assert!(!w.sizeless && !w.merged && !w.mixed);
    }

    #[test]
    fn sizeless_bytes_under_a_declared_size_are_inside() {
        let members = [
            (0x0, 0x100, tag(Who::Index, None)),
            (0x0, 0x40, tag(Who::Index, Some(0x40))),
        ];
        let w = weigh_plain(&members, 0, 0x100, &[(0, 0x100)]);
        assert_eq!(w.split, [0x40, 0xC0, 0, 0]);
        assert!(w.merged && !w.mixed && w.sizeless);
    }

    #[test]
    fn huge_declared_sizes_stop_at_the_address_space_end() {
        let members = [(usize::MAX - 0x10, 0x8, tag(Who::Fill, Some(u64::MAX - 1)))];
        let w = weigh_plain(
            &members,
            usize::MAX - 0x10,
            usize::MAX,
            &[(usize::MAX - 0x10, usize::MAX)],
        );
        assert_eq!(w.split, [0x10, 0, 0, 0]);
    }

    #[test]
    fn empty_or_reversed_span_declares_nothing() {
        let members = [(0x100, 0x100, tag(Who::TableSrv, Some(0x100)))];
        let w = weigh_plain(&members, 0x300, 0x200, &[]);
        assert_eq!(w.declared, 0);
        assert_eq!(w.asked_bytes, 0);
        assert_eq!(w.split, [0; 4]);
    }

    #[test]
    fn tally_is_kept_only_while_open() {
        TALLY.with(|cell| *cell.borrow_mut() = Tally::default());
        note(|t| t.said_bytes += 5);
        TALLY.with(|cell| assert_eq!(cell.borrow().said_bytes, 0));
        unit_opens();
        note(|t| {
            t.said_bytes += 5;
            t.ranges.push((1, 2));
        });
        TALLY.with(|cell| {
            let t = cell.borrow();
            assert_eq!((t.said_bytes, t.ranges.len(), t.running), (5, 1, true));
        });
        unit_opens();
        TALLY.with(|cell| {
            let t = cell.borrow();
            assert_eq!((t.said_bytes, t.ranges.len(), t.running), (0, 0, true));
        });
        TALLY.with(|cell| *cell.borrow_mut() = Tally::default());
    }
}
