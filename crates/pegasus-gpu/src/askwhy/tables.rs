//! The counts kept between two reports: per (reservation, asker), per
//! reservation and per host copy, and the totals since the start.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use super::Who;
use super::classes::{CLASSES, MIXED, REASONS, SILENCES};
use super::unit::Weighed;
use crate::bufobj::seen::Desc;

/// Number of askers ([`Who`]'s variants).
pub(super) const ASKERS: usize = 17;

/// One unit, as [`super::unit::unit_closes`] hands it over.
pub(super) struct Facts {
    pub(super) who: Who,
    /// The reservation of the unit's span.
    pub(super) base: usize,
    /// The host copy's number.
    pub(super) id: u64,
    /// The unit's span, clamped to the copy.
    pub(super) span: (usize, usize),
    /// The copy's start, length and whether it is a window.
    pub(super) copy: (u64, u64, bool),
    pub(super) askings: u64,
    pub(super) ask_us: u64,
    pub(super) said: u64,
    /// Why it asked nothing, when it did not ask.
    pub(super) silence: Option<usize>,
    /// Its one reason and what a mixed one holds, when it asked.
    pub(super) reason: Option<(usize, [bool; REASONS])>,
    pub(super) weighed: Weighed,
}

/// Per (reservation, asker).
#[derive(Default, Clone, Debug, PartialEq)]
pub(super) struct AskerRow {
    pub(super) units: u64,
    pub(super) asking_units: u64,
    pub(super) askings: u64,
    pub(super) ask_us: u64,
    /// Bytes of the units' spans.
    pub(super) span_bytes: u64,
    pub(super) declared: u64,
    pub(super) sizeless_units: u64,
    /// Asked bytes: inside the declared, size unknown, past the declared
    /// inside a member, between members.
    pub(super) split: [u64; 4],
    pub(super) repeats: u64,
    pub(super) repeats_asking: u64,
    pub(super) repeats_for_nothing: u64,
    pub(super) merged: u64,
    pub(super) merged_mixed: u64,
}

/// Counts for one reservation.
#[derive(Default, Clone, Debug, PartialEq)]
pub(super) struct ReservationRow {
    pub(super) units: u64,
    /// Distinct copies per frame, summed over the frames.
    pub(super) copies: u64,
    pub(super) silences: [u64; SILENCES],
    pub(super) classes: [u64; CLASSES],
    pub(super) reasons: [u64; REASONS],
    pub(super) mixes: [u64; REASONS],
}

/// Counts for one host copy.
#[derive(Default, Clone)]
pub(super) struct CopyRow {
    pub(super) start: u64,
    pub(super) len: u64,
    pub(super) window: bool,
    pub(super) base: usize,
    pub(super) units: u64,
    pub(super) askings: u64,
    /// Distinct spans per frame, summed over the frames.
    pub(super) spans: u64,
    pub(super) asked: u64,
    pub(super) said: u64,
    pub(super) by_asker: [u64; ASKERS],
    pub(super) classes: [u64; CLASSES],
    /// The creation holding the copy's first byte, looked up the first time
    /// the copy was seen since the last report, and how many creations met
    /// the copy then.
    pub(super) creation: Option<Option<Desc>>,
    pub(super) creations: usize,
}

/// Indices of [`Tables::since_start`].
pub(super) const EVER_UNITS: usize = 0;
pub(super) const EVER_ASKING: usize = 1;
pub(super) const EVER_ASKINGS: usize = 2;
pub(super) const EVER_US: usize = 3;
pub(super) const EVER_BYTES: usize = 4;
pub(super) const EVER_FOR_NOTHING: usize = 5;

#[derive(Default)]
pub(super) struct Tables {
    pub(super) askers: HashMap<(usize, Who), AskerRow>,
    pub(super) reservations: HashMap<usize, ReservationRow>,
    pub(super) copies: HashMap<u64, CopyRow>,
    /// The frame the two sets below belong to: (copy, first, past) spans
    /// and (reservation, copy) pairs met in it.
    frame: u64,
    spans_seen: HashSet<(u64, usize, usize)>,
    copies_seen: HashSet<(usize, u64)>,
    /// Since the start: units, units that asked, askings, asking
    /// microseconds, bytes asked about, repeats that asked for nothing.
    pub(super) since_start: [u64; 6],
}

/// What a report takes: the rows by asker, by reservation and by copy, and
/// the totals since the start.
pub(super) type Taken = (
    HashMap<(usize, Who), AskerRow>,
    HashMap<usize, ReservationRow>,
    HashMap<u64, CopyRow>,
    [u64; 6],
);

/// The tables, made at the first unit.
pub(super) static TABLES: Mutex<Option<Tables>> = Mutex::new(None);

impl Tables {
    /// Books one unit of frame `frame` (the last presented).
    /// `creation(first, past)` gives the creation holding `first` and the
    /// number of creations meeting `[first, past)`; it is called, with the
    /// tables locked, the first time a copy is booked after a report.
    pub(super) fn enter(
        &mut self,
        frame: u64,
        unit: &Facts,
        creation: impl FnOnce(usize, usize) -> (Option<Desc>, usize),
    ) {
        if self.frame != frame {
            self.frame = frame;
            self.spans_seen.clear();
            self.copies_seen.clear();
        }
        let (lo, hi) = unit.span;
        let seen_before = !self.spans_seen.insert((unit.id, lo, hi));
        let first_in_frame = self.copies_seen.insert((unit.base, unit.id));
        let w = &unit.weighed;
        let did_ask = unit.askings > 0;

        let asker = self.askers.entry((unit.base, unit.who)).or_default();
        asker.units += 1;
        asker.asking_units += u64::from(did_ask);
        asker.askings += unit.askings;
        asker.ask_us += unit.ask_us;
        asker.span_bytes += hi.saturating_sub(lo) as u64;
        asker.declared += w.declared;
        asker.sizeless_units += u64::from(w.sizeless);
        for (sum, add) in asker.split.iter_mut().zip(w.split) {
            *sum += add;
        }
        if seen_before {
            asker.repeats += 1;
            if did_ask {
                asker.repeats_asking += 1;
                if unit.said == 0 {
                    asker.repeats_for_nothing += 1;
                    self.since_start[EVER_FOR_NOTHING] += 1;
                }
            }
        }
        asker.merged += u64::from(w.merged);
        asker.merged_mixed += u64::from(w.mixed);

        let reservation = self.reservations.entry(unit.base).or_default();
        reservation.units += 1;
        reservation.copies += u64::from(first_in_frame);
        if let Some(why) = unit.silence {
            reservation.silences[why] += 1;
        }
        for (sum, add) in reservation.classes.iter_mut().zip(w.classes) {
            *sum += add;
        }
        if let Some((one, holds)) = unit.reason {
            reservation.reasons[one] += 1;
            if one == MIXED {
                for (sum, held) in reservation.mixes.iter_mut().zip(holds) {
                    *sum += u64::from(held);
                }
            }
        }

        let (start, len, window) = unit.copy;
        let copy = self.copies.entry(unit.id).or_default();
        copy.start = start;
        copy.len = len;
        copy.window = window;
        copy.base = unit.base;
        if copy.creation.is_none() {
            let (holder, meeting) = creation(start as usize, (start + len) as usize);
            copy.creation = Some(holder);
            copy.creations = meeting;
        }
        for (sum, add) in copy.classes.iter_mut().zip(w.classes) {
            *sum += add;
        }
        copy.units += 1;
        copy.askings += unit.askings;
        copy.spans += u64::from(!seen_before);
        copy.asked += w.asked_bytes;
        copy.said += unit.said;
        copy.by_asker[unit.who as usize] += 1;

        let ever = &mut self.since_start;
        ever[EVER_UNITS] += 1;
        ever[EVER_ASKING] += u64::from(did_ask);
        ever[EVER_ASKINGS] += unit.askings;
        ever[EVER_US] += unit.ask_us;
        ever[EVER_BYTES] += w.asked_bytes;
    }

    /// Takes the per-report rows; the frame's sets and the totals since the
    /// start stay.
    pub(super) fn take_rows(&mut self) -> Taken {
        (
            std::mem::take(&mut self.askers),
            std::mem::take(&mut self.reservations),
            std::mem::take(&mut self.copies),
            self.since_start,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::askwhy::classes::{ELSEWHERE, UNWRITTEN};

    fn facts(id: u64, span: (usize, usize), askings: u64, said: u64) -> Facts {
        let mut classes = [0u64; CLASSES];
        classes[ELSEWHERE] = 0x30 * askings;
        classes[UNWRITTEN] = 0x10 * askings;
        Facts {
            who: Who::TableCbv,
            base: 0x2000_0000,
            id,
            span,
            copy: (0x2000_1000, 0x1000, false),
            askings,
            ask_us: 7 * askings,
            said,
            silence: (askings == 0).then_some(3),
            reason: (askings > 0).then_some((MIXED, [false, true, false, false, false, true])),
            weighed: Weighed {
                split: [0x40 * askings, 0, 0, 0],
                classes,
                asked_bytes: 0x40 * askings,
                declared: 0x100,
                sizeless: false,
                merged: true,
                mixed: false,
            },
        }
    }

    #[test]
    fn repeats_and_new_copies_per_frame() {
        let mut t = Tables::default();
        let mut lookups = 0;
        let mut look = |a: usize, b: usize| {
            lookups += 1;
            assert_eq!((a, b), (0x2000_1000, 0x2000_2000));
            (None, 2)
        };
        t.enter(5, &facts(1, (0x2000_1000, 0x2000_1100), 1, 0), &mut look);
        // Same span in the same frame: a repeat that asked for nothing.
        t.enter(5, &facts(1, (0x2000_1000, 0x2000_1100), 2, 0), &mut look);
        // Same span, said something: a repeat that asked.
        t.enter(5, &facts(1, (0x2000_1000, 0x2000_1100), 1, 64), &mut look);
        // Same span, asked nothing: a repeat only.
        t.enter(5, &facts(1, (0x2000_1000, 0x2000_1100), 0, 0), &mut look);
        // The next frame: not a repeat, a new copy again.
        t.enter(6, &facts(1, (0x2000_1000, 0x2000_1100), 1, 0), &mut look);
        assert_eq!(lookups, 1);

        let row = &t.askers[&(0x2000_0000, Who::TableCbv)];
        assert_eq!(row.units, 5);
        assert_eq!(row.asking_units, 4);
        assert_eq!(row.askings, 5);
        assert_eq!(row.ask_us, 35);
        assert_eq!(row.span_bytes, 5 * 0x100);
        assert_eq!(row.declared, 5 * 0x100);
        assert_eq!(
            (row.repeats, row.repeats_asking, row.repeats_for_nothing),
            (3, 2, 1)
        );
        assert_eq!((row.merged, row.merged_mixed), (5, 0));
        assert_eq!(row.split, [5 * 0x40, 0, 0, 0]);

        let res = &t.reservations[&0x2000_0000];
        assert_eq!((res.units, res.copies), (5, 2));
        assert_eq!(res.silences[3], 1);
        assert_eq!(res.reasons[MIXED], 4);
        assert_eq!(res.mixes, [0, 4, 0, 0, 0, 4]);
        assert_eq!(res.classes[ELSEWHERE], 5 * 0x30);

        let copy = &t.copies[&1];
        assert_eq!(
            (copy.start, copy.len, copy.window, copy.base),
            (0x2000_1000, 0x1000, false, 0x2000_0000)
        );
        assert_eq!((copy.units, copy.askings, copy.spans), (5, 5, 2));
        assert_eq!((copy.asked, copy.said), (5 * 0x40, 64));
        assert_eq!(copy.by_asker[Who::TableCbv as usize], 5);
        assert!(copy.creation == Some(None) && copy.creations == 2);

        assert_eq!(t.since_start, [5, 4, 5, 35, 5 * 0x40, 1]);
    }

    #[test]
    fn taking_rows_keeps_the_frame_sets_and_totals() {
        let mut t = Tables::default();
        t.enter(9, &facts(4, (0x2000_1000, 0x2000_1100), 1, 0), |_, _| {
            (None, 0)
        });
        let (askers, reservations, copies, ever) = t.take_rows();
        assert_eq!((askers.len(), reservations.len(), copies.len()), (1, 1, 1));
        assert_eq!(ever[EVER_UNITS], 1);
        // Same frame after the report: still a repeat, not a new copy; the
        // creation is looked up again for the new rows.
        let mut looked = false;
        t.enter(9, &facts(4, (0x2000_1000, 0x2000_1100), 1, 0), |_, _| {
            looked = true;
            (None, 0)
        });
        assert!(looked);
        let row = &t.askers[&(0x2000_0000, Who::TableCbv)];
        assert_eq!(row.repeats_for_nothing, 1);
        assert_eq!(t.reservations[&0x2000_0000].copies, 0);
        assert_eq!(t.since_start[EVER_UNITS], 2);
        assert_eq!(t.since_start[EVER_FOR_NOTHING], 1);
    }
}
