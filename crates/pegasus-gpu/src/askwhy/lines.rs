//! The report: one summary line, then the rows by (reservation, asker), by
//! reservation, by host copy and by the kind of creation at a copy's start.
//! Every figure is per frame unless it says "since start".

use std::collections::{BTreeMap, HashMap};

use super::classes::{
    CLASS_NAMES, CLASSES, MIX_NAMES, MIXED, PRINT_ORDER, REASON_NAMES, SILENCE_NAMES,
};
use super::tables::{
    ASKERS, AskerRow, CopyRow, EVER_ASKING, EVER_ASKINGS, EVER_BYTES, EVER_FOR_NOTHING, EVER_UNITS,
    EVER_US, ReservationRow, TABLES,
};
use super::unit::on;
use super::{ORIGIN_NAMES, Who};
use crate::bufobj::seen::{Desc, Kind as CreationKind};

/// Megabytes a frame.
fn megabytes(byte_count: u64, frame_count: f64) -> f64 {
    (byte_count as f64 / 1e6) / frame_count
}

/// The asker that asked most and its count; of equal counts the last.
pub(super) fn top_asker(counts: &[u64; ASKERS]) -> (usize, u64) {
    let mut winner = (0, 0);
    for (index, &count) in counts.iter().enumerate() {
        if index == 0 || count >= winner.1 {
            winner = (index, count);
        }
    }
    winner
}

/// `count` as a percentage of `of`, 0 for none.
fn share(count: u64, of: u64) -> f64 {
    if of == 0 {
        0.0
    } else {
        count as f64 * 100.0 / of as f64
    }
}

/// `name value` for every non-zero value, or "none".
fn named_list(names: &[&str], values: &[u64], value: impl Fn(u64) -> String) -> String {
    let shown: Vec<String> = names
        .iter()
        .zip(values)
        .filter(|(_, count)| **count != 0)
        .map(|(name, count)| format!("{name} {}", value(*count)))
        .collect();
    match shown.len() {
        0 => String::from("none"),
        _ => shown.join(", "),
    }
}

/// Counts a frame, one decimal.
fn per_frame_list(names: &[&str], values: &[u64], frames: f64) -> String {
    named_list(names, values, |n| format!("{:.1}", n as f64 / frames))
}

/// Bytes by class in MB a frame, three decimals.
fn class_list(values: &[u64; CLASSES], frames: f64) -> String {
    named_list(&CLASS_NAMES, values, |n| {
        format!("{:.3}", megabytes(n, frames))
    })
}

pub(super) fn summary_line(
    askers: &HashMap<(usize, Who), AskerRow>,
    reservations: &HashMap<usize, ReservationRow>,
    ever: &[u64; 6],
    frames: f64,
) -> String {
    let total = |field: fn(&AskerRow) -> u64| askers.values().map(field).sum::<u64>();
    let units: u64 = reservations.values().map(|r| r.units).sum();
    let distinct: u64 = reservations.values().map(|r| r.copies).sum();
    let each = if distinct == 0 {
        0.0
    } else {
        units as f64 / distinct as f64
    };
    let per_frame = |count: u64| count as f64 / frames;
    format!(
        "  ask-why per frame: {:.0} units on {:.0} distinct host copies ({:.1} units each); {:.0} units asked the \
         write watch {:.0} times in {:.1} ms about {:.1} MB; {:.0} units repeated a (copy, span) pair of the same \
         frame, {:.0} of them asked and {:.0} of those learnt of no write; since start: {} units, {} asking, {} \
         askings, {:.0} ms, {:.0} MB asked about, {} repeats that learnt of no write",
        per_frame(units),
        per_frame(distinct),
        each,
        per_frame(total(|r| r.asking_units)),
        per_frame(total(|r| r.askings)),
        total(|r| r.ask_us) as f64 / 1e3 / frames,
        megabytes(total(|r| r.split.iter().sum()), frames),
        per_frame(total(|r| r.repeats)),
        per_frame(total(|r| r.repeats_asking)),
        per_frame(total(|r| r.repeats_for_nothing)),
        ever[EVER_UNITS],
        ever[EVER_ASKING],
        ever[EVER_ASKINGS],
        ever[EVER_US] as f64 / 1e3,
        ever[EVER_BYTES] as f64 / 1e6,
        ever[EVER_FOR_NOTHING],
    )
}

pub(super) fn asker_line(region: &str, who: Who, row: &AskerRow, frames: f64) -> String {
    let per_frame = |count: u64| count as f64 / frames;
    format!(
        "  ask-why {region} | {}: {:.1} units, {:.1} asking ({:.1} askings, {:.2} ms); spans {:.2} MB, declared \
         {:.2} MB, {:.1} units with a sizeless member; asked MB: inside declared {:.2}, past declared in a member \
         {:.2}, between members {:.2}, size unknown {:.2}; repeats {:.1} (asking {:.1}, learnt nothing {:.1}); \
         merged {:.1} (with another asker {:.1})",
        ORIGIN_NAMES[who as usize],
        per_frame(row.units),
        per_frame(row.asking_units),
        per_frame(row.askings),
        row.ask_us as f64 / 1e3 / frames,
        megabytes(row.span_bytes, frames),
        megabytes(row.declared, frames),
        per_frame(row.sizeless_units),
        megabytes(row.split[0], frames),
        megabytes(row.split[2], frames),
        megabytes(row.split[3], frames),
        megabytes(row.split[1], frames),
        per_frame(row.repeats),
        per_frame(row.repeats_asking),
        per_frame(row.repeats_for_nothing),
        per_frame(row.merged),
        per_frame(row.merged_mixed),
    )
}

/// The reservation's line, and its line of bytes by class when it has any.
pub(super) fn reservation_lines(
    region: &str,
    row: &ReservationRow,
    frames: f64,
) -> (String, Option<String>) {
    let mix = if row.reasons[MIXED] > 0 {
        format!(
            " (mixed units hold: {})",
            per_frame_list(&MIX_NAMES, &row.mixes, frames)
        )
    } else {
        String::new()
    };
    let first = format!(
        "  ask-why {region}: {:.1} units on {:.1} distinct copies per frame; no asking because: {}; single reason \
         of the asking units: {}{mix}",
        row.units as f64 / frames,
        row.copies as f64 / frames,
        per_frame_list(&SILENCE_NAMES, &row.silences, frames),
        per_frame_list(&REASON_NAMES, &row.reasons, frames),
    );
    let second = row.classes.iter().any(|&n| n > 0).then(|| {
        let values: Vec<String> = PRINT_ORDER
            .iter()
            .map(|&class| {
                format!(
                    "{} {:.2}",
                    CLASS_NAMES[class],
                    megabytes(row.classes[class], frames)
                )
            })
            .collect();
        format!(
            "  ask-why {region}: MB asked about per event class: {}",
            values.join(", ")
        )
    });
    (first, second)
}

/// What the report says of a buffer object at a creation's place:
/// `None` no object of its size, `Some(None)` one in its class,
/// `Some(Some(why))` one that left it.
pub(super) type ObjectState = Option<Option<&'static str>>;

/// What the write-combined registry holds at a creation's place: initial
/// data, write locks, and for a buffer the card owns, its uploads at
/// unlock.
pub(super) type RegistryState = Option<(bool, u64, Option<u64>)>;

/// The text after a copy's class list about the creation at its start.
pub(super) fn creation_text(holder: Option<(String, ObjectState, RegistryState)>) -> String {
    let Some((described, object, registry)) = holder else {
        return String::from("; no creation seen at its start");
    };
    let object = match object {
        None => String::default(),
        Some(None) => String::from("; buffer object in class"),
        Some(Some(why)) => format!("; buffer object out of class ({why})"),
    };
    let registry = match registry {
        None => String::default(),
        Some((seeded, locks, card)) => format!(
            "; WC registry: creation data {}, {locks} write locks{}",
            if seeded { "yes" } else { "no" },
            card.map_or_else(String::new, |uploads| format!(
                ", card-owned with {uploads} unlock uploads"
            )),
        ),
    };
    format!("; creation at its start: {described}{object}{registry}")
}

pub(super) fn copy_line(
    id: u64,
    copy: &CopyRow,
    region: &str,
    creation: &str,
    frames: f64,
) -> String {
    let (top, count) = top_asker(&copy.by_asker);
    let per_frame = |count: u64| count as f64 / frames;
    format!(
        "  ask-why copy {id} {:#x}+{:#x} ({}, {region}): per frame {:.1} units, {:.1} askings, {:.1} distinct \
         spans, {:.2} MB asked about, {:.3} MB reported written; top asker {} ({:.0}%); MB by class: {}{creation}; \
         {} creations overlap the copy",
        copy.start,
        copy.len,
        if copy.window {
            "window over loose memory"
        } else {
            "buffer"
        },
        per_frame(copy.units),
        per_frame(copy.askings),
        per_frame(copy.spans),
        megabytes(copy.asked, frames),
        megabytes(copy.said, frames),
        ORIGIN_NAMES[top],
        share(count, copy.units),
        class_list(&copy.classes, frames),
        copy.creations,
    )
}

/// The asking copies of one reservation whose start lies in creations of
/// one kind.
#[derive(Default)]
pub(super) struct Group {
    copy_count: u64,
    unit_count: u64,
    asking_count: u64,
    asked: u64,
    said_bytes: u64,
    classes: [u64; CLASSES],
    by_asker: [u64; ASKERS],
    /// The shortest and longest copy.
    lengths: Option<(u64, u64)>,
    /// Copies that reach past the creation at their start.
    reaching_out: u64,
    objects_in_class: u64,
    objects_left: BTreeMap<&'static str, u64>,
}

impl Group {
    /// Adds a copy, with the creation at its start (place and size) and
    /// what [`ObjectState`] says of the object there.
    pub(super) fn add(
        &mut self,
        copy: &CopyRow,
        holder: Option<(usize, usize)>,
        object_state: ObjectState,
    ) {
        self.copy_count += 1;
        self.unit_count += copy.units;
        self.asking_count += copy.askings;
        self.asked += copy.asked;
        self.said_bytes += copy.said;
        for (sum, add) in self.classes.iter_mut().zip(copy.classes) {
            *sum += add;
        }
        for (sum, add) in self.by_asker.iter_mut().zip(copy.by_asker) {
            *sum += add;
        }
        self.lengths = Some(match self.lengths {
            None => (copy.len, copy.len),
            Some((low, high)) => (low.min(copy.len), high.max(copy.len)),
        });
        if let Some((base, bytes)) = holder {
            let reaches_out =
                copy.start < base as u64 || copy.start + copy.len > (base + bytes) as u64;
            self.reaching_out += u64::from(reaches_out);
            match object_state {
                None => {}
                Some(None) => self.objects_in_class += 1,
                Some(Some(why)) => *self.objects_left.entry(why).or_default() += 1,
            }
        }
    }

    pub(super) fn line(&self, region: &str, kind: Option<&CreationKind>, frames: f64) -> String {
        let (top, count) = top_asker(&self.by_asker);
        let per_frame = |count: u64| count as f64 / frames;
        let lengths = match self.lengths {
            Some((low, high)) if low != high => format!("{low} to {high} B"),
            Some((only, _)) => format!("{only} B"),
            None => String::from("0 B"),
        };
        let creation = match kind {
            Some(kind) => format!("creation at their start: {}", Desc::kind_words(kind)),
            None => String::from("no creation seen at their start"),
        };
        let left_total: u64 = self.objects_left.values().sum();
        let objects = if self.objects_in_class + left_total == 0 {
            String::new()
        } else {
            let mut parts = vec![format!("{} in class", self.objects_in_class)];
            parts.extend(
                self.objects_left
                    .iter()
                    .map(|(why, n)| format!("{n} out of class ({why})")),
            );
            format!("; buffer objects: {}", parts.join(", "))
        };
        format!(
            "  ask-why by creation in {region}: {} asking copies of {lengths}, per frame {:.1} units, {:.1} askings, \
             {:.2} MB asked about, {:.3} MB reported written; top asker {} ({:.0}%); MB by class: {}; \
             {creation}{objects} ({} copies reach past the creation)",
            self.copy_count,
            per_frame(self.unit_count),
            per_frame(self.asking_count),
            megabytes(self.asked, frames),
            megabytes(self.said_bytes, frames),
            ORIGIN_NAMES[top],
            share(count, self.unit_count),
            class_list(&self.classes, frames),
            self.reaching_out,
        )
    }
}

/// Whether a buffer object of exactly the creation's place and size exists,
/// and whether it left its class (and why).
fn object_at(holder: &Desc) -> ObjectState {
    crate::bufobj::at(holder.base)
        .filter(|object| object.bytes == holder.bytes)
        .map(|object| object.demotion_words())
}

/// The report, logged at debug level with the frame lines
/// (`crate::copystat`), over `frames` frames.
pub(crate) fn report(frame_count: f64) {
    let frames = frame_count;
    if !on() {
        return;
    }
    let (askers, reservations, copies, ever) = {
        let mut guard = TABLES
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.get_or_insert_with(Default::default).take_rows()
    };
    tracing::debug!("{}", summary_line(&askers, &reservations, &ever, frames));
    if !crate::wcheap::seen_any() {
        tracing::debug!(
            "  ask-why: the write-combined heap's creation hook never fired (it may not be installed in this \
             build), so its bytes count as outside every registered buffer"
        );
    }
    let mut region_names: HashMap<usize, String> = HashMap::new();
    let mut region = |base: usize| -> String {
        region_names
            .entry(base)
            .or_insert_with(|| crate::regions::describe(base))
            .clone()
    };

    let mut askers: Vec<((usize, Who), AskerRow)> = askers.into_iter().collect();
    askers.sort_by(|(_, a), (_, b)| b.ask_us.cmp(&a.ask_us).then(b.units.cmp(&a.units)));
    for ((base, who), row) in &askers {
        tracing::debug!("{}", asker_line(&region(*base), *who, row, frames));
    }

    let mut reservations: Vec<(usize, ReservationRow)> = reservations.into_iter().collect();
    reservations.sort_by(|(_, a), (_, b)| b.units.cmp(&a.units));
    for (base, row) in &reservations {
        let (first, classes) = reservation_lines(&region(*base), row, frames);
        tracing::debug!("{first}");
        if let Some(classes) = classes {
            tracing::debug!("{classes}");
        }
    }

    let mut asking: Vec<(u64, CopyRow)> =
        copies.into_iter().filter(|(_, c)| c.askings > 0).collect();
    asking.sort_by(|(_, a), (_, b)| b.asked.cmp(&a.asked).then(b.askings.cmp(&a.askings)));
    let listed = asking
        .iter()
        .filter(|(_, c)| megabytes(c.asked, frames) >= 0.1)
        .count();
    tracing::debug!(
        "  ask-why copies: {} host copies asked; listed below: the {listed} asking about 0.1 MB or more per \
         frame, then all asking copies grouped by the creation at their start",
        asking.len()
    );
    {
        // The registry stays locked while the listed copies are written.
        let book = crate::wcheap::registry();
        for (id, copy) in asking.iter().take(listed) {
            let start = copy.start as usize;
            let holder = copy.creation.flatten().map(|holder| {
                let registry = crate::wcheap::meeting(&book, start, start + 1)
                    .next()
                    .filter(|(at, _)| *at == holder.base)
                    .map(|(_, entry)| {
                        (
                            entry.had_initial_data,
                            entry.write_lock_count,
                            entry.gpu_owned.then_some(entry.close_uploads_sent),
                        )
                    });
                (holder.describe(), object_at(&holder), registry)
            });
            let creation = creation_text(holder);
            tracing::debug!(
                "{}",
                copy_line(*id, copy, &region(copy.base), &creation, frames)
            );
        }
    }

    let mut by_kind: HashMap<(usize, Option<CreationKind>), Group> = HashMap::new();
    for (_, copy) in &asking {
        let holder = copy.creation.flatten();
        let group = by_kind
            .entry((copy.base, holder.map(|h| h.creation_kind())))
            .or_insert_with(Group::default);
        group.add(
            copy,
            holder.map(|h| (h.base, h.bytes)),
            holder.as_ref().and_then(object_at),
        );
    }
    let mut groups: Vec<((usize, Option<CreationKind>), Group)> = by_kind.into_iter().collect();
    groups.sort_by(|(_, a), (_, b)| {
        b.asking_count
            .cmp(&a.asking_count)
            .then(b.asked.cmp(&a.asked))
    });
    for ((base, kind), group) in &groups {
        tracing::debug!("{}", group.line(&region(*base), kind.as_ref(), frames));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_asker_takes_the_last_of_equal_counts() {
        let mut counts = [0u64; ASKERS];
        assert_eq!(top_asker(&counts), (16, 0));
        counts[3] = 5;
        counts[7] = 5;
        counts[2] = 4;
        assert_eq!(top_asker(&counts), (7, 5));
        counts[1] = 9;
        assert_eq!(top_asker(&counts), (1, 9));
    }

    #[test]
    fn summary_line_fields_and_precision() {
        let mut askers = HashMap::new();
        askers.insert(
            (0x1800, Who::Vertex),
            AskerRow {
                units: 10,
                asking_units: 3,
                askings: 5,
                ask_us: 1500,
                split: [1_000_000, 500_000, 250_000, 250_000],
                repeats: 4,
                repeats_asking: 2,
                repeats_for_nothing: 1,
                ..AskerRow::default()
            },
        );
        let mut reservations = HashMap::new();
        reservations.insert(
            0x1800,
            ReservationRow {
                units: 10,
                copies: 4,
                ..ReservationRow::default()
            },
        );
        let ever = [100, 30, 50, 12_345, 7_600_000, 9];
        let line = summary_line(&askers, &reservations, &ever, 2.0);
        assert_eq!(
            line,
            "  ask-why per frame: 5 units on 2 distinct host copies (2.5 units each); 2 units asked the write watch \
             2 times in 0.8 ms about 1.0 MB; 2 units repeated a (copy, span) pair of the same frame, 1 of them asked \
             and 0 of those learnt of no write; since start: 100 units, 30 asking, 50 askings, 12 ms, 8 MB asked \
             about, 9 repeats that learnt of no write"
        );
        let empty = summary_line(&HashMap::new(), &HashMap::new(), &[0; 6], 1.0);
        assert!(empty.contains("(0.0 units each)"), "{empty}");
    }

    #[test]
    fn asker_line_fields_in_order() {
        let row = AskerRow {
            units: 20,
            asking_units: 10,
            askings: 30,
            ask_us: 4000,
            span_bytes: 8_000_000,
            declared: 6_000_000,
            sizeless_units: 2,
            split: [1_000_000, 2_000_000, 3_000_000, 4_000_000],
            repeats: 6,
            repeats_asking: 4,
            repeats_for_nothing: 2,
            merged: 8,
            merged_mixed: 1,
        };
        assert_eq!(
            asker_line("heap A", Who::RootCbv, &row, 4.0),
            "  ask-why heap A | root-cbv: 5.0 units, 2.5 asking (7.5 askings, 1.00 ms); spans 2.00 MB, declared \
             1.50 MB, 0.5 units with a sizeless member; asked MB: inside declared 0.25, past declared in a member \
             0.75, between members 1.00, size unknown 0.50; repeats 1.5 (asking 1.0, learnt nothing 0.5); merged \
             2.0 (with another asker 0.2)"
        );
    }

    #[test]
    fn reservation_lines_list_causes_and_classes() {
        let mut row = ReservationRow {
            units: 4,
            copies: 2,
            ..ReservationRow::default()
        };
        let (first, second) = reservation_lines("R", &row, 2.0);
        assert_eq!(
            first,
            "  ask-why R: 2.0 units on 1.0 distinct copies per frame; no asking because: none; single reason of the \
             asking units: none"
        );
        assert!(second.is_none());
        row.silences[0] = 2;
        row.silences[3] = 1;
        row.reasons[1] = 2;
        row.reasons[MIXED] = 2;
        row.mixes = [2, 0, 0, 0, 1, 2];
        for (class, value) in row.classes.iter_mut().enumerate() {
            *value = (class as u64 + 1) * 10_000;
        }
        let (first, second) = reservation_lines("R", &row, 2.0);
        assert_eq!(
            first,
            "  ask-why R: 2.0 units on 1.0 distinct copies per frame; no asking because: card-owned copy 1.0, \
             unwatched memory (copied in full) 0.5; single reason of the asking units: all in buffers the CPU never \
             wrote 1.0, mixed causes 1.0 (mixed units hold: past declared 1.0, open write lock 0.5, rest 1.0)"
        );
        let second = second.unwrap();
        // Seventeen values, in the print order: class 9 (elsewhere) last.
        let values: Vec<&str> = second
            .split(", ")
            .map(|part| part.rsplit(' ').next().unwrap())
            .collect();
        assert_eq!(values.len(), CLASSES);
        let expected: Vec<String> = PRINT_ORDER
            .iter()
            .map(|&c| format!("{:.2}", (c as f64 + 1.0) * 10_000.0 / 1e6 / 2.0))
            .collect();
        assert_eq!(values, expected);
        assert!(
            second.ends_with("outside the WC heap and coherent memory 0.05"),
            "{second}"
        );
    }

    #[test]
    fn creation_text_forms() {
        assert_eq!(creation_text(None), "; no creation seen at its start");
        assert_eq!(
            creation_text(Some((String::from("D"), None, None))),
            "; creation at its start: D"
        );
        assert_eq!(
            creation_text(Some((String::from("D"), Some(None), Some((true, 3, None))))),
            "; creation at its start: D; buffer object in class; WC registry: creation data yes, 3 write locks"
        );
        assert_eq!(
            creation_text(Some((
                String::from("D"),
                Some(Some("why")),
                Some((false, 0, Some(4)))
            ))),
            "; creation at its start: D; buffer object out of class (why); WC registry: creation data no, 0 write \
             locks, card-owned with 4 unlock uploads"
        );
    }

    fn copy(len: u64, start: u64, units: u64, who: Who) -> CopyRow {
        let mut by_asker = [0u64; ASKERS];
        by_asker[who as usize] = units;
        let mut classes = [0u64; CLASSES];
        classes[9] = 150_000;
        CopyRow {
            start,
            len,
            window: false,
            base: 0x10,
            units,
            askings: 2 * units,
            spans: units,
            asked: 300_000,
            said: 2_000,
            by_asker,
            classes,
            creation: Some(None),
            creations: 3,
        }
    }

    #[test]
    fn copy_line_fields_in_order() {
        let mut c = copy(0x2000, 0x7000_0000, 4, Who::Index);
        c.by_asker[Who::Vertex as usize] = 1;
        c.window = true;
        assert_eq!(
            copy_line(12, &c, "R", "; no creation seen at its start", 2.0),
            "  ask-why copy 12 0x70000000+0x2000 (window over loose memory, R): per frame 2.0 units, 4.0 askings, \
             2.0 distinct spans, 0.15 MB asked about, 0.001 MB reported written; top asker index-buf (100%); MB by \
             class: outside the WC heap and coherent memory 0.075; no creation seen at its start; 3 creations \
             overlap the copy"
        );
    }

    #[test]
    fn groups_sum_copies_and_say_their_spread() {
        let mut g = Group::default();
        g.add(
            &copy(0x100, 0x1000, 2, Who::Fill),
            Some((0x1000, 0x100)),
            Some(None),
        );
        g.add(
            &copy(0x300, 0x2000, 1, Who::Fill),
            Some((0x2000, 0x100)),
            Some(Some("lock")),
        );
        g.add(
            &copy(0x200, 0x3000, 1, Who::CopyDest),
            Some((0x2f00, 0x400)),
            None,
        );
        assert_eq!(
            g.line("R", None, 1.0),
            "  ask-why by creation in R: 3 asking copies of 256 to 768 B, per frame 4.0 units, 8.0 askings, 0.90 MB \
             asked about, 0.006 MB reported written; top asker fill-or-upload (75%); MB by class: outside the WC \
             heap and coherent memory 0.450; no creation seen at their start; buffer objects: 1 in class, 1 out of \
             class (lock) (1 copies reach past the creation)"
        );
        let mut single = Group::default();
        single.add(&copy(0x40, 0x1000, 1, Who::Fill), None, None);
        let line = single.line("R", None, 1.0);
        assert!(line.contains("1 asking copies of 64 B,"), "{line}");
        assert!(
            line.contains("no creation seen at their start (0 copies"),
            "{line}"
        );
    }
}
