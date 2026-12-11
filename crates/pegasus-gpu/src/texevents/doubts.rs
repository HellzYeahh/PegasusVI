//! Diagnostics: doubts about registry entries, followed until a later event
//! or a release settles them, and the round-robin check that hashes entry
//! bytes again to find changes with no event.
//!
//! Lock order: the registry, then the doubts.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::registry::{Placements, with_placements};
use super::shape::{LevelShape, hash_pieces, level_pieces};
use super::tally::*;
use super::upload::{Reader, with_runs};

/// Kinds of doubt about an entry: bytes that changed after the event (the
/// check); an event named memory it holds; one of our writes landed in it;
/// its shown levels were not all there at its read.
pub(super) const CHANGED: usize = 0;
pub(super) const OVERLAP: usize = 1;
pub(super) const OWN_WRITE: usize = 2;
pub(super) const NOT_THERE: usize = 3;
const KINDS: usize = 4;

/// Frames a doubt is followed before it counts as standing: no later event
/// at the entry's address (or for an overlap, at either side's).
const PATIENCE: u64 = 120;

/// Most doubts open at one time.
const MOST_OPEN: usize = 1 << 16;

/// Per kind, since the start: found, settled by a later event, settled by a
/// release, standing after [`PATIENCE`] frames, not followed (over the
/// bound), the longest a settled one took, and their frames summed.
mod outcome {
    pub(super) const FOUND: usize = 0;
    pub(super) const SUPERSEDED: usize = 1;
    pub(super) const RELEASED: usize = 2;
    pub(super) const STANDING: usize = 3;
    pub(super) const UNFOLLOWED: usize = 4;
    pub(super) const LONGEST: usize = 5;
    pub(super) const FRAMES: usize = 6;
    pub(super) const ALL: usize = 7;
}
use outcome::*;

static OUTCOMES: [[AtomicU64; ALL]; KINDS] = [const { [const { AtomicU64::new(0) }; ALL] }; KINDS];

/// An entry identified by its start and the number of its event.
type Mark = (u64, u64);

struct Suspect {
    kind: usize,
    entry: Mark,
    /// For an overlap, the other entry.
    other: Option<Mark>,
    found_in: u64,
    remark: String,
}

#[derive(Default)]
struct Ledger {
    open: Vec<Suspect>,
    /// Open doubts and standing ones: each is followed once.
    known: HashSet<(usize, Mark, Option<Mark>)>,
}

static LEDGER: Mutex<Option<Ledger>> = Mutex::new(None);

/// Follows a doubt of `kind` about `entry` (and `other`) found in frame
/// `found_in`. Called with the registry's lock held.
pub(super) fn follow(kind: usize, entry: Mark, other: Option<Mark>, found_in: u64, noted: String) {
    let mut guard = LEDGER.lock().unwrap_or_else(|e| e.into_inner());
    let ledger = guard.get_or_insert_default();
    let key = (kind, entry, other);
    if !ledger.known.insert(key) {
        return;
    }
    OUTCOMES[kind][FOUND].fetch_add(1, Relaxed);
    if ledger.open.len() >= MOST_OPEN {
        ledger.known.remove(&key);
        OUTCOMES[kind][UNFOLLOWED].fetch_add(1, Relaxed);
        return;
    }
    ledger.open.push(Suspect {
        kind,
        entry,
        other,
        found_in,
        remark: noted,
    });
}

/// How an entry stands against a doubt about event `serial`: still that
/// event's (`None`), superseded by a later event at its address (`true`),
/// or gone (`false`).
fn standing(r: &Placements, (at, serial): Mark) -> Option<bool> {
    r.entries
        .get(&at)
        .map_or(Some(false), |now| (now.serial != serial).then_some(true))
}

/// An entry as a log line names it.
fn described(r: &Placements, at: u64, frame: u64) -> String {
    const EVENT_KINDS: [&str; 4] = [
        "a new address",
        "the same address at other levels",
        "another texture at the address",
        "the same texture again",
    ];
    let Some(entry) = r.entries.get(&at) else {
        return format!("{at:#x} (no entry)");
    };
    format!(
        "{at:#x}+{:#x} (reads {:#x}) from level {} of {}, placed by {} {} frames ago (return chain {}), description \
         {:x?}",
        entry.shape.shown_bytes(),
        entry.shape.read_span(),
        entry.first,
        entry.shape.layout().desc.mips,
        EVENT_KINDS[entry.kind],
        frame.saturating_sub(entry.frame),
        crate::writers::chain_text(&entry.chain),
        entry.key,
    )
}

/// The levels an entry shows were not all there at its read (`absent`
/// bytes, read as zeros): counted, and followed until a later event or the
/// entry's release, so the report says how long the zeros showed. Called
/// while the registry's lock is held.
pub(super) fn not_there(
    r: &Placements,
    entry: Mark,
    levels: &LevelShape,
    absent: u64,
    at_drain: bool,
    frame: u64,
) {
    if absent == 0 {
        return;
    }
    add(PARTIAL_READS, 1);
    add(PARTIAL_BYTES, absent);
    let shown: u64 = levels.pieces().iter().map(|&(_, len)| len).sum();
    let reader = if at_drain {
        "the drain's"
    } else {
        "the event's"
    };
    let noted =
        format!("{absent:#x} of the {shown:#x} bytes of its shown levels absent at {reader} read");
    static TOLD: AtomicU64 = AtomicU64::new(0);
    if TOLD.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            texture = %described(r, entry.0, frame),
            noted = %noted,
            "texture events: an entry's shown levels were not all there at its read (zeros shown until a later \
             event or its release; followed)"
        );
    }
    follow(NOT_THERE, entry, None, frame, noted);
}

/// The first title level of `levels` from which every level's bytes at `at`
/// are there now (by 64 KiB block, `crate::texture::mapped_bytes`), the
/// levels from `l` on being the pieces [`level_pieces`] gives for `l`.
/// Where the layout's slices are not the title's: all or nothing.
/// `crate::texlevels::NONE_THERE` when even the smallest level is absent.
pub(super) fn complete_from(at: u64, levels: &LevelShape) -> u32 {
    use crate::texlevels::NONE_THERE as NOTHING_COMPLETE;
    let present = |pieces: &[(u64, u64)]| {
        pieces.iter().all(|&(offset, len)| {
            crate::texture::mapped_bytes((at + offset) as *const u8, len as usize) >= len
        })
    };
    let first = levels.first_read();
    let end = levels.layout().desc.mips.max(first + 1);
    (first..end)
        .find(|&level| match level_pieces(levels.layout(), level) {
            Some(pieces) => present(&pieces),
            None => level == first && present(levels.pieces()),
        })
        .unwrap_or(NOTHING_COMPLETE)
}

/// The check's share of a frame: up to `PER_FRAME` bytes of entries hashed
/// again, round robin, each against its hash at upload. A change is
/// followed: a later event settles it (a creation view written before its
/// bytes, superseded by the swap-in's view); one with none is a class of
/// writes with no event.
pub(super) fn check(frame: u64) {
    const PER_FRAME: usize = 64 << 20;
    let _zone = pegasus_tracy::zone!("texture events: hashes checked again");
    if !super::hash_checks_on() {
        return;
    }
    let due: Vec<(u64, Arc<LevelShape>, blake3::Hash, u64)> = with_placements(|r| {
        let mut picked = Vec::new();
        let mut budget_used = 0;
        let mut reached = None;
        let from = r.cursor;
        for (&at, entry) in r.entries.range(from..).chain(r.entries.range(..from)) {
            if budget_used >= PER_FRAME {
                break;
            }
            reached = Some(at);
            if let Some(at_upload) = entry.hash {
                budget_used += entry.shape.read_span();
                picked.push((at, entry.shape.clone(), at_upload, entry.serial));
            }
        }
        r.cursor = reached.map_or(0, |at| at + 1);
        picked
    });
    let began = std::time::Instant::now();
    for (at, levels, then, serial) in due {
        let pieces = levels.pieces();
        let (now, _) = with_runs(at, levels.read_span(), pieces, Reader::HashCheck, |bytes| {
            hash_pieces(bytes, pieces)
        });
        add(CHECK_HASHED, pieces.iter().map(|&(_, len)| len).sum());
        if now == then {
            continue;
        }
        with_placements(|reg| {
            let Some(entry) = reg.entries.get_mut(&at).filter(|x| x.serial == serial) else {
                return;
            };
            entry.hash = Some(now);
            let noted = format!(
                "changed {} frames after its event",
                frame.saturating_sub(entry.frame)
            );
            follow(CHANGED, (at, serial), None, frame, noted);
        });
    }
    add(CHECK_MICROS, began.elapsed().as_micros() as u64);
}

/// Settles the doubts a later event or a release answered, and logs the
/// first that stood for [`PATIENCE`] frames.
pub(super) fn settle(frame: u64) {
    const MOST_LOGGED: u64 = 32;
    static LOGGED: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
    let _zone = pegasus_tracy::zone!("texture events: doubts settled");
    let pending = {
        let mut guard = LEDGER.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_mut() {
            Some(ledger) if !ledger.open.is_empty() => std::mem::take(&mut ledger.open),
            _ => return,
        }
    };
    with_placements(|reg| {
        let r = &*reg;
        let mut still_open = Vec::with_capacity(pending.len());
        let mut answered = Vec::new();
        for suspect in pending {
            let verdict = match suspect.other {
                // An overlap holds while both entries exist and their
                // ranges meet, whatever events came (the same view written
                // again leaves it as it was).
                Some(other) if suspect.kind == OVERLAP => {
                    let range = |at: u64| {
                        r.entries
                            .get(&at)
                            .map(|e| (at, at + e.shape.shown_bytes().max(1)))
                    };
                    let both = range(suspect.entry.0).zip(range(other.0));
                    both.map_or(Some(false), |(x, y)| {
                        (x.1 <= y.0 || y.1 <= x.0).then_some(true)
                    })
                }
                _ => standing(r, suspect.entry),
            };
            let took = frame.saturating_sub(suspect.found_in);
            let tally = &OUTCOMES[suspect.kind];
            match verdict {
                Some(by_event) => {
                    tally[if by_event { SUPERSEDED } else { RELEASED }].fetch_add(1, Relaxed);
                    tally[LONGEST].fetch_max(took, Relaxed);
                    tally[FRAMES].fetch_add(took, Relaxed);
                    answered.push((suspect.kind, suspect.entry, suspect.other));
                }
                None if took >= PATIENCE => {
                    tally[STANDING].fetch_add(1, Relaxed);
                    if LOGGED[suspect.kind].fetch_add(1, Relaxed) < MOST_LOGGED {
                        let what = match suspect.kind {
                            CHANGED => {
                                "an entry's bytes changed after its event with no later event at its address \
                                        (a class of writes with no event)"
                            }
                            OVERLAP => {
                                "an event named memory an entry of another start holds and neither has had a \
                                        later event or gone (a release with no event, or shown ranges overlapping)"
                            }
                            OWN_WRITE => {
                                "one of our writes landed in an entry and no later event came (a level \
                                          shown ahead of its bytes, or a release without an event)"
                            }
                            _ => {
                                "an entry's shown levels were not all there at its read with no later event or \
                                  release (zeros shown where bytes were absent)"
                            }
                        };
                        let other = suspect
                            .other
                            .map_or_else(String::new, |(at, _)| described(r, at, frame));
                        tracing::warn!(
                            texture = %described(r, suspect.entry.0, frame),
                            other = %other,
                            noted = %suspect.remark,
                            frames_open = took,
                            "texture events: {what}, {PATIENCE} frames on"
                        );
                    }
                }
                None => still_open.push(suspect),
            }
        }
        let mut guard = LEDGER.lock().unwrap_or_else(|e| e.into_inner());
        let ledger = guard.get_or_insert_default();
        for key in answered {
            ledger.known.remove(&key);
        }
        // Doubts found while settling come after the ones kept.
        still_open.append(&mut ledger.open);
        ledger.open = still_open;
    });
}

/// The followed doubts' report line, since the start.
pub(super) fn doubts_report() {
    let line = |kind: usize| {
        let at = |i: usize| OUTCOMES[kind][i].load(Relaxed);
        let settled = at(SUPERSEDED) + at(RELEASED);
        let average = if settled == 0 {
            0.0
        } else {
            at(FRAMES) as f64 / settled as f64
        };
        format!(
            "found {}, settled by a later event {} or a release {} (longest {} frames, {average:.1} on average), \
             standing {} (expected 0), not followed {}",
            at(FOUND),
            at(SUPERSEDED),
            at(RELEASED),
            at(LONGEST),
            at(STANDING),
            at(UNFOLLOWED),
        )
    };
    let open = LEDGER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |l| l.open.len());
    tracing::debug!(
        "  texture events followed since the start (a doubted entry is settled by a later event at its address or \
         its release, or stands after {PATIENCE} frames; the first 32 standing per kind are logged): bytes changed \
         after the event {}; events in memory another entry holds (settled once the ranges part or one goes) {}; our \
         writes into an entry {}; shown levels absent at the read {}; {open} followed now",
        line(CHANGED),
        line(OVERLAP),
        line(OWN_WRITE),
        line(NOT_THERE),
    );
}
