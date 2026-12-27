//! The order between the two host queues while flights are in the air.
//!
//! A submission to one queue may have to wait for a flight still running
//! on the other. That is decided from a summary of what each side uses, as
//! far as the layer can see it: the title textures its lists name, and per
//! host copy the byte ranges it refreshes, writes and copies from on the
//! card, whether its compare or its fills read the copy, and whether the
//! lists only hold it. What shaders reach through views they index in a
//! heap is not in the summary; the few textures the layer itself moves for
//! a read-back are asked about separately ([`untold`], [`bracketed`]).

use std::sync::{Arc, OnceLock};

use super::{CardPlan, DIRTY_CARD_READS, DIRTY_NAMED, FastMap, HostList, Step, touches};
use crate::shadow::HeldBatch;

/// Work of the layer's own that a submission did around the title's
/// commands: the textures it took to a copy layout and back for a texture
/// read-back, and the host copies its fills on the card read (both by host
/// copy pointer).
#[derive(Default)]
pub(super) struct PreludeTally {
    pub(super) moves: Vec<usize>,
    pub(super) read: Vec<usize>,
}

/// How a submission uses one title texture.
#[derive(Clone, Copy)]
pub(super) struct TexUse {
    /// A title command writes it; otherwise it is only read or has its
    /// layout stated by a title barrier.
    pub(super) write: bool,
    /// The layer moves it to a copy layout and back after the lists, to
    /// read it back: the only layout change that is not the title's.
    pub(super) bracket: bool,
}

/// How a submission uses one host copy. An entry exists only once one of
/// its parts was set, and every range list it holds is sorted and joined
/// once the summary is built ([`QueueReach::of`]).
#[derive(Default)]
pub(super) struct CopyUse {
    /// Title ranges the lists bring up to date before they run.
    pub(super) refreshed: Vec<(usize, usize)>,
    /// Title ranges its shaders or the layer's card copies write.
    pub(super) written: Vec<(usize, usize)>,
    /// Title ranges the layer's copies on the card read out of it.
    pub(super) copied_from: Vec<(usize, usize)>,
    /// The compare in the card's memory reads it.
    pub(super) compared: bool,
    /// A fill done on the card reads it.
    pub(super) filled: bool,
    /// The lists hold it (a copy of memory the GPU owns, or a buffer
    /// object): read or written, the layer cannot tell.
    pub(super) held: bool,
}

/// A summary of what one submission touches, for [`meet`].
#[derive(Default)]
pub(super) struct QueueReach {
    /// Title textures, by host copy pointer.
    pub(super) textures: FastMap<usize, TexUse>,
    /// Host copies, by pointer.
    pub(super) copies: FastMap<usize, CopyUse>,
    /// Shared batches of held copies the lists keep, each once.
    pub(super) batches: Vec<Arc<HeldBatch>>,
    /// Whether the submission runs a compare in the card's memory at all.
    pub(super) compares: bool,
    /// The last value of the submission's queue fence signalled before its
    /// lists. Its group marks and its own fence value lie above it, with no
    /// other signal of that queue in between ([`bracketed`]).
    pub(super) from: u64,
}

impl QueueReach {
    /// The summary of a submission's lists `runs`, its compare `card` and
    /// its own work `noted`, with `from` its queue's last signal before them.
    pub(super) fn of(
        lists: &[&HostList],
        compare: Option<&CardPlan>,
        own: &PreludeTally,
        last_signal: u64,
    ) -> QueueReach {
        let mut summary = QueueReach {
            from: last_signal,
            ..QueueReach::default()
        };
        for &each in lists {
            summary.gather(each);
        }
        for &texture in &own.moves {
            summary.texture(texture).bracket = true;
        }
        for &copy in &own.read {
            summary.copy(copy).filled = true;
        }
        if let Some(plan) = compare {
            summary.compares |= !plan.ranges.is_empty();
            for span in &plan.ranges {
                summary.copy(Arc::as_ptr(&span.shadow) as usize).compared = true;
            }
        }
        for usage in summary.copies.values_mut() {
            for spans in [
                &mut usage.refreshed,
                &mut usage.written,
                &mut usage.copied_from,
            ] {
                // One range or none is already sorted and joined.
                if spans.len() > 1 {
                    *spans = crate::shadow::joined(std::mem::take(spans));
                }
            }
        }
        summary
    }

    /// Adds what one host list names, taking its locks one after another
    /// in the order the list's fields are read: textures, deferred work,
    /// declared card writes, card copies between host copies, card reads.
    fn gather(&mut self, list: &HostList) {
        if list.is_dirty(DIRTY_NAMED) {
            for (&key, named) in list.named.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                self.texture(key).write |= named.write;
            }
        }
        {
            let work = list.deferred();
            for step in &work.copies {
                match step {
                    Step::Refresh(copy, at, len, _) | Step::Exact(copy, at, len, _) => {
                        self.copy(Arc::as_ptr(copy) as usize)
                            .refreshed
                            .push((*at, *at + *len));
                    }
                    Step::GpuWrite(copy, at, len) => {
                        self.copy(Arc::as_ptr(copy) as usize)
                            .written
                            .push((*at, *at + *len));
                    }
                    _ => {}
                }
            }
            for &key in work.copies_held.keys() {
                self.copy(key).held = true;
            }
            for batch in &work.held_batches {
                if !self.batches.iter().any(|kept| Arc::ptr_eq(kept, batch)) {
                    self.batches.push(Arc::clone(batch));
                }
            }
        }
        for (copy, at, len) in list
            .card_declared
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
        {
            self.copy(Arc::as_ptr(copy) as usize)
                .written
                .push((*at, *at + *len));
        }
        for (into, at, len, source) in list
            .card_closed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
        {
            let span = (*at, *at + *len);
            self.copy(Arc::as_ptr(into) as usize).written.push(span);
            self.copy(Arc::as_ptr(source) as usize)
                .copied_from
                .push(span);
        }
        if list.is_dirty(DIRTY_CARD_READS) {
            for &(source, start, end) in list
                .card_reads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
            {
                self.copy(source).copied_from.push((start, end));
            }
        }
    }

    /// The use of texture `key`, made if it is not there yet.
    pub(super) fn texture(&mut self, key: usize) -> &mut TexUse {
        self.textures.entry(key).or_insert(TexUse {
            write: false,
            bracket: false,
        })
    }

    /// The use of host copy `key`, made if it is not there yet.
    pub(super) fn copy(&mut self, key: usize) -> &mut CopyUse {
        self.copies.entry(key).or_default()
    }

    /// Whether the submission names host copy `key` in any way.
    pub(super) fn names(&self, key: usize) -> bool {
        self.copies.contains_key(&key) || self.batches.iter().any(|b| b.held_keys.contains(&key))
    }

    /// The host copies named other than only by a fill on the card.
    pub(super) fn named_beside_fills(&self) -> impl Iterator<Item = usize> + '_ {
        self.copies.iter().filter_map(|(&key, usage)| {
            let beside = usage.held
                || usage.compared
                || !usage.refreshed.is_empty()
                || !usage.written.is_empty()
                || !usage.copied_from.is_empty();
            beside.then_some(key)
        })
    }

    /// Whether some copy this side holds (on its own or in a batch) is
    /// named in any way by `other`.
    fn holds_any_of(&self, other: &QueueReach) -> bool {
        let alone = self
            .copies
            .iter()
            .any(|(&key, usage)| usage.held && other.names(key));
        alone
            || self.batches.iter().any(|batch| {
                other.copies.keys().any(|key| batch.held_keys.contains(key))
                    || other
                        .batches
                        .iter()
                        .any(|theirs| batches_meet(batch, theirs))
            })
    }
}

/// Whether two held batches are the same one or share a copy; the smaller
/// key set is walked.
fn batches_meet(one: &Arc<HeldBatch>, two: &Arc<HeldBatch>) -> bool {
    if Arc::ptr_eq(one, two) {
        return true;
    }
    let (walk, probe) = if one.held_keys.len() > two.held_keys.len() {
        (two, one)
    } else {
        (one, two)
    };
    walk.held_keys
        .iter()
        .any(|key| probe.held_keys.contains(key))
}

/// What a submission and a flight of the other queue have in common.
#[derive(Default)]
pub(super) struct Shared {
    /// The submission has to run behind the flight.
    pub(super) order: bool,
    /// Part of that: a texture one of them writes by a title command.
    pub(super) textures: bool,
    /// Part of that: host copy bytes one writes and the other refreshes or
    /// writes. With `textures`, the pairs the title's own fences between
    /// its queues should order.
    pub(super) bytes: bool,
    /// Both name a copy one of them only holds. Counted, never a reason.
    pub(super) pinned: bool,
}

/// Whether submission `a` must run behind flight `b` of the other queue,
/// and why. The rule is symmetric. Reasons to order:
///
/// - a texture both name where either writes it by a title command, or
///   either moves it for a read-back (the layer's own layout change must
///   not meet a use on the other queue). Title barriers alone are no
///   reason: the title orders them with its own fences, as on the console;
/// - bytes of a host copy one side writes that the other refreshes or
///   writes;
/// - a host copy one side writes that the other's card copies read in that
///   range, or that the other compares or fills from at all;
/// - a fill on one side from a copy the other side compares;
/// - a compare on both sides, whatever they read: the fetch behind each
///   compare draws its tickets on the card in run order, and the landings
///   rely on that being the line's order (`inflight_tickets_landed`).
///
/// Copies both sides only name through holds are not a reason. The layer
/// never copies into them or moves them inside a list: its own sends to
/// them go ahead of the lists (`Host::graphics_send`, the compute queue's
/// wait for the sends), so what remains is the title's commands, which its
/// fences order. Such pairs are only counted.
pub(super) fn meet(a: &QueueReach, b: &QueueReach) -> Shared {
    let mut found = Shared::default();
    for (key, ours) in &a.textures {
        if let Some(theirs) = b.textures.get(key) {
            let written = ours.write || theirs.write;
            found.textures |= written;
            found.order |= written || ours.bracket || theirs.bracket;
        }
    }
    for (one, other) in [(a, b), (b, a)] {
        for (key, usage) in &one.copies {
            let Some(there) = other.copies.get(key) else {
                continue;
            };
            if !usage.written.is_empty() {
                let w = &usage.written;
                if ranges_meet(&there.refreshed, w) || ranges_meet(&there.written, w) {
                    found.order = true;
                    found.bytes = true;
                }
                if ranges_meet(&there.copied_from, w) || there.compared || there.filled {
                    found.order = true;
                }
            }
            if usage.filled && there.compared {
                found.order = true;
            }
        }
    }
    if a.compares && b.compares {
        found.order = true;
    }
    found.pinned = a.holds_any_of(b) || b.holds_any_of(a);
    found
}

/// Textures of submission `t` that the layer moves for a read-back and
/// that no title command of `t` writes, which `newest` (the newest flight
/// of the other queue `t` is not yet behind) does not name either. A flight
/// of the other queue could read any of them through a heap view no
/// summary shows, so each asks `t` to wait for every such flight. Textures
/// `t` writes by title commands are the title's to order; ones `newest`
/// names are [`meet`]'s, and `newest` is already behind the flights before
/// it on its queue.
pub(super) fn untold(t: &QueueReach, newest: &QueueReach) -> u32 {
    let mut count = 0;
    for (key, usage) in &t.textures {
        if usage.bracket && !usage.write && !newest.textures.contains_key(key) {
            count += 1;
        }
    }
    count
}

/// The other direction of [`untold`]: textures flight `f` of the other
/// queue moves for a read-back that submission `t`, sent after it, does not
/// name; `t`'s heap views could reach them, so each asks `t` to wait for
/// all of `f`. The read-back follows `f`'s last list, behind every group
/// mark of `f`, so a title wait met at one of those marks orders `t` behind
/// `f`'s lists up to there and not behind the read-back.
///
/// A texture `f` writes by title commands counts only when the title's
/// waits already put `t` behind a mark of `f` (`floor`, a value of `f`'s
/// queue fence, above `f`'s `from`): the title orders other queues' uses
/// of it behind that write, and a use behind none of `f` would meet the
/// write on the console too. One `f` does not write counts whatever the
/// waits say.
pub(super) fn bracketed(t: &QueueReach, f: &QueueReach, floor: u64) -> u32 {
    let inside = floor > f.from;
    let mut count = 0;
    for (key, usage) in &f.textures {
        let counts = usage.bracket && (inside || !usage.write);
        if counts && !t.textures.contains_key(key) {
            count += 1;
        }
    }
    count
}

/// Submission `t` for host queue `queue`, checked against the other
/// queue's flights above the title's order, oldest first: each with its
/// fence value and its summary, if known. `waited` is the other queue's
/// fence value `queue` already waits for; `floor` the one the title's
/// waits put `t` behind (`Host::title_ordered`).
///
/// Returns the fence value of the newest flight `t` must run behind (0 for
/// none; a flight with no summary always counts), and, when [`bracketed`]
/// or [`untold`] found textures to ask about on flights above `waited`, the
/// fence of the newest such flight with the counts `[untold, bracketed]`.
/// The pairs the title's own waits should order are counted on `queue`.
pub(super) fn across(
    to_queue: usize,
    ours: &QueueReach,
    others: &[(u64, Option<&QueueReach>)],
    already: u64,
    title_floor: u64,
) -> (u64, Asked) {
    let mut behind = 0;
    let mut tally = [0u64; 3];
    let mut asked: Asked = None;
    for &(value, summary) in others {
        let Some(flight) = summary else {
            behind = value;
            continue;
        };
        let shared = meet(ours, flight);
        if shared.order {
            behind = value;
        }
        tally[0] += u64::from(shared.textures);
        tally[1] += u64::from(shared.bytes);
        tally[2] += u64::from(shared.pinned);
        if value > already {
            let moved = bracketed(ours, flight, title_floor);
            if moved > 0 {
                let entry = asked.get_or_insert((0, [0, 0]));
                entry.0 = value;
                entry.1[1] += moved;
            }
        }
    }
    crate::queues::unordered(to_queue, tally);
    if let Some(&(value, Some(newest))) = others.last()
        && value > already
    {
        let moved = untold(ours, newest);
        if moved > 0 {
            let entry = asked.get_or_insert((0, [0, 0]));
            entry.0 = value;
            entry.1[0] = moved;
        }
    }
    (behind, asked)
}

/// Flights to ask about for moved textures: the newest one's fence value,
/// and the counts `[untold, bracketed]`.
pub(super) type Asked = Option<(u64, [u32; 2])>;

/// Whether any range of `other` overlaps one of `ranges` (sorted and
/// joined, of one host copy).
pub(super) fn ranges_meet(ranges: &[(usize, usize)], other: &[(usize, usize)]) -> bool {
    other
        .iter()
        .any(|&(start, end)| touches(ranges, start, end))
}

/// A flight's summary: built when it was sent (the other queue had flights
/// in the air), or built the first time a check across the queues asks.
pub(super) enum LazyTouch {
    /// Built when the flight was sent.
    Built(Box<QueueReach>),
    /// The flight's own notes and its queue's last signal before its
    /// lists, kept until a check asks; `cell` then holds the summary.
    Later {
        notes: PreludeTally,
        last_signal: u64,
        cell: OnceLock<Box<QueueReach>>,
    },
}

impl LazyTouch {
    /// A summary to build on first use.
    pub(super) fn later(notes: PreludeTally, last_signal: u64) -> LazyTouch {
        let cell = OnceLock::new();
        LazyTouch::Later {
            notes,
            last_signal,
            cell,
        }
    }

    /// The summary, made with `build` from the kept notes on first use.
    pub(super) fn get_or_build(
        &self,
        build: impl FnOnce(&PreludeTally, u64) -> QueueReach,
    ) -> &QueueReach {
        match self {
            LazyTouch::Built(summary) => summary,
            LazyTouch::Later {
                notes,
                last_signal,
                cell,
            } => cell.get_or_init(|| Box::new(build(notes, *last_signal))),
        }
    }
}
