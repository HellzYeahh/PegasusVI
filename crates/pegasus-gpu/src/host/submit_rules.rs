//! The choices a submission makes that need no card: whether the layer's
//! lists made ahead of it ride in its first `ExecuteCommandLists` call,
//! where its lists are cut into separate calls, whether a title list goes
//! to the card at all, and which fence value a host queue is told to wait
//! for and why. `Host::submit` and the helpers that send to the queues ask
//! these, so that `submit_pins.rs` can hold each choice to what it was.

use std::sync::Arc;

use super::crossing::QueueReach;
use super::line::Closed;
use crate::queues::{MAIN, WAIT_FOR_TITLE, WHY_SEND, WHY_SETUP, WHY_SHARED, WHY_UNTOLD};
use crate::shadow::Shadow;

/// Whether a submission's work may be taken as the graphics queue's
/// alone: not the layer's own submission, on the graphics queue, and the
/// compute queue never signalled (`compute_signalled` gives its last
/// value). `flag` is the switch that asks for the shortcut and is read
/// last; each closure runs only if every test before it passed.
///
/// Two shortcuts use it: the layer's lists made ahead of a submission
/// sent ahead join its first call (`opt_coalesce_ecl`), and a submission
/// sent ahead is handed to the `pegasus-submit` thread
/// (`opt_async_submit`).
pub(super) fn graphics_only(
    layers_own: bool,
    on: usize,
    compute_signalled: impl FnOnce() -> u64,
    flag: impl FnOnce() -> bool,
) -> bool {
    if layers_own || on != MAIN {
        return false;
    }
    compute_signalled() == 0 && flag()
}

/// What becomes of one title run's own list in a submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fate {
    /// Given back with nothing recorded since: not run, as its allocator
    /// may have been reset.
    GivenBack,
    /// A title list that recorded nothing the card has to do: left out of
    /// the call, its run still reset as usual.
    LeftOut,
    /// Goes to the card.
    Runs,
}

/// The fate of a run's list. Leaving a list out needs the switch
/// (`skip_on`), no PIX capture under way, a title list in a title
/// submission, no deferred steps run for it now, and nothing on it the
/// card must do (`nothing_to_do`). The closures are asked in that order,
/// each only while the answer is still "left out".
pub(super) fn fate(
    given_back: bool,
    layers_own: bool,
    had_steps: bool,
    skip_on: impl FnOnce() -> bool,
    capturing: impl FnOnce() -> bool,
    is_title: impl FnOnce() -> bool,
    nothing_to_do: impl FnOnce() -> bool,
) -> Fate {
    if given_back {
        return Fate::GivenBack;
    }
    let left_out =
        skip_on() && !capturing() && !layers_own && is_title() && !had_steps && nothing_to_do();
    if left_out { Fate::LeftOut } else { Fate::Runs }
}

/// Where a submission's lists are cut into calls of their own. A run whose
/// list ends at a bottom-of-pipe write a queue may wait for closes a group
/// right after its list, so that a signal follows it; every run notes the
/// group it fell in, which says whose signal its writes count from.
pub(super) struct Cuts {
    /// Places in the submission's lists where a group closes, rising.
    pub(super) ends: Vec<usize>,
    /// Per run, how many groups had closed before it.
    group: Vec<usize>,
}

impl Cuts {
    pub(super) fn for_runs(runs: usize) -> Cuts {
        Cuts {
            group: Vec::with_capacity(runs),
            ends: Vec::new(),
        }
    }

    /// One more run was placed and the lists now number `placed`; with
    /// `closes` a group ends there.
    pub(super) fn placed(&mut self, placed: usize, closes: bool) {
        self.group.push(self.ends.len());
        if closes {
            self.ends.push(placed);
        }
    }

    /// `front` lists were put ahead of all those placed.
    pub(super) fn put_ahead(&mut self, front: usize) {
        for end in self.ends.iter_mut() {
            *end += front;
        }
    }

    /// A group that would close with the last of `total` lists, or past
    /// it, is the submission itself: not a cut.
    pub(super) fn within(&mut self, total: usize) {
        self.ends.retain(|&end| end < total);
    }

    /// Per run, in order, the group it is in.
    pub(super) fn groups(&self) -> &[usize] {
        &self.group
    }
}

/// The fence value a run's writes count from: the signal behind its group
/// (`marks`, one per closed group), or `last`, the submission's, if its
/// group is the final one.
pub(super) fn mark_of(marks: &[u64], group: usize, last: u64) -> u64 {
    match marks.get(group) {
        Some(&mark) => mark,
        None => last,
    }
}

/// The calls of the groups that `ends` close, in order: each is made, and
/// followed by its signal, even when it holds no list.
#[cfg(test)]
pub(super) fn group_calls(ends: &[usize]) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut begun = 0;
    ends.iter().map(move |&to| {
        let call = begun..to;
        begun = to;
        call
    })
}

/// Where the lists after the last closed group begin.
#[cfg(test)]
pub(super) fn rest_from(ends: &[usize]) -> usize {
    ends.last().copied().unwrap_or(0)
}

/// With per-list timing (diagnostics) a synchronous submission sends each
/// run's lists in a call of its own: the run at `firsts[i]` up to the next
/// run's first, the last one up to `total`.
#[cfg(any(test, feature = "diagnostics"))]
pub(super) fn run_calls(firsts: &[usize], total: usize) -> Vec<std::ops::Range<usize>> {
    let mut calls = Vec::with_capacity(firsts.len());
    for (i, &from) in firsts.iter().enumerate() {
        let to = firsts.get(i + 1).copied().unwrap_or(total);
        calls.push(from..to);
    }
    calls
}

/// Whether a host queue must be told to wait for the other's fence to
/// reach `value`: not if it was told to wait for that much before
/// (`told`), nor if the fence is there already (`reached`, read only when
/// the first test does not settle it).
pub(super) fn must_wait(value: u64, told: u64, reached: impl FnOnce() -> u64) -> bool {
    value > told && reached() < value
}

/// The one wait a compute submission's lists get on the graphics queue:
/// the furthest of what the title's waits ask (`title`), all sent so far
/// for a setup list (`setup`), the layer's last sends (`sends`), and the
/// graphics flights the lists share something with (`shared`) or may read
/// unseen (`untold`). Named for the first reason that asked the furthest,
/// in that order.
pub(super) fn furthest(
    title: u64,
    setup: Option<u64>,
    sends: u64,
    shared: Option<u64>,
    untold: Option<u64>,
) -> (u64, usize) {
    let asks = [
        (setup, WHY_SETUP),
        (Some(sends), WHY_SEND),
        (shared, WHY_SHARED),
        (untold, WHY_UNTOLD),
    ];
    let mut chosen = (title, WAIT_FOR_TITLE);
    for (value, why) in asks {
        if let Some(value) = value
            && value > chosen.0
        {
            chosen = (value, why);
        }
    }
    chosen
}

/// For a send of the layer's to the graphics queue: of the compute flights
/// (fence value and what each touches, `None` if not known) those above
/// `told` (what the graphics queue already waits for), the newest one's
/// value, and whether any of them is said to touch what the send writes
/// (one whose touches are not known counts as touching). `None` if no
/// flight is above `told`.
pub(super) fn send_waits_for(
    air: &[(u64, Option<&QueueReach>)],
    already: u64,
    touches: impl Fn(&QueueReach) -> bool,
) -> Option<(u64, bool)> {
    let mut newest = None;
    let mut named = false;
    for &(fence, touch) in air {
        if fence <= already {
            continue;
        }
        newest = Some(fence);
        named = named || touch.is_none_or(&touches);
    }
    newest.map(|fence| (fence, named))
}

/// The bytes a read-back of `rows` rows of `row` bytes, `pitch` apart,
/// starting at `at` covers; `None` for an empty one.
pub(super) fn back_span(at: usize, [row, rows, pitch]: [usize; 3]) -> Option<(usize, usize)> {
    if row == 0 || rows == 0 {
        return None;
    }
    let span = rows
        .saturating_sub(1)
        .saturating_mul(pitch)
        .saturating_add(row);
    Some((at, at.saturating_add(span)))
}

/// Notes that the card copy `copy` was closed over `range` taking from
/// `from`: added to the entry of the same pair, once per range, or as a
/// new entry.
pub(super) fn note_closed(
    closed: &mut Vec<Closed>,
    copy: &Arc<Shadow>,
    span: (usize, usize),
    from: &Arc<Shadow>,
) {
    let same = closed
        .iter_mut()
        .find(|(c, _, f)| Arc::ptr_eq(c, copy) && Arc::ptr_eq(f, from));
    match same {
        Some((_, ranges, _)) if ranges.contains(&span) => {}
        Some((_, ranges, _)) => ranges.push(span),
        None => closed.push((Arc::clone(copy), vec![span], Arc::clone(from))),
    }
}

/// Grows the span kept for one host copy (`key`) so that it also covers
/// `start..end`; the first range named for a copy is its span. A
/// submission asks the write watch once for the union per copy.
pub(super) fn widen(
    spans: &mut crate::host::FastMap<usize, (usize, usize)>,
    key: usize,
    start: usize,
    end: usize,
) {
    spans
        .entry(key)
        .and_modify(|(low, high)| {
            *low = (*low).min(start);
            *high = (*high).max(end);
        })
        .or_insert((start, end));
}

/// How a submission sent ahead orders its lists against the other host
/// queue, and when what they touch is worked out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Crossing {
    /// Worked out now; the graphics lists go behind the compute flights
    /// they need (`Host::graphics_lists`).
    Graphics,
    /// Worked out now; the compute lists wait with it in hand
    /// (`Host::compute_waits` given the touch).
    Compute,
    /// Left for later; the compute lists wait for what the title and
    /// setup need alone (`Host::compute_waits` given nothing).
    ComputeBlind,
    /// Left for later, and no wait is placed.
    Nothing,
}

impl Crossing {
    /// Whether what the lists touch is worked out at once.
    pub(super) fn built_now(self) -> bool {
        matches!(self, Crossing::Graphics | Crossing::Compute)
    }
}

/// The [`Crossing`] of a submission sent ahead. The layer's own work
/// always works out its touch. A title submission does so only when the
/// other queue has flights in the air (`other_flying`, asked only then).
pub(super) fn crossing(own: bool, graphics: bool, other_flying: impl FnOnce() -> bool) -> Crossing {
    let on_queue = if graphics {
        Crossing::Graphics
    } else {
        Crossing::Compute
    };
    if own || other_flying() {
        on_queue
    } else if graphics {
        Crossing::Nothing
    } else {
        Crossing::ComputeBlind
    }
}

/// The fence values of a submission handed to the submit thread: one per
/// group end, in order, and one more for the whole; `top` is the queue's
/// last value and becomes the whole's.
#[cfg(test)]
pub(super) fn number_groups(top: &mut u64, groups: usize) -> (Vec<u64>, u64) {
    let mut marks = Vec::with_capacity(groups);
    marks.extend((1..=groups as u64).map(|n| *top + n));
    *top += groups as u64 + 1;
    (marks, *top)
}
