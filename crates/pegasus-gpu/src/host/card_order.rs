//! Steps a submission can hand to the card, in queue order, instead of
//! settling the flights in the air: title buffer copies (`copies_on_card`),
//! refreshes over another copy's shader writes (`refreshes_on_card`) and fills
//! of upload memory (`fills_on_card`).
//!
//! [`plan_card_side`] looks at a submission once, before it is checked
//! against the flights, and leaves its decisions in [`CARD_PLAN`], keyed by
//! the address of each step. The steps themselves (`super::steps`) and the
//! checks for what blocks a submission read that plan; the card copies it
//! leads to are gathered in [`CARD_COPIES`] and sent ahead of the lists
//! (`Host::card_before`).

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{
    CARD_WORK, FILL_LATE, FastMap, HostList, Late, Step, copies_on_card, fills_on_card, line,
    refreshes_on_card, touches, touches_other,
};
use crate::shadow::Shadow;

/// A copy on the card between two host copies, sent ahead of all of a
/// submission's lists (as the title buffer copies done on the CPU and the
/// refreshes are): `len` bytes from `src`'s buffer at offset `from` into
/// `dst`'s at offset `to`.
pub(super) struct CardCopy {
    pub(super) src: Arc<Shadow>,
    pub(super) from: u64,
    pub(super) dst: Arc<Shadow>,
    pub(super) to: u64,
    pub(super) len: u64,
}

/// A host copy and a title range (address, end) of it.
type CopySpan = (Arc<Shadow>, usize, usize);

/// What the card does for one step instead of a settle.
pub(super) enum Planned {
    /// A title buffer copy, from the first copy into the second: the
    /// source's title address and length, and other host copies holding
    /// destination bytes this submission refreshes, each with the part of
    /// the destination it holds; those are copied into from the source too.
    Copy(Arc<Shadow>, Arc<Shadow>, usize, usize, Vec<CopySpan>),
    /// A refresh; after it, these spans are copied on the card from the
    /// host copies whose flights write them.
    Refresh(Vec<CopySpan>),
    /// A fill: from this copy at this offset into this scratch chunk at
    /// that offset (the third and fourth numbers: chunk offset, copy
    /// offset); then the fill's list in the submission and the title bytes
    /// it reads (from, to).
    Fill(Arc<Shadow>, ID3D12Resource, u64, u64, usize, usize, usize),
    /// A fill that stays on the CPU, done after the flights writing its
    /// bytes have landed. They are waited for just before its own list's
    /// steps (its index, then from, to), not before the whole submission.
    AfterLanding(usize, usize, usize),
}

thread_local! {
    /// Card copies for the submission this thread prepares, sent in a list
    /// of their own right behind the send-up of host copies' changes and
    /// ahead of the submission's lists (`Host::card_before`).
    pub(super) static CARD_COPIES: RefCell<Vec<CardCopy>> = const { RefCell::new(Vec::new()) };
    /// This thread's plan for the submission it prepares, by step address.
    pub(super) static CARD_PLAN: RefCell<FastMap<usize, Planned>> =
        RefCell::new(FastMap::default());
}

/// Whether the current plan hands `step` to the card.
pub(super) fn planned(step: &Step) -> bool {
    let key = step as *const Step as usize;
    CARD_PLAN.with(|cell| {
        let plan = cell.borrow();
        !plan.is_empty() && plan.contains_key(&key)
    })
}

/// Since the last frame-rate line: 0 title buffer copies done on the card
/// and 1 their bytes; 2 such copies left to a settle; 3 refreshes followed
/// by card copies and 4 their bytes; 5 such refreshes left to a settle;
/// 6 steps taken off the plan after the write-watch asking
/// ([`recheck_plan`]) and 7 the microseconds of waits that caused; 8 card
/// copies that carry a title buffer copy's bytes on into the other copies
/// over its destination; 9 refreshes so followed whose copy is not in the card's
/// memory.
pub(super) static CARD_ORDER: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Since the last frame-rate line, [`recheck_plan`]'s removals at
/// `kind * 3 + why`: kind 0 a title buffer copy, 1 a refresh, 2 a fill;
/// why as `Shadow::stale_why` says (memory not write-watched, the asking
/// did not cover it, a page written since the copy took it).
pub(super) static RECHECK: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// The host copy step `index` of list `list` names, for refreshes, exact
/// refreshes and shader writes; cloned only when the plan keeps it.
pub(super) fn clone_step_shadow(
    lists: &[&HostList],
    which: usize,
    index: usize,
) -> Option<Arc<Shadow>> {
    let work = lists.get(which)?.deferred();
    let copy = match work.copies.get(index)? {
        Step::Refresh(copy, ..) | Step::Exact(copy, ..) | Step::GpuWrite(copy, ..) => copy,
        _ => return None,
    };
    Some(Arc::clone(copy))
}

/// Books one card copy from the host copies `sources` into `target` in
/// the single list that does all of them, where every buffer stays in one
/// state: no buffer may be both read and written there. Returns false,
/// booking nothing, if this copy would make one so.
pub(super) fn take(
    sources_read: &mut Vec<usize>,
    targets_written: &mut Vec<usize>,
    sources: &[usize],
    into: usize,
) -> bool {
    let clash = sources_read.contains(&into)
        || sources
            .iter()
            .any(|source| *source == into || targets_written.contains(source));
    if clash {
        return false;
    }
    sources_read.extend_from_slice(sources);
    targets_written.push(into);
    true
}

/// What kind of step the planner sees.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A title buffer copy; `start..end` is its destination, `other` its
    /// source address.
    TitleCopy,
    /// A fill of upload memory; `start..end` is the title bytes it reads,
    /// `other` its destination in the list's scratch.
    UploadFill,
    /// A refresh of a host copy.
    CopyRefresh,
    /// An exact refresh (with its copy) or a CPU read (without one).
    CpuRead,
    /// A declared shader write of a host copy.
    ShaderWrite,
    /// A step of ours that may write title memory anywhere.
    Runs,
}

/// One step of the submission as the planner sees it.
struct Surveyed {
    in_list: usize,
    index: usize,
    /// The step's address: the plan's key.
    key: usize,
    step_kind: Kind,
    start: usize,
    end: usize,
    other: usize,
    /// The host copy the step names (its pointer), or 0.
    names: usize,
}

/// How the planner sees `step`: its kind, title start, length, other
/// address and host copy; `None` for host-only work.
fn classify(step: &Step) -> Option<(Kind, usize, usize, usize, usize)> {
    let ptr = |copy: &Arc<Shadow>| Arc::as_ptr(copy) as usize;
    Some(match *step {
        Step::TitleCopy(into, from, bytes, _) => (Kind::TitleCopy, into, bytes, from, 0),
        Step::UploadFill(into, from, bytes, _) => (Kind::UploadFill, from, bytes, into, 0),
        Step::Refresh(ref c, at, bytes, _) => (Kind::CopyRefresh, at, bytes, 0, ptr(c)),
        Step::Exact(ref c, at, bytes, _) => (Kind::CpuRead, at, bytes, 0, ptr(c)),
        Step::HostRead(from, bytes, _) => (Kind::CpuRead, from, bytes, 0, 0),
        Step::GpuWrite(ref c, at, bytes) => (Kind::ShaderWrite, at, bytes, 0, ptr(c)),
        Step::Run(_) => (Kind::Runs, 0, 0, 0, 0),
        Step::Host(_) => return None,
    })
}

/// Every step of `runs` but host-only work, list after list.
fn survey(runs: &[&HostList]) -> Vec<Surveyed> {
    let mut found = Vec::new();
    for (in_list, run) in runs.iter().enumerate() {
        for (index, step) in run.deferred().copies.iter().enumerate() {
            let Some((step_kind, start, len, other, names)) = classify(step) else {
                continue;
            };
            let key = step as *const Step as usize;
            let end = start + len;
            found.push(Surveyed {
                in_list,
                index,
                key,
                step_kind,
                start,
                end,
                other,
                names,
            });
        }
    }
    found
}

/// Why a step stays with the settle instead of going to the card.
#[derive(Clone, Copy)]
enum NotOnCard {
    DestinationInAir,
    NoSourceCopy,
    NoDestinationCopy,
    CopiesUnfit,
    SourceForeign,
    LaterCopyReads,
    SourceHolds,
    OtherStep,
    HolderUnfit,
    ShadersWriteHere,
    CopyWrites,
    LaterFill,
    LaterRead,
    ListClash,
    TextureReadBack,
    TwoWriters,
    Unfit,
    OwnShaders,
    Landing,
}

impl NotOnCard {
    /// Said by the diagnostics.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    fn text(self) -> &'static str {
        match self {
            NotOnCard::DestinationInAir => "flights in the air write the copy's destination",
            NotOnCard::NoSourceCopy => "its source has no host copy",
            NotOnCard::NoDestinationCopy => "its destination has no host copy",
            NotOnCard::CopiesUnfit => {
                "a copy is the fed heap's, too short, or source and destination are one copy"
            }
            NotOnCard::SourceForeign => "a different copy's shaders write its source",
            NotOnCard::LaterCopyReads => "a later title buffer copy reads its destination",
            NotOnCard::SourceHolds => "the source's copy also holds destination bytes",
            NotOnCard::OtherStep => "some other step of the submission touches its destination",
            NotOnCard::HolderUnfit => "a copy over its destination is the fed heap's, or too short",
            NotOnCard::ShadersWriteHere => {
                "this submission's shaders write its destination through another copy"
            }
            NotOnCard::CopyWrites => "a different title buffer copy writes its destination",
            NotOnCard::LaterFill => "a later fill reads its destination",
            NotOnCard::LaterRead => {
                "a later texture, CPU read or exact refresh reads its destination"
            }
            NotOnCard::ListClash => "its card copies would read and write one buffer in the list",
            NotOnCard::TextureReadBack => "a texture read-back writes those bytes",
            NotOnCard::TwoWriters => "shaders of two copies write the same bytes",
            NotOnCard::Unfit => "a copy is the fed heap's, or too short",
            NotOnCard::OwnShaders => {
                "this submission's shaders write those bytes in the copy itself"
            }
            NotOnCard::Landing => "the flight writing them is being landed",
        }
    }
}

/// The planner's view of one submission against the flights in the air.
struct Planner<'a> {
    runs: &'a [&'a HostList],
    steps: Vec<Surveyed>,
    /// The line's `written` and `written_by_owner`.
    in_air: Vec<(usize, usize)>,
    owners: Vec<(usize, usize, usize)>,
    /// The host copies the flights in the line declare (closed ranges
    /// counted as the copy they came from), by pointer.
    flying: Vec<(usize, Arc<Shadow>)>,
    /// This submission's declared shader writes by copy: (list, from, to).
    /// Looked up per fill and refresh; scanning all steps each time cost
    /// 1.9 % of the submitting thread in one profile.
    shader_writes: FastMap<usize, Vec<(usize, usize, usize)>>,
    /// Buffers the card copies read and write so far ([`take`]).
    sources_read: Vec<usize>,
    targets_written: Vec<usize>,
}

/// Adds `by` to counter `at` of `row`.
fn add(row: &[AtomicU64], at: usize, by: u64) {
    row[at].fetch_add(by, Ordering::Relaxed);
}

/// Whether the copy is fit for a card copy of `len` bytes at title address
/// `at`: not the fed heap's (the layer puts no copy of its own into it),
/// and holding the whole range.
fn usable(copy: &Shadow, at: usize, len: usize) -> bool {
    if copy.writes_stay() || copy.offset_in(at as u64).is_none() {
        return false;
    }
    copy.left(at as u64) >= len as u64
}

fn key_of(copy: &Arc<Shadow>) -> usize {
    Arc::as_ptr(copy) as usize
}

impl Planner<'_> {
    fn in_air(&self, start: usize, end: usize) -> bool {
        touches(&self.in_air, start, end)
    }

    /// The one copy whose flights write `[start, end)`, if exactly one does.
    fn single_owner(&self, start: usize, end: usize) -> Option<usize> {
        let mut over = self
            .owners
            .iter()
            .filter(|&&(_, a, b)| a < end && start < b);
        let first = over.next()?.0;
        over.all(|entry| entry.0 == first).then_some(first)
    }

    /// Whether copy `copy`'s shaders write `[start, end)` in a list of
    /// this submission before list `before`.
    fn written_here(&self, copy: usize, before: usize, start: usize, end: usize) -> bool {
        let Some(spans) = self.shader_writes.get(&copy) else {
            return false;
        };
        spans
            .iter()
            .any(|&(list, a, b)| list < before && a < end && start < b)
    }

    /// A fill whose bytes flights write: copied on the card in its list's
    /// prelude where one host copy alone writes them and the list's scratch
    /// can take them, else waited for before its list.
    fn fill(&self, at: usize) -> Planned {
        let step = &self.steps[at];
        let (source, end, list) = (step.start, step.end, step.in_list);
        let len = end - source;
        let on_card = || {
            let owner = self.single_owner(source, end)?;
            let copy = crate::shadow::find(source as u64, len as u64)?;
            if key_of(&copy) != owner || !usable(&copy, source, len) {
                return None;
            }
            let offset = copy.offset_in(source as u64)?;
            let (chunk, chunk_at) = self.runs[list].fill_chunk(step.other, len)?;
            // The prelude runs after the lists before this one, so none of
            // them may write these bytes: the CPU fill takes them as they
            // were before all the lists.
            if self.written_here(owner, list, source, end) {
                return None;
            }
            Some(Planned::Fill(
                copy, chunk, chunk_at, offset, list, source, end,
            ))
        };
        on_card().unwrap_or(Planned::AfterLanding(list, source, end))
    }

    /// A title buffer copy meeting the flights' writes, done on the card
    /// between host copies if nothing else in the submission depends on
    /// the destination's title bytes in a way that cannot follow.
    fn copy(&mut self, at: usize) -> Result<Planned, NotOnCard> {
        let step = &self.steps[at];
        let (dst, dst_end, src) = (step.start, step.end, step.other);
        let len = dst_end - dst;
        if self.in_air(dst, dst_end) {
            return Err(NotOnCard::DestinationInAir);
        }
        let source = crate::shadow::find(src as u64, len as u64).ok_or(NotOnCard::NoSourceCopy)?;
        let target =
            crate::shadow::find(dst as u64, len as u64).ok_or(NotOnCard::NoDestinationCopy)?;
        let (from_key, to_key) = (key_of(&source), key_of(&target));
        if from_key == to_key || !usable(&source, src, len) || !usable(&target, dst, len) {
            return Err(NotOnCard::CopiesUnfit);
        }
        let foreign = self
            .owners
            .iter()
            .any(|&(o, a, b)| a < src + len && src < b && o != from_key);
        if foreign {
            return Err(NotOnCard::SourceForeign);
        }
        // Other steps over the destination's bytes. One before the copy
        // that reads them sees title memory from before the copy, as on the
        // CPU (title memory is not written now). A later refresh of another
        // copy holding them takes them from the source on the card too (the
        // CPU copy would have put them into title memory before that
        // refresh read it). Anything else after it reading them, and
        // anything writing them, keeps the settle.
        let mut also: Vec<CopySpan> = Vec::new();
        for (index, other) in self.steps.iter().enumerate() {
            if index == at {
                continue;
            }
            let after = index > at;
            if after && other.step_kind == Kind::TitleCopy {
                let read_end = other.other + (other.end - other.start);
                if other.other < dst_end && dst < read_end {
                    return Err(NotOnCard::LaterCopyReads);
                }
            }
            if !(other.start < dst_end && dst < other.end) {
                continue;
            }
            let copy = other.names;
            match other.step_kind {
                Kind::CopyRefresh | Kind::ShaderWrite if copy != 0 && copy == to_key => {}
                // Not a fill the plan may move to the card: that reads a
                // copy's buffer after the card copies.
                Kind::UploadFill
                    if !after && !(fills_on_card() && self.in_air(other.start, other.end)) => {}
                Kind::CopyRefresh | Kind::CpuRead if !after => {}
                Kind::CopyRefresh if copy != 0 => {
                    if copy == from_key {
                        return Err(NotOnCard::SourceHolds);
                    }
                    if also.iter().any(|held| key_of(&held.0) == copy) {
                        continue;
                    }
                    let Some(holder) = clone_step_shadow(self.runs, other.in_list, other.index)
                    else {
                        return Err(NotOnCard::OtherStep);
                    };
                    // All of the destination this copy holds.
                    let (base, size) = holder.span();
                    let lo = dst.max(base as usize);
                    let hi = dst_end.min((base + size) as usize);
                    if lo >= hi || !usable(&holder, lo, hi - lo) {
                        return Err(NotOnCard::HolderUnfit);
                    }
                    also.push((holder, lo, hi));
                }
                Kind::ShaderWrite => {
                    return Err(NotOnCard::ShadersWriteHere);
                }
                Kind::TitleCopy => return Err(NotOnCard::CopyWrites),
                Kind::UploadFill => return Err(NotOnCard::LaterFill),
                Kind::CpuRead => {
                    return Err(NotOnCard::LaterRead);
                }
                _ => return Err(NotOnCard::OtherStep),
            }
        }
        // The one list doing card copies reads the source and writes each
        // destination, and no buffer both.
        let targets: Vec<usize> = std::iter::once(to_key)
            .chain(also.iter().map(|held| key_of(&held.0)))
            .collect();
        let clash = self.targets_written.contains(&from_key)
            || targets
                .iter()
                .any(|&t| t == from_key || self.sources_read.contains(&t));
        if clash {
            return Err(NotOnCard::ListClash);
        }
        for &t in &targets {
            take(
                &mut self.sources_read,
                &mut self.targets_written,
                &[from_key],
                t,
            );
        }
        Ok(Planned::Copy(source, target, src, len, also))
    }

    /// A refresh of `copy` over bytes other copies' flights write: done
    /// around them, then those bytes copied in on the card from the copies
    /// that write them. The bytes stay closed to this copy's refreshes
    /// until the submission lands, so whether the copy is in the card's
    /// memory or a window the card reads where the CPU writes it, the CPU
    /// writes nothing there that the card copy wrote.
    fn refresh(&mut self, at: usize, copy: &Arc<Shadow>) -> Result<Planned, NotOnCard> {
        let step = &self.steps[at];
        let (start, end, mine) = (step.start, step.end, step.names);
        let mut spans: Vec<CopySpan> = Vec::new();
        let mut sources: Vec<usize> = Vec::new();
        for &(owner, a, b) in &self.owners {
            if owner == mine || !(a < end && start < b) {
                continue;
            }
            let (lo, hi) = (a.max(start), b.min(end));
            if owner == 0 {
                return Err(NotOnCard::TextureReadBack);
            }
            if self
                .owners
                .iter()
                .any(|&(o, c, d)| o != owner && c < hi && lo < d)
            {
                return Err(NotOnCard::TwoWriters);
            }
            let flying = self.flying.iter().find(|(key, _)| *key == owner);
            let source = flying
                .map(|(_, c)| Arc::clone(c))
                .ok_or(NotOnCard::Landing)?;
            if !usable(&source, lo, hi - lo) || !usable(copy, lo, hi - lo) {
                return Err(NotOnCard::Unfit);
            }
            if self.written_here(mine, usize::MAX, lo, hi) {
                return Err(NotOnCard::OwnShaders);
            }
            sources.push(owner);
            spans.push((source, lo, hi));
        }
        if !take(
            &mut self.sources_read,
            &mut self.targets_written,
            &sources,
            mine,
        ) {
            return Err(NotOnCard::ListClash);
        }
        Ok(Planned::Refresh(spans))
    }
}

/// Before a submission sent ahead is checked against the flights: decides
/// which of its steps the card does in queue order instead of a settle,
/// and with [`fills_on_card`] counts its fills that meet a flight's writes.
/// The plan of the previous submission is dropped first in any case.
pub(super) fn plan_card_side(runs: &[&HostList]) {
    let _zone = pegasus_tracy::zone!("card_order::plan");
    CARD_PLAN.with(|cell| cell.borrow_mut().clear());
    CARD_COPIES.with(|cell| cell.borrow_mut().clear());
    let any_on = fills_on_card() || copies_on_card() || refreshes_on_card();
    if !any_on {
        return;
    }
    // Card copies go in a list of the card work's own.
    let has_card_work = CARD_WORK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some();
    let (in_air, owners, flying) = {
        let held = line();
        if held.written.is_empty() {
            return;
        }
        let mut flying: Vec<(usize, Arc<Shadow>)> = Vec::new();
        for item in &held.line {
            let Late::Run(flight) = item else {
                continue;
            };
            let declared = flight.back.iter().map(|entry| &entry.0);
            let closed_from = flight.closed.iter().map(|entry| &entry.2);
            for copy in declared.chain(closed_from) {
                let key = key_of(copy);
                if flying.iter().all(|known| known.0 != key) {
                    flying.push((key, Arc::clone(copy)));
                }
            }
        }
        (held.written.clone(), held.written_by_owner.clone(), flying)
    };
    let steps = survey(runs);
    let mut shader_writes: FastMap<usize, Vec<(usize, usize, usize)>> = FastMap::default();
    for step in &steps {
        if step.step_kind == Kind::ShaderWrite && step.names != 0 {
            shader_writes
                .entry(step.names)
                .or_default()
                .push((step.in_list, step.start, step.end));
        }
    }
    // A step that may write title memory anywhere settles whatever else.
    if steps.iter().any(|step| step.step_kind == Kind::Runs) {
        return;
    }
    let mut planner = Planner {
        runs,
        steps,
        in_air,
        owners,
        flying,
        shader_writes,
        sources_read: Vec::new(),
        targets_written: Vec::new(),
    };
    // With fills on the card: how many of this submission's fills meet the
    // flights' writes as it begins.
    let counts_fills = fills_on_card();
    if counts_fills {
        let fills = planner
            .steps
            .iter()
            .filter(|step| step.step_kind == Kind::UploadFill);
        let meeting = fills
            .filter(|step| planner.in_air(step.start, step.end))
            .count();
        add(&FILL_LATE, 3, meeting as u64);
    }
    // The map emptied above, kept for its memory.
    let mut plan = CARD_PLAN.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    for at in 0..planner.steps.len() {
        let step = &planner.steps[at];
        let key = step.key;
        match step.step_kind {
            Kind::UploadFill if fills_on_card() => {
                if planner.in_air(step.start, step.end) {
                    plan.insert(key, planner.fill(at));
                }
            }
            Kind::TitleCopy if copies_on_card() && has_card_work => {
                let (dst, src, len) = (step.start, step.other, step.end - step.start);
                if !planner.in_air(src, src + len) && !planner.in_air(dst, dst + len) {
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                let list = step.in_list;
                let outcome = planner.copy(at);
                #[cfg(feature = "diagnostics")]
                say_blocked_copy(
                    runs[list],
                    (dst, src, len),
                    &planner.owners,
                    outcome.as_ref().err().map(|why| why.text()),
                );
                match outcome {
                    Ok(done) => {
                        plan.insert(key, done);
                    }
                    Err(_) => {
                        add(&CARD_ORDER, 2, 1);
                    }
                }
            }
            Kind::CopyRefresh if refreshes_on_card() && has_card_work => {
                let (start, end, mine) = (step.start, step.end, step.names);
                if mine == 0 || !touches_other(&planner.in_air, &planner.owners, mine, start, end) {
                    continue;
                }
                let Some(copy) = clone_step_shadow(runs, step.in_list, step.index) else {
                    continue;
                };
                let outcome = planner.refresh(at, &copy);
                #[cfg(feature = "diagnostics")]
                say_blocked_refresh(
                    &copy,
                    (start, end),
                    &planner.owners,
                    outcome.as_ref().err().map(|why| why.text()),
                );
                match outcome {
                    Ok(done) => {
                        plan.insert(key, done);
                    }
                    Err(_) => {
                        add(&CARD_ORDER, 5, 1);
                    }
                }
            }
            _ => {}
        }
    }
    CARD_PLAN.with(|cell| *cell.borrow_mut() = plan);
}

/// After the submission's write-watch asking: drops from the plan every
/// step whose source copy the title wrote under the flights' declared
/// writes since the copy took it (`Shadow::stale_why`). There the copy
/// holds older bytes than title memory where the flights' shaders write
/// nothing, and the card would copy those. A fill so dropped becomes a
/// [`Planned::AfterLanding`], done on the CPU once its flights have landed.
/// Returns whether a copy or refresh was dropped (the submission may be
/// blocked now).
pub(super) fn recheck_plan() -> bool {
    // Whether `[at, at + len)` of `copy` still has title changes the copy
    // has not taken; counted in `RECHECK` under `kind`.
    let stale = |copy: &Shadow, at: usize, len: usize, kind: usize| match copy.stale_why(at, len) {
        Some(cause) => {
            add(&RECHECK, kind * 3 + cause, 1);
            true
        }
        None => false,
    };
    CARD_PLAN.with(|cell| {
        let mut plan = cell.borrow_mut();
        let mut demoted: Vec<(usize, Planned)> = Vec::new();
        let mut gone = 0usize;
        plan.retain(|&key, entry| {
            let keep = match entry {
                Planned::Copy(source, _, at, len, _) => !stale(source, *at, *len, 0),
                Planned::Fill(copy, .., list, from, to) => {
                    let fresh = !stale(copy, *from, *to - *from, 2);
                    if !fresh {
                        demoted.push((key, Planned::AfterLanding(*list, *from, *to)));
                    }
                    fresh
                }
                // Every piece is asked (and counted), not just up to the
                // first stale one.
                Planned::Refresh(spans) => {
                    let mut any = false;
                    for (copy, from, to) in spans.iter() {
                        any |= stale(copy, *from, to - from, 1);
                    }
                    !any
                }
                // A wait stays.
                _ => true,
            };
            gone += usize::from(!keep);
            keep
        });
        add(&CARD_ORDER, 6, gone as u64);
        // Fills turned into waits stay in the plan; the rest are gone.
        let copies_or_refreshes_gone = gone > demoted.len();
        plan.extend(demoted);
        copies_or_refreshes_gone
    })
}

/// Diagnostics: a title buffer copy whose bytes flights write, for the
/// first 24 different (destination, source, bytes): the copies on both
/// sides, the flights' writes it meets, up to four pipelines its list
/// binds, and why it is not done on the card, if it is not.
#[cfg(feature = "diagnostics")]
fn say_blocked_copy(
    list: &HostList,
    (into, from, len): (usize, usize, usize),
    owners: &[(usize, usize, usize)],
    refused: Option<&str>,
) {
    static TOLD: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());
    if !first_of(&TOLD, (into, from, len)) {
        return;
    }
    let describe = |at: usize| {
        crate::shadow::find(at as u64, len as u64).map(|copy| {
            let (base, size) = copy.span();
            let place = if copy.carded() { " on the card" } else { "" };
            format!("{base:#x}+{size:#x}{place}")
        })
    };
    let meets = |a: usize, b: usize| (a < from + len && from < b) || (a < into + len && into < b);
    let flights = writes_met(owners, meets);
    let bound: Vec<String> = {
        let names = list.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        names.iter().take(4).map(|name| name.to_string()).collect()
    };
    tracing::debug!(
        into = format_args!("{into:#x}"),
        from = format_args!("{from:#x}"),
        bytes = len,
        source = ?describe(from),
        destination = ?describe(into),
        flights = ?flights,
        pipelines = ?bound,
        carded = refused.is_none(),
        refused = refused.unwrap_or(""),
        "card order: a title buffer copy meets bytes flights' shaders write (first 24 told)"
    );
}

/// Diagnostics: the same for a refresh meeting bytes that a different
/// copy's shaders write (the first 24 different copies and ranges).
#[cfg(feature = "diagnostics")]
fn say_blocked_refresh(
    copy: &Shadow,
    (start, end): (usize, usize),
    owners: &[(usize, usize, usize)],
    refused: Option<&str>,
) {
    static TOLD: std::sync::Mutex<Vec<(u64, usize, usize)>> = std::sync::Mutex::new(Vec::new());
    let (base, size) = copy.span();
    if !first_of(&TOLD, (base, start, end)) {
        return;
    }
    let flights = writes_met(owners, |a, b| a < end && start < b);
    let place = if copy.carded() { " on the card" } else { "" };
    tracing::debug!(
        copy = format_args!("{base:#x}+{size:#x}{place}"),
        id = format_args!("{:#x}", copy as *const Shadow as usize),
        range = format_args!("{start:#x}..{end:#x}"),
        flights = ?flights,
        carded = refused.is_none(),
        refused = refused.unwrap_or(""),
        "card order: a refresh meets bytes another copy's shaders write (first 24 told)"
    );
}

/// Diagnostics: notes `what` among the first 24 told; whether it is new.
#[cfg(feature = "diagnostics")]
fn first_of<T: PartialEq>(told: &std::sync::Mutex<Vec<T>>, what: T) -> bool {
    let mut told = told.lock().unwrap_or_else(|e| e.into_inner());
    if told.len() >= 24 || told.contains(&what) {
        return false;
    }
    told.push(what);
    true
}

/// Diagnostics: the flights' writes `meets` picks, as text.
#[cfg(feature = "diagnostics")]
fn writes_met(
    owners: &[(usize, usize, usize)],
    meets: impl Fn(usize, usize) -> bool,
) -> Vec<String> {
    owners
        .iter()
        .filter(|&&(_, a, b)| meets(a, b))
        .map(|&(owner, a, b)| format!("{a:#x}..{b:#x} by {owner:#x}"))
        .collect()
}
