//! Diagnostics: the textures behind two picture faults that the other frame
//! lines only total. It counts and nothing else; what is drawn is untouched.
//!
//! 1. A stage binds a texture view (a table or list entry the stage names,
//!    see `crate::draw`'s `readable`) whose host texture is short of the
//!    bytes of a level the view covers. A registry texture
//!    (`crate::texevents`) reports the first level its last read found
//!    complete; a texture object fed by the title's events reports whether
//!    its last fill met absent pages ([`bound`]). Rows are by texture, the
//!    most bound first. Shaders that index the heap themselves bind
//!    nothing, so they are not seen.
//! 2. A host slot is built straight away for a registry texture while a
//!    list that may execute before the texture's first copy is still open
//!    (the case `crate::texevents::hold` leaves). These are counted by what
//!    the slot used to show, and among them the ones a submission not yet
//!    finished had bound through a table entry ([`bind`], [`submitted`],
//!    [`in_flight`]): draws that sampled the texture before its bytes.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// What a stage found when it bound a texture view.
#[derive(Clone, Copy)]
enum Finding {
    /// Registry: every covered level complete at its last read.
    Full,
    /// Registry: its first copy still queued at the bind (the queue is
    /// drained before the list runs, so its bytes arrive in time).
    NotDrained,
    /// Registry: no read ever delivered bytes (its uploads were dropped).
    Never,
    /// Registry: a covered level had pages absent at its last read, so
    /// zeros are sampled.
    Missing,
    /// A texture object the title's events feed.
    ObjFed,
    /// Such an object whose last fill met absent pages.
    ObjMissing,
    /// Not a finding of its own: a registry view starting at a level finer
    /// than the host texture holds. The view is clamped to what is held,
    /// so the texture is drawn coarser than the title asked.
    Coarser,
}

pub(crate) const FULL: usize = Finding::Full as usize;
pub(crate) const NOT_DRAINED: usize = Finding::NotDrained as usize;
pub(crate) const NEVER: usize = Finding::Never as usize;
pub(crate) const MISSING: usize = Finding::Missing as usize;
pub(crate) const OBJ_FED: usize = Finding::ObjFed as usize;
pub(crate) const OBJ_MISSING: usize = Finding::ObjMissing as usize;
const COARSER: usize = Finding::Coarser as usize;
const FINDINGS: usize = COARSER + 1;

/// The first level found complete (`crate::texevents`' `present`) of a
/// texture none of whose reads has reached a copy yet.
pub(crate) const NEVER_READ: u32 = !0;
/// The last read found even the smallest level incomplete.
pub(crate) const NONE_THERE: u32 = NEVER_READ - 1;

impl Finding {
    const ALL: [Finding; FINDINGS] = [
        Finding::Full,
        Finding::NotDrained,
        Finding::Never,
        Finding::Missing,
        Finding::ObjFed,
        Finding::ObjMissing,
        Finding::Coarser,
    ];

    fn label(self) -> &'static str {
        match self {
            Finding::Full => "complete",
            Finding::NotDrained => "first copy still queued",
            Finding::Never => "never given bytes",
            Finding::Missing => "covered level with absent pages at its read",
            Finding::ObjFed => "event-fed",
            Finding::ObjMissing => "event-fed, absent pages at its last fill",
            Finding::Coarser => "covers a level finer than held",
        }
    }

    /// Findings that put the texture in the per-texture rows (with
    /// [`Finding::Coarser`], which any finding can carry).
    fn short(kind: usize) -> bool {
        kind == NEVER || kind == MISSING || kind == OBJ_MISSING
    }
}

/// A texture as a row names it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TexKey {
    pub(crate) addr: u64,
    pub(crate) size: u64,
    pub(crate) wide: u64,
    pub(crate) high: u32,
    pub(crate) layers: u32,
    pub(crate) levels: u32,
    pub(crate) dxgi: u32,
    /// A registry texture; otherwise a texture object.
    pub(crate) in_registry: bool,
}

/// What one texture's binds found since the last report.
#[derive(Default)]
struct Sighting {
    binds: [u64; FINDINGS],
    /// The newest bind's covered levels (first, end), the first level the
    /// host texture holds, and the first found complete (registry;
    /// [`NEVER_READ`] or [`NONE_THERE`] possible).
    last: (u32, u32, u32, u32),
}

impl Sighting {
    fn total(&self) -> u64 {
        self.binds.iter().sum()
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

static BY_KIND: [AtomicU64; FINDINGS] = [const { AtomicU64::new(0) }; FINDINGS];
static SIGHTINGS: LazyLock<Mutex<HashMap<TexKey, Sighting>>> = LazyLock::new(Default::default);

/// A stage bound a view covering the title levels `levels` (first, end)
/// and found `seen`. `coarser`: the view starts finer than `held_from`, the
/// first level the host texture holds. `complete_from`: the first level
/// complete at the texture's last read (registry; [`NEVER_READ`],
/// [`NONE_THERE`]; 0 for objects). `describe` is asked only when the bind
/// goes into a texture's sighting.
pub(crate) fn bound(
    seen: usize,
    coarser: bool,
    describe: impl FnOnce() -> TexKey,
    levels: (u32, u32),
    held_from: u32,
    complete_from: u32,
) {
    let slot = seen.min(COARSER);
    BY_KIND[slot].fetch_add(1, Relaxed);
    if coarser {
        BY_KIND[COARSER].fetch_add(1, Relaxed);
    }
    if !coarser && !Finding::short(seen) {
        return;
    }
    let texture = describe();
    let mut sightings = lock(&SIGHTINGS);
    let sighting = sightings.entry(texture).or_default();
    sighting.binds[slot] += 1;
    if coarser {
        sighting.binds[COARSER] += 1;
    }
    sighting.last = (levels.0, levels.1, held_from, complete_from);
}

/// What a slot built from a registry record had shown before (the
/// `SHOWED_` classes of `crate::texevents`), in their order. The last two
/// are held rather than built straight away.
const CLASS_LABELS: [&str; 6] = [
    "this same texture",
    "nothing of the registry",
    "a texture whose record was copied in",
    "a different texture",
    "this texture at other levels, same place",
    "this texture elsewhere",
];
const CLASSES: usize = CLASS_LABELS.len();
/// The class that showed nothing of the registry.
const EMPTY_CLASS: usize = 1;

/// For a slot that showed nothing: whose record it was built from.
#[derive(Clone, Copy)]
enum Whose {
    /// The title's view slot a texture event wrote: a first appearance, or
    /// the slot reused after its texture went.
    Own,
    /// A record copied into the slot.
    CopiedIn,
}

pub(crate) const BEFORE_OWN: u8 = Whose::Own as u8;
pub(crate) const BEFORE_COPIED: u8 = Whose::CopiedIn as u8;

impl Whose {
    const ALL: [Whose; 2] = [Whose::Own, Whose::CopiedIn];

    fn label(self) -> &'static str {
        match self {
            Whose::Own => "its own record (from an event)",
            Whose::CopiedIn => "a copied record",
        }
    }
}

/// Where [`exposed`] counts. Each slot is a pair: every case, and of them
/// those bound by a list in flight.
mod slot {
    use super::{CLASSES, Whose};
    /// Built straight away, by class.
    pub(super) const BUILT: usize = 0;
    /// Of "a different texture": the slot's old view but for its address
    /// (same description and first level: a fresh range swapped in or
    /// dropped as the title writes it) ...
    pub(super) const MOVED: usize = BUILT + CLASSES;
    /// ... and of those, the old texture still in the registry (it could
    /// have stood in).
    pub(super) const MOVED_LIVE: usize = MOVED + 1;
    /// Of "nothing", by whose record.
    pub(super) const EMPTY_FROM: usize = MOVED_LIVE + 1;
    /// Holds begun while exposed (reads the hold kept on the old texture).
    pub(super) const HOLDS: usize = EMPTY_FROM + Whose::ALL.len();
    /// Of the holds, the slot's old view but for its address.
    pub(super) const HOLDS_MOVED: usize = HOLDS + 1;
    pub(super) const COUNT: usize = HOLDS_MOVED + 1;
}

static EXPOSURE: [[AtomicU64; 2]; slot::COUNT] =
    [const { [const { AtomicU64::new(0) }; 2] }; slot::COUNT];
/// Built straight away and bound in flight, since the start; the first 16 are named.
static WARNED: AtomicU64 = AtomicU64::new(0);

fn tick(at: usize, flying: bool) {
    let [every, in_flight] = &EXPOSURE[at];
    every.fetch_add(1, Relaxed);
    if flying {
        in_flight.fetch_add(1, Relaxed);
    }
}

/// A host slot was built straight away (`holding` false) or held
/// (`holding` true) from a registry record while a list that may run before
/// the new texture's copy was open. `shown`: what the slot showed;
/// `same_view`: its old view is the new one but for the address, with
/// whether the old texture is still in the registry; `record`: for
/// "nothing", whose record ([`BEFORE_OWN`], [`BEFORE_COPIED`]); `flying`: a
/// list of an unfinished submission had bound the slot ([`in_flight`]).
/// The first 16 built straight away while in flight are logged with
/// `naming`.
pub(crate) fn exposed(
    shown: usize,
    holding: bool,
    same_view: Option<bool>,
    record: u8,
    flying: bool,
    naming: impl FnOnce() -> String,
) {
    if holding {
        tick(slot::HOLDS, flying);
        if same_view.is_some() {
            tick(slot::HOLDS_MOVED, flying);
        }
        return;
    }
    let shown = shown.min(CLASSES - 1);
    tick(slot::BUILT + shown, flying);
    if let Some(old_still_live) = same_view {
        tick(slot::MOVED, flying);
        if old_still_live {
            tick(slot::MOVED_LIVE, flying);
        }
    }
    if shown == EMPTY_CLASS {
        tick(
            slot::EMPTY_FROM + usize::from(record).min(Whose::ALL.len() - 1),
            flying,
        );
    }
    if flying && WARNED.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            showed = CLASS_LABELS[shown],
            texture = %naming(),
            "texture events: a slot was built straight away for a texture whose copy had not run yet, and an \
             unfinished submission's list had bound that slot, so a draw sampled the texture before its bytes"
        );
    }
}

/// Per list (its address): the title view slots its table entries bound
/// since its last reset, in bind order with repeats in a row dropped.
static LIST_SLOTS: LazyLock<Mutex<HashMap<usize, Vec<u64>>>> = LazyLock::new(Default::default);
/// Per title view slot (its record's handle): the two newest submissions
/// whose lists bound it, newest first.
static SLOT_RUNS: LazyLock<Mutex<HashMap<u64, [u64; 2]>>> = LazyLock::new(Default::default);

/// A draw recorded in `recorder` (a list) bound the title view slot
/// `slot` through a table entry, so the list reads the slot's host copy
/// when it executes. (A list entry is a copy the list makes at the bind;
/// later writes to the title's slot never reach it, so those are not
/// noted.)
pub(crate) fn bind(recorder: usize, slot: u64) {
    let mut lists = lock(&LIST_SLOTS);
    let bound = lists.entry(recorder).or_default();
    if bound.last() != Some(&slot) {
        bound.push(slot);
    }
}

/// The list `recorder` was reset: what it bound is forgotten.
pub(crate) fn reset(recorder: usize) {
    lock(&LIST_SLOTS).remove(&recorder);
}

/// The list `recorder` executes in `submission`: each slot it bound
/// remembers that.
pub(crate) fn submitted(recorder: usize, submission: u64) {
    // Copied out so the two locks are never held together.
    let bound = lock(&LIST_SLOTS)
        .get(&recorder)
        .filter(|b| !b.is_empty())
        .cloned();
    let Some(bound) = bound else { return };
    let mut runs = lock(&SLOT_RUNS);
    for slot in bound {
        let [newest, older] = runs.entry(slot).or_default();
        if *newest != submission {
            *older = *newest;
            *newest = submission;
        }
    }
}

/// Whether a list of a submission later than the last finished one and
/// earlier than `copy_ahead_of` (the first submission the new texture's
/// copy runs before) bound the title view slot `slot`.
pub(crate) fn in_flight(slot: u64, copy_ahead_of: u64) -> bool {
    let done = crate::host::finished_through();
    let runs = lock(&SLOT_RUNS);
    runs.get(&slot)
        .is_some_and(|pair| pair.iter().any(|&n| done < n && n < copy_ahead_of))
}

/// The first level found complete, as a sighting prints it.
fn complete_text(level: u32) -> String {
    match level {
        NEVER_READ => "(nothing read yet)".into(),
        NONE_THERE => "nowhere".into(),
        level => format!("{level}"),
    }
}

/// One texture's sighting: where and what it is, the newest bind's levels,
/// then each shortfall found, per frame.
fn sighting_text(texture: &TexKey, sighting: &Sighting, per_frame: &dyn Fn(u64) -> f64) -> String {
    let (first, end, held_from, complete_from) = sighting.last;
    use std::fmt::Write as _;
    let shortfalls = Finding::ALL
        .iter()
        .enumerate()
        .filter(|&(k, _)| sighting.binds[k] != 0 && (k == COARSER || Finding::short(k)));
    let found = crate::hostmem::report_list(shortfalls, ", ", "", |out, (k, finding)| {
        write!(
            out,
            "{} {:.1}",
            finding.label(),
            per_frame(sighting.binds[k])
        )
    });
    format!(
        "{} at {:#x} ({:#x} bytes, {}x{}x{}, format {}, {} levels) bound for levels {} to {}, host holds from {}, \
         complete from {}: {}",
        if texture.in_registry {
            "registry texture"
        } else {
            "texture object"
        },
        texture.addr,
        texture.size,
        texture.wide,
        texture.high,
        texture.layers,
        texture.dxgi,
        texture.levels,
        first,
        end.saturating_sub(1),
        held_from,
        complete_text(complete_from),
        found,
    )
}

/// The two frame lines, per frame over `frames_spanned`. The bind counts,
/// the sightings, the counts by class and by record are taken every time;
/// the other exposure pairs only when the second line is logged.
pub(crate) fn report(frames_spanned: f64) {
    let per_frame = |n: u64| n as f64 / frames_spanned;
    let kinds: [u64; FINDINGS] = std::array::from_fn(|k| BY_KIND[k].swap(0, Relaxed));
    let mut sightings: Vec<(TexKey, Sighting)> =
        std::mem::take(&mut *lock(&SIGHTINGS)).into_iter().collect();
    sightings.sort_unstable_by_key(|(texture, sighting)| (Reverse(sighting.total()), texture.addr));
    // The most bound textures by name; the rest only count.
    const NAMED: usize = 16;
    let listed: Vec<String> = sightings
        .iter()
        .take(NAMED)
        .map(|(t, s)| sighting_text(t, s, &per_frame))
        .collect();
    tracing::debug!(
        "  texture levels per frame, views stages bound (table and list entries they name; shaders indexing the \
         heap are unseen): registry textures complete {:.1}, with the first copy still queued (drained before the \
         list) {:.1}; short of a covered level's bytes: never given any (uploads dropped) {:.2}, pages absent at \
         the last read (zeros sampled) {:.2}; covering a level finer than the host holds (clamped, drawn coarser) \
         {:.2}; event-fed texture objects {:.1}, with pages absent at the last fill {:.2}; textures, most bound \
         first, {} of them: [{}]",
        per_frame(kinds[FULL]),
        per_frame(kinds[NOT_DRAINED]),
        per_frame(kinds[NEVER]),
        per_frame(kinds[MISSING]),
        per_frame(kinds[COARSER]),
        per_frame(kinds[OBJ_FED]),
        per_frame(kinds[OBJ_MISSING]),
        sightings.len(),
        listed.join("; "),
    );
    let pair = |at: usize| {
        let [every, in_flight] = EXPOSURE[at].each_ref().map(|n| n.swap(0, Relaxed));
        format!("{:.2} ({:.2})", per_frame(every), per_frame(in_flight))
    };
    let by_class = CLASS_LABELS
        .iter()
        .enumerate()
        .map(|(i, label)| format!("{label} {}", pair(slot::BUILT + i)))
        .collect::<Vec<_>>();
    let by_record = Whose::ALL
        .iter()
        .enumerate()
        .map(|(i, r)| format!("{} {}", r.label(), pair(slot::EMPTY_FROM + i)))
        .collect::<Vec<_>>();
    tracing::debug!(
        "  texture events per frame, slots built straight away for a registry texture while a list that may run \
         before its copy was open (what holds leave), and in brackets those an unfinished submission's list had \
         bound through a table entry (sampled before the copy; shaders indexing the heap are unseen), by what the \
         slot had shown: [{}]; of \"a different texture\", the old view but for its address (same description \
         and first level: a fresh range swapped in, which is held now, so none expected) {}, and of those with \
         the old texture still in the registry {}; of \"nothing\", by whose record: [{}]; holds begun while so \
         exposed {} (in brackets: reads the hold kept on the old texture), and of them the old view but for its \
         address {}",
        by_class.join(", "),
        pair(slot::MOVED),
        pair(slot::MOVED_LIVE),
        by_record.join(", "),
        pair(slot::HOLDS),
        pair(slot::HOLDS_MOVED),
    );
}

#[cfg(test)]
mod pins;
