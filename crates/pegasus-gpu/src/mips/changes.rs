//! A handle's level set and the changes that move it.
//!
//! Every change of the levels a handle holds (the hand-out's first, then
//! each [`set_levels`]) gets its own host texture of the levels from its
//! first one down. Changes finish strictly in the order they were opened,
//! each once it was [`issued`] and all its reads were detiled. Finishing
//! copies the levels it keeps on the card from the texture shown so far,
//! then makes its texture the one shown; the drain rebuilds the slots that
//! show the handle after those copies. This order is what keeps streamed
//! levels from popping: do not let a later change overtake an earlier one.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::detile::{Detiled, Piece, copyable, host_sub, layout_layers};
use super::given_up::{self, AsyncShrinkJob, GivenUpTracker};
use super::loaded::LoadedState;
use super::report::{Doubt, Tally, doubt, tally};
use super::stock::{Hashes, Name, Stock, kept_check};
use super::{
    DrainStep, HANDLE, Layer, PlainLevel, RangeAsk, RangeKind, lock_drain_and_append, push_drain,
    with_layer,
};
use crate::hyperion_dstorage::{self, HyperionChangePlan};
use crate::texevents::{self, LevelShape, RegistryTexture};

/// Order-independent `PEGASUS_HYPERION_CHECK=1` parity tracker comparing Hyperion `.pgtx`
/// piece hashes against stock Xbox BCPack/detile piece hashes.
#[derive(Default)]
pub(crate) struct HyperionCheckPair {
    entry_hash: u64,
    hyperion: BTreeMap<Piece, u64>,
    stock: BTreeMap<Piece, u64>,
    compared: BTreeSet<Piece>,
}

impl HyperionCheckPair {
    pub(super) fn new(entry_hash: u64) -> Self {
        Self {
            entry_hash,
            hyperion: BTreeMap::new(),
            stock: BTreeMap::new(),
            compared: BTreeSet::new(),
        }
    }

    pub(crate) fn record_hyperion(&mut self, handle: u64, pieces: &[(Piece, u64)]) {
        for &(piece, hash) in pieces {
            self.hyperion.insert(piece, hash);
        }
        self.reconcile(handle);
    }

    pub(super) fn record_stock(&mut self, handle: u64, pieces: &[(Piece, u64)]) {
        for &(piece, hash) in pieces {
            self.stock.insert(piece, hash);
        }
        self.reconcile(handle);
    }

    fn reconcile(&mut self, handle: u64) {
        let mut newly_checked = Vec::new();
        for (&piece, &h_hash) in &self.hyperion {
            if self.compared.contains(&piece) {
                continue;
            }
            if let Some(&s_hash) = self.stock.get(&piece) {
                newly_checked.push((piece, h_hash, s_hash));
            }
        }
        for (piece, h_hash, s_hash) in newly_checked {
            self.compared.insert(piece);
            let matched = h_hash == s_hash;
            hyperion_dstorage::record_global_check(matched);
            if !matched {
                tracing::warn!(
                    handle = format_args!("{handle:#x}"),
                    entry_hash = format_args!("{:#018x}", self.entry_hash),
                    mip = piece.0,
                    slice = piece.1,
                    hyperion_hash = format_args!("{h_hash:#018x}"),
                    stock_hash = format_args!("{s_hash:#018x}"),
                    "hyperion: PEGASUS_HYPERION_CHECK content hash mismatch vs stock detile"
                );
            }
        }
    }
}

/// Lock-free completion gate tying a title mip-residency job's sequence slot
/// (`job + 0x58`) to every asynchronous Hyperion `.pgtx` load opened during that job.
///
/// While any Hyperion load for the job is in flight, `job + 0x58` holds `u64::MAX`
/// so the title's `jobs_reading_drain` (`completed_seq() >= *(job + 0x58)`) waits
/// asynchronously instead of running `hook_swap_in` before reads land. Once the final
/// Hyperion load finishes [`hyperion_filled`] (settling into `texevents::PLACEMENTS`
/// and `DRAIN`) and [`finish_residency_job`] arms the slot, the final `release_one`
/// atomically publishes `target_seq` with `Ordering::Release`.
pub(crate) struct HyperionJobGate {
    remaining: AtomicU32,
    job_seq_slot: AtomicUsize,
    target_seq: AtomicU64,
}

impl HyperionJobGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            // Starts at 1 for the residency-job builder sentinel released in `finish_residency_job`.
            remaining: AtomicU32::new(1),
            job_seq_slot: AtomicUsize::new(0),
            target_seq: AtomicU64::new(0),
        })
    }

    fn acquire(self: &Arc<Self>) -> JobGateGuard {
        self.remaining.fetch_add(1, Ordering::AcqRel);
        JobGateGuard(Some(Arc::clone(self)))
    }

    fn release_one(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let seq_ptr = self.job_seq_slot.load(Ordering::Acquire);
            if seq_ptr != 0 {
                let seq = self.target_seq.load(Ordering::Relaxed);
                // SAFETY: `seq_ptr` points to the live title mip-job's 8-byte-aligned
                // sequence field (`job + 0x58`), which stays pinned on `jobs_reading`
                // until a non-`u64::MAX` sequence value is published here.
                unsafe {
                    (*(seq_ptr as *const AtomicU64)).store(seq, Ordering::Release);
                }
            }
        }
    }

    fn arm_and_release_builder(&self, job_seq_addr: usize, issued_seq: u64) {
        self.target_seq.store(issued_seq, Ordering::Relaxed);
        self.job_seq_slot.store(job_seq_addr, Ordering::Release);
        self.release_one();
    }
}

/// RAII token held by a dispatched Hyperion load until [`hyperion_filled`] returns.
pub(crate) struct JobGateGuard(Option<Arc<HyperionJobGate>>);

impl Drop for JobGateGuard {
    fn drop(&mut self) {
        if let Some(gate) = self.0.take() {
            gate.release_one();
        }
    }
}

thread_local! {
    static ACTIVE_JOB_GATE: RefCell<Option<Arc<HyperionJobGate>>> = const { RefCell::new(None) };
}

fn acquire_active_job_gate() -> Option<JobGateGuard> {
    ACTIVE_JOB_GATE.with(|cell| cell.borrow().as_ref().map(HyperionJobGate::acquire))
}

/// Opens a Hyperion completion gate for the title mip-residency job starting on
/// the current thread (`hook_residency_update`). Zero-overhead no-op when
/// Hyperion packs are not mounted.
pub fn begin_residency_job() {
    if !hyperion_dstorage::is_global_active() {
        return;
    }
    ACTIVE_JOB_GATE.with(|cell| {
        *cell.borrow_mut() = Some(HyperionJobGate::new());
    });
}

/// Arms `job_seq_addr` (`job + 0x58`, currently holding `u64::MAX` on `jobs_reading`)
/// to receive `issued_seq` once every Hyperion load started during the current
/// residency job has settled. If zero Hyperion loads were started (or all already
/// settled), publishes `issued_seq` synchronously right away.
///
/// # Safety
/// `job_seq_addr` must point to a valid 8-byte-aligned `u64` field (`job + 0x58`)
/// that remains live until `issued_seq` is published into it.
pub unsafe fn finish_residency_job(job_seq_addr: usize, issued_seq: u64) {
    let gate = ACTIVE_JOB_GATE.with(|cell| cell.borrow_mut().take());
    if let Some(gate) = gate {
        gate.arm_and_release_builder(job_seq_addr, issued_seq);
    } else if job_seq_addr != 0 {
        // SAFETY: Caller guarantees `job_seq_addr` is a live aligned `u64` slot.
        unsafe {
            (*(job_seq_addr as *const AtomicU64)).store(issued_seq, Ordering::Release);
        }
    }
}

/// Async Hyperion work queued by [`open`] and dispatched **outside** `LAYER` lock.
struct HyperionDispatch {
    change_number: u64,
    hosted: Arc<RegistryTexture>,
    plan: HyperionChangePlan,
    check_pair: Option<Arc<Mutex<HyperionCheckPair>>>,
    gate_guard: Option<JobGateGuard>,
}

/// The texture a handle shows now, and what the store knows of it.
pub(super) struct Showing {
    pub(super) first: u32,
    pub(super) form: Arc<LevelShape>,
    pub(super) texture: Arc<RegistryTexture>,
    /// The store's name for it while the handle counts as one of its users.
    pub(super) name: Option<Name>,
    /// Every piece of its levels was filled.
    pub(super) whole: bool,
    pub(super) hashes: Option<Arc<Hashes>>,
}

/// Where a change's texture comes from.
enum Origin {
    /// Its own reads, with their content hashes (only under the check).
    Reads(Hashes),
    /// A texture of the store, with the hashes it was filled with.
    Stored(Option<Arc<Hashes>>),
    /// Served asynchronously from a baked Hyperion `.pgtx` pack.
    Hyperion {
        hashes: Hashes,
        check_pair: Option<Arc<Mutex<HyperionCheckPair>>>,
    },
    /// Phase 4C `given_up`: deferred mip drop keeping the larger backing texture live.
    DeferredShrink {
        backing_first: u32,
        given_up_bytes: u64,
    },
    /// Phase 4C `given_up`: instant zero-copy upgrade covered by the live backing texture.
    DeferredUpgrade { new_given_up_bytes: u64 },
}

pub(super) struct Change {
    pub(super) number: u64,
    /// The first title level held once it finishes.
    pub(super) first: u32,
    /// Levels the handle lacked before, `[from, to)`: empty for a drop.
    pub(super) brings: (u32, u32),
    /// None when no layout is known or the host makes no texture.
    pub(super) texture: Option<(Arc<LevelShape>, Arc<RegistryTexture>)>,
    /// Reads not yet landed and detiled.
    pub(super) outstanding: u32,
    pub(super) all_asked: bool,
    filled: BTreeSet<Piece>,
    pub(super) name: Option<Name>,
    origin: Origin,
}

impl Change {
    pub(super) fn found(&self) -> bool {
        matches!(self.origin, Origin::Stored(_))
    }

    pub(super) fn is_hyperion(&self) -> bool {
        matches!(self.origin, Origin::Hyperion { .. })
    }

    pub(super) fn is_deferred(&self) -> bool {
        matches!(
            self.origin,
            Origin::DeferredShrink { .. } | Origin::DeferredUpgrade { .. }
        )
    }

    pub(super) fn hyperion_check_pair(&self) -> Option<Arc<Mutex<HyperionCheckPair>>> {
        match &self.origin {
            Origin::Hyperion { check_pair, .. } => check_pair.clone(),
            _ => None,
        }
    }

    pub(super) fn stored_hashes(&self) -> Option<Arc<Hashes>> {
        match &self.origin {
            Origin::Stored(hashes) => hashes.clone(),
            Origin::Reads(_)
            | Origin::Hyperion { .. }
            | Origin::DeferredShrink { .. }
            | Origin::DeferredUpgrade { .. } => None,
        }
    }
}

/// Level 0 for a texture the title's CPU reads.
#[derive(Default)]
pub(super) struct Level0 {
    slices: BTreeMap<u32, Vec<u8>>,
    image: Option<PlainLevel>,
}

/// Everything known about one live handle.
pub(super) struct HandleState {
    pub(super) range: RangeAsk,
    /// `range.desc` reduced to the words views are compared on
    /// (`placed_desc_key` in `crate::resource`).
    pub(super) key: [u32; 14],
    pub(super) showing: Option<Showing>,
    /// First level of the newest change.
    pub(super) aim: u32,
    /// Changes not finished, oldest first.
    pub(super) open_changes: VecDeque<Change>,
    numbered: u64,
    /// Monotonic generation guard bumped on every residency change/release so
    /// asynchronous `given_up` shrinks never race live upgrades or destruction.
    pub(super) shrink_gen: u64,
    level0: Level0,
    /// Only for a loaded handle.
    pub(super) loaded: Option<Box<LoadedState>>,
}

impl HandleState {
    pub(super) fn new(asked: RangeAsk, key: [u32; 14], loaded: Option<Box<LoadedState>>) -> Self {
        Self {
            aim: asked.first_level,
            range: asked,
            key,
            showing: None,
            open_changes: VecDeque::with_capacity(2),
            numbered: 0,
            shrink_gen: 0,
            level0: Level0::default(),
            loaded,
        }
    }

    fn waiting_on_reads(&self) -> bool {
        self.open_changes.iter().any(|c| c.outstanding > 0)
    }
}

/// The texture for a change the store did not answer. Under test, when
/// [`super::pins::UNHOSTED`] is on, a texture that is only described.
fn fresh_texture(shape: &LevelShape) -> Option<Arc<RegistryTexture>> {
    #[cfg(test)]
    if super::pins::UNHOSTED.with(std::cell::Cell::get) {
        return Some(RegistryTexture::unhosted(shape));
    }
    RegistryTexture::for_handle(shape)
}

/// Opens a change of `held` to the levels from `first`, bringing `brings`;
/// answered from the store when it has the texture by name, or asynchronously
/// from baked Hyperion `.pgtx` packs when matched.
fn open(
    store: &mut Stock,
    held: &mut HandleState,
    first: u32,
    brings: (u32, u32),
) -> Option<HyperionDispatch> {
    let shape = crate::texevents::handle_shape(&held.key, first);
    let name = match held.range.content_name {
        Some(content) if !held.range.cpu_reads_level0 => Some(Name {
            path: content.path_hash,
            index: content.index,
            first,
        }),
        _ => None,
    };
    let stored = match (&shape, name) {
        (Some(_), Some(name)) => store.take_user(name, &held.key, held.range.texinfo_label),
        _ => None,
    };

    let change_number = held.numbered;
    let mut dispatch: Option<HyperionDispatch> = None;
    let mut initial_outstanding = 0u32;

    let (hosted, origin) = match stored {
        Some((hosted, hashes)) => (Some(hosted), Origin::Stored(hashes)),
        None => {
            let hyperion_match = if !held.range.cpu_reads_level0
                && brings.0 < brings.1
                && held.range.name_hash != 0
                && hyperion_dstorage::is_global_active()
            {
                shape.as_deref().and_then(|s| {
                    let plan =
                        hyperion_dstorage::can_serve_change(held.range.name_hash, s, brings)?;
                    let tex = if plan.use_direct_gpu {
                        RegistryTexture::for_hyperion_direct(s)?
                    } else {
                        fresh_texture(s)?
                    };
                    Some((tex, plan))
                })
            } else {
                None
            };

            if let Some((tex, plan)) = hyperion_match {
                let check_pair = hyperion_dstorage::check_mode()
                    .then(|| Arc::new(Mutex::new(HyperionCheckPair::new(held.range.name_hash))));
                initial_outstanding = 1;
                dispatch = Some(HyperionDispatch {
                    change_number,
                    hosted: Arc::clone(&tex),
                    plan,
                    check_pair: check_pair.clone(),
                    gate_guard: acquire_active_job_gate(),
                });
                (
                    Some(tex),
                    Origin::Hyperion {
                        hashes: Hashes::new(),
                        check_pair,
                    },
                )
            } else {
                (
                    shape.as_deref().and_then(fresh_texture),
                    Origin::Reads(Hashes::new()),
                )
            }
        }
    };
    let known_layout = shape.is_some();
    if !known_layout {
        let (texinfo, class) = (held.range.texinfo_label, held.range.class_key);
        doubt(Doubt::Misplaced, || {
            format!(
                "no console layout for texinfo {texinfo:#x} (class {class:#x}); its levels are never uploaded"
            )
        });
    }
    held.numbered += 1;
    held.aim = first;
    held.open_changes.push_back(Change {
        number: change_number,
        first,
        brings,
        texture: shape.zip(hosted),
        outstanding: initial_outstanding,
        all_asked: false,
        filled: BTreeSet::new(),
        name,
        origin,
    });
    dispatch
}

/// A new handle for `range`, its first change filling a host texture and
/// open until [`issued`]. Never 0.
pub fn hand_out(asked: &RangeAsk) -> u64 {
    tally(
        if asked.kind == RangeKind::InPlace {
            Tally::InPlaceOut
        } else {
            Tally::WholeOut
        },
        1,
    );
    let key = crate::resource::placed_desc_key(&asked.console_desc);
    if !asked.cpu_reads_level0 && asked.content_name.is_none() {
        let label = asked.texinfo_label;
        doubt(Doubt::KeptUnnamed, || {
            format!("texinfo {label:#x} has no content name; its textures are never kept")
        });
    }
    let mut held = HandleState::new(*asked, key, None);
    let levels = crate::texevents::handle_shape(&key, 0).map_or(0, |s| s.layout().desc.mips);
    let first = asked.first_level;
    let (handle, dispatch) = with_layer(|layer| {
        let dispatch = open(
            &mut layer.store,
            &mut held,
            first,
            (first, levels.max(first)),
        );
        (layer.admit(held), dispatch)
    });
    if handle != HANDLE
        && let Some(job) = dispatch
        && let Err(gate_guard) = hyperion_dstorage::enqueue_change_load(
            handle,
            job.change_number,
            job.hosted,
            job.plan,
            job.check_pair,
            job.gate_guard,
        )
    {
        hyperion_filled(handle, job.change_number, None, Vec::new(), Vec::new());
        drop(gate_guard);
    }
    handle
}

/// Moves the in-place handle's level set to the levels from `first`: fewer
/// levels than now is a growth whose reads follow, more is a drop with no
/// reads. Until the change finishes the handle shows what it showed; an
/// earlier change may still be waiting, and they finish in order.
pub fn set_levels(id: u64, first: u32) {
    let handle = id;
    let dispatch = with_layer(|layer| {
        let held = match layer.mip(handle) {
            Ok(found) => found,
            Err(why) => {
                doubt(why, || format!("set_levels({handle:#x}, {first})"));
                return None;
            }
        };
        let was = held.aim;
        tally(
            if first < was {
                Tally::Grown
            } else {
                Tally::Shrunk
            },
            1,
        );
        let Ok(held) = layer.table.get(handle) else {
            return None;
        };

        // Phase 4C `given_up` zero-copy upgrade: if the live backing texture STILL covers
        // `first` (whether currently tracked in `layer.given_up` or with an async shrink
        // still in flight off-lock), satisfy instantly with zero reads and zero GPU copies,
        // and bump `shrink_gen` so any in-flight async shrink aborts cleanly!
        if first < was
            && held.open_changes.is_empty()
            && let Some(showing) = held.showing.as_ref()
            && first >= showing.first
        {
            let new_given_up_bytes = if first == showing.first {
                0
            } else {
                given_up::estimate_given_up_bytes(&held.key, &showing.form, &showing.texture, first)
                    .unwrap_or(0)
            };
            held.shrink_gen = held.shrink_gen.wrapping_add(1);
            let change_number = held.numbered;
            held.numbered += 1;
            held.aim = first;
            held.open_changes.push_back(Change {
                number: change_number,
                first,
                brings: (first, first),
                texture: Some((Arc::clone(&showing.form), Arc::clone(&showing.texture))),
                outstanding: 0,
                all_asked: false,
                filled: BTreeSet::new(),
                name: None,
                origin: Origin::DeferredUpgrade { new_given_up_bytes },
            });
            return None;
        }

        // Phase 4C `given_up` deferred mip drop: when lowering residency (`first > was`)
        // under a positive unified retention budget, keep the existing larger texture live
        // instead of allocating and copying immediately.
        if first > was
            && given_up::is_enabled()
            && held.open_changes.is_empty()
            && !held.range.cpu_reads_level0
            && let Some(showing) = held.showing.as_ref()
            && first > showing.first
        {
            let ceiling = layer.store.unified_ceiling();
            if ceiling > 0
                && let Some(delta) = given_up::estimate_given_up_bytes(
                    &held.key,
                    &showing.form,
                    &showing.texture,
                    first,
                )
                && delta > 0
                && delta <= ceiling
            {
                let backing_first = showing.first;
                held.shrink_gen = held.shrink_gen.wrapping_add(1);
                let change_number = held.numbered;
                held.numbered += 1;
                held.aim = first;
                held.open_changes.push_back(Change {
                    number: change_number,
                    first,
                    brings: (first, first),
                    texture: Some((Arc::clone(&showing.form), Arc::clone(&showing.texture))),
                    outstanding: 0,
                    all_asked: false,
                    filled: BTreeSet::new(),
                    name: None,
                    origin: Origin::DeferredShrink {
                        backing_first,
                        given_up_bytes: delta,
                    },
                });
                return None;
            }
        }

        // Regular growth/drop path: bump shrink generation and cancel any deferred shrink.
        held.shrink_gen = held.shrink_gen.wrapping_add(1);
        layer.given_up.cancel(handle);
        open(&mut layer.store, held, first, (first, was.max(first)))
    });
    if let Some(job) = dispatch
        && let Err(gate_guard) = hyperion_dstorage::enqueue_change_load(
            handle,
            job.change_number,
            job.hosted,
            job.plan,
            job.check_pair,
            job.gate_guard,
        )
    {
        hyperion_filled(handle, job.change_number, None, Vec::new(), Vec::new());
        drop(gate_guard);
    }
}

/// Whether the front end should read for the handle's waiting change. Not
/// when the store or Hyperion answered it, unless the corresponding parity
/// check wants the stock bytes anyway. An unknown handle reads (and
/// [`super::read_into`] logs it).
pub fn wants_reads(id: u64) -> bool {
    with_layer(|layer| {
        let Ok(held) = layer.mip(id) else { return true };
        let skip = held.open_changes.back().is_some_and(|c| {
            !c.all_asked
                && (c.is_deferred()
                    || (c.found() && !kept_check())
                    || (c.is_hyperion() && !hyperion_dstorage::check_mode()))
        });
        !skip
    })
}

/// All reads of the handle's newest unissued change have been requested;
/// it finishes once they land (now, if there were none).
pub fn issued(id: u64) {
    let handle = id;
    let shrink_jobs = with_layer(|layer| {
        if let Err(reason) = layer.mip(handle) {
            doubt(reason, || format!("issued({handle:#x})"));
            return Vec::new();
        }
        let Ok(held) = layer.table.get(handle) else {
            return Vec::new();
        };
        let Some(change) = held.open_changes.iter_mut().rev().find(|c| !c.all_asked) else {
            doubt(Doubt::NoChange, || {
                format!("issued({handle:#x}) with nothing waiting")
            });
            return Vec::new();
        };
        change.all_asked = true;
        let check_overflow = settle(&mut layer.store, &mut layer.given_up, handle, held);
        if check_overflow {
            let ceiling = layer.store.unified_ceiling();
            collect_overflow_shrink_jobs(layer, ceiling, 8)
        } else {
            Vec::new()
        }
    });
    given_up::dispatch_async_shrinks(shrink_jobs);
}

/// Whether a read into the handle has yet to land. The title's
/// `tex_mip_release_ready_q` and `tex_mip_drop_ready_q` answer true when
/// this is false.
pub fn reads_pending(id: u64) -> bool {
    with_layer(|layer| match layer.mip(id) {
        Ok(held) => held.waiting_on_reads(),
        Err(reason) => {
            doubt(reason, || format!("reads_pending({id:#x})"));
            false
        }
    })
}

/// The title gave the handle up. Its texture goes once no submission in
/// flight and no slot uses it.
pub fn release(id: u64) {
    let handle = id;
    with_layer(|layer| {
        let early = match layer.mip(handle) {
            Ok(held) => held.waiting_on_reads(),
            Err(why) => return doubt(why, || format!("release({handle:#x})")),
        };
        if early {
            doubt(Doubt::Unlanded, || {
                format!("handle {handle:#x} released before its reads landed; they are dropped")
            });
        }
        tally(Tally::ReleasedMips, 1);
        if let Ok(held) = layer.table.get(handle) {
            held.shrink_gen = held.shrink_gen.wrapping_add(1);
            drop_users(&mut layer.store, held);
        }
        layer.evict(handle);
    });
}

/// `held` stops using the store's textures: those of its answered changes
/// and the one it shows.
pub(super) fn drop_users(store: &mut Stock, held: &HandleState) {
    for change in &held.open_changes {
        if let (true, Some(name), Some((_, hosted))) =
            (change.found(), change.name, &change.texture)
        {
            store.drop_user(name, hosted);
        }
    }
    if let Some(shown) = &held.showing
        && let Some(name) = shown.name
    {
        store.drop_user(name, &shown.texture);
    }
}

/// Level 0 as a plain image, for a handle given out with
/// [`RangeAsk::cpu_reads_level0`]; none until every slice of it was detiled.
pub fn cpu_image(id: u64) -> Option<PlainLevel> {
    with_layer(|layer| match layer.mip(id) {
        Ok(held) => held.level0.image.clone(),
        Err(reason) => {
            doubt(reason, || format!("cpu_image({id:#x})"));
            None
        }
    })
}

/// A buffer of change `number` of `owner` was detiled into `made`: queue
/// its upload, keep its level-0 image, and let the change move on. The
/// upload is queued under the handles' lock, ahead of any finish it allows.
pub(super) fn filled(
    layer: &mut Layer,
    handle: u64,
    number: u64,
    form: &LevelShape,
    made: Detiled,
    origin: (RangeKind, bool),
) {
    let Ok(held) = layer.table.get(handle) else {
        return;
    };
    if let Some(upload) = made.upload {
        push_drain(upload);
    }
    held.level0.slices.extend(made.level0);
    if held.range.cpu_reads_level0 && held.level0.image.is_none() {
        held.level0.image = level0_image(&mut held.level0.slices, form.layout());
    }
    let Some(change) = held.open_changes.iter_mut().find(|c| c.number == number) else {
        return;
    };
    change.filled.extend(made.pieces);
    if let Origin::Reads(hashes) = &mut change.origin {
        hashes.extend(
            made.hashes
                .into_iter()
                .map(|(piece, hash)| (piece, (hash, origin.0, origin.1))),
        );
    }
    change.outstanding -= 1;
    let _ = settle(&mut layer.store, &mut layer.given_up, handle, held);
}

/// Called by the Hyperion streaming worker once an async `.pgtx` load for
/// `(handle, number)` finishes. Safe if `handle` was released or evicted early.
pub(crate) fn hyperion_filled(
    handle: u64,
    number: u64,
    upload: Option<DrainStep>,
    pieces: Vec<Piece>,
    piece_hashes: Vec<(Piece, u64)>,
) {
    with_layer(|layer| {
        let Ok(held) = layer.table.get(handle) else {
            // Handle released/evicted while Hyperion worker was in flight: drop cleanly.
            return;
        };
        if let Some(step) = upload {
            push_drain(step);
        }
        let kind = held.range.kind;
        let shifted = held.range.starts_at_first;
        let Some(change) = held.open_changes.iter_mut().find(|c| c.number == number) else {
            return;
        };
        change.filled.extend(pieces);
        if let Origin::Hyperion { hashes, .. } = &mut change.origin {
            hashes.extend(
                piece_hashes
                    .into_iter()
                    .map(|(piece, hash)| (piece, (hash, kind, shifted))),
            );
        }
        change.outstanding = change.outstanding.saturating_sub(1);
        let _ = settle(&mut layer.store, &mut layer.given_up, handle, held);
    });
}

/// Level 0 is ready once each array layer (one for a volume) has arrived.
fn level0_image(
    slices: &mut BTreeMap<u32, Vec<u8>>,
    laid: &pegasus_formats::texture::Layout,
) -> Option<PlainLevel> {
    let layers = layout_layers(laid);
    if (slices.len() as u32) < layers {
        return None;
    }
    let top = laid.mips.first()?;
    // Slices are keyed by index, so their values come out in slice order.
    let joined: Vec<u8> = std::mem::take(slices).into_values().flatten().collect();
    let image = PlainLevel {
        bytes: joined.into(),
        width: laid.desc.width,
        height: laid.desc.height,
        depth: top.depth.max(layers),
        row_len: laid.desc.element_bytes * top.width,
        rows: top.height,
    };
    Some(image)
}

#[cfg(test)]
#[test]
fn cpu_top_of_volume_is_one_piece_with_all_depth_planes() {
    use pegasus_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
    let texture = Texture::new(&TextureDesc {
        dimension: Dimension::Tex3d,
        width: 32,
        height: 64,
        depth_or_array: 32,
        mips: 1,
        format: 10,
        samples: 1,
        swizzle: Swizzle::SW_64KB_S,
    })
    .unwrap();
    let layout = &texture.planes[0].layout;
    let mut tiled = vec![0; layout.size as usize];
    for z in 0..32 {
        tiled[layout.offset(0, 3, 5, z).unwrap() as usize] = (z + 1) as u8;
    }
    let plain = super::detile::tight_level0(layout, &tiled, 0).unwrap();
    let mut slices = BTreeMap::from([(0, plain)]);
    let image = level0_image(&mut slices, layout).unwrap();
    assert_eq!((image.row_len, image.rows, image.depth), (256, 64, 32));
    assert_eq!(image.bytes.len(), 256 * 64 * 32);
    for z in 0..32 {
        assert_eq!(image.bytes[(z * 64 + 5) * 256 + 3 * 8], (z + 1) as u8);
    }
}

/// Finishes `held`'s changes from the oldest while they are ready; stops at
/// the first that is not. Returns `true` if a `DeferredShrink` settled and
/// unified retention budget should be checked for overflow.
pub(super) fn settle(
    store: &mut Stock,
    given_up: &mut GivenUpTracker,
    handle: u64,
    held: &mut HandleState,
) -> bool {
    let mut check_overflow = false;
    loop {
        let can_finish = matches!(
            held.open_changes.front(),
            Some(oldest) if oldest.all_asked && oldest.outstanding == 0
        );
        if !can_finish {
            break;
        }
        let Some(change) = held.open_changes.pop_front() else {
            break;
        };
        check_overflow |= finish(store, given_up, handle, held, change);
    }
    check_overflow
}

/// Change `change` of `handle` is ready. The levels it keeps are copied on
/// the card from the shown texture into its own, which is then shown; the
/// drain rebuilds the handle's slots after those copies. A texture with
/// every piece filled joins the store; the one shown before is let go. A
/// change the store answered just shows its texture.
fn finish(
    store: &mut Stock,
    given_up: &mut GivenUpTracker,
    handle: u64,
    held: &mut HandleState,
    change: Change,
) -> bool {
    match change.origin {
        Origin::DeferredShrink {
            backing_first,
            given_up_bytes,
        } => {
            given_up.defer(
                handle,
                backing_first,
                change.first,
                given_up_bytes,
                held.shrink_gen,
            );
            return true;
        }
        Origin::DeferredUpgrade { new_given_up_bytes } => {
            if let Some(saved) = given_up.apply_zero_copy_upgrade(
                handle,
                change.first,
                new_given_up_bytes,
                held.shrink_gen,
            ) {
                super::stock::note_read_saved(saved);
            } else if new_given_up_bytes > 0
                && let Some(showing) = held.showing.as_ref()
                && change.first > showing.first
            {
                // Handle was already popped for an in-flight async shrink that our
                // `shrink_gen` bump just invalidated; keep tracking any remaining
                // given-up top mips so unified retention accounting never leaks.
                given_up.defer(
                    handle,
                    showing.first,
                    change.first,
                    new_given_up_bytes,
                    held.shrink_gen,
                );
            }
            return false;
        }
        _ => {}
    }
    let Some((shape, hosted)) = change.texture else {
        return false;
    };
    if let Origin::Stored(hashes) = change.origin {
        let Some(name) = change.name else {
            return false;
        };
        let already = held
            .showing
            .as_ref()
            .is_some_and(|s| Arc::ptr_eq(&s.texture, &hosted));
        if already {
            store.drop_user(name, &hosted);
            return false;
        }
        show(handle, held.key, change.first, &shape, &hosted, Vec::new());
        replace_showing(
            store,
            held,
            Showing {
                first: change.first,
                form: shape,
                texture: hosted,
                name: Some(name),
                whole: true,
                hashes,
            },
        );
        return false;
    }
    let mut hashes = match change.origin {
        Origin::Reads(hashes) | Origin::Hyperion { hashes, .. } => hashes,
        Origin::Stored(_) | Origin::DeferredShrink { .. } | Origin::DeferredUpgrade { .. } => {
            return false;
        }
    };
    let laid = shape.layout();
    let layers = layout_layers(laid);
    let (from, to) = change.brings;
    let mut unfilled = 0usize;
    for level in from..to.min(laid.desc.mips) {
        unfilled += (0..layers)
            .filter(|&slice| !change.filled.contains(&(level, slice)))
            .count();
    }
    if unfilled > 0 {
        doubt(Doubt::Misplaced, || {
            format!(
                "handle {handle:#x}: {unfilled} pieces of levels {from}..{to} were in no read whole; not uploaded"
            )
        });
    }
    // Same levels as shown and nothing new: nothing to do.
    let same = held
        .showing
        .as_ref()
        .is_some_and(|s| s.first == change.first);
    if from == to && same {
        return false;
    }
    let mut complete = unfilled == 0;
    let mut filled_mask = 0u32;
    for level in from..to.min(laid.desc.mips).min(32) {
        if (0..layers).all(|slice| change.filled.contains(&(level, slice))) {
            filled_mask |= 1u32 << level;
        }
    }
    let mut before_swap: Vec<DrainStep> = Vec::new();
    let keeps: Vec<u32> = (change.first..laid.desc.mips)
        .filter(|level| !(from..to).contains(level))
        .collect();
    if !keeps.is_empty() {
        match &held.showing {
            None => {
                complete = false;
                doubt(Doubt::Misplaced, || {
                    format!(
                        "handle {handle:#x} keeps levels {keeps:?} it never had (its first change brought none)"
                    )
                });
            }
            Some(old) => {
                complete &= old.whole;
                let old_mask = old.texture.filled_levels();
                let mut pairs = Vec::new();
                let mut absent = 0;
                let mut copy_bytes = 0u64;
                for &level in &keeps {
                    let mut level_ok = true;
                    for slice in 0..layers {
                        let src = host_sub(&old.form, &old.texture, level, slice);
                        let dst = host_sub(&shape, &hosted, level, slice);
                        let (Some(src), Some(dst)) = (src, dst) else {
                            absent += 1;
                            level_ok = false;
                            continue;
                        };
                        pairs.push((src, dst));
                        copy_bytes += copyable(hosted.host_description(), dst).map_or(0, |c| c.3);
                        if let Some(&known) =
                            old.hashes.as_ref().and_then(|h| h.get(&(level, slice)))
                        {
                            hashes.insert((level, slice), known);
                        }
                    }
                    if level_ok
                        && level < 32
                        && (old_mask == 0 || (old_mask & (1u32 << level)) != 0)
                    {
                        filled_mask |= 1u32 << level;
                    }
                }
                if absent > 0 {
                    complete = false;
                    doubt(Doubt::Misplaced, || {
                        format!(
                            "handle {handle:#x}: {absent} kept pieces are missing from its texture"
                        )
                    });
                }
                tally(Tally::CardCopies, pairs.len() as u64);
                tally(Tally::CardBytes, copy_bytes);
                if !pairs.is_empty() {
                    before_swap.push(DrainStep::Copy {
                        from: old.texture.clone(),
                        into: hosted.clone(),
                        subresources: pairs,
                    });
                }
            }
        }
    }
    hosted.record_filled_levels(filled_mask);
    show(handle, held.key, change.first, &shape, &hosted, before_swap);
    let shared = kept_check().then(|| Arc::new(hashes));
    let indexed = match change.name {
        Some(name) if complete && store.index(name, held.key, &hosted, shared.clone()) => {
            Some(name)
        }
        _ => None,
    };
    replace_showing(
        store,
        held,
        Showing {
            first: change.first,
            form: shape,
            texture: hosted,
            name: indexed,
            whole: complete,
            hashes: shared,
        },
    );
    false
}

/// Enforces the unified retention cap (`Stock::idle_bytes + given_up::total_bytes <= ceiling`),
/// trimming idle `Stock` entries first and then popping the oldest eligible lowered handles
/// into off-lock [`AsyncShrinkJob`]s bounded by available async queue capacity. Handles with
/// open changes stay accounted in `layer.given_up` so zero VRAM bytes ever leak.
pub(super) fn collect_overflow_shrink_jobs(
    layer: &mut Layer,
    ceiling: u64,
    max_batch: usize,
) -> Vec<AsyncShrinkJob> {
    if layer.given_up.len() == 0 {
        return Vec::new();
    }
    let effective_batch = max_batch.min(given_up::available_async_shrink_slots());
    if effective_batch == 0 {
        return Vec::new();
    }
    layer
        .store
        .trim_idle_for_unified_cap(layer.given_up.total_bytes(), ceiling);
    let table = &layer.table;
    let victims = layer.given_up.pop_overflow_victims_where(
        layer.store.idle_bytes,
        ceiling,
        effective_batch,
        |v| {
            let Ok(held) = table.get_ref(v.handle) else {
                // Dead handle: pop and discard cleanly below.
                return true;
            };
            // Keep busy handles (`!open_changes.is_empty()`) accounted until settled.
            if !held.open_changes.is_empty() {
                return false;
            }
            if held.shrink_gen != v.generation {
                // Stale generation: pop and discard below.
                return true;
            }
            held.showing.is_some()
                && crate::texevents::handle_shape(&held.key, v.logical_first).is_some()
        },
    );
    let mut jobs = Vec::with_capacity(victims.len());
    for v in victims {
        let Ok(held) = layer.table.get(v.handle) else {
            continue;
        };
        if held.shrink_gen != v.generation || !held.open_changes.is_empty() {
            continue;
        }
        let Some(showing) = held.showing.as_ref() else {
            continue;
        };
        let Some(target_shape) = crate::texevents::handle_shape(&held.key, v.logical_first) else {
            continue;
        };
        jobs.push(AsyncShrinkJob {
            handle: v.handle,
            desc_key: held.key,
            backing_first: showing.first,
            target_first: v.logical_first,
            given_up_bytes: v.given_up_bytes,
            expected_generation: held.shrink_gen,
            expected_backing: Arc::clone(&showing.texture),
            target_shape,
        });
    }
    jobs
}

/// Updates `held.showing` after a race-verified async shrink commits its copy+swap.
pub(super) fn replace_showing_after_async_shrink(
    store: &mut Stock,
    held: &mut HandleState,
    first: u32,
    form: Arc<LevelShape>,
    texture: Arc<RegistryTexture>,
    whole: bool,
    hashes: Option<Arc<Hashes>>,
) {
    replace_showing(
        store,
        held,
        Showing {
            first,
            form,
            texture,
            name: None,
            whole,
            hashes,
        },
    );
}

/// `next` is shown from now on; the store hears that the old one lost a user.
fn replace_showing(store: &mut Stock, held: &mut HandleState, next: Showing) {
    let Some(previous) = held.showing.replace(next) else {
        return;
    };
    if let Some(name) = previous.name {
        store.drop_user(name, &previous.texture);
    }
}

/// Makes `texture` (shape `form`, from title level `first`) the texture of
/// `handle` once `ops` ran. The registry entry and the ops change under the
/// ops queue's lock together, so a drain sees both or neither. A texture no
/// drain has sent yet waits behind the handle's current entry until the
/// drain that sends these ops (`crate::texevents::handle_shows`).
pub(super) fn show(
    handle: u64,
    desc_key: [u32; 14],
    first: u32,
    form: &Arc<LevelShape>,
    texture: &Arc<RegistryTexture>,
    mut ops: Vec<DrainStep>,
) {
    tally(Tally::Exchanged, 1);
    ops.push(DrainStep::Swap {
        hosted: Arc::clone(texture),
        handle,
    });
    lock_drain_and_append(
        || {
            texevents::handle_shows(
                handle,
                desc_key,
                first,
                Arc::clone(form),
                Arc::clone(texture),
            );
        },
        &mut ops,
    );
}

#[cfg(test)]
mod hyperion_intercept_tests {
    use super::*;

    fn test_tex2d(width: u32, height: u32, mips: u16, format: u32) -> [u32; 14] {
        let mut d = [0u32; 14];
        d[0] = 3;
        d[2] = 0x1_0000;
        d[4] = width;
        d[6] = height;
        d[7] = 1 | (u32::from(mips) << 16);
        d[8] = format;
        d[9] = 1;
        d
    }

    #[test]
    fn hyperion_origin_skips_stock_reads_waits_pending_and_handles_early_release() {
        let _serial = super::super::pins::serial();
        let desc = test_tex2d(64, 64, 3, 28);
        let key = crate::resource::placed_desc_key(&desc);
        let shape = crate::texevents::handle_shape(&key, 0).expect("layout");
        let hosted = RegistryTexture::unhosted(&shape);
        let asked = RangeAsk {
            kind: RangeKind::InPlace,
            texinfo_label: 0x9001,
            class_key: 0x11,
            console_desc: desc,
            first_level: 0,
            size: shape.layout().size,
            cpu_reads_level0: false,
            starts_at_first: false,
            content_name: None,
            name_hash: 0xABCD_EF01_2345_6789,
        };

        // 1. Simulate a Hyperion-answered change on a live handle: wants_reads=false, reads_pending=true.
        let handle = with_layer(|layer| {
            let mut held = HandleState::new(asked, key, None);
            held.numbered = 1;
            held.open_changes.push_back(Change {
                number: 0,
                first: 0,
                brings: (0, 3),
                texture: Some((Arc::clone(&shape), Arc::clone(&hosted))),
                outstanding: 1,
                all_asked: false,
                filled: BTreeSet::new(),
                name: None,
                origin: Origin::Hyperion {
                    hashes: Hashes::new(),
                    check_pair: None,
                },
            });
            layer.admit(held)
        });

        assert!(!wants_reads(handle));
        assert!(reads_pending(handle));
        issued(handle);
        assert!(reads_pending(handle));

        // Completing the Hyperion async load fills all 3 mips and settles the change.
        hyperion_filled(handle, 0, None, vec![(0, 0), (1, 0), (2, 0)], Vec::new());
        assert!(!reads_pending(handle));

        // 2. Early release while a second Hyperion change is still in flight must NOT panic or UAF.
        with_layer(|layer| {
            let held = layer.table.get(handle).unwrap();
            held.open_changes.push_back(Change {
                number: 1,
                first: 0,
                brings: (0, 1),
                texture: Some((Arc::clone(&shape), Arc::clone(&hosted))),
                outstanding: 1,
                all_asked: true,
                filled: BTreeSet::new(),
                name: None,
                origin: Origin::Hyperion {
                    hashes: Hashes::new(),
                    check_pair: None,
                },
            });
        });
        assert!(reads_pending(handle));
        release(handle);
        // Late worker completion after release is cleanly ignored.
        hyperion_filled(handle, 1, None, vec![(0, 0)], Vec::new());
        let _ = super::super::take_queued();
    }

    #[test]
    fn hyperion_check_pair_reconciles_in_either_arrival_order() {
        let mut pair_a = HyperionCheckPair::new(0x1234);
        pair_a.record_hyperion(0x10, &[((0, 0), 0xAAAA), ((1, 0), 0xBBBB)]);
        assert!(pair_a.compared.is_empty());
        pair_a.record_stock(0x10, &[((0, 0), 0xAAAA), ((1, 0), 0xCCCC)]);
        assert_eq!(pair_a.compared.len(), 2);

        let mut pair_b = HyperionCheckPair::new(0x5678);
        pair_b.record_stock(0x20, &[((0, 0), 0xDDDD)]);
        assert!(pair_b.compared.is_empty());
        pair_b.record_hyperion(0x20, &[((0, 0), 0xDDDD)]);
        assert_eq!(pair_b.compared.len(), 1);
    }

    #[test]
    fn hyperion_job_gate_publishes_seq_only_after_all_workers_and_builder_complete() {
        // Case 1: Zero Hyperion work -> publishes immediately at finish_residency_job.
        let seq_slot_0 = AtomicU64::new(u64::MAX);
        let gate_0 = HyperionJobGate::new();
        gate_0.arm_and_release_builder(std::ptr::from_ref(&seq_slot_0) as usize, 42);
        assert_eq!(seq_slot_0.load(Ordering::Acquire), 42);

        // Case 2: Two async workers finish AFTER builder arms the job slot.
        let seq_slot_1 = AtomicU64::new(u64::MAX);
        let gate_1 = HyperionJobGate::new();
        let w1 = gate_1.acquire();
        let w2 = gate_1.acquire();
        gate_1.arm_and_release_builder(std::ptr::from_ref(&seq_slot_1) as usize, 100);
        assert_eq!(seq_slot_1.load(Ordering::Acquire), u64::MAX);
        drop(w1);
        assert_eq!(seq_slot_1.load(Ordering::Acquire), u64::MAX);
        drop(w2);
        assert_eq!(seq_slot_1.load(Ordering::Acquire), 100);

        // Case 3: Fast worker finishes BEFORE builder finishes the residency job.
        let seq_slot_2 = AtomicU64::new(u64::MAX);
        let gate_2 = HyperionJobGate::new();
        let fast_w = gate_2.acquire();
        drop(fast_w);
        assert_eq!(seq_slot_2.load(Ordering::Acquire), u64::MAX);
        gate_2.arm_and_release_builder(std::ptr::from_ref(&seq_slot_2) as usize, 777);
        assert_eq!(seq_slot_2.load(Ordering::Acquire), 777);
    }

    #[test]
    fn given_up_deferred_shrink_zero_copy_upgrade_overflow_and_races() {
        let _serial = super::super::pins::serial();
        struct TestGuard;
        impl Drop for TestGuard {
            fn drop(&mut self) {
                super::super::pins::UNHOSTED.with(|on| on.set(false));
                given_up::TEST_CEILING.with(|c| c.set(None));
            }
        }
        let _guard = TestGuard;
        super::super::pins::UNHOSTED.with(|on| on.set(true));
        // Large enough to retain 1 lowered 256x256 RGBA8 texture, small enough to overflow on 2!
        let desc = test_tex2d(256, 256, 9, 28);
        let key = crate::resource::placed_desc_key(&desc);
        let full_shape = crate::texevents::handle_shape(&key, 0).expect("shape 0");
        let small_shape = crate::texevents::handle_shape(&key, 2).expect("shape 2");
        let single_delta = full_shape
            .layout()
            .bytes_from(0)
            .saturating_sub(small_shape.layout().bytes_from(2));
        assert!(single_delta > 0);
        given_up::TEST_CEILING.with(|c| c.set(Some(single_delta + single_delta / 2)));

        let mk = |label: usize| RangeAsk {
            kind: RangeKind::InPlace,
            texinfo_label: label,
            class_key: 0,
            console_desc: desc,
            first_level: 0,
            size: full_shape.layout().size,
            cpu_reads_level0: false,
            starts_at_first: false,
            content_name: None,
            name_hash: 0,
        };

        // 1. Hand out handle A at level 0 and lower to level 2 -> deferred with ZERO copy!
        let a = hand_out(&mk(0xA001));
        issued(a);
        assert_eq!(super::super::take_queued().len(), 1); // initial swap

        set_levels(a, 2);
        assert!(!wants_reads(a));
        issued(a);
        assert!(
            super::super::take_queued().is_empty(),
            "deferred shrink must emit ZERO DrainStep::Copy/Swap while within unified budget"
        );
        assert_eq!(super::super::given_up_telemetry().live_bytes, single_delta);

        // 2. Camera pans back: upgrade A from 2 -> 0 -> instant zero-copy upgrade, wants_reads=false!
        set_levels(a, 0);
        assert!(!wants_reads(a));
        issued(a);
        assert!(super::super::take_queued().is_empty());
        assert_eq!(super::super::given_up_telemetry().live_bytes, 0);

        // 3. Lower A (0 -> 2) again, then lower B (0 -> 2) -> overflows unified cap!
        set_levels(a, 2);
        issued(a);
        let b = hand_out(&mk(0xB002));
        issued(b);
        let _ = super::super::take_queued();

        // Manually collect overflow jobs (same path as `issued` / `trim_given_up`) to test
        // deterministic commit AND race abort cleanly with unhosted mock textures!
        let jobs_for_a = with_layer(|layer| {
            let entry_a = layer.given_up.get(a).expect("a deferred");
            assert_eq!(entry_a.logical_first, 2);
            collect_overflow_shrink_jobs(layer, 0, 4)
        });
        assert_eq!(jobs_for_a.len(), 1);
        assert_eq!(jobs_for_a[0].handle, a);

        // 4. Race test A: upgrade A concurrently BEFORE async shrink commits -> MUST abort!
        set_levels(a, 0);
        issued(a);
        let mock_small = RegistryTexture::unhosted(&jobs_for_a[0].target_shape);
        let res_race = given_up::execute_async_shrink_job(
            AsyncShrinkJob {
                handle: jobs_for_a[0].handle,
                desc_key: jobs_for_a[0].desc_key,
                backing_first: jobs_for_a[0].backing_first,
                target_first: jobs_for_a[0].target_first,
                given_up_bytes: jobs_for_a[0].given_up_bytes,
                expected_generation: jobs_for_a[0].expected_generation,
                expected_backing: Arc::clone(&jobs_for_a[0].expected_backing),
                target_shape: Arc::clone(&jobs_for_a[0].target_shape),
            },
            given_up::ShrinkAllocMode::Inject(mock_small),
        );
        assert_eq!(
            res_race,
            given_up::ShrinkCommitCheck::AbortGenerationMismatch
        );
        assert!(super::super::take_queued().is_empty());

        // 5. Queue-full & transient alloc-failure re-queueing (zero VRAM accounting leak!):
        set_levels(b, 2);
        issued(b);
        assert_eq!(super::super::given_up_telemetry().live_bytes, single_delta);
        let jobs_for_b_fail = with_layer(|layer| collect_overflow_shrink_jobs(layer, 0, 4));
        assert_eq!(jobs_for_b_fail.len(), 1);
        assert_eq!(super::super::given_up_telemetry().live_bytes, 0);
        // Simulate full shrink queue (cap=0) -> overflow job returned and re-queued cleanly!
        let mut tiny_q = VecDeque::new();
        let overflow = given_up::enqueue_shrink_jobs_bounded(&mut tiny_q, jobs_for_b_fail, 0);
        assert_eq!(overflow.len(), 1);
        given_up::requeue_failed_shrinks(overflow);
        assert_eq!(
            super::super::given_up_telemetry().live_bytes,
            single_delta,
            "queue-full overflow MUST restore given_up byte accounting"
        );
        // Simulate transient D3D12 allocation failure ->
        // victim MUST be re-inserted back into `given_up` rather than leaking VRAM!
        let jobs_for_b_alloc_fail = with_layer(|layer| collect_overflow_shrink_jobs(layer, 0, 4));
        assert_eq!(jobs_for_b_alloc_fail.len(), 1);
        let res_alloc_fail = given_up::execute_async_shrink_job(
            jobs_for_b_alloc_fail.into_iter().next().unwrap(),
            given_up::ShrinkAllocMode::SimulateAllocFailure,
        );
        assert_eq!(
            res_alloc_fail,
            given_up::ShrinkCommitCheck::AbortBackingChanged
        );
        assert_eq!(
            super::super::given_up_telemetry().live_bytes,
            single_delta,
            "transient allocation failure MUST restore given_up byte accounting"
        );

        // 6. Clean async shrink commit on B (pop job, commit with unhosted tex):
        let jobs_for_b = with_layer(|layer| collect_overflow_shrink_jobs(layer, 0, 4));
        assert_eq!(jobs_for_b.len(), 1);
        let mock_small_b = RegistryTexture::unhosted(&jobs_for_b[0].target_shape);
        let res_ok = given_up::execute_async_shrink_job(
            AsyncShrinkJob {
                handle: jobs_for_b[0].handle,
                desc_key: jobs_for_b[0].desc_key,
                backing_first: jobs_for_b[0].backing_first,
                target_first: jobs_for_b[0].target_first,
                given_up_bytes: jobs_for_b[0].given_up_bytes,
                expected_generation: jobs_for_b[0].expected_generation,
                expected_backing: Arc::clone(&jobs_for_b[0].expected_backing),
                target_shape: Arc::clone(&jobs_for_b[0].target_shape),
            },
            given_up::ShrinkAllocMode::Inject(mock_small_b),
        );
        assert_eq!(res_ok, given_up::ShrinkCommitCheck::Commit);
        // Cleanly emitted Copy + Swap!
        let drained = super::super::take_queued();
        assert_eq!(drained.len(), 2);
        assert!(matches!(drained[0], DrainStep::Copy { .. }));
        assert!(matches!(drained[1], DrainStep::Swap { .. }));

        // 7. Race test B: release B while a second stale shrink job tries to commit -> AbortMissingHandle!
        release(b);
        let mock_small_b2 = RegistryTexture::unhosted(&small_shape);
        let res_gone = given_up::execute_async_shrink_job(
            AsyncShrinkJob {
                handle: b,
                desc_key: key,
                backing_first: 0,
                target_first: 2,
                given_up_bytes: single_delta,
                expected_generation: 0,
                expected_backing: RegistryTexture::unhosted(&full_shape),
                target_shape: Arc::clone(&small_shape),
            },
            given_up::ShrinkAllocMode::Inject(mock_small_b2),
        );
        assert_eq!(res_gone, given_up::ShrinkCommitCheck::AbortMissingHandle);
        release(a);
        let _ = super::super::take_queued();
    }
}
