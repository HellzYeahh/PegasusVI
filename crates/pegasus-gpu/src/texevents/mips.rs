//! Diagnostics: the title's mip streaming decisions, followed per mip slot,
//! and its stream-memory state, fed by the detours `apps/pegasus` places on
//! the streaming functions (`mip_counts` in its `hooks.rs`).
//!
//! A mip slot is named by the title's own index (the u16 at texinfo+6, an
//! index into `g_tex_mip_slots`). A "level" here is a level count, the way
//! the title keeps them: more is finer, 0 is none. Everything is read in the
//! title's code, on the title's threads.

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// A load and a drop of one slot (either order) this many frames apart or
/// closer count as a reversal.
const REVERSAL_WINDOW: u64 = 120;
/// Events remembered per slot for the report.
const KEPT_EVENTS: usize = 12;

/// Absolute addresses of the title globals the counts read.
#[derive(Clone, Copy, Debug)]
pub struct StreamGlobals {
    /// `g_tex_mip_slots`: points at the 16-byte slots.
    pub mip_slots: usize,
    /// `g_tex_mip_class_table`: 56-byte class records.
    pub class_table: usize,
    /// The three job limits, u32 each, 4 bytes apart.
    pub job_limits: usize,
    /// The stream memory globals: the starved and pressure bytes
    /// (`g_mem_stream_starved`, `g_mem_stream_pressure`),
    /// `g_mem_stream_pressure_reserve`, `g_mem_stream_pool_used` and
    /// `g_mem_stream_pool_budget` (u64 bytes each), `g_frame_step_ms_q`
    /// (u32).
    pub starved_flag: usize,
    pub pressure_flag: usize,
    pub pressure_reserve: usize,
    pub pool_used: usize,
    pub pool_budget: usize,
    pub frame_step: usize,
    /// The streaming tick's viewport (f32 field of view, f32 aspect, u32
    /// width); four f32 scales (projected at 3840x2160, the current
    /// viewport's, exp2(-mip bias), its square); the samplers' global mip
    /// bias (f32).
    pub viewport: usize,
    pub view_scales: usize,
    pub sampler_bias: usize,
    /// `tex_stream_motion_state_update_q`'s state: speed f32 at +0x10, at
    /// +0x1D the byte that lets a rising band drop at speed, at +0x30 the
    /// speed it drops from (f32).
    pub motion_state: usize,
}

static TITLE: OnceLock<StreamGlobals> = OnceLock::new();

/// The detours are in place; `globals` says where the title keeps things.
pub fn hooked(globals: StreamGlobals) {
    let _ = TITLE.set(globals);
}

/// # Safety
/// `address` holds a live `T` of the title's.
unsafe fn peek<T: Copy>(address: usize) -> T {
    // SAFETY: the caller vouches for the address.
    unsafe { std::ptr::read_volatile(address as *const T) }
}

/// The title's mip slot index of a texinfo record.
///
/// # Safety
/// `texinfo` is a live texinfo of the title's.
unsafe fn slot_index(texinfo: usize) -> u16 {
    // SAFETY: as the caller says.
    unsafe { peek::<u16>(texinfo + 6) }
}

/// What a mip slot says: its texture object, the levels requested (+12)
/// and the levels last queued (+13).
struct SlotBytes {
    texture: usize,
    requested: u8,
    queued: u8,
}

fn read_slot(globals: &StreamGlobals, index: u16) -> Option<SlotBytes> {
    // SAFETY: the title's slot array pointer, and when it is set the slot
    // the title's own index names.
    unsafe {
        let first_slot = peek::<usize>(globals.mip_slots);
        if first_slot == 0 {
            return None;
        }
        let at = first_slot + usize::from(index) * 16;
        Some(SlotBytes {
            texture: peek(at),
            requested: peek(at + 12),
            queued: peek(at + 13),
        })
    }
}

/// Which way a slot's level last moved.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Heading {
    #[default]
    Still,
    Up,
    Down,
}

impl Heading {
    fn between(was: Option<u8>, now: u8) -> Heading {
        match was {
            Some(w) if now > w => Heading::Up,
            Some(w) if now < w => Heading::Down,
            _ => Heading::Still,
        }
    }

    fn mark(self) -> char {
        match self {
            Heading::Up => '+',
            Heading::Down => '-',
            Heading::Still => '=',
        }
    }

    fn opposes(self, other: Heading) -> bool {
        matches!(
            (self, other),
            (Heading::Up, Heading::Down) | (Heading::Down, Heading::Up)
        )
    }
}

/// One mip slot followed.
#[derive(Default)]
struct Track {
    /// (frame, mark, level): `+n`/`-n` a swap-in to n levels that loaded or
    /// dropped, `=n` one that changed nothing, `?n` an ask for n.
    events: VecDeque<(u64, char, u8)>,
    current: Option<u8>,
    heading: Heading,
    turned_at: u64,
    /// Swap-ins and turns back since the last report; turns back since
    /// the beginning.
    swaps_now: u32,
    turns_now: u32,
    turns_ever: u64,
    /// Width, height, title format code and levels from the texture's
    /// `rage_tex_desc` at the last swap-in.
    dims: (u16, u16, u8, u8),
}

impl Track {
    fn remember(&mut self, frame: u64, mark: char, level: u8) {
        while self.events.len() >= KEPT_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back((frame, mark, level));
    }

    /// A swap-in to `level` in `frame`: its heading, and whether it turned
    /// back on the last move within [`REVERSAL_WINDOW`].
    fn swap_in(&mut self, frame: u64, level: u8) -> (Heading, bool) {
        self.swaps_now += 1;
        let heading = Heading::between(self.current, level);
        self.remember(frame, heading.mark(), level);
        self.current = Some(level);
        if heading == Heading::Still {
            return (heading, false);
        }
        let turned = heading.opposes(self.heading)
            && frame.saturating_sub(self.turned_at) <= REVERSAL_WINDOW;
        if turned {
            self.turns_now += 1;
            self.turns_ever += 1;
        }
        self.heading = heading;
        self.turned_at = frame;
        (heading, turned)
    }
}

static TRACKS: Mutex<Option<HashMap<u16, Track>>> = Mutex::new(None);

fn track<R>(index: u16, f: impl FnOnce(&mut Track) -> R) -> R {
    let mut tracks = TRACKS.lock().unwrap_or_else(|e| e.into_inner());
    f(tracks.get_or_insert_default().entry(index).or_default())
}

/// What is counted between reports.
#[derive(Clone, Copy)]
enum Stat {
    /// `tex_mip_job_add_entry_q`: calls; added, refused for the job's
    /// pages, refused for its ring; asks above the slot's last queued
    /// level, below it.
    Asks,
    AskAdded,
    AskNoPages,
    AskNoRing,
    AskAbove,
    AskBelow,
    /// `tex_mip_request_eligible_q`: calls; unforced refusals by the fresh
    /// load limit, the entry limit, the page limit, one job per texture;
    /// forced refusals.
    Checks,
    NoFresh,
    NoEntries,
    NoPages,
    OneJob,
    Forced,
    /// Swap-ins that loaded, dropped, changed nothing; reversals.
    Loaded,
    LevelsDropped,
    Unchanged,
    Turned,
    /// `tex_stream_budget_lower_caps` called short of budget: calls, bytes
    /// short, bytes the lowered caps give back.
    Lowerings,
    Shortfall,
    Saved,
    /// Live handles released by `tex_stream_handle_release` while
    /// `tex_stream_records_expire_q` runs (a record timed out) or anywhere
    /// else; records made by `tex_stream_record_init_q`.
    TimedOut,
    OtherRelease,
    Records,
    /// `tex_stream_owner_set_band` to a finer band, to a coarser one.
    Finer,
    Coarser,
    /// Frames sampled; with the starved byte set; with pressure.
    Sampled,
    Starved,
    Pressured,
}

const COUNTS: usize = Stat::Pressured as usize + 1;
static TALLY: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// The least and the most frame step over the frames sampled.
static STEP_RANGE: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
/// Frames sampled at or over the speed bands drop from (with the byte that
/// allows it set), and the greatest speed sampled in thousandths.
static FAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn bump(what: Stat, by: u64) {
    TALLY[what as usize].fetch_add(by, Relaxed);
}

/// Tests: a count since the last report, by name.
#[cfg(test)]
pub(crate) fn tally(name: &str) -> u64 {
    let what = match name {
        "asked" => Stat::Asks,
        "added" => Stat::AskAdded,
        "ask_pages" => Stat::AskNoPages,
        "ask_ring" => Stat::AskNoRing,
        "ask_more" => Stat::AskAbove,
        "ask_fewer" => Stat::AskBelow,
        "eligible" => Stat::Checks,
        "refused_fresh" => Stat::NoFresh,
        "refused_entries" => Stat::NoEntries,
        "refused_pages" => Stat::NoPages,
        "refused_one_job" => Stat::OneJob,
        "refused_forced" => Stat::Forced,
        "loads" => Stat::Loaded,
        "drops" => Stat::LevelsDropped,
        "same" => Stat::Unchanged,
        "reversals" => Stat::Turned,
        "lower_calls" => Stat::Lowerings,
        "lower_shortfall" => Stat::Shortfall,
        "lower_saved" => Stat::Saved,
        "expired" => Stat::TimedOut,
        "released_elsewhere" => Stat::OtherRelease,
        "records_made" => Stat::Records,
        "band_finer" => Stat::Finer,
        "band_coarser" => Stat::Coarser,
        "frames" => Stat::Sampled,
        "starved_frames" => Stat::Starved,
        "pressure_frames" => Stat::Pressured,
        _ => panic!("no count {name}"),
    };
    TALLY[what as usize].load(Relaxed)
}

/// After `tex_mip_job_add_entry_q(job, texinfo, target, prio)`: `result` 0
/// added, 1 no pages, else no ring room; `last_queued` the slot's queued
/// level read before the call ([`queued`]).
pub fn asked(record: usize, wanted: u8, last_queued: u8, result: u32) {
    bump(Stat::Asks, 1);
    bump(
        match result {
            0 => Stat::AskAdded,
            1 => Stat::AskNoPages,
            _ => Stat::AskNoRing,
        },
        1,
    );
    if wanted > last_queued {
        bump(Stat::AskAbove, 1);
    } else if wanted < last_queued {
        bump(Stat::AskBelow, 1);
    }
    // SAFETY: the title's texinfo, alive through the call it is detoured in.
    let index = unsafe { slot_index(record) };
    let frame = crate::frame::frame_index();
    track(index, |t| t.remember(frame, '?', wanted));
}

/// The slot's last queued level (its +13 byte), read before
/// `tex_mip_job_add_entry_q` runs.
pub fn queued(record: usize) -> u8 {
    let Some(globals) = TITLE.get() else { return 0 };
    // SAFETY: the title's texinfo, alive through the call it is detoured in.
    let index = unsafe { slot_index(record) };
    read_slot(globals, index).map_or(0, |s| s.queued)
}

/// The numbers the eligibility check refuses by: the job's fresh loads,
/// entries and pages against the three limits.
struct JobLoad {
    fresh: u32,
    entries: u32,
    pages: u32,
    limits: [u32; 3],
}

/// Which limit an unforced refusal came from, in the order the title tests
/// them: the fresh load limit binds a slot with nothing requested or one
/// whose class already has the target's levels.
fn refused_by(requested: u8, class_levels: u32, target: u8, load: &JobLoad) -> Stat {
    let fresh_load = requested == 0 || class_levels >= u32::from(target);
    if fresh_load && load.fresh >= load.limits[0] {
        Stat::NoFresh
    } else if load.entries >= load.limits[1] {
        Stat::NoEntries
    } else if load.pages > load.limits[2] {
        Stat::NoPages
    } else {
        Stat::OneJob
    }
}

/// `tex_mip_request_eligible_q(class, slot, job, target, force)` returned
/// `passed`.
pub fn eligible(class: u32, slot: u16, job: usize, wanted: u8, forced: bool, granted: bool) {
    bump(Stat::Checks, 1);
    if granted {
        return;
    }
    if forced {
        bump(Stat::Forced, 1);
        return;
    }
    let Some(globals) = TITLE.get() else { return };
    // SAFETY: the job, class table and limits the refused check just read.
    let (load, class_levels) = unsafe {
        let field = |offset: usize| peek::<u32>(job + offset);
        let limit = |i: usize| peek::<u32>(globals.job_limits + 4 * i);
        let class_word = peek::<u32>(globals.class_table + (class as usize & 0xFFF) * 56 + 4);
        let load = JobLoad {
            fresh: field(0x90),
            entries: field(0x70),
            pages: field(0x74),
            limits: [limit(0), limit(1), limit(2)],
        };
        (load, (class_word >> 24) & 7)
    };
    let requested = read_slot(globals, slot).map_or(0, |s| s.requested);
    bump(refused_by(requested, class_levels, wanted, &load), 1);
}

/// `tex_mip_swap_in_levels(texinfo, entry)` returned: the slot's texture
/// now has `wanted` levels.
pub fn swapped(record: usize, levels_now: u8) {
    let Some(globals) = TITLE.get() else { return };
    // SAFETY: the title's texinfo, alive through the call it is detoured in.
    let index = unsafe { slot_index(record) };
    let Some(slot) = read_slot(globals, index) else {
        return;
    };
    // SAFETY: a non-null texture object of the slot; its `rage_tex_desc`
    // starts at +0x38.
    let dims = (slot.texture != 0).then(|| unsafe {
        let desc = slot.texture + 0x38;
        (
            peek::<u16>(desc),
            peek::<u16>(desc + 2),
            peek::<u8>(desc + 7),
            peek::<u8>(desc + 10),
        )
    });
    let frame = crate::frame::frame_index();
    let (heading, turned) = track(index, |t| {
        if let Some(d) = dims {
            t.dims = d;
        }
        t.swap_in(frame, levels_now)
    });
    bump(
        match heading {
            Heading::Up => Stat::Loaded,
            Heading::Down => Stat::LevelsDropped,
            Heading::Still => Stat::Unchanged,
        },
        1,
    );
    if turned {
        bump(Stat::Turned, 1);
    }
}

/// `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)` moved `saved`
/// by `delta` bytes.
pub fn lowered(short_by: i64, moved: i64) {
    if short_by != 0 {
        bump(Stat::Lowerings, 1);
        bump(Stat::Shortfall, short_by.unsigned_abs());
        bump(Stat::Saved, moved.unsigned_abs());
    }
}

thread_local! {
    /// How deep this thread is in `tex_stream_records_expire_q`.
    static IN_EXPIRY: Cell<u32> = const { Cell::new(0) };
}

/// This thread enters (`true`) or leaves `tex_stream_records_expire_q`.
pub fn expiring(inside: bool) {
    IN_EXPIRY.with(|depth| {
        depth.set(if inside {
            depth.get() + 1
        } else {
            depth.get().saturating_sub(1)
        })
    });
}

/// A live handle went through `tex_stream_handle_release`.
pub fn handle_released_seen() {
    let timed_out = IN_EXPIRY.with(Cell::get) > 0;
    bump(
        if timed_out {
            Stat::TimedOut
        } else {
            Stat::OtherRelease
        },
        1,
    );
}

/// A stream record was made (`tex_stream_record_init_q`).
pub fn stream_record_made() {
    bump(Stat::Records, 1);
}

/// `tex_stream_owner_set_band(owner, band)` moved the owner from band `was`
/// to `now` (0..=3, 3 the finest; 4 and up: none, below every band).
pub fn band_set(was: u8, now: u8) {
    let fineness = |band: u8| if band < 4 { i32::from(band) } else { -1 };
    let (from, to) = (fineness(was), fineness(now));
    if to > from {
        bump(Stat::Finer, 1);
    } else if to < from {
        bump(Stat::Coarser, 1);
    }
}

/// Once a frame (at the frame's first texture-event drain): the starved and
/// pressure bytes, the frame step and the motion state, sampled.
pub(crate) fn sample_frame() {
    let Some(g) = TITLE.get() else { return };
    // SAFETY: globals of the title, read where it keeps them.
    let (starved, pressure, step, speed, may_drop, drop_speed) = unsafe {
        (
            peek::<u8>(g.starved_flag),
            peek::<u8>(g.pressure_flag),
            peek::<u32>(g.frame_step),
            peek::<f32>(g.motion_state + 0x10),
            peek::<u8>(g.motion_state + 0x1D),
            peek::<f32>(g.motion_state + 0x30),
        )
    };
    bump(Stat::Sampled, 1);
    bump(Stat::Starved, u64::from(starved != 0));
    bump(Stat::Pressured, u64::from(pressure != 0));
    STEP_RANGE[0].fetch_min(u64::from(step), Relaxed);
    STEP_RANGE[1].fetch_max(u64::from(step), Relaxed);
    FAST[0].fetch_add(u64::from(may_drop == 1 && speed >= drop_speed), Relaxed);
    FAST[1].fetch_max((speed.max(0.0) * 1000.0) as u64, Relaxed);
}

/// A slot that reversed since the last report, for its line.
struct Reverser {
    index: u16,
    turns: u32,
    ever: u64,
    dims: (u16, u16, u8, u8),
    history: String,
}

/// Slots changed and reversing since the last report, the reversals, and
/// the reversing slots most reversed first; the per-report counts restart.
fn take_slot_summary() -> (usize, usize, u64, Vec<Reverser>) {
    let mut tracks = TRACKS.lock().unwrap_or_else(|e| e.into_inner());
    let tracks = tracks.get_or_insert_default();
    let mut changed = 0;
    let mut reversers = Vec::new();
    for (&index, t) in tracks.iter_mut() {
        changed += usize::from(t.swaps_now > 0);
        if t.turns_now > 0 {
            let history = t
                .events
                .iter()
                .map(|&(f, mark, level)| format!("{mark}{level}@{f}"))
                .collect::<Vec<_>>();
            reversers.push(Reverser {
                index,
                turns: t.turns_now,
                ever: t.turns_ever,
                dims: t.dims,
                history: history.join(" "),
            });
        }
        t.swaps_now = 0;
        t.turns_now = 0;
    }
    let reversals = reversers.iter().map(|r| u64::from(r.turns)).sum();
    let reversing = reversers.len();
    reversers.sort_unstable_by(|a, b| {
        b.turns
            .cmp(&a.turns)
            .then(b.ever.cmp(&a.ever))
            .then(a.index.cmp(&b.index))
    });
    (changed, reversing, reversals, reversers)
}

/// The report's lines.
pub(crate) fn report(span: f64) {
    let Some(g) = TITLE.get() else { return };
    let n: [u64; COUNTS] = std::array::from_fn(|i| TALLY[i].swap(0, Relaxed));
    let rate = |what: Stat| n[what as usize] as f64 / span;
    let step_least = STEP_RANGE[0].swap(u64::MAX, Relaxed);
    let step_most = STEP_RANGE[1].swap(0, Relaxed);
    let (changed, reversing, reversals, reversers) = take_slot_summary();
    tracing::debug!(
        "  mip slots: {changed} changed (swap-ins a frame: {:.1} loads, {:.1} drops, {:.1} unchanged); {reversing} \
         slots turned back within {REVERSAL_WINDOW} frames, {reversals} times; job asks a frame {:.1} ({:.1} added, \
         {:.2} refused for the job's pages, {:.2} for its ring; {:.1} above the last queued level, {:.1} below); \
         eligibility checks a frame {:.1}, unforced refusals by the fresh-load limit {:.2}, the entry limit {:.2}, \
         the page limit {:.2}, one job per texture {:.2}; forced refusals {:.2}",
        rate(Stat::Loaded),
        rate(Stat::LevelsDropped),
        rate(Stat::Unchanged),
        rate(Stat::Asks),
        rate(Stat::AskAdded),
        rate(Stat::AskNoPages),
        rate(Stat::AskNoRing),
        rate(Stat::AskAbove),
        rate(Stat::AskBelow),
        rate(Stat::Checks),
        rate(Stat::NoFresh),
        rate(Stat::NoEntries),
        rate(Stat::NoPages),
        rate(Stat::OneJob),
        rate(Stat::Forced),
    );
    // SAFETY: globals of the title, read where it keeps them.
    let (fov_aspect, width, scales, bias, drop_speed) = unsafe {
        (
            peek::<[f32; 2]>(g.viewport),
            peek::<u32>(g.viewport + 8),
            peek::<[f32; 4]>(g.view_scales),
            peek::<f32>(g.sampler_bias),
            peek::<f32>(g.motion_state + 0x30),
        )
    };
    let [at_4k, here, _, band_scale] = scales;
    let distance_scale = if at_4k == 0.0 { 0.0 } else { here / at_4k };
    tracing::debug!(
        "  mip stream scales as the title has them now: viewport {width} wide, aspect {:.3}, field of view {:.2}; \
         projected scale {:.4} (at 3840x2160 {:.4}, distance scale {distance_scale:.3}); samplers' global mip bias \
         {bias:.3}, band scale {:.3}; at or over the band drop speed ({drop_speed:.2}) in {} of {} frames, fastest \
         {:.2}",
        fov_aspect[1],
        fov_aspect[0],
        here,
        at_4k,
        band_scale,
        FAST[0].swap(0, Relaxed),
        n[Stat::Sampled as usize],
        FAST[1].swap(0, Relaxed) as f64 / 1000.0,
    );
    // SAFETY: as above.
    let (starved, pressure, reserve, used, budget, step) = unsafe {
        (
            peek::<u8>(g.starved_flag),
            peek::<u8>(g.pressure_flag),
            peek::<u64>(g.pressure_reserve),
            peek::<u64>(g.pool_used),
            peek::<u64>(g.pool_budget),
            peek::<u32>(g.frame_step),
        )
    };
    let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
    tracing::debug!(
        "  mip stream memory: starved {starved} now, in {} of {} frames; pressure {pressure} now, in {} frames; \
         reserve {:.1} MB; pool {:.1} MB used of {:.1} MB; frame step {step} ms (least {}, most {step_most}); budget \
         lowering a frame: {:.2} calls, {:.2} MB short, {:.2} MB saved; a frame {:.1} records timed out, {:.1} other \
         handle releases, {:.1} records made; band changes a frame {:.1} finer, {:.1} coarser",
        n[Stat::Starved as usize],
        n[Stat::Sampled as usize],
        n[Stat::Pressured as usize],
        mib(reserve),
        mib(used),
        mib(budget),
        if step_least == u64::MAX {
            0
        } else {
            step_least
        },
        rate(Stat::Lowerings),
        mib(n[Stat::Shortfall as usize]) / span,
        mib(n[Stat::Saved as usize]) / span,
        rate(Stat::TimedOut),
        rate(Stat::OtherRelease),
        rate(Stat::Records),
        rate(Stat::Finer),
        rate(Stat::Coarser),
    );
    for r in reversers.iter().take(16) {
        let (w, h, format, levels) = r.dims;
        tracing::debug!(
            "  mip slot {} turned back {} times ({} since the start): {w}x{h}, format {format}, {levels} levels; recent \
             events (+n loaded to n levels, -n dropped, =n unchanged, ?n asked, @frame) {}",
            r.index,
            r.turns,
            r.ever,
            r.history
        );
    }
}
