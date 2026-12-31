//! Wave 2 Stage `43C`: Zero-Replay Direct Native Command List Pass-Through,
//! Inline `DirectStateTracker` Redundant-State Elision, and Legacy UMA
//! `watch.rs` / VEH Guard Diet.
//!
//! # Runtime Toggle & Safety Guards
//! - `PEGASUS_DIRECT_NATIVE_CL`: default ON (`true`); `0`/`off`/`false`/`no`
//!   cleanly reverts Stage `43C` direct graphics cutoff, inline state elision,
//!   and sub-range watch/VEH diet back to Stage `43B` behavior.
//! - Automatically yields when `crate::pix::capturing()`,
//!   `crate::diag_snapshot::is_recording()`, `PEGASUS_GPU_TIMING`, or DRED
//!   (`crate::host::dred_on()`) is active, and respects `PEGASUS_SEAM_STRICT=1`
//!   (`crate::native_book::strict_mode()`).
//!
//! # Architecture
//! 1. **Inline [`DirectStateTracker`]:** Lives on every [`crate::host::HostList`]
//!    and mirrors the exact last hardware-bound D3D12 COM state on its open
//!    `ID3D12GraphicsCommandList7` across all 10 tracked state slots
//!    (`heaps`, `gfx_root_sig`, `comp_root_sig`, `pso`, `topology`, `stencil_ref`,
//!    `blend_factor`, `viewports`, `scissors`, `index_buffer`). Synchronized from
//!    `ReplayTracker` immediately upon `CmdStream` materialization and
//!    automatically invalidated on any out-of-band `HostList::d3d_list()` /
//!    `d3d_list_v7()` layer injection (`Solarius`, `DLSS-RR`, `Sentinel`, `OMM`,
//!    `RT builds`, `WarpForge`, `hudless`, `overlay`, `card_constant_slot`,
//!    `diag_snapshot`, custom-signature `ExecuteIndirect`).
//! 2. **Direct graphics recording:** Two large graphics samples at a phase
//!    ordinal (or consecutive unkeyed title uses) arm a state, draw or ordered
//!    enhanced barrier opener. Changed work resumes graph capture on the
//!    same host. Spills and legacy cutoffs are measured separately.
//! 3. **Sound Legacy `watch.rs` & VEH Guard Diet:** Clips provably GPU-owned /
//!    readback / fed-heap / pieces / live-`finals` sub-ranges out of mirrored
//!    `Shadow` refresh spans and submission-wide `ask_once`/`ask_ahead` spans
//!    before `GetWriteWatch` or `PAGE_READONLY` VEH guards execute, without ever
//!    skipping genuinely CPU-writable mirrored memory.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{D3D12_INDEX_BUFFER_VIEW, D3D12_VIEWPORT};

/// Pure graphics command-count cutoff before a mega draw-bearing graphics list
/// transitions from `CmdStream` capture to zero-replay direct recording.
///
/// Aligned with `Coalesce 2.0`'s `2048`-command capture budget so normal lists keep
/// full cross-list merging and background `EarlyReplay` worker offload off RAGE's
/// critical-path subrender threads, while oversized mega-lists record directly.
pub(crate) const DIRECT_GFX_CUTOFF_CMDS: usize = 2048;

/// Pure graphics draw-call cutoff (`DrawInstanced`, `DrawIndexedInstanced`,
/// `DispatchMesh`, graphics `ExecuteIndirect`) before transitioning to
/// zero-replay direct recording (preserving `Coalesce 2.0` + `EarlyReplay`
/// parallel recording on standard 32..300-draw lists).
pub(crate) const DIRECT_GFX_CUTOFF_DRAWS: u32 = 512;

/// Inline viewport/scissor tracking slots inside [`DirectStateTracker`] (covers
/// 99.9%+ of title graphics draws while keeping `HostList` / `ReplayTracker` L1-lean;
/// multi-viewport calls with `> 4` entries cleanly bypass elision and pass straight through).
pub(crate) const MAX_TRACKED_VIEWPORTS: usize = 4;
pub(crate) const MAX_TRACKED_SCISSORS: usize = 4;

/// D3D12 default blend factor `[1.0; 4]` (passed explicitly instead of `NULL`
/// to avoid NVIDIA driver dereference).
pub(crate) const DEFAULT_BLEND_FACTOR: [f32; 4] = [1.0; 4];

/// Sentinel count value indicating an unknown / uninitialized array slot in
/// [`DirectStateTracker`].
const COUNT_UNKNOWN: u8 = u8::MAX;

/// Pure parser for `PEGASUS_DIRECT_NATIVE_CL` (default ON; `0`/`off`/`false`/`no` disables).
#[inline]
#[must_use]
pub fn parse_direct_native_env(raw: Option<&str>) -> bool {
    let Some(word) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(word == "0"
        || word.eq_ignore_ascii_case("off")
        || word.eq_ignore_ascii_case("false")
        || word.eq_ignore_ascii_case("no"))
}

/// Returns `true` when Stage `43C` zero-replay direct command list pass-through,
/// inline state elision, and watch/VEH diet are enabled (`PEGASUS_DIRECT_NATIVE_CL`, default ON).
#[inline]
#[must_use]
pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_DIRECT_NATIVE_CL").ok();
        parse_direct_native_env(raw.as_deref())
    })
}

/// Independent opt-out for native starts. Preserve the prior graphics
/// cutoff, merge limits, watch filters and direct state toggle.
#[inline]
pub(crate) fn zero_replay_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled()
        && *ON.get_or_init(|| {
            let raw = pegasus_core::env::var("PEGASUS_ZERO_REPLAY").ok();
            parse_direct_native_env(raw.as_deref())
        })
}

// A scheduler invocation may record several lists, on a different worker
// and with different title objects each frame. Only the score survives it.
// Zero is the unkeyed sentinel. Overflow never aliases a valid phase or list.
const PHASE_ORDINALS: usize = 16;
const PHASE_SLOTS: usize = 256 * PHASE_ORDINALS;
static PHASE_HEAT: [AtomicU8; PHASE_SLOTS] = [const { AtomicU8::new(0) }; PHASE_SLOTS];

thread_local! {
    static PHASE: Cell<Option<(u32, usize)>> = const { Cell::new(None) };
}

/// Scope a prediction hint to an existing scheduler call, including nested calls.
/// Never use this identity for resource, order or lifetime decisions.
pub fn with_recording_phase<T>(phase: Option<u32>, record: impl FnOnce() -> T) -> T {
    if !zero_replay_enabled() {
        return record();
    }
    struct Restore(Option<(u32, usize)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PHASE.set(self.0);
        }
    }
    let _guard = Restore(PHASE.replace(phase.filter(|id| *id < 256).map(|id| (id, 0))));
    record()
}

pub(crate) fn next_phase_slot() -> usize {
    let Some((id, ordinal)) = PHASE.get() else {
        return 0;
    };
    if ordinal >= PHASE_ORDINALS {
        return 0;
    }
    PHASE.set(Some((id, ordinal + 1)));
    1 + id as usize * PHASE_ORDINALS + ordinal
}

pub(crate) fn phase_heat(slot: usize) -> u8 {
    PHASE_HEAT[slot - 1].load(Ordering::Relaxed)
}

pub(crate) fn train_phase(slot: usize, eligible: bool) {
    if slot != 0 {
        let heat = &PHASE_HEAT[slot - 1];
        if eligible {
            // Concurrent closes may undertrain. A stale positive observation
            // must never overwrite a newer negative observation.
            let prior = heat.load(Ordering::Relaxed);
            if prior < 2 {
                let _ =
                    heat.compare_exchange(prior, prior + 1, Ordering::Relaxed, Ordering::Relaxed);
            }
        } else {
            heat.store(0, Ordering::Relaxed);
        }
    }
}

/// Graphics nodes always carry Unknown and no shader hash. The only
/// production registrations, water and lights, operate on tagged compute
/// passes. Reject an unexpected registry or a changed graphics decision.
pub(crate) fn graphics_hooks_allow_native() -> bool {
    use pegasus_framegraph::hooks;
    if !pegasus_framegraph::dag_enabled() || !hooks::has_hooks() {
        return true;
    }
    graphics_hooks_compatible(
        hooks::hook_count(),
        crate::omnissiah_rt_plugins::rt_water_active(),
        crate::omnissiah_rt_plugins::rt_lights_active(),
        || {
            hooks::evaluate_hooks(
                pegasus_framegraph::tags::FgPassTag::Unknown,
                None,
                &Default::default(),
            )
        },
    )
}

fn graphics_hooks_compatible(
    registered: usize,
    water: bool,
    lights: bool,
    evaluate: impl FnOnce() -> pegasus_framegraph::hooks::HookAction,
) -> bool {
    registered == usize::from(water) + usize::from(lights)
        && matches!(evaluate(), pegasus_framegraph::hooks::HookAction::Keep)
}

/// Opt-in gate for per-setter `Mutex<DirectStateTracker>` redundant-state elision on open
/// `HostList`s (`PEGASUS_DIRECT_STATE_ELIDE=1|on|true|yes`). Default `false` because
/// `SingleWriterDrawState` already deduplicates 99.98% of title state transitions before
/// reaching `HostList::direct_set_*`, so locking a `Mutex` on every genuine state change
/// across 10k+ draws/f yielded only `~0.9` elisions/f while adding thousands of locks/f.
#[inline]
#[must_use]
pub fn direct_state_elide_enabled() -> bool {
    #[cfg(test)]
    if TEST_FORCE_DIRECT_STATE_ELIDE.load(Ordering::Relaxed) {
        return true;
    }
    static ELIDE: OnceLock<bool> = OnceLock::new();
    *ELIDE.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_DIRECT_STATE_ELIDE").ok();
        matches!(
            raw.as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("1" | "on" | "true" | "yes")
        )
    })
}

#[cfg(test)]
static TEST_FORCE_DIRECT_STATE_ELIDE: AtomicBool = AtomicBool::new(false);

/// Returns `true` when strict named-seam verification (`PEGASUS_SEAM_STRICT=1`) is enabled.
#[inline]
#[must_use]
pub fn strict_mode() -> bool {
    crate::native_book::strict_mode()
}

/// Pure decision predicate for [`active_for_direct_state`].
/// Intentionally remains `true` under `D3D12_DRED=1` (`dred_on`) so inline
/// [`DirectStateTracker`] elision is exercised and validated by the D3D12 Debug Layer.
#[inline]
#[must_use]
pub(crate) const fn should_engage_direct_state(
    enabled: bool,
    pix_capturing: bool,
    diag_snapshot_recording: bool,
    diag_timing: bool,
) -> bool {
    enabled && !pix_capturing && !diag_snapshot_recording && !diag_timing
}

/// Pure decision predicate for [`active_for_recording`] (heavy-graphics zero-replay
/// cutoff from `CmdStream`; yields cleanly under DRED alongside `should_capture_stream`).
#[inline]
#[must_use]
pub(crate) const fn should_engage_recording(
    enabled: bool,
    pix_capturing: bool,
    diag_snapshot_recording: bool,
    diag_timing: bool,
    dred_on: bool,
) -> bool {
    should_engage_direct_state(enabled, pix_capturing, diag_snapshot_recording, diag_timing)
        && !dred_on
}

/// Returns `true` when inline [`DirectStateTracker`] redundant-setter elision should
/// engage on open `ID3D12GraphicsCommandList7` lists.
///
/// Remains active under `D3D12_DEBUG=1` + `D3D12_DRED=1` (`dred_on()`) so inline state
/// elision is validated by the D3D12 Debug Layer (`HostList::should_capture_stream()`
/// already gates `CmdStream` capture under DRED, and `stamp_before()` accesses
/// `d3d_list()` which automatically invalidates `DirectStateTracker`).
#[inline]
#[must_use]
pub fn active_for_direct_state() -> bool {
    if !direct_state_elide_enabled() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    let diag_timing = crate::host::timing_run();
    #[cfg(not(feature = "diagnostics"))]
    let diag_timing = false;
    should_engage_direct_state(
        enabled(),
        crate::pix::capturing(),
        crate::diag_snapshot::is_recording(),
        diag_timing,
    )
}

/// Returns `true` when Stage `43C` zero-replay direct-recording cutoff should engage
/// (enabled and NOT yielding to PIX, `diag_snapshot`, `PEGASUS_GPU_TIMING`, or DRED).
#[inline]
#[must_use]
pub fn active_for_recording() -> bool {
    #[cfg(feature = "diagnostics")]
    let diag_timing = crate::host::timing_run();
    #[cfg(not(feature = "diagnostics"))]
    let diag_timing = false;
    should_engage_recording(
        enabled(),
        crate::pix::capturing(),
        crate::diag_snapshot::is_recording(),
        diag_timing,
        crate::host::dred_on(),
    )
}

/// Returns `true` when Stage `43C` legacy `watch.rs` / VEH guard sub-range diet is active.
#[inline]
#[must_use]
pub fn watch_diet_active() -> bool {
    enabled() && crate::native_book::enabled()
}

/// Emit the configuration and counter legend once per process.
pub fn log_startup_config() {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if LOGGED.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::info!(
        direct_native_cl = enabled(),
        zero_replay = zero_replay_enabled(),
        seam_strict = strict_mode(),
        gfx_cutoff_cmds = DIRECT_GFX_CUTOFF_CMDS,
        gfx_cutoff_draws = DIRECT_GFX_CUTOFF_DRAWS,
        "direct_native: Stage 43C configuration initialized"
    );
    tracing::info!(
        "direct_native legend | direct_lists counts legacy graphics cutoffs. replay_cmds_avoided \
         counts only their diverted pushes within the capture cap. zero_used counts qualifying native \
         lists at Close. zero_pushes counts their typed pushes, including work beyond the cap. \
         Use replay_cmds for actual replay input. direct_submitted includes pre-replayed lists."
    );
}

// -----------------------------------------------------------------------------
// Lock-Free Periodic Telemetry (`INFO pegasus_gpu::direct_native:`)
// -----------------------------------------------------------------------------

/// A title-close sample and a replayed stream are different units. Donors,
/// asynchronous and split work can replay in a later reporting interval.
#[derive(Clone, Copy)]
pub(crate) enum RecordingEvent {
    Reset,
    Armed,
    CaptureOff,
    Split,
    Small,
    Mixed,
    Eligible,
    Warming,
    Blocked,
    Hooks,
    Gated,
    StateFirst,
    Used,
    Changed,
    Pushes,
    Graph,
    Merged,
    Other,
    Submitted,
    PhaseBound,
    PhaseArmed,
    PhaseUsed,
    Ordered,
    OrderedUsed,
    MixedCompute,
    MixedCopy,
    MixedClear,
    MixedRaw,
    NativeStarts,
    NativePushes,
    EarlyCmds,
    SpillCmds,
    CutoffCmds,
    ForcedCmds,
    TailCmds,
    SubmitCmds,
    DonorCmds,
    AsyncCmds,
    ComputeCmds,
    CopyCmds,
    ClearCmds,
    BarrierCmds,
    GraphicsCmds,
    OtherCmds,
    Replayed,
}

use RecordingEvent as Event;

const EVENT_COUNT: usize = Event::Replayed as usize + 1;
static RECORDINGS: [AtomicU64; EVENT_COUNT] = [const { AtomicU64::new(0) }; EVENT_COUNT];

impl RecordingEvent {
    #[cfg(test)]
    pub(crate) fn count(self) -> u64 {
        RECORDINGS[self as usize].load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn note(self) {
        self.add(1);
    }

    #[inline]
    pub(crate) fn add(self, n: usize) {
        RECORDINGS[self as usize].fetch_add(n as u64, Ordering::Relaxed);
    }
}

fn report_recordings(frames: f64) {
    let counts: [u64; EVENT_COUNT] =
        std::array::from_fn(|i| RECORDINGS[i].swap(0, Ordering::Relaxed));
    log_recordings(frames, &counts);
}

fn log_recordings(frames: f64, counts: &[u64; EVENT_COUNT]) {
    if counts.iter().all(|&n| n == 0) {
        return;
    }
    let rate = |event: Event| counts[event as usize] as f64 / frames;
    let used = rate(Event::Used);
    let pushes = rate(Event::Pushes);
    tracing::info!(
        target: "pegasus_gpu::direct_native",
        zero_replay_lists = format_args!("{used:.2}"),
        zero_replay_typed_pushes = format_args!("{pushes:.1}"),
        "recording/f zero_on={} zero_reset={:.2} zero_armed={:.2} zero_capture_off={:.2} zero_split={:.2} zero_small={:.2} zero_mixed={:.2} zero_eligible={:.2} zero_warming={:.2} zero_blocked={:.2} zero_hooks={:.2} zero_gated={:.2} zero_state_first={:.2} zero_used={:.2} zero_changed={:.2} zero_pushes={:.1} replay_graph={:.2} replay_merge={:.2} replay_other={:.2} replay_cmds={:.1}",
        zero_replay_enabled(),
        rate(Event::Reset),
        rate(Event::Armed),
        rate(Event::CaptureOff),
        rate(Event::Split),
        rate(Event::Small),
        rate(Event::Mixed),
        rate(Event::Eligible),
        rate(Event::Warming),
        rate(Event::Blocked),
        rate(Event::Hooks),
        rate(Event::Gated),
        rate(Event::StateFirst),
        used,
        rate(Event::Changed),
        pushes,
        rate(Event::Graph),
        rate(Event::Merged),
        rate(Event::Other),
        rate(Event::Replayed),
    );
    tracing::info!(
        target: "pegasus_gpu::direct_native",
        "recording sources/f direct_submitted={:.2} zero_phase={:.2} zero_phase_armed={:.2} zero_phase_used={:.2} zero_ordered={:.2} zero_ordered_used={:.2} mixed_compute={:.2} mixed_copy={:.2} mixed_clear={:.2} mixed_raw={:.2} native_starts={:.2} native_pushes={:.1} replay_early_cmds={:.1} replay_spill_cmds={:.1} replay_cutoff_cmds={:.1} replay_forced_cmds={:.1} replay_tail_cmds={:.1} replay_submit_cmds={:.1} replay_donor_cmds={:.1} replay_async_cmds={:.1} stream_compute_cmds={:.1} stream_copy_cmds={:.1} stream_clear_cmds={:.1} stream_barrier_cmds={:.1} stream_graphics_cmds={:.1} stream_other_cmds={:.1}",
        rate(Event::Submitted),
        rate(Event::PhaseBound),
        rate(Event::PhaseArmed),
        rate(Event::PhaseUsed),
        rate(Event::Ordered),
        rate(Event::OrderedUsed),
        rate(Event::MixedCompute),
        rate(Event::MixedCopy),
        rate(Event::MixedClear),
        rate(Event::MixedRaw),
        rate(Event::NativeStarts),
        rate(Event::NativePushes),
        rate(Event::EarlyCmds),
        rate(Event::SpillCmds),
        rate(Event::CutoffCmds),
        rate(Event::ForcedCmds),
        rate(Event::TailCmds),
        rate(Event::SubmitCmds),
        rate(Event::DonorCmds),
        rate(Event::AsyncCmds),
        rate(Event::ComputeCmds),
        rate(Event::CopyCmds),
        rate(Event::ClearCmds),
        rate(Event::BarrierCmds),
        rate(Event::GraphicsCmds),
        rate(Event::OtherCmds),
    );
}

/// Disjoint replay counts. Graph/async takes precedence over merged
/// donors. The remainder includes opening streams, early and forced spills.
pub(crate) fn note_replay(cmds: usize, graph: bool, merged: bool) {
    if cmds == 0 || !enabled() {
        return;
    }
    if graph {
        Event::Graph.note();
    } else if merged {
        Event::Merged.note();
    } else {
        Event::Other.note();
    }
    Event::Replayed.add(cmds);
}

static DIRECT_ACCESSES: AtomicU64 = AtomicU64::new(0);
static PREV_DIRECT_ACCESSES: AtomicU64 = AtomicU64::new(0);
static DIRECT_LISTS: AtomicU64 = AtomicU64::new(0);
static MERGED_MICRO_LISTS: AtomicU64 = AtomicU64::new(0);
static DIRECT_STATE_ELIDED: AtomicU64 = AtomicU64::new(0);
static REPLAY_CMDS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static WATCH_QUERIES_ELIDED: AtomicU64 = AtomicU64::new(0);
static VEH_GUARDS_ELIDED: AtomicU64 = AtomicU64::new(0);

static PREV_DIRECT_LISTS: AtomicU64 = AtomicU64::new(0);
static PREV_MERGED_MICRO_LISTS: AtomicU64 = AtomicU64::new(0);
static PREV_DIRECT_STATE_ELIDED: AtomicU64 = AtomicU64::new(0);
static PREV_REPLAY_CMDS_AVOIDED: AtomicU64 = AtomicU64::new(0);
static PREV_WATCH_QUERIES_ELIDED: AtomicU64 = AtomicU64::new(0);
static PREV_VEH_GUARDS_ELIDED: AtomicU64 = AtomicU64::new(0);

/// Cumulative telemetry snapshot for Stage `43C` (`direct_native`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirectNativeStats {
    /// Legacy graphics cutoffs only. Native starts have separate close counters.
    pub direct_lists: u64,
    /// Direct handles and tracked setters, including calls without a cutoff.
    pub direct_accesses: u64,
    pub merged_micro_lists: u64,
    pub direct_state_elided: u64,
    /// In-budget typed pushes diverted by the legacy cutoff only.
    pub replay_cmds_avoided: u64,
    pub watch_queries_elided: u64,
    pub veh_guards_elided: u64,
}

#[inline]
pub(crate) fn note_direct_list() {
    if enabled() {
        DIRECT_LISTS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_merged_micro_list() {
    if enabled() {
        MERGED_MICRO_LISTS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn add_direct_state_elided(count: u64) {
    if count != 0 && enabled() {
        DIRECT_STATE_ELIDED.fetch_add(count, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn add_direct_accesses(count: u64) {
    if count != 0 {
        DIRECT_ACCESSES.fetch_add(count, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn add_replay_cmds_avoided(count: u64) {
    if count != 0 && enabled() {
        REPLAY_CMDS_AVOIDED.fetch_add(count, Ordering::Relaxed);
    }
}

/// Pure helper computing `HostList::effective_materialized_cmds` so disabling
/// `PEGASUS_DIRECT_NATIVE_CL=0` preserves exact Stage `43B` `Host::gather` merge budgets.
#[inline]
#[must_use]
pub(crate) const fn effective_materialized_cmds_for(
    direct_native_enabled: bool,
    early_materialized_cmds: usize,
    direct_cmds_avoided: u64,
) -> usize {
    if direct_native_enabled {
        early_materialized_cmds.saturating_add(direct_cmds_avoided as usize)
    } else {
        early_materialized_cmds
    }
}

#[inline]
pub(crate) fn note_watch_query_elided() {
    if enabled() {
        WATCH_QUERIES_ELIDED.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_veh_guard_elided() {
    if enabled() {
        VEH_GUARDS_ELIDED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Returns cumulative Stage `43C` counter totals.
#[must_use]
pub fn stats_snapshot() -> DirectNativeStats {
    DirectNativeStats {
        direct_accesses: DIRECT_ACCESSES.load(Ordering::Relaxed),
        direct_lists: DIRECT_LISTS.load(Ordering::Relaxed),
        merged_micro_lists: MERGED_MICRO_LISTS.load(Ordering::Relaxed),
        direct_state_elided: DIRECT_STATE_ELIDED.load(Ordering::Relaxed),
        replay_cmds_avoided: REPLAY_CMDS_AVOIDED.load(Ordering::Relaxed),
        watch_queries_elided: WATCH_QUERIES_ELIDED.load(Ordering::Relaxed),
        veh_guards_elided: VEH_GUARDS_ELIDED.load(Ordering::Relaxed),
    }
}

/// Emits one periodic structured `INFO pegasus_gpu::direct_native:` telemetry line
/// every 5-second frame-meter window.
pub(crate) fn report_line(frames: f64) {
    if !enabled() {
        return;
    }
    let denom = frames.max(1.0);
    report_recordings(denom);
    let accesses = DIRECT_ACCESSES.load(Ordering::Relaxed);
    let direct_now = DIRECT_LISTS.load(Ordering::Relaxed);
    let merged_now = MERGED_MICRO_LISTS.load(Ordering::Relaxed);
    let state_now = DIRECT_STATE_ELIDED.load(Ordering::Relaxed);
    let avoided_now = REPLAY_CMDS_AVOIDED.load(Ordering::Relaxed);
    let watch_now = WATCH_QUERIES_ELIDED.load(Ordering::Relaxed);
    let veh_now = VEH_GUARDS_ELIDED.load(Ordering::Relaxed);

    if (accesses | direct_now | merged_now | state_now | avoided_now | watch_now | veh_now) == 0 {
        return;
    }

    let direct_delta =
        direct_now.saturating_sub(PREV_DIRECT_LISTS.swap(direct_now, Ordering::Relaxed));
    let merged_delta =
        merged_now.saturating_sub(PREV_MERGED_MICRO_LISTS.swap(merged_now, Ordering::Relaxed));
    let state_delta =
        state_now.saturating_sub(PREV_DIRECT_STATE_ELIDED.swap(state_now, Ordering::Relaxed));
    let avoided_delta =
        avoided_now.saturating_sub(PREV_REPLAY_CMDS_AVOIDED.swap(avoided_now, Ordering::Relaxed));
    let watch_delta =
        watch_now.saturating_sub(PREV_WATCH_QUERIES_ELIDED.swap(watch_now, Ordering::Relaxed));
    let veh_delta = veh_now.saturating_sub(PREV_VEH_GUARDS_ELIDED.swap(veh_now, Ordering::Relaxed));

    let access_pf = accesses.saturating_sub(PREV_DIRECT_ACCESSES.swap(accesses, Ordering::Relaxed))
        as f64
        / denom;
    let direct_pf = direct_delta as f64 / denom;
    let merged_pf = merged_delta as f64 / denom;
    let state_pf = state_delta as f64 / denom;
    let avoided_pf = avoided_delta as f64 / denom;
    let watch_pf = watch_delta as f64 / denom;
    let veh_pf = veh_delta as f64 / denom;

    tracing::info!(
        target: "pegasus_gpu::direct_native",
        direct_accesses = format_args!("{access_pf:.1}/f"),
        direct_lists = format_args!("{direct_pf:.1}/f"),
        merged_micro_lists = format_args!("{merged_pf:.1}/f"),
        direct_state_elided = format_args!("{state_pf:.1}/f"),
        replay_cmds_avoided = format_args!("{avoided_pf:.1}/f"),
        watch_queries_elided = format_args!("{watch_pf:.1}/f"),
        veh_guards_elided = format_args!("{veh_pf:.1}/f"),
        legacy_gfx_cutoffs = format_args!("{direct_pf:.1}/f"),
        legacy_cutoff_pushes_avoided = format_args!("{avoided_pf:.1}/f"),
        "direct_native: direct_lists={direct_pf:.1}/f direct_accesses={access_pf:.1}/f merged_micro_lists={merged_pf:.1}/f direct_state_elided={state_pf:.1}/f replay_cmds_avoided={avoided_pf:.1}/f watch_queries_elided={watch_pf:.1}/f veh_guards_elided={veh_pf:.1}/f",
    );
}

// -----------------------------------------------------------------------------
// Inline Hardware-State Redundant-Setter Elision (`DirectStateTracker`)
// -----------------------------------------------------------------------------

#[inline]
fn viewport_bits(vp: &D3D12_VIEWPORT) -> [u32; 6] {
    [
        vp.TopLeftX.to_bits(),
        vp.TopLeftY.to_bits(),
        vp.Width.to_bits(),
        vp.Height.to_bits(),
        vp.MinDepth.to_bits(),
        vp.MaxDepth.to_bits(),
    ]
}

#[inline]
const fn scissor_corners(r: &RECT) -> [i32; 4] {
    [r.left, r.top, r.right, r.bottom]
}

#[inline]
fn blend_bits(factor: Option<[f32; 4]>) -> [u32; 4] {
    factor.unwrap_or(DEFAULT_BLEND_FACTOR).map(f32::to_bits)
}

#[inline]
const fn index_buffer_key(view: Option<&D3D12_INDEX_BUFFER_VIEW>) -> Option<(u64, u32, i32)> {
    match view {
        Some(v) => Some((v.BufferLocation, v.SizeInBytes, v.Format.0)),
        None => None,
    }
}

/// Exact hardware-bound D3D12 state cache attached inline to every open
/// [`crate::host::HostList`] (`ID3D12GraphicsCommandList7`).
///
/// Tracks all 10 redundant-setter state slots in O(1) with zero heap allocations:
/// - `heaps` (`[usize; 2]` + `heap_count`) — changing heaps invalidates BOTH root signatures
/// - `gfx_root_sig` (`usize`)
/// - `comp_root_sig` (`usize`)
/// - `pso` (`usize`)
/// - `topology` (`Option<i32>`)
/// - `stencil_ref` (`Option<u32>`)
/// - `blend_factor` (`Option<[u32; 4]>`, bit-exact `f32::to_bits`)
/// - `viewports` (`[[u32; 6]; 16]` + `viewport_count`, bit-exact)
/// - `scissors` (`[[i32; 4]; 16]` + `scissor_count`)
/// - `index_buffer` (`Option<Option<(u64, u32, i32)>>`)
///
/// Synchronized immediately from `ReplayTracker` on `CmdStream` materialization and
/// invalidated via [`Self::invalidate_for_layer_injection`] on any out-of-band layer
/// access (`HostList::d3d_list` / `d3d_list_v7`, `DrawState::forget_host_state`, or
/// custom-signature `ExecuteIndirect`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DirectStateTracker {
    heap_count: u8,
    heaps: [usize; 2],
    gfx_root_sig: usize,
    comp_root_sig: usize,
    pso: usize,
    topology: Option<i32>,
    stencil_ref: Option<u32>,
    blend_factor: Option<[u32; 4]>,
    viewport_count: u8,
    viewports: [[u32; 6]; MAX_TRACKED_VIEWPORTS],
    scissor_count: u8,
    scissors: [[i32; 4]; MAX_TRACKED_SCISSORS],
    index_buffer: Option<Option<(u64, u32, i32)>>,
}

impl Default for DirectStateTracker {
    #[inline]
    fn default() -> Self {
        Self::new_unknown()
    }
}

impl DirectStateTracker {
    /// Creates an empty tracker where every hardware state slot is unknown.
    #[inline]
    #[must_use]
    pub(crate) const fn new_unknown() -> Self {
        Self {
            heap_count: COUNT_UNKNOWN,
            heaps: [0; 2],
            gfx_root_sig: 0,
            comp_root_sig: 0,
            pso: 0,
            topology: None,
            stencil_ref: None,
            blend_factor: None,
            viewport_count: COUNT_UNKNOWN,
            viewports: [[0; 6]; MAX_TRACKED_VIEWPORTS],
            scissor_count: COUNT_UNKNOWN,
            scissors: [[0; 4]; MAX_TRACKED_SCISSORS],
            index_buffer: None,
        }
    }

    /// Resets all tracked state slots back to unknown (on list reset/close).
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.heap_count = COUNT_UNKNOWN;
        self.heaps = [0; 2];
        self.gfx_root_sig = 0;
        self.comp_root_sig = 0;
        self.pso = 0;
        self.topology = None;
        self.stencil_ref = None;
        self.blend_factor = None;
        self.viewport_count = COUNT_UNKNOWN;
        self.scissor_count = COUNT_UNKNOWN;
        self.index_buffer = None;
    }

    /// Invalidates every tracked state slot around an out-of-band layer injection
    /// (`Solarius`, `DLSS-RR`, `Sentinel`, `OMM`, `RT builds`, `WarpForge`, `hudless`,
    /// `overlay`, `diag_snapshot`, `card_constant_slot`, custom-signature `ExecuteIndirect`)
    /// so no subsequent title command can ever elide against mutated hardware state.
    #[inline]
    pub(crate) fn invalidate_for_layer_injection(&mut self) {
        self.reset();
    }

    /// Returns `true` if at least one hardware state slot is currently cached.
    #[inline]
    #[must_use]
    pub(crate) const fn has_tracked_state(&self) -> bool {
        self.heap_count != COUNT_UNKNOWN
            || self.gfx_root_sig != 0
            || self.comp_root_sig != 0
            || self.pso != 0
            || self.topology.is_some()
            || self.stencil_ref.is_some()
            || self.blend_factor.is_some()
            || self.viewport_count != COUNT_UNKNOWN
            || self.scissor_count != COUNT_UNKNOWN
            || self.index_buffer.is_some()
    }

    /// Returns `true` if `SetDescriptorHeaps` matches the already-bound heap set and
    /// can be elided. On any change, updates cached heaps and clears BOTH root
    /// signatures per D3D12 hardware specification.
    #[inline]
    pub(crate) fn try_elide_descriptor_heaps(&mut self, count: u8, raw_pair: [usize; 2]) -> bool {
        if count == 0 || count > 2 {
            self.heap_count = COUNT_UNKNOWN;
            self.heaps = [0; 2];
            self.gfx_root_sig = 0;
            self.comp_root_sig = 0;
            return false;
        }
        let normalized = if count == 1 {
            [raw_pair[0], 0]
        } else {
            raw_pair
        };
        if self.heap_count == count && self.heaps == normalized {
            return true;
        }
        self.heap_count = count;
        self.heaps = normalized;
        // D3D12 invalidates both graphics and compute root signatures on heap change.
        self.gfx_root_sig = 0;
        self.comp_root_sig = 0;
        false
    }

    /// Returns `true` if `SetGraphicsRootSignature` / `SetComputeRootSignature` matches
    /// the already-bound signature at that bind point.
    #[inline]
    pub(crate) fn try_elide_root_signature(&mut self, compute: bool, raw: usize) -> bool {
        let slot = if compute {
            &mut self.comp_root_sig
        } else {
            &mut self.gfx_root_sig
        };
        if raw == 0 {
            *slot = 0;
            return false;
        }
        if *slot == raw {
            return true;
        }
        *slot = raw;
        false
    }

    /// Returns `true` if `SetPipelineState` matches the already-bound PSO pointer.
    #[inline]
    pub(crate) fn try_elide_pipeline_state(&mut self, raw: usize) -> bool {
        if raw == 0 {
            self.pso = 0;
            return false;
        }
        if self.pso == raw {
            return true;
        }
        self.pso = raw;
        false
    }

    /// Returns `true` if `IASetPrimitiveTopology` matches the already-bound topology.
    #[inline]
    pub(crate) fn try_elide_topology(&mut self, topo: i32) -> bool {
        if self.topology == Some(topo) {
            return true;
        }
        self.topology = Some(topo);
        false
    }

    /// Returns `true` if `OMSetStencilRef` matches the already-bound stencil reference.
    #[inline]
    pub(crate) fn try_elide_stencil_ref(&mut self, reference: u32) -> bool {
        if self.stencil_ref == Some(reference) {
            return true;
        }
        self.stencil_ref = Some(reference);
        false
    }

    /// Records stencil ref unconditionally (e.g. during replay boundary resets).
    #[inline]
    pub(crate) fn record_stencil_ref(&mut self, reference: u32) {
        self.stencil_ref = Some(reference);
    }

    /// Returns `true` if `OMSetBlendFactor` matches the already-bound bit pattern
    /// (`None` normalizes to D3D12 default `[1.0; 4]`).
    #[inline]
    pub(crate) fn try_elide_blend_factor(&mut self, factor: Option<[f32; 4]>) -> bool {
        let bits = blend_bits(factor);
        if self.blend_factor == Some(bits) {
            return true;
        }
        self.blend_factor = Some(bits);
        false
    }

    /// Records blend factor unconditionally (e.g. during replay boundary resets).
    #[inline]
    pub(crate) fn record_blend_factor(&mut self, factor: Option<[f32; 4]>) {
        self.blend_factor = Some(blend_bits(factor));
    }

    /// Returns `true` if `RSSetViewports` matches the already-bound viewport array
    /// bit-for-bit. Empty or oversized (`> 16`) slices are never elided.
    #[inline]
    pub(crate) fn try_elide_viewports(&mut self, vps: &[D3D12_VIEWPORT]) -> bool {
        if vps.is_empty() || vps.len() > MAX_TRACKED_VIEWPORTS {
            self.viewport_count = COUNT_UNKNOWN;
            return false;
        }
        let n = vps.len();
        if usize::from(self.viewport_count) == n
            && vps
                .iter()
                .enumerate()
                .all(|(i, vp)| self.viewports[i] == viewport_bits(vp))
        {
            return true;
        }
        for (i, vp) in vps.iter().enumerate() {
            self.viewports[i] = viewport_bits(vp);
        }
        self.viewport_count = n as u8;
        false
    }

    /// Records viewports unconditionally (used during `CmdStream` replay -> direct sync).
    #[inline]
    pub(crate) fn record_viewports(&mut self, vps: &[D3D12_VIEWPORT]) {
        if vps.is_empty() || vps.len() > MAX_TRACKED_VIEWPORTS {
            self.viewport_count = COUNT_UNKNOWN;
            return;
        }
        for (i, vp) in vps.iter().enumerate() {
            self.viewports[i] = viewport_bits(vp);
        }
        self.viewport_count = vps.len() as u8;
    }

    /// Returns `true` if `RSSetScissorRects` matches the already-bound scissor array.
    /// Empty or oversized (`> 16`) slices are never elided.
    #[inline]
    pub(crate) fn try_elide_scissors(&mut self, rects: &[RECT]) -> bool {
        if rects.is_empty() || rects.len() > MAX_TRACKED_SCISSORS {
            self.scissor_count = COUNT_UNKNOWN;
            return false;
        }
        let n = rects.len();
        if usize::from(self.scissor_count) == n
            && rects
                .iter()
                .enumerate()
                .all(|(i, r)| self.scissors[i] == scissor_corners(r))
        {
            return true;
        }
        for (i, r) in rects.iter().enumerate() {
            self.scissors[i] = scissor_corners(r);
        }
        self.scissor_count = n as u8;
        false
    }

    /// Records scissor rectangles unconditionally (used during `CmdStream` replay -> direct sync).
    #[inline]
    pub(crate) fn record_scissors(&mut self, rects: &[RECT]) {
        if rects.is_empty() || rects.len() > MAX_TRACKED_SCISSORS {
            self.scissor_count = COUNT_UNKNOWN;
            return;
        }
        for (i, r) in rects.iter().enumerate() {
            self.scissors[i] = scissor_corners(r);
        }
        self.scissor_count = rects.len() as u8;
    }

    /// Returns `true` if `IASetIndexBuffer` matches the already-bound `(gpu_va, size, fmt)`
    /// (including consecutive `None` unbinds).
    #[inline]
    pub(crate) fn try_elide_index_buffer(
        &mut self,
        view: Option<&D3D12_INDEX_BUFFER_VIEW>,
    ) -> bool {
        let encoded = index_buffer_key(view);
        if self.index_buffer == Some(encoded) {
            return true;
        }
        self.index_buffer = Some(encoded);
        false
    }

    /// Records index buffer unconditionally (used during `CmdStream` replay -> direct sync).
    #[inline]
    pub(crate) fn record_index_buffer(&mut self, view: Option<&D3D12_INDEX_BUFFER_VIEW>) {
        self.index_buffer = Some(index_buffer_key(view));
    }
}

// -----------------------------------------------------------------------------
// Zero-Replay Direct Graphics Cutoff Predicate
// -----------------------------------------------------------------------------

/// Pure decision predicate determining whether a `CmdStream` capturing a pure-graphics
/// draw list should immediately materialize onto its open `ID3D12GraphicsCommandList7`
/// so all subsequent draws/roots/states record zero-replay directly.
///
/// Guarantees:
/// - `PEGASUS_DIRECT_NATIVE_CL=0` (or PIX/timing/DRED/diag_snapshot) returns `false`.
/// - Pure `BARRIER_ONLY` (`gfx_draws == 0, !has_graphics`) and `WRITE_ONLY` lists stay
///   captured for `Coalesce 1.0/2.0` folding/skipping.
/// - Clear-only micro-lists (`gfx_draws == 0`) remain eligible for `AegisDAG` clear dedup.
/// - Small graphics micro-lists (`< DIRECT_GFX_CUTOFF_CMDS` and `< DIRECT_GFX_CUTOFF_DRAWS`)
///   remain captured for `Coalesce 2.0` micro-stream merging.
/// - Compute queue lists and mixed lists with any compute `Dispatch` or compute
///   `ExecuteIndirect` return `false` so `AegisDAG 2.0` wave-packing & `AutoAsync` stay 100% active.
#[inline]
#[must_use]
pub(crate) const fn should_materialize_for_direct_graphics(
    direct_native_active: bool,
    is_compute_list: bool,
    has_graphics: bool,
    has_dispatch: bool,
    has_compute_indirect: bool,
    stream_cmds: usize,
    gfx_draws: u32,
) -> bool {
    if !direct_native_active
        || is_compute_list
        || !has_graphics
        || has_dispatch
        || has_compute_indirect
    {
        return false;
    }
    gfx_draws >= DIRECT_GFX_CUTOFF_DRAWS || (gfx_draws > 0 && stream_cmds >= DIRECT_GFX_CUTOFF_CMDS)
}

// -----------------------------------------------------------------------------
// Sound Legacy UMA `watch.rs` & VEH Guard Sub-Range Diet
// -----------------------------------------------------------------------------

/// Pure half-open interval subtraction: appends all non-empty sub-ranges of `[lo, hi)`
/// NOT covered by any hole in `holes` (which may be unsorted or overlapping) into `out`,
/// returning `true` iff at least one byte of `[lo, hi)` was clipped out.
pub(crate) fn subtract_exempt_holes(
    lo: usize,
    hi: usize,
    holes: &mut [(usize, usize)],
    out: &mut Vec<(usize, usize)>,
) -> bool {
    if lo >= hi {
        return false;
    }
    if holes.is_empty() {
        out.push((lo, hi));
        return false;
    }
    holes.sort_unstable_by_key(|&(a, _)| a);
    let mut cursor = lo;
    let mut clipped_any = false;
    for &(h_lo, h_hi) in holes.iter() {
        if h_hi <= cursor {
            continue;
        }
        if h_lo >= hi {
            break;
        }
        let cut_lo = h_lo.max(cursor);
        let cut_hi = h_hi.min(hi);
        if cut_lo > cursor {
            out.push((cursor, cut_lo));
        }
        if cut_hi > cut_lo {
            clipped_any = true;
            cursor = cut_hi;
            if cursor >= hi {
                break;
            }
        }
    }
    if cursor < hi {
        out.push((cursor, hi));
    }
    clipped_any
}

/// Returns `true` iff `[lo, hi)` is wholly covered by a provably GPU-only / readback /
/// fed-heap / pieces authority where the title performs no untracked CPU writes.
#[inline]
#[must_use]
pub(crate) fn is_span_gpu_owned_exempt(lo: usize, hi: usize) -> bool {
    if lo >= hi || !watch_diet_active() {
        return false;
    }
    let len = hi - lo;
    crate::regions::owned(lo, len)
        || crate::heapfeed::holds(lo as u64, len as u64)
        || crate::pieces::bounds()
            .is_some_and(|(p_lo, p_hi)| (lo as u64) >= p_lo && (hi as u64) <= p_hi)
        || crate::native_book::is_watch_exempt_host_shelf(lo, len)
}

/// The diet already checks both authoritative ownership and host shelves.
/// Only the legacy path needs the full book lookup.
#[inline]
pub(crate) fn watch_exempt(lo: usize, hi: usize) -> bool {
    if watch_diet_active() {
        is_span_gpu_owned_exempt(lo, hi)
    } else {
        lo < hi && crate::native_book::is_watch_exempt_owned(lo, hi - lo)
    }
}

/// Collects all provably GPU-owned / non-CPU-writable sub-ranges overlapping `[lo, hi)`
/// into `holes` (regions::owned pool+taken, layer-owned `D3D12_HEAP_TYPE_READBACK` shelves
/// via lock-free `host_shelf_envelope`, `heapfeed`, and `pieces`).
pub(crate) fn collect_gpu_exempt_subranges(lo: usize, hi: usize, holes: &mut Vec<(usize, usize)>) {
    if lo >= hi || !watch_diet_active() {
        return;
    }
    let len = hi - lo;
    if crate::regions::touches_owned(lo, len) {
        holes.extend(crate::regions::owned_ranges_meeting(lo, len));
    }
    let shelf_hits = crate::native_book::host_shelf_ranges_meeting(lo, hi);
    if !shelf_hits.is_empty() {
        holes.extend(shelf_hits);
    }
    if let Some((f_lo, f_hi)) = crate::heapfeed::fed_bounds() {
        let a = (f_lo as usize).max(lo);
        let b = (f_hi as usize).min(hi);
        if a < b {
            holes.push((a, b));
        }
    }
    if let Some((p_lo, p_hi)) = crate::pieces::bounds() {
        let a = (p_lo as usize).max(lo);
        let b = (p_hi as usize).min(hi);
        if a < b {
            holes.push((a, b));
        }
    }
}

/// Clips provably watch-exempt sub-ranges out of `[lo, hi)` before issuing
/// `watch::ask_once` / `watch::ask_ahead` kernel queries.
///
/// When `clip_finals` is `true` (the owning `Shadow` has NO in-flight shader writes
/// requiring `stale_why` journal coverage), live `crate::finals` ranges (`StreamedChunk`
/// and unlocked `WriteCombined` buffers, which `Shadow::update` refreshes via
/// `finals::refresh_finals` without ever querying `watch::writes_into`) are clipped out too.
///
/// Returns true when any bytes were clipped. Only a fully removed span
/// spares an entire query. Partial savings still count as book bypasses.
pub(crate) fn clip_watch_ask_span(
    lo: usize,
    hi: usize,
    clip_finals: bool,
    out: &mut Vec<(usize, usize)>,
) -> bool {
    if lo >= hi {
        return false;
    }
    if !watch_diet_active() {
        if crate::native_book::is_watch_exempt_owned(lo, hi - lo) {
            crate::native_book::note_watch_bypassed();
            return true;
        }
        out.push((lo, hi));
        return false;
    }
    // Fast whole-span bypass before allocating any holes vector.
    if is_span_gpu_owned_exempt(lo, hi) || (clip_finals && crate::finals::covers_whole_span(lo, hi))
    {
        note_watch_query_elided();
        crate::native_book::note_watch_bypassed();
        return true;
    }
    let mut holes: Vec<(usize, usize)> = Vec::new();
    collect_gpu_exempt_subranges(lo, hi, &mut holes);
    if clip_finals && crate::finals::touches(lo, hi) {
        holes.extend(crate::finals::live_spans_meeting(lo, hi));
    }
    if holes.is_empty() {
        out.push((lo, hi));
        return false;
    }
    let clipped = clip_watch_holes(lo, hi, &mut holes, out, note_watch_query_elided);
    if clipped {
        crate::native_book::note_watch_bypassed();
    }
    clipped
}

#[inline]
fn clip_watch_holes(
    lo: usize,
    hi: usize,
    holes: &mut [(usize, usize)],
    out: &mut Vec<(usize, usize)>,
    note_whole_query: impl FnOnce(),
) -> bool {
    let before = out.len();
    let clipped = subtract_exempt_holes(lo, hi, holes, out);
    if clipped && out.len() == before {
        note_whole_query();
    }
    clipped
}

/// Classification of one 64 KiB block inside `watch::guard_known_view_locked`
/// for sound `PAGE_READONLY` VEH guard elimination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VehBlockAction {
    /// Genuinely CPU-writable mirrored memory: install `PAGE_READONLY` guard and
    /// mark dirty as normal.
    GuardNormally,
    /// Provably GPU-owned / non-CPU-writable (`regions::owned`, `heapfeed`, `pieces`,
    /// authoritative `NativeResourceBook` `GpuOnly`/`Readback`): skip `VirtualProtect`
    /// AND omit from dirty pages (zero CPU writes possible).
    SkipGpuOwned,
    /// Entire 64 KiB block is covered by live `crate::finals` promises: skip installing
    /// `VirtualProtect(PAGE_READONLY)` (eliminating future `tex_lock` VEH traps), while
    /// keeping the block out of `table.clean`/`table.guarded` and reporting it dirty if
    /// queried directly (`merge_under_writes` soundness).
    SkipFinalGuardOnly,
}

/// Pure classifier used by `watch::guard_known_view_locked` (and unit tests).
#[inline]
#[must_use]
pub(crate) const fn classify_veh_block(
    watch_diet_on: bool,
    gpu_owned_exempt: bool,
    whole_block_final: bool,
) -> VehBlockAction {
    if !watch_diet_on {
        return VehBlockAction::GuardNormally;
    }
    if gpu_owned_exempt {
        VehBlockAction::SkipGpuOwned
    } else if whole_block_final {
        VehBlockAction::SkipFinalGuardOnly
    } else {
        VehBlockAction::GuardNormally
    }
}

/// Live classifier for one 64 KiB view block `[blk_va, blk_va + block_bytes)`.
#[inline]
#[must_use]
pub(crate) fn classify_live_veh_block(blk_va: usize, block_bytes: usize) -> VehBlockAction {
    let on = watch_diet_active();
    if !on || block_bytes == 0 {
        return VehBlockAction::GuardNormally;
    }
    let end = blk_va.saturating_add(block_bytes);
    let gpu_exempt = is_span_gpu_owned_exempt(blk_va, end);
    let whole_final = !gpu_exempt && crate::finals::covers_whole_span(blk_va, end);
    classify_veh_block(on, gpu_exempt, whole_final)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT};

    // These fixtures force the same elision switch or measure the same direct-list counters.
    static DIRECT_RECORDING_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn d47_zero_replay_labels_keep_close_counts_separate_from_all_native_starts() {
        let mut counts = [0; EVENT_COUNT];
        counts[Event::Used as usize] = 6;
        counts[Event::Pushes as usize] = 26_262;
        counts[Event::NativeStarts as usize] = 8;
        counts[Event::NativePushes as usize] = 26_300;
        let lines = crate::framewaits::log_capture::lines_of(|| log_recordings(2.0, &counts));
        let line = lines.iter().find(|s| s.contains("recording/f ")).unwrap();
        for field in [
            "zero_used=3.00",
            "zero_pushes=13131.0",
            "zero_replay_lists=3.00",
            "zero_replay_typed_pushes=13131.0",
        ] {
            assert!(
                line.split_whitespace().any(|s| s == field),
                "{field}: {line}"
            );
        }
    }

    fn make_vp(w: f32, h: f32) -> D3D12_VIEWPORT {
        D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: w,
            Height: h,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }
    }

    fn make_rect(r: i32, b: i32) -> RECT {
        RECT {
            left: 0,
            top: 0,
            right: r,
            bottom: b,
        }
    }

    fn make_ib(va: u64, size: u32, fmt: i32) -> D3D12_INDEX_BUFFER_VIEW {
        D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: va,
            SizeInBytes: size,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(fmt),
        }
    }

    #[test]
    fn env_toggle_parser_matches_specification() {
        assert!(parse_direct_native_env(None));
        assert!(parse_direct_native_env(Some("")));
        assert!(parse_direct_native_env(Some("1")));
        assert!(parse_direct_native_env(Some("on")));
        assert!(parse_direct_native_env(Some("true")));
        assert!(parse_direct_native_env(Some("YES")));
        assert!(!parse_direct_native_env(Some("0")));
        assert!(!parse_direct_native_env(Some("off")));
        assert!(!parse_direct_native_env(Some("FALSE")));
        assert!(!parse_direct_native_env(Some(" no ")));
    }

    #[test]
    fn direct_state_tracker_covers_all_10_slots_elides_repeats_emits_deltas_and_invalidates() {
        let mut t = DirectStateTracker::new_unknown();
        assert!(!t.has_tracked_state());

        // 1. Descriptor heaps + D3D12 root-signature invalidation invariant.
        assert!(!t.try_elide_descriptor_heaps(2, [0x1000, 0x2000]));
        assert!(t.has_tracked_state());
        assert!(t.try_elide_descriptor_heaps(2, [0x1000, 0x2000]));
        // Bind both graphics and compute root signatures.
        assert!(!t.try_elide_root_signature(false, 0x3000));
        assert!(t.try_elide_root_signature(false, 0x3000));
        assert!(!t.try_elide_root_signature(true, 0x4000));
        assert!(t.try_elide_root_signature(true, 0x4000));
        // Changing descriptor heaps MUST invalidate BOTH root signatures!
        assert!(!t.try_elide_descriptor_heaps(1, [0x1000, 0x9999]));
        assert!(t.try_elide_descriptor_heaps(1, [0x1000, 0x0]));
        assert!(!t.try_elide_root_signature(false, 0x3000));
        assert!(!t.try_elide_root_signature(true, 0x4000));
        // Root signature deltas emit and repeat elides.
        assert!(!t.try_elide_root_signature(false, 0x3008));
        assert!(t.try_elide_root_signature(false, 0x3008));
        assert!(!t.try_elide_root_signature(true, 0x4008));
        assert!(t.try_elide_root_signature(true, 0x4008));

        // 2. Pipeline State Object (PSO).
        assert!(!t.try_elide_pipeline_state(0x5000));
        assert!(t.try_elide_pipeline_state(0x5000));
        assert!(!t.try_elide_pipeline_state(0x5008));
        assert!(t.try_elide_pipeline_state(0x5008));
        // Zero pointer never elides and clears cached PSO.
        assert!(!t.try_elide_pipeline_state(0));
        assert!(!t.try_elide_pipeline_state(0x5008));

        // 3. Primitive Topology.
        assert!(!t.try_elide_topology(4));
        assert!(t.try_elide_topology(4));
        assert!(!t.try_elide_topology(5));
        assert!(t.try_elide_topology(5));

        // 4. Stencil Ref.
        assert!(!t.try_elide_stencil_ref(0));
        assert!(t.try_elide_stencil_ref(0));
        assert!(!t.try_elide_stencil_ref(0xFF));
        assert!(t.try_elide_stencil_ref(0xFF));

        // 5. Blend Factor (including None -> [1.0; 4] and bit-exact 0.0 vs -0.0).
        assert!(!t.try_elide_blend_factor(None));
        assert!(t.try_elide_blend_factor(Some([1.0, 1.0, 1.0, 1.0])));
        assert!(!t.try_elide_blend_factor(Some([0.0, 0.0, 0.0, 0.0])));
        assert!(!t.try_elide_blend_factor(Some([-0.0, 0.0, 0.0, 0.0])));
        assert!(t.try_elide_blend_factor(Some([-0.0, 0.0, 0.0, 0.0])));

        // 6. Viewports (single, multi, delta, empty/oversized never elided).
        let vp1 = [make_vp(2560.0, 1440.0)];
        let vp2 = [make_vp(2560.0, 1440.0), make_vp(1280.0, 720.0)];
        assert!(!t.try_elide_viewports(&vp1));
        assert!(t.try_elide_viewports(&vp1));
        assert!(!t.try_elide_viewports(&vp2));
        assert!(t.try_elide_viewports(&vp2));
        assert!(!t.try_elide_viewports(&[]));
        assert!(!t.try_elide_viewports(&vp2));
        let vp_too_many = [make_vp(1.0, 1.0); MAX_TRACKED_VIEWPORTS + 1];
        assert!(!t.try_elide_viewports(&vp_too_many));
        assert!(!t.try_elide_viewports(&vp1));

        // 7. Scissor Rects (single, multi, delta, empty/oversized never elided).
        let sc1 = [make_rect(2560, 1440)];
        let sc2 = [make_rect(2560, 1440), make_rect(1280, 720)];
        assert!(!t.try_elide_scissors(&sc1));
        assert!(t.try_elide_scissors(&sc1));
        assert!(!t.try_elide_scissors(&sc2));
        assert!(t.try_elide_scissors(&sc2));
        assert!(!t.try_elide_scissors(&[]));
        assert!(!t.try_elide_scissors(&sc2));
        let sc_too_many = [make_rect(1, 1); MAX_TRACKED_SCISSORS + 1];
        assert!(!t.try_elide_scissors(&sc_too_many));
        assert!(!t.try_elide_scissors(&sc1));

        // 8. Index Buffer (`Some` vs `None`, format/size/va deltas).
        let ib_a = make_ib(0x1_0000_0000, 4096, DXGI_FORMAT_R16_UINT.0);
        let ib_b = make_ib(0x1_0000_0000, 4096, DXGI_FORMAT_R32_UINT.0);
        assert!(!t.try_elide_index_buffer(Some(&ib_a)));
        assert!(t.try_elide_index_buffer(Some(&ib_a)));
        assert!(!t.try_elide_index_buffer(Some(&ib_b)));
        assert!(t.try_elide_index_buffer(Some(&ib_b)));
        assert!(!t.try_elide_index_buffer(None));
        assert!(t.try_elide_index_buffer(None));
        assert!(!t.try_elide_index_buffer(Some(&ib_a)));

        // 9. Full invalidation for layer injection (`Solarius`, `DLSS-RR`, `Sentinel`, etc.)
        //    must force EVERY slot to re-emit on the very next call!
        t.invalidate_for_layer_injection();
        assert!(!t.has_tracked_state());
        assert!(!t.try_elide_descriptor_heaps(1, [0x1000, 0]));
        assert!(!t.try_elide_root_signature(false, 0x3008));
        assert!(!t.try_elide_root_signature(true, 0x4008));
        assert!(!t.try_elide_pipeline_state(0x5008));
        assert!(!t.try_elide_topology(5));
        assert!(!t.try_elide_stencil_ref(0xFF));
        assert!(!t.try_elide_blend_factor(Some([-0.0, 0.0, 0.0, 0.0])));
        assert!(!t.try_elide_viewports(&vp1));
        assert!(!t.try_elide_scissors(&sc1));
        assert!(!t.try_elide_index_buffer(Some(&ib_a)));
    }

    #[test]
    fn direct_graphics_cutoff_preserves_coalesce_and_aegis_dag_while_bypassing_heavy_draw_lists() {
        // Kill-switch (`PEGASUS_DIRECT_NATIVE_CL=0`) ALWAYS keeps Stage 43B stream capture.
        assert!(!should_materialize_for_direct_graphics(
            false, false, true, false, false, 1000, 200
        ));
        // BARRIER_ONLY / WRITE_ONLY lists (`has_graphics == false`, `gfx_draws == 0`) stay coalesced.
        assert!(!should_materialize_for_direct_graphics(
            true, false, false, false, false, 500, 0
        ));
        // Clear-only / state-only graphics micro-list (`gfx_draws == 0`) stays coalesced.
        assert!(!should_materialize_for_direct_graphics(
            true, false, true, false, false, 250, 0
        ));
        // Small graphics micro-list (`< 192` cmds AND `< 32` draws) stays Coalesce 2.0 merged.
        assert!(!should_materialize_for_direct_graphics(
            true,
            false,
            true,
            false,
            false,
            DIRECT_GFX_CUTOFF_CMDS - 1,
            DIRECT_GFX_CUTOFF_DRAWS - 1
        ));
        // Compute queue list ALWAYS preserves AegisDAG wave-packing & AutoAsync.
        assert!(!should_materialize_for_direct_graphics(
            true, true, true, false, false, 500, 100
        ));
        // Mixed list with compute `Dispatch` or compute `ExecuteIndirect` preserves AegisDAG.
        assert!(!should_materialize_for_direct_graphics(
            true, false, true, true, false, 500, 100
        ));
        assert!(!should_materialize_for_direct_graphics(
            true, false, true, false, true, 500, 100
        ));
        // Heavy pure-graphics draw list hitting command cutoff with >= 1 draw transitions!
        assert!(should_materialize_for_direct_graphics(
            true,
            false,
            true,
            false,
            false,
            DIRECT_GFX_CUTOFF_CMDS,
            1
        ));
        // Heavy pure-graphics draw list hitting draw cutoff transitions even under 192 cmds!
        assert!(should_materialize_for_direct_graphics(
            true,
            false,
            true,
            false,
            false,
            64,
            DIRECT_GFX_CUTOFF_DRAWS
        ));
    }

    #[test]
    fn subtract_exempt_holes_clips_exempt_subranges_and_preserves_writable_gaps() {
        // Unsorted, overlapping, and out-of-bounds holes over `[0x10_0000, 0x50_0000)`.
        let mut holes = vec![
            (0x30_0000, 0x40_0000),
            (0x18_0000, 0x22_0000),
            (0x20_0000, 0x28_0000), // overlaps previous
            (0x00_0000, 0x12_0000), // extends before `lo`
            (0x48_0000, 0x60_0000), // extends past `hi`
        ];
        let mut out = Vec::new();
        assert!(subtract_exempt_holes(
            0x10_0000, 0x50_0000, &mut holes, &mut out
        ));
        // Exact remaining genuinely CPU-writable gaps:
        assert_eq!(
            out,
            vec![
                (0x12_0000, 0x18_0000),
                (0x28_0000, 0x30_0000),
                (0x40_0000, 0x48_0000),
            ]
        );

        // Fully covered span -> empty output, clipped == true.
        let mut full_holes = vec![(0x10_0000, 0x30_0000), (0x30_0000, 0x50_0000)];
        let mut full_out = Vec::new();
        assert!(subtract_exempt_holes(
            0x10_0000,
            0x50_0000,
            &mut full_holes,
            &mut full_out
        ));
        assert!(full_out.is_empty());

        // Disjoint holes -> original writable span preserved verbatim, clipped == false.
        let mut miss_holes = vec![(0x00_0000, 0x10_0000), (0x50_0000, 0x60_0000)];
        let mut miss_out = Vec::new();
        assert!(!subtract_exempt_holes(
            0x10_0000,
            0x50_0000,
            &mut miss_holes,
            &mut miss_out
        ));
        assert_eq!(miss_out, vec![(0x10_0000, 0x50_0000)]);
    }

    #[test]
    fn veh_block_classifier_respects_kill_switch_and_never_skips_writable_blocks() {
        assert_eq!(
            classify_veh_block(false, true, true),
            VehBlockAction::GuardNormally
        );
        assert_eq!(
            classify_veh_block(true, true, false),
            VehBlockAction::SkipGpuOwned
        );
        assert_eq!(
            classify_veh_block(true, false, true),
            VehBlockAction::SkipFinalGuardOnly
        );
        // Any mirrored CPU-writable block MUST keep full VEH guard coverage.
        assert_eq!(
            classify_veh_block(true, false, false),
            VehBlockAction::GuardNormally
        );
    }

    #[test]
    fn live_clip_watch_ask_span_clips_gpu_owned_readback_and_finals_while_keeping_writable_memory()
    {
        // Synthetic high VA region well clear of live process allocations and sibling tests.
        const BASE: usize = 0x0000_743C_1000_0000;
        const SPAN_END: usize = BASE + 0x10_0000; // 1 MiB
        const OWNED_LO: usize = BASE + 0x2_0000;
        const OWNED_LEN: usize = 0x2_0000; // [BASE+0x20000, BASE+0x40000)
        const SHELF_LO: usize = BASE + 0x5_0000;
        const SHELF_LEN: usize = 0x1_0000; // [BASE+0x50000, BASE+0x60000)
        const FINAL_LO: usize = BASE + 0x7_0000;
        const FINAL_LEN: usize = 0x2_0000; // [BASE+0x70000, BASE+0x90000)

        // 1. Register taken GPU-owned sub-range (`regions::take`), host readback shelf
        //    (`register_texture_readback`), and live `finals` range (`FinalKind::WriteCombined`).
        assert!(crate::regions::take(OWNED_LO, OWNED_LEN));
        let h_shelf = crate::native_book::register_texture_readback(
            SHELF_LO as u64,
            SHELF_LEN as u64,
            "test::p43c_host_shelf",
        );
        assert!(h_shelf.is_valid());
        crate::finals::make(
            crate::finals::FinalKind::WriteCombined,
            FINAL_LO,
            FINAL_LO + FINAL_LEN,
            FINAL_LO,
            "test::p43c_final",
        );

        // 2. Also register an UNOWNED GpuOnly entry in the first writable gap — it MUST NOT
        //    be clipped because it lacks authoritative `regions::owned` / `host_shelf`!
        let h_unowned =
            crate::native_book::global_book().register(crate::native_book::NativeEntryDesc::new(
                (BASE + 0x1_0000) as u64,
                0x1_0000,
                crate::native_book::ResourcePurpose::GpuOnly,
                crate::native_book::HeapBacking::Default,
                true,
                0x0010,
                0x0080,
                "test::p43c_unowned_must_not_clip",
            ));
        assert!(h_unowned.is_valid());

        // 3. With `clip_finals = true`: owned, host-shelf, and final sub-ranges clip out,
        //    leaving every writable byte (including the unowned entry!) 100% watched.
        let mut out_with_finals = Vec::new();
        assert!(clip_watch_ask_span(
            BASE,
            SPAN_END,
            true,
            &mut out_with_finals
        ));
        assert_eq!(
            out_with_finals,
            vec![
                (BASE, OWNED_LO),
                (OWNED_LO + OWNED_LEN, SHELF_LO),
                (SHELF_LO + SHELF_LEN, FINAL_LO),
                (FINAL_LO + FINAL_LEN, SPAN_END),
            ]
        );

        // 4. With `clip_finals = false` (when `writes_pending()` is true): finals STAY watched,
        //    while GPU-owned and host-shelf ranges still clip out cleanly!
        let mut out_no_finals = Vec::new();
        assert!(clip_watch_ask_span(
            BASE,
            SPAN_END,
            false,
            &mut out_no_finals
        ));
        assert_eq!(
            out_no_finals,
            vec![
                (BASE, OWNED_LO),
                (OWNED_LO + OWNED_LEN, SHELF_LO),
                (SHELF_LO + SHELF_LEN, SPAN_END),
            ]
        );

        // 5. Verify per-block VEH classifier matches live ownership & final states.
        assert_eq!(
            classify_live_veh_block(OWNED_LO, 0x1_0000),
            VehBlockAction::SkipGpuOwned
        );
        assert_eq!(
            classify_live_veh_block(SHELF_LO, 0x1_0000),
            VehBlockAction::SkipGpuOwned
        );
        assert_eq!(
            classify_live_veh_block(FINAL_LO, 0x1_0000),
            VehBlockAction::SkipFinalGuardOnly
        );
        // Writable block (including unowned GpuOnly) ALWAYS guards normally!
        assert_eq!(
            classify_live_veh_block(BASE, 0x1_0000),
            VehBlockAction::GuardNormally
        );
        assert_eq!(
            classify_live_veh_block(BASE + 0x1_0000, 0x1_0000),
            VehBlockAction::GuardNormally
        );

        // Cleanup global state so sibling tests stay completely isolated.
        crate::finals::end_origin(
            crate::finals::FinalKind::WriteCombined,
            FINAL_LO,
            crate::finals::EndReason::BufferFreed,
        );
        assert!(crate::native_book::global_book().retire_handle(
            h_shelf,
            crate::native_book::FenceTicket::EMPTY,
            crate::native_book::global_retire_ring(),
        ));
        assert!(crate::native_book::global_book().retire_handle(
            h_unowned,
            crate::native_book::FenceTicket::EMPTY,
            crate::native_book::global_retire_ring(),
        ));
        assert!(crate::regions::untake(OWNED_LO));
    }

    #[test]
    fn mock_com_host_list_verifies_direct_state_elision_replay_handoff_and_layer_invalidation() {
        let _serial = DIRECT_RECORDING_TEST
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        use crate::host::pix_test_support::{
            FakePixCall, make_fake_heap, make_fake_pso, make_fake_root, mock_host_list,
        };
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        use windows::core::Interface as _;

        struct ForceElideGuard(bool);
        impl Drop for ForceElideGuard {
            fn drop(&mut self) {
                TEST_FORCE_DIRECT_STATE_ELIDE.store(self.0, Ordering::Relaxed);
            }
        }
        let _elide_guard =
            ForceElideGuard(TEST_FORCE_DIRECT_STATE_ELIDE.swap(true, Ordering::Relaxed));

        let (mut list, journal) = mock_host_list();
        list.mark_for_title();

        let heap_a = make_fake_heap();
        let heap_b = make_fake_heap();
        let root_g = make_fake_root();
        let root_c = make_fake_root();
        let pso_a = make_fake_pso();
        let pso_b = make_fake_pso();
        let vp1 = [make_vp(2560.0, 1440.0)];
        let sc1 = [make_rect(2560, 1440)];
        let ib1 = make_ib(0x2000_0000, 1024, DXGI_FORMAT_R16_UINT.0);

        // 1. Direct-mode redundant setter elision across ALL tracked slots on fake COM vtable.
        list.direct_set_descriptor_heaps(&[Some(heap_a.clone())]);
        list.direct_set_descriptor_heaps(&[Some(heap_a.clone())]); // ELIDED
        list.direct_set_root_signature(false, &root_g);
        list.direct_set_root_signature(false, &root_g); // ELIDED
        list.direct_set_root_signature(true, &root_c);
        list.direct_set_root_signature(true, &root_c); // ELIDED
        list.direct_set_pipeline_state(&pso_a);
        list.direct_set_pipeline_state(&pso_a); // ELIDED
        list.direct_set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.direct_set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST); // ELIDED
        list.direct_set_stencil_ref(7);
        list.direct_set_stencil_ref(7); // ELIDED
        list.direct_set_blend_factor(None);
        list.direct_set_blend_factor(Some(&[1.0, 1.0, 1.0, 1.0])); // ELIDED
        list.direct_set_viewports(&vp1);
        list.direct_set_viewports(&vp1); // ELIDED
        list.direct_set_scissors(&sc1);
        list.direct_set_scissors(&sc1); // ELIDED
        list.direct_set_index_buffer(Some(&ib1));
        list.direct_set_index_buffer(Some(&ib1)); // ELIDED

        let ops_phase1 = journal.ops.lock().unwrap().clone();
        assert_eq!(
            ops_phase1,
            vec![
                FakePixCall::SetDescriptorHeaps(1, [heap_a.as_raw() as usize, 0]),
                FakePixCall::SetGraphicsRootSignature(root_g.as_raw() as usize),
                FakePixCall::SetComputeRootSignature(root_c.as_raw() as usize),
                FakePixCall::SetPipelineState(pso_a.as_raw() as usize),
                FakePixCall::IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0),
                FakePixCall::OMSetStencilRef(7),
                FakePixCall::OMSetBlendFactor([1.0f32.to_bits(); 4]),
                FakePixCall::RSSetViewports(1),
                FakePixCall::RSSetScissorRects(1),
                FakePixCall::IASetIndexBuffer(Some((0x2000_0000, 1024, DXGI_FORMAT_R16_UINT.0))),
            ]
        );
        assert_eq!(list.direct_state_elided_count(), 10);

        // 2. Changing descriptor heaps invalidates BOTH root signatures on the live COM path!
        journal.ops.lock().unwrap().clear();
        list.direct_set_descriptor_heaps(&[Some(heap_b.clone())]);
        list.direct_set_root_signature(false, &root_g);
        list.direct_set_root_signature(true, &root_c);
        assert_eq!(
            journal.ops.lock().unwrap().clone(),
            vec![
                FakePixCall::SetDescriptorHeaps(1, [heap_b.as_raw() as usize, 0]),
                FakePixCall::SetGraphicsRootSignature(root_g.as_raw() as usize),
                FakePixCall::SetComputeRootSignature(root_c.as_raw() as usize),
            ]
        );

        // 3. Out-of-band layer injection via `list.d3d_list()` MUST auto-invalidate DirectStateTracker!
        journal.ops.lock().unwrap().clear();
        let _layer_cmd = list.d3d_list();
        list.direct_set_pipeline_state(&pso_a);
        list.direct_set_stencil_ref(7);
        list.direct_set_index_buffer(Some(&ib1));
        assert_eq!(
            journal.ops.lock().unwrap().clone(),
            vec![
                FakePixCall::SetPipelineState(pso_a.as_raw() as usize),
                FakePixCall::OMSetStencilRef(7),
                FakePixCall::IASetIndexBuffer(Some((0x2000_0000, 1024, DXGI_FORMAT_R16_UINT.0))),
            ]
        );

        // 4. Verify `CmdStream` materialization -> `DirectStateTracker` exact sync handoff!
        let (mut stream_list, stream_journal) = mock_host_list();
        stream_list.mark_for_title();
        stream_list.coalesce.mark_opened(true);
        assert!(
            stream_list
                .coalesce
                .push_descriptor_heaps(&stream_list, &[Some(heap_a.clone())])
        );
        assert!(
            stream_list
                .coalesce
                .push_root_signature(&stream_list, false, &root_g)
        );
        assert!(
            stream_list
                .coalesce
                .push_pipeline_state(&stream_list, &pso_b)
        );
        assert!(
            stream_list
                .coalesce
                .push_topology(&stream_list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0)
        );
        assert!(stream_list.coalesce.push_stencil_ref(&stream_list, 42));
        assert!(
            stream_list
                .coalesce
                .push_blend_factor(&stream_list, Some([0.25, 0.5, 0.75, 1.0]))
        );
        assert!(stream_list.coalesce.push_viewports(&stream_list, &vp1));
        assert!(stream_list.coalesce.push_scissors(&stream_list, &sc1));
        assert!(
            stream_list
                .coalesce
                .push_index_buffer(&stream_list, Some(ib1))
        );
        // Materialize captured stream onto `stream_list` — replays once and syncs `DirectStateTracker`!
        stream_list.materialize_stream();
        let replayed = stream_journal.ops.lock().unwrap().len();
        assert_eq!(replayed, 9);

        // Subsequent direct calls matching the replayed state MUST ALL BE ELIDED (zero new COM calls)!
        stream_journal.ops.lock().unwrap().clear();
        stream_list.direct_set_descriptor_heaps(&[Some(heap_a.clone())]);
        stream_list.direct_set_root_signature(false, &root_g);
        stream_list.direct_set_pipeline_state(&pso_b);
        stream_list.direct_set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        stream_list.direct_set_stencil_ref(42);
        stream_list.direct_set_blend_factor(Some(&[0.25, 0.5, 0.75, 1.0]));
        stream_list.direct_set_viewports(&vp1);
        stream_list.direct_set_scissors(&sc1);
        stream_list.direct_set_index_buffer(Some(&ib1));
        assert!(
            stream_journal.ops.lock().unwrap().is_empty(),
            "all 9 direct setters matching replayed CmdStream state must elide cleanly"
        );
        assert_eq!(stream_list.direct_state_elided_count(), 9);

        // Delta after handoff emits immediately.
        stream_list.direct_set_stencil_ref(99);
        assert_eq!(
            stream_journal.ops.lock().unwrap().clone(),
            vec![FakePixCall::OMSetStencilRef(99)]
        );

        journal.assert_clean();
        stream_journal.assert_clean();
    }

    #[test]
    fn d47_native_graphics_allows_known_keep_hooks_only() {
        use pegasus_framegraph::hooks::HookAction::{Keep, Suppress};
        assert!(graphics_hooks_compatible(1, true, false, || Keep));
        assert!(graphics_hooks_compatible(1, false, true, || Keep));
        assert!(graphics_hooks_compatible(2, true, true, || Keep));
        assert!(!graphics_hooks_compatible(2, true, true, || Suppress));
        assert!(!graphics_hooks_compatible(3, true, true, || unreachable!()));
    }

    #[test]
    fn d47_handle_access_and_forced_replay_are_not_direct_cutoffs() {
        let _serial = DIRECT_RECORDING_TEST
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        use crate::host::pix_test_support::mock_host_list;
        let (mut list, log) = mock_host_list();
        list.mark_for_title();
        list.coalesce.mark_opened(true);
        assert!(list.coalesce.push_draw_instanced(&list, 3, 1, 0, 0));
        let before = stats_snapshot();
        let _ = list.d3d_list_direct();
        let _ = list.d3d_list_v7_direct();
        assert_eq!(list.coalesce.early_materialized_cmds(), 1);
        list.flush_direct_native_counters();
        let after = stats_snapshot();
        assert_eq!(after.replay_cmds_avoided, before.replay_cmds_avoided);
        assert_eq!(after.direct_lists, before.direct_lists);
        log.assert_clean();
    }

    #[test]
    fn d47_partial_watch_clip_does_not_count_a_whole_query() {
        // Exercise the accounting decision with a local range and counter.
        // No process-wide pieces reservation or unrelated telemetry is involved.
        let mut spans = Vec::new();
        let mut skipped = 0;
        assert!(clip_watch_holes(
            100,
            400,
            &mut [(200, 300)],
            &mut spans,
            || skipped += 1
        ));
        assert_eq!(spans, [(100, 200), (300, 400)]);
        assert_eq!(skipped, 0);
        assert!(clip_watch_holes(
            400,
            600,
            &mut [(400, 500), (500, 600)],
            &mut spans,
            || skipped += 1
        ));
        assert_eq!(spans, [(100, 200), (300, 400)]);
        assert_eq!(skipped, 1);
    }

    #[test]
    fn heavy_graphics_list_transitions_to_zero_replay_direct_while_micro_and_compute_stay_coalesced()
     {
        let _serial = DIRECT_RECORDING_TEST
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        use crate::host::pix_test_support::{
            FakePixCall, make_fake_pso, make_fake_root, mock_host_list,
        };
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;

        let root_g = make_fake_root();
        let pso_a = make_fake_pso();

        // 1. Small graphics micro-list (< DIRECT_GFX_CUTOFF_DRAWS and < DIRECT_GFX_CUTOFF_CMDS)
        //    stays captured in `CmdStream` for Coalesce 2.0 micro-stream merging.
        let (mut micro, micro_log) = mock_host_list();
        micro.mark_for_title();
        micro.coalesce.mark_opened(true);
        assert!(micro.coalesce.push_root_signature(&micro, false, &root_g));
        assert!(micro.coalesce.push_pipeline_state(&micro, &pso_a));
        for _ in 0..8 {
            assert!(micro.coalesce.push_draw_instanced(&micro, 3, 1, 0, 0));
        }
        assert!(micro.coalesce.is_stream_capturing());
        assert!(micro_log.ops.lock().unwrap().is_empty());
        micro.coalesce.discard_stream();

        // 2. Mixed list with compute `Dispatch` + 40 graphics draws stays captured in `CmdStream`
        //    so `AegisDAG 2.0` compute wave-packing remains 100% active.
        let (mut mixed, mixed_log) = mock_host_list();
        mixed.mark_for_title();
        mixed.coalesce.mark_opened(true);
        assert!(mixed.coalesce.push_dispatch(&mixed, 8, 1, 1));
        for _ in 0..(DIRECT_GFX_CUTOFF_DRAWS + 8) {
            assert!(mixed.coalesce.push_draw_instanced(&mixed, 3, 1, 0, 0));
        }
        assert!(mixed.coalesce.is_stream_capturing());
        assert!(mixed_log.ops.lock().unwrap().is_empty());
        mixed.coalesce.discard_stream();

        // 3. Pure heavy graphics draw list hitting `DIRECT_GFX_CUTOFF_DRAWS` transitions cleanly
        //    to zero-replay direct recording, replays its prefix once, syncs `DirectStateTracker`
        //    when opt-in direct state elision is enabled, and elides identical subsequent setters.
        struct ForceElideGuard(bool);
        impl Drop for ForceElideGuard {
            fn drop(&mut self) {
                TEST_FORCE_DIRECT_STATE_ELIDE.store(self.0, Ordering::Relaxed);
            }
        }
        let _elide_guard =
            ForceElideGuard(TEST_FORCE_DIRECT_STATE_ELIDE.swap(true, Ordering::Relaxed));
        let (mut heavy, heavy_log) = mock_host_list();
        heavy.mark_for_title();
        heavy.coalesce.mark_opened(true);
        assert!(heavy.coalesce.push_root_signature(&heavy, false, &root_g));
        assert!(heavy.coalesce.push_pipeline_state(&heavy, &pso_a));
        assert!(
            heavy
                .coalesce
                .push_topology(&heavy, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0)
        );
        assert!(heavy.coalesce.push_stencil_ref(&heavy, 11));
        for _ in 0..DIRECT_GFX_CUTOFF_DRAWS {
            assert!(heavy.coalesce.push_draw_instanced(&heavy, 3, 1, 0, 0));
        }
        assert!(heavy.coalesce.is_stream_capturing());
        let before_cutoff = stats_snapshot();
        // The command after crossing the cutoff returns `false` and materializes the prefix!
        assert!(!heavy.coalesce.push_draw_instanced(&heavy, 3, 1, 0, 0));
        assert!(!heavy.coalesce.is_stream_capturing());
        // Record draw #33 directly zero-replay onto `d3d_list_direct()`.
        // SAFETY: fake command list is open.
        unsafe { heavy.d3d_list_direct().DrawInstanced(3, 1, 0, 0) };
        let draw_count_before = heavy_log
            .ops
            .lock()
            .unwrap()
            .iter()
            .filter(|op| matches!(op, FakePixCall::DrawInstanced(..)))
            .count();
        assert_eq!(draw_count_before, (DIRECT_GFX_CUTOFF_DRAWS + 1) as usize);

        // Identical direct setters after automatic transition MUST all elide cleanly!
        heavy_log.ops.lock().unwrap().clear();
        heavy.direct_set_root_signature(false, &root_g);
        heavy.direct_set_pipeline_state(&pso_a);
        heavy.direct_set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        heavy.direct_set_stencil_ref(11);
        assert!(heavy_log.ops.lock().unwrap().is_empty());
        assert_eq!(heavy.direct_state_elided_count(), 4);
        assert!(heavy.direct_cmds_avoided_count() >= 5);
        assert!(!heavy.coalesce.push_draw_instanced(&heavy, 3, 1, 0, 0));
        // SAFETY: the test list is still open.
        unsafe { heavy.d3d_list_direct().DrawInstanced(3, 1, 0, 0) };
        heavy.flush_direct_native_counters();
        heavy.flush_direct_native_counters();
        let after = stats_snapshot();
        assert_eq!(after.direct_lists - before_cutoff.direct_lists, 1);
        assert_eq!(
            after.replay_cmds_avoided - before_cutoff.replay_cmds_avoided,
            2
        );

        micro_log.assert_clean();
        mixed_log.assert_clean();
        heavy_log.assert_clean();
    }

    #[test]
    fn pieces_straddling_span_is_never_whole_exempt_but_clips_inside_prefix_cleanly() {
        // Guard global `pieces::bounds()` with RAII restore so sibling tests stay unaffected.
        struct PiecesBoundsGuard((u64, u64));
        impl Drop for PiecesBoundsGuard {
            fn drop(&mut self) {
                let _ = crate::pieces::swap_bounds_for_test(self.0.0, self.0.1);
            }
        }
        const P_LO: usize = 0x0000_743C_8000_0000;
        const P_SIZE: usize = 0x0010_0000; // 1 MiB synthetic pieces reservation
        const P_HI: usize = P_LO + P_SIZE;
        let _guard = PiecesBoundsGuard(crate::pieces::swap_bounds_for_test(
            P_LO as u64,
            P_SIZE as u64,
        ));

        // 1. Span wholly inside `[P_LO, P_HI)` IS whole-span GPU-owned exempt.
        assert!(is_span_gpu_owned_exempt(P_LO, P_HI));
        assert!(is_span_gpu_owned_exempt(P_LO + 0x1_0000, P_HI));

        // 2. Span starting inside `[P_LO, P_HI)` and straddling past `P_HI` MUST NOT be
        //    whole-span exempt (even though `pieces::holds(start, len)` only checks `start`!).
        let straddle_lo = P_HI - 0x2_0000;
        let straddle_hi = P_HI + 0x3_0000;
        assert!(crate::pieces::holds(
            straddle_lo as u64,
            (straddle_hi - straddle_lo) as u64
        ));
        assert!(
            !is_span_gpu_owned_exempt(straddle_lo, straddle_hi),
            "straddling span extending past pieces p_hi must NOT bypass watch whole-span"
        );

        // 3. Sub-range clipping MUST clip ONLY `[straddle_lo, P_HI)` and preserve the
        //    writable tail `[P_HI, straddle_hi)` verbatim!
        let mut remaining = Vec::new();
        assert!(clip_watch_ask_span(
            straddle_lo,
            straddle_hi,
            false,
            &mut remaining
        ));
        assert_eq!(remaining, vec![(P_HI, straddle_hi)]);
    }

    #[test]
    fn direct_state_stays_active_under_dred_and_kill_switch_preserves_43b_merge_budget() {
        // Under DRED (`dred_on = true`), inline `DirectStateTracker` stays active for
        // D3D12 Debug Layer + DRED validation while `active_for_recording` yields cleanly.
        assert!(should_engage_direct_state(true, false, false, false));
        assert!(!should_engage_recording(true, false, false, false, true));
        assert!(should_engage_recording(true, false, false, false, false));

        // PIX, diag_snapshot, timing, and `PEGASUS_DIRECT_NATIVE_CL=0` disable both.
        assert!(!should_engage_direct_state(false, false, false, false));
        assert!(!should_engage_direct_state(true, true, false, false));
        assert!(!should_engage_direct_state(true, false, true, false));
        assert!(!should_engage_direct_state(true, false, false, true));

        // P2 #4: `PEGASUS_DIRECT_NATIVE_CL=0` must NOT add `direct_cmds_avoided` into
        // `Host::gather`'s `pending_open.merged_cmds` budget (exact Stage 43B behavior).
        assert_eq!(effective_materialized_cmds_for(false, 48, 500), 48);
        assert_eq!(effective_materialized_cmds_for(true, 48, 500), 548);
    }

    #[test]
    fn partial_gpu_owned_overlap_clip_matches_ask_once_and_stale_why_subspans() {
        // Synthetic declared span straddling a GPU-owned taken buffer (e.g., loose window
        // partially overlapping a taken WC-heap buffer): clipping with `clip_finals = false`
        // produces identical writable sub-spans for `ask_watch`, `ask_once`, and `stale_why`.
        const BASE: usize = 0x0000_743C_B000_0000;
        const OWNED_LO: usize = BASE + 0x2_0000;
        const OWNED_LEN: usize = 0x2_0000;
        const END: usize = BASE + 0x6_0000;

        assert!(crate::regions::take(OWNED_LO, OWNED_LEN));

        let mut ask_spans = Vec::new();
        assert!(clip_watch_ask_span(BASE, END, false, &mut ask_spans));
        let mut stale_spans = Vec::new();
        assert!(clip_watch_ask_span(BASE, END, false, &mut stale_spans));
        assert_eq!(
            ask_spans,
            vec![(BASE, OWNED_LO), (OWNED_LO + OWNED_LEN, END)]
        );
        assert_eq!(stale_spans, ask_spans);

        // Fully owned declared span clips to empty -> `stale_why` treats as exempt (`None`).
        let mut owned_only = Vec::new();
        assert!(clip_watch_ask_span(
            OWNED_LO,
            OWNED_LO + OWNED_LEN,
            false,
            &mut owned_only
        ));
        assert!(owned_only.is_empty());

        assert!(crate::regions::untake(OWNED_LO));
    }
}
