//! PegasusVI Frame Graph (`pegasus-framegraph`).
//!
//! Provides the master/per-phase runtime switchboard, lock-free telemetry
//! counters, D3D12 Enhanced Barrier validation & hazard classification
//! ([`hazard`]), linear-time O(N) DAG compiler & SM wave packer ([`dag`]),
//! semantic pass tags ([`tags`]), per-frame scene handle snapshots
//! ([`scene`]), and zero-overhead cold-wire pass hooks ([`hooks`]).

pub mod dag;
pub mod hazard;
pub mod hooks;
pub mod scene;
pub mod tags;

pub use hooks::has_hooks;

use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Coined telemetry identity for the PegasusVI linear-time frame-graph DAG compiler.
pub const DAG_IDENTITY: &str = "AegisDAG";

#[derive(Clone, Copy, PartialEq, Eq)]
enum DefaultState {
    On,
    Off,
}

#[inline]
fn evaluate_env(raw: Option<&OsStr>, default_state: DefaultState) -> bool {
    let trimmed = raw.and_then(OsStr::to_str).map(str::trim);
    match default_state {
        DefaultState::On => {
            !matches!(trimmed, Some(s) if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false"))
        }
        DefaultState::Off => {
            matches!(trimmed, Some(s) if s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true"))
        }
    }
}

#[inline]
fn evaluate_sub_toggle(master_on: bool, raw: Option<&OsStr>, default_state: DefaultState) -> bool {
    master_on && evaluate_env(raw, default_state)
}

fn resolve_master(cell: &OnceLock<bool>) -> bool {
    *cell.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_FRAMEGRAPH");
        let enabled = evaluate_env(raw.as_deref(), DefaultState::On);
        tracing::info!(
            subsystem = DAG_IDENTITY,
            flag = "PEGASUS_FRAMEGRAPH",
            enabled,
            description = "PegasusVI Frame Graph master switch",
            "pegasus-framegraph toggle"
        );
        enabled
    })
}

fn resolve_sub(
    cell: &OnceLock<bool>,
    env_name: &str,
    desc: &str,
    default_state: DefaultState,
) -> bool {
    *cell.get_or_init(|| {
        let master = framegraph_enabled();
        let raw = pegasus_core::env::var_os(env_name);
        let enabled = evaluate_sub_toggle(master, raw.as_deref(), default_state);
        tracing::info!(
            subsystem = DAG_IDENTITY,
            flag = env_name,
            enabled,
            master,
            description = desc,
            "pegasus-framegraph toggle"
        );
        enabled
    })
}

/// Master PegasusVI Frame Graph switch (`PEGASUS_FRAMEGRAPH`, default ON).
/// Setting `PEGASUS_FRAMEGRAPH=0` force-disables every phase toggle below.
#[inline]
pub fn framegraph_enabled() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    resolve_master(&STATE)
}

#[inline]
fn parse_explicit_env(raw: Option<&OsStr>) -> Option<bool> {
    let trimmed = raw.and_then(OsStr::to_str).map(str::trim)?;
    if trimmed == "1" || trimmed.eq_ignore_ascii_case("on") || trimmed.eq_ignore_ascii_case("true")
    {
        Some(true)
    } else if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("false")
    {
        Some(false)
    } else {
        None
    }
}

#[inline]
fn resolve_scoped_barriers(master_on: bool, explicit: Option<bool>, host_nvidia: bool) -> bool {
    if !master_on {
        return false;
    }
    explicit.unwrap_or(!host_nvidia)
}

#[cfg(test)]
#[inline]
fn evaluate_scoped_barriers(master_on: bool, raw: Option<&OsStr>, host_nvidia: bool) -> bool {
    resolve_scoped_barriers(master_on, parse_explicit_env(raw), host_nvidia)
}

static HOST_NVIDIA: AtomicBool = AtomicBool::new(false);
static SCOPED_BARRIERS_LOGGED: AtomicBool = AtomicBool::new(false);

/// Records whether the active D3D12 adapter is NVIDIA (`VendorId == 0x10DE`).
///
/// Must be called once at host device creation before command-list recording.
/// On NVIDIA adapters, `PEGASUS_FG_SCOPED_BARRIERS` auto-defaults to OFF because
/// `nvwgf2umx.dll` handles coalesced `GlobalBarrier`s with GPU parity while
/// avoiding ~1.0–1.3 ms/frame of CPU/driver recording overhead from ~1,500
/// per-buffer `D3D12_BUFFER_BARRIER`s; AMD RDNA and Intel Arc keep scoped
/// buffer barriers ON by default, and explicit `PEGASUS_FG_SCOPED_BARRIERS=0/1`
/// always overrides on any GPU.
pub fn set_host_nvidia(nvidia: bool) {
    HOST_NVIDIA.store(nvidia, Ordering::Relaxed);
    let enabled = scoped_barriers_enabled();
    if !SCOPED_BARRIERS_LOGGED.swap(true, Ordering::Relaxed) {
        tracing::info!(
            flag = "PEGASUS_FG_SCOPED_BARRIERS",
            enabled,
            master = framegraph_enabled(),
            host_nvidia = nvidia,
            description = "exact scoped D3D12_BUFFER_BARRIER extinction for title buffer barriers (auto-OFF on NVIDIA, auto-ON on AMD/Intel)",
            "pegasus-framegraph toggle"
        );
    }
}

/// Phase 1: Exact scoped `D3D12_BUFFER_BARRIER` extinction
/// (`PEGASUS_FG_SCOPED_BARRIERS`, auto-OFF on NVIDIA `0x10DE`, auto-ON on
/// AMD/Intel/other when master is ON; explicit `=0`/`=1` always overrides).
#[inline]
pub fn scoped_barriers_enabled() -> bool {
    static EXPLICIT: OnceLock<Option<bool>> = OnceLock::new();
    let master_on = framegraph_enabled();
    if !master_on {
        return false;
    }
    let explicit = *EXPLICIT.get_or_init(|| {
        parse_explicit_env(pegasus_core::env::var_os("PEGASUS_FG_SCOPED_BARRIERS").as_deref())
    });
    resolve_scoped_barriers(master_on, explicit, HOST_NVIDIA.load(Ordering::Relaxed))
}

/// Phase 2: Unified GPU buffer arena (`PEGASUS_FG_UNIFIED_ARENA`, default OFF).
#[inline]
pub fn unified_arena_enabled() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    resolve_sub(
        &STATE,
        "PEGASUS_FG_UNIFIED_ARENA",
        "unified GPU buffer arena (Phase 2)",
        DefaultState::Off,
    )
}

/// Phase 3: Frame pass DAG, barrier-free SM wave packing & cross-pass barrier pruning
/// (`PEGASUS_FG_DAG`, default ON when master is ON).
#[inline]
pub fn dag_enabled() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    resolve_sub(
        &STATE,
        "PEGASUS_FG_DAG",
        "frame pass DAG, SM wave packing, and hazard-driven barrier pruning (Phase 3)",
        DefaultState::On,
    )
}

/// Phase 3C / AegisDAG 2.0: Exact per-dispatch UAV/SRV/CBV hazard capture and
/// barrier-free SM wave packing across disjoint compute dispatches and pure-buffer
/// global barriers (`PEGASUS_DAG_WAVEPACK=0` opts out; default ON on this lab branch
/// when `PEGASUS_FG_DAG` is ON; also honors explicit `PEGASUS_FG_DAG_WAVE_PACK=0/1`
/// if `PEGASUS_DAG_WAVEPACK` is unset).
#[inline]
fn resolve_dag_wave_pack(
    dag_on: bool,
    primary_raw: Option<&OsStr>,
    legacy_raw: Option<&OsStr>,
) -> bool {
    if !dag_on {
        return false;
    }
    if let Some(explicit) = parse_explicit_env(primary_raw) {
        return explicit;
    }
    if let Some(legacy) = parse_explicit_env(legacy_raw) {
        return legacy;
    }
    true
}

#[inline]
pub fn dag_wave_pack_enabled() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    *STATE.get_or_init(|| {
        let dag_on = dag_enabled();
        let primary = pegasus_core::env::var_os("PEGASUS_DAG_WAVEPACK");
        let legacy = pegasus_core::env::var_os("PEGASUS_FG_DAG_WAVE_PACK");
        let enabled = resolve_dag_wave_pack(dag_on, primary.as_deref(), legacy.as_deref());
        tracing::info!(
            subsystem = DAG_IDENTITY,
            flag = "PEGASUS_DAG_WAVEPACK",
            enabled,
            dag = dag_on,
            description = "AegisDAG 2.0 disjoint-UAV compute wave packing & pure-buffer global barrier elision (default ON)",
            "pegasus-framegraph toggle"
        );
        enabled
    })
}

/// Phase 3: Parallel `DeferredClose` render-pass replay worker pool
/// (`PEGASUS_FG_PARALLEL_REPLAY`, default ON when master is ON).
#[inline]
pub fn parallel_replay_enabled() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    resolve_sub(
        &STATE,
        "PEGASUS_FG_PARALLEL_REPLAY",
        "parallel multi-worker DeferredClose command-stream replay (Phase 3)",
        DefaultState::On,
    )
}

/// Phase 3B: Fused <=2-sync automatic async-compute offload onto `AsyncRtEngine::queue`
/// (`PEGASUS_FG_AUTO_ASYNC`, default OFF for controlled 3-way A/B gating).
#[inline]
pub fn auto_async_enabled() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    resolve_sub(
        &STATE,
        "PEGASUS_FG_AUTO_ASYNC",
        "automatic fused async-compute pass offload onto dedicated compute queue (Phase 3B)",
        DefaultState::Off,
    )
}

/// Phase 4: Mega-indirect draw compaction (`PEGASUS_FG_MEGA_INDIRECT`, default ON when master is ON).
#[inline]
pub fn mega_indirect_enabled() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    resolve_sub(
        &STATE,
        "PEGASUS_FG_MEGA_INDIRECT",
        "Phase 4 full multi-argument MegaIndirect draw collapser",
        DefaultState::On,
    )
}

/// Snapshot of PegasusVI Frame Graph telemetry counters (either a periodic
/// window or cumulative session totals).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TelemetrySnapshot {
    // Phase 1: Scoped buffer barriers
    pub scoped_buf_barriers: u64,
    pub global_barriers_killed: u64,
    pub global_barriers_kept: u64,
    pub buf_resolve_shadow: u64,
    pub buf_resolve_heapfeed: u64,
    pub buf_resolve_pieces: u64,
    pub buf_resolve_miss: u64,
    pub buf_barriers_coalesced: u64,
    // Phase 2-4 telemetry
    pub arena_allocs: u64,
    pub arena_reuses: u64,
    pub dag_passes_tracked: u64,
    pub dag_nodes_compiled: u64,
    pub dag_waves_packed: u64,
    pub dag_barriers_pruned: u64,
    pub dag_opaque_fences: u64,
    pub dag_compute_nodes_tracked: u64,
    pub dag_buffer_globals_pruned: u64,
    pub dag_uav_barriers_elided: u64,
    pub parallel_replay_batches: u64,
    pub parallel_replay_lists: u64,
    pub async_passes_dispatched: u64,
    pub async_waves_offloaded: u64,
    pub mega_indirect_batches: u64,
}

/// Lock-free atomic counter bank backing both the periodic window and
/// cumulative session totals.
#[derive(Debug)]
pub struct TelemetryCounters {
    pub scoped_buf_barriers: AtomicU64,
    pub global_barriers_killed: AtomicU64,
    pub global_barriers_kept: AtomicU64,
    pub buf_resolve_shadow: AtomicU64,
    pub buf_resolve_heapfeed: AtomicU64,
    pub buf_resolve_pieces: AtomicU64,
    pub buf_resolve_miss: AtomicU64,
    pub buf_barriers_coalesced: AtomicU64,
    pub arena_allocs: AtomicU64,
    pub arena_reuses: AtomicU64,
    pub dag_passes_tracked: AtomicU64,
    pub dag_nodes_compiled: AtomicU64,
    pub dag_waves_packed: AtomicU64,
    pub dag_barriers_pruned: AtomicU64,
    pub dag_opaque_fences: AtomicU64,
    pub dag_compute_nodes_tracked: AtomicU64,
    pub dag_buffer_globals_pruned: AtomicU64,
    pub dag_uav_barriers_elided: AtomicU64,
    pub parallel_replay_batches: AtomicU64,
    pub parallel_replay_lists: AtomicU64,
    pub async_passes_dispatched: AtomicU64,
    pub async_waves_offloaded: AtomicU64,
    pub mega_indirect_batches: AtomicU64,
}

impl Default for TelemetryCounters {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryCounters {
    pub const fn new() -> Self {
        Self {
            scoped_buf_barriers: AtomicU64::new(0),
            global_barriers_killed: AtomicU64::new(0),
            global_barriers_kept: AtomicU64::new(0),
            buf_resolve_shadow: AtomicU64::new(0),
            buf_resolve_heapfeed: AtomicU64::new(0),
            buf_resolve_pieces: AtomicU64::new(0),
            buf_resolve_miss: AtomicU64::new(0),
            buf_barriers_coalesced: AtomicU64::new(0),
            arena_allocs: AtomicU64::new(0),
            arena_reuses: AtomicU64::new(0),
            dag_passes_tracked: AtomicU64::new(0),
            dag_nodes_compiled: AtomicU64::new(0),
            dag_waves_packed: AtomicU64::new(0),
            dag_barriers_pruned: AtomicU64::new(0),
            dag_opaque_fences: AtomicU64::new(0),
            dag_compute_nodes_tracked: AtomicU64::new(0),
            dag_buffer_globals_pruned: AtomicU64::new(0),
            dag_uav_barriers_elided: AtomicU64::new(0),
            parallel_replay_batches: AtomicU64::new(0),
            parallel_replay_lists: AtomicU64::new(0),
            async_passes_dispatched: AtomicU64::new(0),
            async_waves_offloaded: AtomicU64::new(0),
            mega_indirect_batches: AtomicU64::new(0),
        }
    }

    /// Reads every counter non-destructively.
    pub fn snapshot(&self) -> TelemetrySnapshot {
        TelemetrySnapshot {
            scoped_buf_barriers: self.scoped_buf_barriers.load(Ordering::Relaxed),
            global_barriers_killed: self.global_barriers_killed.load(Ordering::Relaxed),
            global_barriers_kept: self.global_barriers_kept.load(Ordering::Relaxed),
            buf_resolve_shadow: self.buf_resolve_shadow.load(Ordering::Relaxed),
            buf_resolve_heapfeed: self.buf_resolve_heapfeed.load(Ordering::Relaxed),
            buf_resolve_pieces: self.buf_resolve_pieces.load(Ordering::Relaxed),
            buf_resolve_miss: self.buf_resolve_miss.load(Ordering::Relaxed),
            buf_barriers_coalesced: self.buf_barriers_coalesced.load(Ordering::Relaxed),
            arena_allocs: self.arena_allocs.load(Ordering::Relaxed),
            arena_reuses: self.arena_reuses.load(Ordering::Relaxed),
            dag_passes_tracked: self.dag_passes_tracked.load(Ordering::Relaxed),
            dag_nodes_compiled: self.dag_nodes_compiled.load(Ordering::Relaxed),
            dag_waves_packed: self.dag_waves_packed.load(Ordering::Relaxed),
            dag_barriers_pruned: self.dag_barriers_pruned.load(Ordering::Relaxed),
            dag_opaque_fences: self.dag_opaque_fences.load(Ordering::Relaxed),
            dag_compute_nodes_tracked: self.dag_compute_nodes_tracked.load(Ordering::Relaxed),
            dag_buffer_globals_pruned: self.dag_buffer_globals_pruned.load(Ordering::Relaxed),
            dag_uav_barriers_elided: self.dag_uav_barriers_elided.load(Ordering::Relaxed),
            parallel_replay_batches: self.parallel_replay_batches.load(Ordering::Relaxed),
            parallel_replay_lists: self.parallel_replay_lists.load(Ordering::Relaxed),
            async_passes_dispatched: self.async_passes_dispatched.load(Ordering::Relaxed),
            async_waves_offloaded: self.async_waves_offloaded.load(Ordering::Relaxed),
            mega_indirect_batches: self.mega_indirect_batches.load(Ordering::Relaxed),
        }
    }

    /// Atomically swaps every counter to `0` and returns the drained values.
    pub fn snapshot_and_reset(&self) -> TelemetrySnapshot {
        TelemetrySnapshot {
            scoped_buf_barriers: self.scoped_buf_barriers.swap(0, Ordering::Relaxed),
            global_barriers_killed: self.global_barriers_killed.swap(0, Ordering::Relaxed),
            global_barriers_kept: self.global_barriers_kept.swap(0, Ordering::Relaxed),
            buf_resolve_shadow: self.buf_resolve_shadow.swap(0, Ordering::Relaxed),
            buf_resolve_heapfeed: self.buf_resolve_heapfeed.swap(0, Ordering::Relaxed),
            buf_resolve_pieces: self.buf_resolve_pieces.swap(0, Ordering::Relaxed),
            buf_resolve_miss: self.buf_resolve_miss.swap(0, Ordering::Relaxed),
            buf_barriers_coalesced: self.buf_barriers_coalesced.swap(0, Ordering::Relaxed),
            arena_allocs: self.arena_allocs.swap(0, Ordering::Relaxed),
            arena_reuses: self.arena_reuses.swap(0, Ordering::Relaxed),
            dag_passes_tracked: self.dag_passes_tracked.swap(0, Ordering::Relaxed),
            dag_nodes_compiled: self.dag_nodes_compiled.swap(0, Ordering::Relaxed),
            dag_waves_packed: self.dag_waves_packed.swap(0, Ordering::Relaxed),
            dag_barriers_pruned: self.dag_barriers_pruned.swap(0, Ordering::Relaxed),
            dag_opaque_fences: self.dag_opaque_fences.swap(0, Ordering::Relaxed),
            dag_compute_nodes_tracked: self.dag_compute_nodes_tracked.swap(0, Ordering::Relaxed),
            dag_buffer_globals_pruned: self.dag_buffer_globals_pruned.swap(0, Ordering::Relaxed),
            dag_uav_barriers_elided: self.dag_uav_barriers_elided.swap(0, Ordering::Relaxed),
            parallel_replay_batches: self.parallel_replay_batches.swap(0, Ordering::Relaxed),
            parallel_replay_lists: self.parallel_replay_lists.swap(0, Ordering::Relaxed),
            async_passes_dispatched: self.async_passes_dispatched.swap(0, Ordering::Relaxed),
            async_waves_offloaded: self.async_waves_offloaded.swap(0, Ordering::Relaxed),
            mega_indirect_batches: self.mega_indirect_batches.swap(0, Ordering::Relaxed),
        }
    }

    /// Resets every counter to `0`.
    pub fn reset(&self) {
        let _ = self.snapshot_and_reset();
    }
}

static WINDOW: TelemetryCounters = TelemetryCounters::new();
static CUMULATIVE: TelemetryCounters = TelemetryCounters::new();

#[inline]
fn bump_both(win: &AtomicU64, tot: &AtomicU64, n: u64) {
    if n != 0 {
        win.fetch_add(n, Ordering::Relaxed);
        tot.fetch_add(n, Ordering::Relaxed);
    }
}

/// Records `n` scoped `D3D12_BUFFER_BARRIER` entries emitted for a title buffer
/// barrier that killed `1` global barrier.
#[inline]
pub fn record_scoped_buffer_emit(emitted_barriers: u64) {
    bump_both(
        &WINDOW.scoped_buf_barriers,
        &CUMULATIVE.scoped_buf_barriers,
        emitted_barriers,
    );
    bump_both(
        &WINDOW.global_barriers_killed,
        &CUMULATIVE.global_barriers_killed,
        1,
    );
}

/// Records `n` title buffer barriers that stayed as `D3D12_GLOBAL_BARRIER`
/// (fail-closed or scoped barriers disabled).
#[inline]
pub fn record_global_kept(n: u64) {
    bump_both(
        &WINDOW.global_barriers_kept,
        &CUMULATIVE.global_barriers_kept,
        n,
    );
}

/// Records one buffer resolution hit in `shadow::TABLE`.
#[inline]
pub fn record_resolve_shadow() {
    bump_both(
        &WINDOW.buf_resolve_shadow,
        &CUMULATIVE.buf_resolve_shadow,
        1,
    );
}

/// Records one buffer resolution hit in `heapfeed`.
#[inline]
pub fn record_resolve_heapfeed() {
    bump_both(
        &WINDOW.buf_resolve_heapfeed,
        &CUMULATIVE.buf_resolve_heapfeed,
        1,
    );
}

/// Records one buffer resolution hit in `pieces`.
#[inline]
pub fn record_resolve_pieces() {
    bump_both(
        &WINDOW.buf_resolve_pieces,
        &CUMULATIVE.buf_resolve_pieces,
        1,
    );
}

/// Records one buffer resolution miss or conservative fail-closed fallback.
#[inline]
pub fn record_resolve_miss() {
    bump_both(&WINDOW.buf_resolve_miss, &CUMULATIVE.buf_resolve_miss, 1);
}

/// Records `n` duplicate/redundant same-resource buffer barriers absorbed or
/// coalesced.
#[inline]
pub fn record_buf_barriers_coalesced(n: u64) {
    bump_both(
        &WINDOW.buf_barriers_coalesced,
        &CUMULATIVE.buf_barriers_coalesced,
        n,
    );
}

/// Records Phase 3 DAG compilation metrics for one compiled stream / pass batch.
#[inline]
pub fn record_dag_compile(nodes: u64, waves: u64, barriers_pruned: u64, opaque_fences: u64) {
    bump_both(
        &WINDOW.dag_passes_tracked,
        &CUMULATIVE.dag_passes_tracked,
        1,
    );
    bump_both(
        &WINDOW.dag_nodes_compiled,
        &CUMULATIVE.dag_nodes_compiled,
        nodes,
    );
    bump_both(
        &WINDOW.dag_waves_packed,
        &CUMULATIVE.dag_waves_packed,
        waves,
    );
    bump_both(
        &WINDOW.dag_barriers_pruned,
        &CUMULATIVE.dag_barriers_pruned,
        barriers_pruned,
    );
    bump_both(
        &WINDOW.dag_opaque_fences,
        &CUMULATIVE.dag_opaque_fences,
        opaque_fences,
    );
}

/// Records `n` pruned barriers discovered during cross-segment replay batching.
#[inline]
pub fn record_dag_barriers_pruned(n: u64) {
    bump_both(
        &WINDOW.dag_barriers_pruned,
        &CUMULATIVE.dag_barriers_pruned,
        n,
    );
}

/// Records Phase 3C tracked compute dispatch counts and eliminated pure-buffer global barriers.
#[inline]
pub fn record_dag_wave_pack(compute_nodes_tracked: u64, buffer_globals_pruned: u64) {
    bump_both(
        &WINDOW.dag_compute_nodes_tracked,
        &CUMULATIVE.dag_compute_nodes_tracked,
        compute_nodes_tracked,
    );
    bump_both(
        &WINDOW.dag_buffer_globals_pruned,
        &CUMULATIVE.dag_buffer_globals_pruned,
        buffer_globals_pruned,
    );
}

/// Records AegisDAG 2.0 disjoint-UAV barriers elided across concurrently wave-packed compute bursts.
#[inline]
pub fn record_dag_uav_elided(uav_barriers_elided: u64) {
    bump_both(
        &WINDOW.dag_uav_barriers_elided,
        &CUMULATIVE.dag_uav_barriers_elided,
        uav_barriers_elided,
    );
}

/// Records one parallel `DeferredClose` replay fan-out batch covering `lists` command lists.
#[inline]
pub fn record_parallel_replay(lists: u64) {
    bump_both(
        &WINDOW.parallel_replay_batches,
        &CUMULATIVE.parallel_replay_batches,
        1,
    );
    bump_both(
        &WINDOW.parallel_replay_lists,
        &CUMULATIVE.parallel_replay_lists,
        lists,
    );
}

/// Records `waves` Phase 3B auto-async compute wave(s) offloaded onto `AsyncRtEngine::queue`.
#[inline]
pub fn record_async_wave_offloaded(waves: u64) {
    bump_both(
        &WINDOW.async_passes_dispatched,
        &CUMULATIVE.async_passes_dispatched,
        waves,
    );
    bump_both(
        &WINDOW.async_waves_offloaded,
        &CUMULATIVE.async_waves_offloaded,
        waves,
    );
}

/// Returns cumulative session telemetry non-destructively (for F10 `state.json`).
#[inline]
pub fn snapshot_cumulative() -> TelemetrySnapshot {
    CUMULATIVE.snapshot()
}

/// Returns the current reporting window's telemetry without resetting it.
#[inline]
pub fn snapshot_window() -> TelemetrySnapshot {
    WINDOW.snapshot()
}

/// Resets the periodic reporting window's counters to `0`.
#[inline]
pub fn reset_window() {
    WINDOW.reset();
}

/// Drains and resets the periodic reporting window's counters (for ~5s logging).
#[inline]
pub fn snapshot_and_reset() -> TelemetrySnapshot {
    WINDOW.snapshot_and_reset()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn master_kill_switch_overrides_all_sub_toggles() {
        assert!(evaluate_env(None, DefaultState::On));
        assert!(evaluate_env(Some(OsStr::new("1")), DefaultState::On));
        assert!(!evaluate_env(Some(OsStr::new("0")), DefaultState::On));
        assert!(!evaluate_env(Some(OsStr::new("off")), DefaultState::On));
        assert!(!evaluate_env(Some(OsStr::new("FALSE")), DefaultState::On));

        assert!(!evaluate_env(None, DefaultState::Off));
        assert!(evaluate_env(Some(OsStr::new("1")), DefaultState::Off));
        assert!(evaluate_env(Some(OsStr::new("on")), DefaultState::Off));
        assert!(evaluate_env(Some(OsStr::new("true")), DefaultState::Off));

        // Master OFF force-disables default-ON and explicitly-ON sub-toggles.
        assert!(!evaluate_sub_toggle(false, None, DefaultState::On));
        assert!(!evaluate_sub_toggle(
            false,
            Some(OsStr::new("1")),
            DefaultState::On
        ));
        assert!(!evaluate_sub_toggle(
            false,
            Some(OsStr::new("1")),
            DefaultState::Off
        ));

        // Master ON delegates to each sub-toggle's default + env override.
        assert!(evaluate_sub_toggle(true, None, DefaultState::On));
        assert!(!evaluate_sub_toggle(
            true,
            Some(OsStr::new("0")),
            DefaultState::On
        ));
        assert!(!evaluate_sub_toggle(true, None, DefaultState::Off));
        assert!(evaluate_sub_toggle(
            true,
            Some(OsStr::new("1")),
            DefaultState::Off
        ));
    }

    #[test]
    fn scoped_barriers_vendor_default_and_env_override() {
        // Non-NVIDIA (AMD RDNA / Intel Arc) defaults ON; explicit 0/off disables.
        assert!(evaluate_scoped_barriers(true, None, false));
        assert!(!evaluate_scoped_barriers(
            true,
            Some(OsStr::new("0")),
            false
        ));
        assert!(!evaluate_scoped_barriers(
            true,
            Some(OsStr::new("off")),
            false
        ));

        // NVIDIA defaults OFF; explicit 1/on/true overrides ON.
        assert!(!evaluate_scoped_barriers(true, None, true));
        assert!(evaluate_scoped_barriers(true, Some(OsStr::new("1")), true));
        assert!(evaluate_scoped_barriers(true, Some(OsStr::new("on")), true));
        assert!(evaluate_scoped_barriers(
            true,
            Some(OsStr::new("TRUE")),
            true
        ));

        // Master PEGASUS_FRAMEGRAPH=0 force-disables regardless of vendor or explicit env.
        assert!(!evaluate_scoped_barriers(false, None, false));
        assert!(!evaluate_scoped_barriers(
            false,
            Some(OsStr::new("1")),
            true
        ));
    }

    #[test]
    fn aegisdag_v2_wavepack_env_knob_defaults_on_and_honors_opt_out() {
        // Default ON when DAG is active.
        assert!(resolve_dag_wave_pack(true, None, None));
        // Primary opt-out PEGASUS_DAG_WAVEPACK=0 disables cleanly.
        assert!(!resolve_dag_wave_pack(true, Some(OsStr::new("0")), None));
        assert!(!resolve_dag_wave_pack(
            true,
            Some(OsStr::new("off")),
            Some(OsStr::new("1"))
        ));
        // Primary explicit =1 overrides legacy =0.
        assert!(resolve_dag_wave_pack(
            true,
            Some(OsStr::new("1")),
            Some(OsStr::new("0"))
        ));
        // Legacy PEGASUS_FG_DAG_WAVE_PACK=0 still honored when primary unset.
        assert!(!resolve_dag_wave_pack(true, None, Some(OsStr::new("0"))));
        // Master / DAG OFF force-disables regardless of env.
        assert!(!resolve_dag_wave_pack(false, Some(OsStr::new("1")), None));
    }

    #[test]
    fn isolated_telemetry_bank_snapshots_and_resets() {
        let bank = TelemetryCounters::new();
        bank.scoped_buf_barriers.fetch_add(7, Ordering::Relaxed);
        bank.global_barriers_killed.fetch_add(5, Ordering::Relaxed);
        bank.buf_resolve_heapfeed.fetch_add(3, Ordering::Relaxed);
        bank.buf_barriers_coalesced.fetch_add(2, Ordering::Relaxed);

        let peek = bank.snapshot();
        assert_eq!(peek.scoped_buf_barriers, 7);
        assert_eq!(peek.global_barriers_killed, 5);
        assert_eq!(peek.buf_resolve_heapfeed, 3);
        assert_eq!(peek.buf_barriers_coalesced, 2);
        assert_eq!(peek.arena_allocs, 0);
        assert_eq!(peek.mega_indirect_batches, 0);

        let drained = bank.snapshot_and_reset();
        assert_eq!(drained, peek);
        assert_eq!(bank.snapshot(), TelemetrySnapshot::default());
    }

    #[test]
    fn global_telemetry_updates_window_and_cumulative() {
        static TEST_LOCK: Mutex<()> = Mutex::new(());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());

        reset_window();
        let cum_before = snapshot_cumulative();

        record_resolve_shadow();
        record_resolve_heapfeed();
        record_resolve_pieces();
        record_resolve_miss();
        record_scoped_buffer_emit(2);
        record_global_kept(1);
        record_buf_barriers_coalesced(3);
        record_dag_compile(10, 3, 2, 1);
        record_dag_wave_pack(6, 4);
        record_parallel_replay(4);
        record_async_wave_offloaded(1);

        let win = snapshot_and_reset();
        assert_eq!(win.buf_resolve_shadow, 1);
        assert_eq!(win.buf_resolve_heapfeed, 1);
        assert_eq!(win.buf_resolve_pieces, 1);
        assert_eq!(win.buf_resolve_miss, 1);
        assert_eq!(win.scoped_buf_barriers, 2);
        assert_eq!(win.global_barriers_killed, 1);
        assert_eq!(win.global_barriers_kept, 1);
        assert_eq!(win.buf_barriers_coalesced, 3);
        assert_eq!(win.dag_passes_tracked, 1);
        assert_eq!(win.dag_nodes_compiled, 10);
        assert_eq!(win.dag_waves_packed, 3);
        assert_eq!(win.dag_barriers_pruned, 2);
        assert_eq!(win.dag_opaque_fences, 1);
        assert_eq!(win.dag_compute_nodes_tracked, 6);
        assert_eq!(win.dag_buffer_globals_pruned, 4);
        assert_eq!(win.parallel_replay_batches, 1);
        assert_eq!(win.parallel_replay_lists, 4);
        assert_eq!(win.async_passes_dispatched, 1);
        assert_eq!(win.async_waves_offloaded, 1);
        assert_eq!(snapshot_window(), TelemetrySnapshot::default());

        let cum_after = snapshot_cumulative();
        assert_eq!(
            cum_after.scoped_buf_barriers - cum_before.scoped_buf_barriers,
            2
        );
        assert_eq!(
            cum_after.global_barriers_killed - cum_before.global_barriers_killed,
            1
        );
        assert_eq!(
            cum_after.global_barriers_kept - cum_before.global_barriers_kept,
            1
        );
    }
}
