//! Environment switches and the plain decisions that follow from them:
//! how many compile threads to run, which pipelines are never built, how a
//! draw waits for a pipeline still being built, and when a preload run may
//! exit. Everything here is a pure function of its inputs except the
//! readers that cache one environment lookup each.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use super::super::Shader;

/// How a switch value reads, after trimming and lower-casing.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Reading {
    Yes,
    No,
    Neither,
}

fn reading(raw: &str) -> Reading {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Reading::Yes,
        "0" | "off" | "false" | "no" => Reading::No,
        _ => Reading::Neither,
    }
}

fn env_text(name: &str) -> Option<String> {
    pegasus_core::env::var(name).ok()
}

/// `PEGASUS_PRELOAD`: a preload run is asked for only by a yes-word. Empty,
/// `0 ` (cmd keeps the trailing space of `set X=0 && ...`) and anything
/// else leave a normal run.
pub(super) fn preload_wanted(raw: Option<&str>) -> bool {
    raw.map(reading) == Some(Reading::Yes)
}

pub(super) fn preload_run() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| preload_wanted(env_text("PEGASUS_PRELOAD").as_deref()))
}

/// Seconds a preload run waits for the blob writer at most.
pub(super) const DEFAULT_FLUSH_SECONDS: u64 = 120;

/// `PEGASUS_PRELOAD_FLUSH_S`, or the default when unset or not a number.
pub(super) fn flush_seconds(raw: Option<&str>) -> u64 {
    raw.and_then(|text| text.trim().parse().ok())
        .unwrap_or(DEFAULT_FLUSH_SECONDS)
}

/// Whether a preload run may exit: the writer reports nothing pending and
/// has had a second (or the whole limit, if shorter) to receive the last
/// blob, or the limit is spent. A fixed 10 s once left 5,722 of 74,632
/// blobs unwritten with 12 threads.
pub(super) fn writer_drained(pending: u64, elapsed: Duration, limit: Duration) -> bool {
    let grace = limit.min(Duration::from_secs(1));
    elapsed >= limit || (pending == 0 && elapsed >= grace)
}

/// `PEGASUS_KEEP_DRAWN_PIPELINES`: on unless a no-word turns it off.
pub(super) fn drawn_retention_wanted(raw: Option<&str>) -> bool {
    raw.map(reading) != Some(Reading::No)
}

/// Default bounded drop timeout (`3000 ms`) when an opt-in `PEGASUS_PIPELINE_WAIT_MS`
/// budget is active, before a repeatedly deferred cold graphics PSO escalates to a
/// blocking wait so no draw can stay invisible indefinitely.
pub(super) const DEFAULT_DROP_TIMEOUT_MS: u64 = 3_000;

/// Startup pipeline pre-warming tier (`PEGASUS_PREWARM_TIER=full|smart|fast|off`, default `Smart`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub enum PrewarmTier {
    /// Prewarms every listed pipeline in `created-pipelines.bin` plus recorded quad variants.
    Full,
    /// Default for fresh setups: prewarms all compute, baked/lasting, and previously drawn
    /// graphics pipelines (+ recorded quad variants) while compiling cold never-drawn graphics
    /// PSOs on demand (blocking unconditionally by default so zero draws are dropped).
    /// Existing full pre-warmed disk caches (`PEGMAN02` + blobs) remain 100% compatible.
    #[default]
    Smart,
    /// Fast boot: prewarms only compute and baked/lasting graphics pipelines at startup.
    Fast,
    /// Skips startup historical catalog pre-warming completely.
    Off,
}

impl PrewarmTier {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("full" | "all") => Self::Full,
            Some("fast" | "minimal" | "compute") => Self::Fast,
            Some("off" | "none" | "0" | "false" | "no") => Self::Off,
            _ => Self::Smart,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Smart => "smart",
            Self::Fast => "fast",
            Self::Off => "off",
        }
    }
}

pub(super) fn prewarm_tier() -> PrewarmTier {
    static TIER: OnceLock<PrewarmTier> = OnceLock::new();
    *TIER.get_or_init(|| {
        let tier = PrewarmTier::parse(env_text("PEGASUS_PREWARM_TIER").as_deref());
        tracing::info!(
            tier = tier.as_str(),
            "pipelines: startup prewarm tier configured (PEGASUS_PREWARM_TIER)"
        );
        tier
    })
}

/// Offline `PEGASUS_PRELOAD=1` runs always warm the full catalog; normal runs honor `configured`.
pub(super) const fn effective_prewarm_tier(
    configured: PrewarmTier,
    is_preload: bool,
) -> PrewarmTier {
    if is_preload {
        PrewarmTier::Full
    } else {
        configured
    }
}

/// Pure classifier deciding whether a listed historical pipeline should be eagerly queued
/// during startup under `tier`.
pub(super) const fn should_prewarm_listed(
    tier: PrewarmTier,
    is_compute: bool,
    is_loss_lasts: bool,
    is_drawn: bool,
    keep_all_graphics: bool,
) -> bool {
    match tier {
        PrewarmTier::Off => false,
        PrewarmTier::Full => true,
        PrewarmTier::Smart => keep_all_graphics || is_compute || is_loss_lasts || is_drawn,
        PrewarmTier::Fast => is_compute || is_loss_lasts,
    }
}

/// `PEGASUS_PIPELINE_WAIT_MS`: opt-in per-frame wait budget for cold graphics PSOs.
/// Defaults to `None` (unconditional blocking wait) when unset or empty so zero draws are
/// ever dropped on cold pipelines by default. Passing an explicit positive millisecond count
/// (e.g. `1`, `8`) opts into a bounded per-frame wait; `0` / `off` / `false` / `no` /
/// `unbounded` / `infinite` (or invalid values) keeps unconditional blocking waits.
pub(super) fn wait_budget_from(raw: Option<&str>) -> Option<Duration> {
    let text = raw?.trim();
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "0" | "off" | "false" | "no" | "unbounded" | "infinite"
    ) {
        return None;
    }
    match lower.parse::<u64>() {
        Ok(ms) if ms > 0 => Some(Duration::from_millis(ms)),
        _ => None,
    }
}

pub(super) fn wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = wait_budget_from(env_text("PEGASUS_PIPELINE_WAIT_MS").as_deref());
        match budget {
            Some(per_frame) => tracing::info!(
                ms = per_frame.as_millis() as u64,
                "pipelines: graphics PSO wait budget active per frame (PEGASUS_PIPELINE_WAIT_MS)"
            ),
            None => tracing::info!(
                "pipelines: graphics PSO wait budget disabled (unbounded blocking wait)"
            ),
        }
        budget
    })
}

/// `PEGASUS_PIPELINE_DROP_TIMEOUT_MS`: maximum milliseconds a cold graphics PSO may defer
/// draws before escalating to a blocking wait (default `3000 ms`; `0`/`off` = unbounded defer).
pub(super) fn drop_timeout_from(raw: Option<&str>) -> Option<Duration> {
    let Some(text) = raw.map(str::trim) else {
        return Some(Duration::from_millis(DEFAULT_DROP_TIMEOUT_MS));
    };
    if text.is_empty() {
        return Some(Duration::from_millis(DEFAULT_DROP_TIMEOUT_MS));
    }
    let lower = text.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "0" | "off" | "false" | "no" | "unbounded" | "infinite"
    ) {
        return None;
    }
    match lower.parse::<u64>() {
        Ok(ms) if ms > 0 => Some(Duration::from_millis(ms)),
        _ => Some(Duration::from_millis(DEFAULT_DROP_TIMEOUT_MS)),
    }
}

pub(super) fn drop_timeout() -> Option<Duration> {
    static TIMEOUT: OnceLock<Option<Duration>> = OnceLock::new();
    *TIMEOUT.get_or_init(|| {
        let timeout = drop_timeout_from(env_text("PEGASUS_PIPELINE_DROP_TIMEOUT_MS").as_deref());
        tracing::info!(
            timeout_ms = timeout.map(|d| d.as_millis() as u64),
            "pipelines: cold PSO drop timeout configured (PEGASUS_PIPELINE_DROP_TIMEOUT_MS)"
        );
        timeout
    })
}

/// `PEGASUS_QUAD_VARIANT_WAIT`: draws wait for their quad mask variant by
/// default so no frame mis-renders with the unmasked base pipeline. Set to
/// `0` / `off` / `false` / `no` to explicitly opt out and fall back to the
/// base pipeline while the variant compiles.
pub(super) fn quad_variants_waited_from(raw: Option<&str>) -> bool {
    raw.map(reading) != Some(Reading::No)
}

pub(super) fn quad_variants_waited_for() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("PEGASUS_QUAD_VARIANT_WAIT").ok();
        let on = quad_variants_waited_from(raw.as_deref());
        if !on {
            tracing::info!(
                "pipelines: draws skip waiting for quad mask variants (PEGASUS_QUAD_VARIANT_WAIT=0)"
            );
        }
        on
    })
}

/// The ways a draw can wait for a pipeline that is not built yet.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum WaitPlan {
    /// Do not wait: the draw falls back to the base pipeline.
    NoWait,
    /// Wait for a compile thread, within this per-frame budget.
    Capped(Duration),
    /// Wait unconditionally until the pipeline is built ([`super::waits::until_built`]).
    Usual,
}

/// What a draw asking for a pipeline does while it is built.
///
/// By default (`per_frame_cap = None`, `variants_waited_for = true`), every pipeline — compute,
/// graphics, and quad mask variants — takes [`WaitPlan::Usual`] (unconditional blocking wait)
/// so zero draws are dropped. Work whose loss would persist (`loss_lasts`: compute dispatches
/// and baked skin/decoration draws) always takes [`WaitPlan::Usual`]. When a user explicitly
/// sets an opt-in per-frame budget (`PEGASUS_PIPELINE_WAIT_MS=<ms>`), quad mask variants fall
/// back to their base pipeline (`WaitPlan::NoWait`) and cold graphics PSOs spend at most
/// `per_frame_cap` per frame (`WaitPlan::Capped`) until either the background worker finishes
/// or `drop_timed_out` exceeds the bounded drop timeout (`3000 ms` default).
pub(super) fn plan_wait(
    loss_lasts: bool,
    quad_variant: bool,
    drop_timed_out: bool,
    per_frame_cap: Option<Duration>,
    variants_waited_for: bool,
) -> WaitPlan {
    if loss_lasts {
        return WaitPlan::Usual;
    }
    if quad_variant && (per_frame_cap.is_some() || !variants_waited_for) {
        return WaitPlan::NoWait;
    }
    match per_frame_cap {
        Some(cap) if !drop_timed_out => WaitPlan::Capped(cap),
        _ => WaitPlan::Usual,
    }
}

/// `PEGASUS_PIPELINE_HOLD_PRIORITY`: compile threads run at normal priority
/// during the menu hold only for `normal` or `1`; `below`, `below_normal`,
/// `0` and anything else keep them below normal.
pub(super) fn normal_priority_in_hold(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|text| text.trim().to_ascii_lowercase()).as_deref(),
        Some("normal" | "1")
    )
}

pub(super) fn hold_priority_raised() -> bool {
    static NORMAL_IN_HOLD: OnceLock<bool> = OnceLock::new();
    *NORMAL_IN_HOLD.get_or_init(|| {
        normal_priority_in_hold(env_text("PEGASUS_PIPELINE_HOLD_PRIORITY").as_deref())
    })
}

/// Whether a compile thread wants normal priority for its next pipeline.
pub(super) fn wants_normal_priority(holding: bool, raise_in_hold: bool) -> bool {
    raise_in_hold && holding
}

/// Compile threads physical memory allows. Each driver compile has a
/// working set of 400-600 MB; a PC sold with n GiB reports a little under
/// n (31 for 32), so each row's bound is inclusive.
fn memory_allows(ram_gib: Option<u64>) -> usize {
    const ROWS: [(u64, usize); 4] = [(16, 4), (24, 6), (32, 12), (64, 16)];
    let Some(gib) = ram_gib else { return 8 };
    ROWS.iter()
        .find(|(upto, _)| gib <= *upto)
        .map_or(24, |(_, threads)| *threads)
}

/// Compile threads in steady play: three quarters of the logical
/// processors within 2..=24, then what memory allows, never under 2.
pub(super) fn steady_threads(logical: usize, ram_gib: Option<u64>) -> usize {
    let by_cpu = (logical * 3 / 4).clamp(2, 24);
    by_cpu.min(memory_allows(ram_gib)).max(2)
}

/// Compile threads while the title is held at its menu, where it has
/// little else to do: one per logical processor within 2..=24 and memory,
/// never fewer than in steady play. The extra ones retire when the hold ends.
pub(super) fn hold_threads(logical: usize, ram_gib: Option<u64>) -> usize {
    let by_cpu = logical.clamp(2, 24).min(memory_allows(ram_gib));
    by_cpu.max(steady_threads(logical, ram_gib))
}

/// Whether compile thread `index` retires: only extra hold threads, and
/// only once the hold is over.
pub(super) fn retires(index: usize, steady: usize, holding: bool) -> bool {
    !holding && index >= steady
}

/// Installed memory in whole GiB, if Windows says.
fn installed_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: MEMORYSTATUSEX is plain data; all zeroes is a valid value.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: the length field names the structure's own size.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    (ok && status.ullTotalPhys != 0).then(|| {
        pegasus_core::sim::clamp_physical_ram(status.ullTotalPhys, status.ullAvailPhys).0 >> 30
    })
}

/// A thread count asked for by `PEGASUS_PRELOAD_THREADS` (or its older
/// name `PEGASUS_PRELOAD_CPU`): `low`, `medium`/`med`, `high`, `max`/`full`
/// or a number from 1 to 32.
fn asked_threads(raw: &str, logical: usize) -> Option<usize> {
    let word = raw.trim().to_ascii_lowercase();
    let count = match word.as_str() {
        "low" => (logical / 4).max(1),
        "medium" | "med" => (logical / 2).max(2),
        "high" => (logical * 3 / 4).clamp(2, 24),
        "max" | "full" => logical.clamp(2, 32),
        number => return number.parse::<usize>().ok().map(|n| n.clamp(1, 32)),
    };
    Some(count)
}

/// Compile threads in steady play and during the hold. A compile occupies
/// its thread throughout (the driver compiles on the caller), and running
/// many side by side costs each a little: one run's 176 slow compute
/// compiles took 344 s one or two at a time, 427 s eight at once and 710 s
/// at 24, so 8 threads did about 6.5 compiles' worth at once and 24 about
/// 11.7.
pub(super) fn thread_counts() -> (usize, usize) {
    let logical = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    let ram_gib = installed_gib();
    let asked = env_text("PEGASUS_PRELOAD_THREADS")
        .or_else(|| env_text("PEGASUS_PRELOAD_CPU"))
        .and_then(|raw| asked_threads(&raw, logical));
    let (steady, held) = match asked {
        Some(count) => (count, count),
        None => (
            steady_threads(logical, ram_gib),
            hold_threads(logical, ram_gib),
        ),
    };
    tracing::info!(steady, held, logical, ram_gib = ?ram_gib, "pipeline compile threads: starting");
    (steady, held)
}

/// Pure resolver for compile worker thread stack reservation:
/// - Explicit `PEGASUS_WORKER_STACK_MB > 0` reserves `min(mb, 1024) MiB`.
/// - Explicit `PEGASUS_WORKER_STACK_MB = 0` keeps the OS default stack.
/// - Unset: reserves `64 MiB` on both Wine (`vkd3d-proton`) and native Windows
///   NVIDIA adapters (`nvwgf2umx.dll` / Blackwell deep compiler recursion); OS
///   address space reservation only, pages commit lazily on touch.
pub(super) fn compile_stack_bytes_for(
    wanted_mb: Option<usize>,
    on_wine: bool,
    is_nvidia: bool,
) -> Option<usize> {
    match wanted_mb {
        Some(megabytes) if megabytes > 0 => Some(megabytes.min(1024) << 20),
        Some(_) => None,
        None if on_wine || is_nvidia => Some(64 << 20),
        None => None,
    }
}

/// Returns `(on_wine, is_nvidia)` for host worker thread stack-size policies.
pub fn compile_host_flags() -> (bool, bool) {
    let on_wine = crate::host::on_wine();
    let is_nvidia = crate::host::host_if_made().is_some_and(crate::host::Host::is_nvidia);
    (on_wine, is_nvidia)
}

/// The compile threads' stack, when not the default 2 MiB: under Wine or native
/// Windows NVIDIA drivers, shader compilation can recurse deeply past 2 MiB.
/// `PEGASUS_WORKER_STACK_MB` sets it (0 for the default, at most 1024);
/// unset, 64 MiB on Wine or NVIDIA adapters. Reserved address space, not committed memory.
pub(super) fn compile_stack_bytes() -> Option<usize> {
    let wanted_mb =
        env_text("PEGASUS_WORKER_STACK_MB").and_then(|raw| raw.trim().parse::<usize>().ok());
    let (on_wine, is_nvidia) = compile_host_flags();
    compile_stack_bytes_for(wanted_mb, on_wine, is_nvidia)
}

/// `PEGASUS_LEAVE_OUT`: comma-separated 16-digit shader hashes whose
/// pipelines are never built (strictly opt-in; empty by default).
fn named_to_leave_out() -> &'static [String] {
    static NAMED: OnceLock<Vec<String>> = OnceLock::new();
    NAMED.get_or_init(|| {
        let raw = env_text("PEGASUS_LEAVE_OUT").unwrap_or_default();
        raw.split(',')
            .map(|item| item.trim().to_ascii_lowercase())
            .filter(|item| item.len() == 16 && item.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect()
    })
}

/// Why a pipeline with these shaders is never built, if it is not.
/// Zero pipelines are skipped by default on any GPU vendor (NVIDIA, AMD, or
/// Intel); only explicit opt-in `PEGASUS_LEAVE_OUT` hashes are excluded.
pub(super) fn never_built(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    let named = named_to_leave_out();
    if !named.is_empty() && shaders.iter().any(|s| named.contains(&s.hash)) {
        return Some("named in PEGASUS_LEAVE_OUT");
    }
    None
}

#[cfg(test)]
mod stack_tests {
    use super::compile_stack_bytes_for;

    #[test]
    fn compile_stack_reserves_64_mib_on_native_windows_nvidia_and_wine() {
        assert_eq!(compile_stack_bytes_for(None, false, true), Some(64 << 20));
        assert_eq!(compile_stack_bytes_for(None, true, false), Some(64 << 20));
        assert_eq!(compile_stack_bytes_for(None, true, true), Some(64 << 20));
        assert_eq!(compile_stack_bytes_for(None, false, false), None);
        assert_eq!(compile_stack_bytes_for(Some(0), true, true), None);
        assert_eq!(
            compile_stack_bytes_for(Some(128), false, false),
            Some(128 << 20)
        );
        assert_eq!(
            compile_stack_bytes_for(Some(2048), false, false),
            Some(1024 << 20)
        );
    }
}
