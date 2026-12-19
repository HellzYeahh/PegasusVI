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

/// `PEGASUS_PIPELINE_WAIT_MS`: a positive whole number of milliseconds
/// turns on a per-frame budget for graphics waits; anything else is off.
pub(super) fn wait_budget_from(raw: Option<&str>) -> Option<Duration> {
    match raw?.trim().parse::<u64>() {
        Ok(ms) if ms > 0 => Some(Duration::from_millis(ms)),
        _ => None,
    }
}

pub(super) fn wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = wait_budget_from(env_text("PEGASUS_PIPELINE_WAIT_MS").as_deref());
        if let Some(per_frame) = budget {
            tracing::info!(
                ms = per_frame.as_millis() as u64,
                "pipelines: graphics waits are capped per frame (PEGASUS_PIPELINE_WAIT_MS)"
            );
        }
        budget
    })
}

/// `PEGASUS_QUAD_VARIANT_WAIT=1`: draws wait for their quad mask variant
/// as they once did. Off by default: an unbuilt variant used to be built on
/// the asking title thread (2.7 s once, the frame held), while drawing with
/// the base pipeline meanwhile only covers the pixels the mask would skip,
/// for the few frames until a compile thread has it.
pub(super) fn quad_variants_waited_for() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // Read straight from the process environment, without the legacy
        // prefix fallback the other switches have.
        let on = std::env::var("PEGASUS_QUAD_VARIANT_WAIT").is_ok_and(|value| value == "1");
        if on {
            tracing::info!(
                "pipelines: draws wait for quad mask variants (PEGASUS_QUAD_VARIANT_WAIT)"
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
    /// The usual wait ([`super::waits`]).
    Usual,
}

/// What a draw asking for a pipeline does while it is built.
///
/// Work whose loss would persist (`lasting`) always takes the usual wait. A
/// quad mask variant is skipped unless variants are waited for, and also
/// whenever a budget is set. Otherwise a budget caps the wait, until the
/// pipeline has lost one draw to it; after that it is waited for in full,
/// so a one-off draw is lost at most once.
pub(super) fn plan_wait(
    loss_lasts: bool,
    quad_variant: bool,
    lost_one: bool,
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
        Some(cap) if !lost_one => WaitPlan::Capped(cap),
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

/// The compile threads' stack, when not the default 2 MiB: under Wine the
/// DXIL to SPIR-V translation recurses past 2 MiB on some programs.
/// `PEGASUS_WORKER_STACK_MB` sets it (0 for the default, at most 1024);
/// unset, 64 MiB under Wine. Reserved address space, not committed memory.
pub(super) fn compile_stack_bytes() -> Option<usize> {
    let wanted_mb =
        env_text("PEGASUS_WORKER_STACK_MB").and_then(|raw| raw.trim().parse::<usize>().ok());
    match wanted_mb {
        Some(megabytes) if megabytes > 0 => Some(megabytes.min(1024) << 20),
        Some(_) => None,
        None if crate::host::on_wine() => Some(64 << 20),
        None => None,
    }
}

/// The breakable-glass alpha prepass pixel program, which crashes AMD's
/// `amdxc64` compiler on RDNA 3 and 4 cards. Not built on AMD unless
/// `PEGASUS_AMD_GLASS_PREPASS=1`.
const GLASS_PREPASS_ON_AMD: &str = "cad3ecfdcdcf2a7d";

/// `PEGASUS_LEAVE_OUT`: comma-separated 16-digit shader hashes whose
/// pipelines are never built.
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

fn glass_prepass_skipped(shaders: &[Arc<Shader>]) -> bool {
    static KEPT_BY_USER: OnceLock<bool> = OnceLock::new();
    static AMD: OnceLock<bool> = OnceLock::new();
    let kept = *KEPT_BY_USER.get_or_init(|| {
        pegasus_core::env::var_os("PEGASUS_AMD_GLASS_PREPASS").is_some_and(|v| v == "1")
    });
    if kept {
        return false;
    }
    let amd = *AMD.get_or_init(|| crate::host::host().is_some_and(|h| h.is_amd()));
    amd && shaders
        .iter()
        .any(|s| s.hash.eq_ignore_ascii_case(GLASS_PREPASS_ON_AMD))
}

/// Why a pipeline with these shaders is never built, if it is not.
pub(super) fn never_built(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    let named = named_to_leave_out();
    if !named.is_empty() && shaders.iter().any(|s| named.contains(&s.hash)) {
        return Some("named in PEGASUS_LEAVE_OUT");
    }
    glass_prepass_skipped(shaders).then_some(
        "amdxc64 crashes on the breakable-glass prepass (PEGASUS_AMD_GLASS_PREPASS=1 builds it)",
    )
}
