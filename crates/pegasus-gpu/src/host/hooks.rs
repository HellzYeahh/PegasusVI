//! What the runtime hands the GPU side to call: on a host GPU failure, with
//! the diagnostics report, and at the start of the layer's frame threads.
//! Also [`end_on_gpu_failure`], which ends the run when the host GPU is lost for good.

use std::sync::{Mutex, MutexGuard, OnceLock};

use super::{host, log_removal_context};

/// The runtime's callbacks, each set once at its start (the report ones may
/// be several).
struct Hooks {
    /// Reports a host GPU failure like a crash and ends the run. The
    /// console has no such state, and carrying on draws nothing at seconds
    /// per frame.
    failure: OnceLock<fn(&str) -> !>,
    /// Lines printed after the GPU side's in each diagnostics report (the
    /// storage module's counts, the settings manager's update), in the
    /// order they were added.
    diagnostics_lines: Mutex<Vec<fn()>>,
    /// A line printed with each report in every build, release too (the
    /// game input counts).
    every_report: OnceLock<fn()>,
    /// Called first by each of the layer's frame threads (the runtime binds
    /// them where the title's threads run).
    frame_thread: OnceLock<fn()>,
}

static HOOKS: Hooks = Hooks {
    failure: OnceLock::new(),
    diagnostics_lines: Mutex::new(Vec::new()),
    every_report: OnceLock::new(),
    frame_thread: OnceLock::new(),
};

/// Sets what a host GPU failure does (the runtime's crash report). Only
/// the first call counts.
pub fn on_failure(report_and_end: fn(&str) -> !) {
    let _ = HOOKS.failure.set(report_and_end);
}

/// Adds a line to each diagnostics report.
pub fn on_report(line: fn()) {
    diagnostics_lines_held().push(line);
}

fn diagnostics_lines_held() -> MutexGuard<'static, Vec<fn()>> {
    match HOOKS.diagnostics_lines.lock() {
        Ok(lines) => lines,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Sets the line printed with each report in every build. Only the first
/// call counts.
pub fn on_every_report(line: fn()) {
    let _ = HOOKS.every_report.set(line);
}

/// Sets what each of the layer's frame threads calls first. Only the first
/// call counts.
pub fn on_frame_thread(first: fn()) {
    let _ = HOOKS.frame_thread.set(first);
}

/// Called first by each of the layer's threads that do a frame's work
/// beside the title's: the relay, its helper and the lander, the memory
/// value watcher, the shadow refresh workers, the texture thread, the frame
/// pacer. Its other threads (pipeline compiles, writers, watchers, the
/// window) do not.
pub(crate) fn mark_frame_thread() {
    if let Some(start) = HOOKS.frame_thread.get() {
        start();
    }
}

/// The report's line of every build ([`on_every_report`]), if one is set.
pub(super) fn every_report_line() {
    if let Some(line) = HOOKS.every_report.get() {
        line();
    }
}

/// The diagnostics report's lines ([`on_report`]). They run on a copy of
/// the list, so one of them may add another without a deadlock.
#[cfg(feature = "diagnostics")]
pub(super) fn diagnostics_lines() {
    let copied = diagnostics_lines_held().clone();
    for print in copied {
        print();
    }
}

/// Ends the run on a host GPU failure, saying what failed, the removal
/// reason and the debug layer's first error if there is one
/// (`PEGASUS_D3D12_DEBUG=1` names the command, on a D3D12 that has the
/// layer).
pub(crate) fn end_on_gpu_failure(what: std::fmt::Arguments) -> ! {
    let mut report = what.to_string();
    let mut device_lost = false;
    if let Some(host) = host() {
        // SAFETY: a plain query of our device.
        if let Err(reason) = unsafe { host.device.GetDeviceRemovedReason() } {
            device_lost = true;
            report += &format!("; device removed: {reason}");
            log_removal_context();
        }
        let first_error = host.log_messages();
        if let Some(first) = &first_error {
            report += &format!("; debug layer: {first}");
        } else if host.messages.is_none() {
            report += "; no debug layer messages (PEGASUS_D3D12_DEBUG=1, where the D3D12 has the layer; \
                       vkd3d-proton has none and writes faults to its own log with VKD3D_CONFIG=fault and \
                       VKD3D_DEBUG=err)";
        }
    }
    tracing::error!("{report}");
    // The driver's dump of the fault, with Aftermath on, is written by a
    // thread of the driver's that the end of the process would cut off.
    #[cfg(feature = "aftermath")]
    if device_lost {
        crate::aftermath::wait_dump();
    }
    // vkd3d-proton writes its fault report only after it has marked the
    // device removed: it may take 5 s to notice the loss and 1 s more for
    // the driver's report (`d3d12_device_report_fault` in its `device.c`).
    // Ending the process now would lose that report.
    if device_lost && let Some(config) = vkd3d_fault_config() {
        tracing::error!(
            "device removal: the process ends in 6 s, after vkd3d-proton's fault report (VKD3D_CONFIG={config})"
        );
        std::thread::sleep(VKD3D_REPORT_GRACE);
    }
    if let Some(report_and_end) = HOOKS.failure.get() {
        report_and_end(&report);
    }
    std::process::abort()
}

/// How long a lost device's process waits for vkd3d-proton's fault report.
const VKD3D_REPORT_GRACE: std::time::Duration = std::time::Duration::from_secs(6);

/// `VKD3D_CONFIG`, when it asks vkd3d-proton for a fault report or
/// breadcrumbs.
fn vkd3d_fault_config() -> Option<String> {
    std::env::var("VKD3D_CONFIG")
        .ok()
        .filter(|config| asks_for_fault_report(config))
}

/// Whether a `VKD3D_CONFIG` value names `fault`, `breadcrumbs`,
/// `breadcrumbs_sync` or `breadcrumbs_trace`: whole options between commas
/// or semicolons, as vkd3d-proton reads them.
fn asks_for_fault_report(config: &str) -> bool {
    const REPORTING: [&str; 4] = [
        "fault",
        "breadcrumbs",
        "breadcrumbs_sync",
        "breadcrumbs_trace",
    ];
    let mut options = config.split(|c: char| matches!(c, ',' | ';'));
    options.any(|option| REPORTING.contains(&option))
}

#[cfg(test)]
mod tests {
    use super::asks_for_fault_report;

    #[test]
    fn only_whole_reporting_options_count() {
        for yes in [
            "fault",
            "dxr,fault",
            "breadcrumbs;pipeline_library_app_cache",
            "breadcrumbs_sync",
            "a,breadcrumbs_trace",
        ] {
            assert!(asks_for_fault_report(yes), "{yes}");
        }
        for no in ["", "faults", "breadcrumb", "dxr11", "fault_x,dxr", " fault"] {
            assert!(!asks_for_fault_report(no), "{no}");
        }
    }
}
