//! PegasusVI runtime optimization toggles.
//!
//! Performance paths default to enabled unless explicitly opt-in. Any flag can
//! be flipped via environment variable for A/B profiling without recompiling.

use std::ffi::{self};
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlagDefault {
    OnByDefault,
    OffByDefault,
}

fn evaluate_env(raw: Option<&ffi::OsStr>, default_state: FlagDefault) -> bool {
    let trimmed = raw.and_then(ffi::OsStr::to_str).map(str::trim);
    match default_state {
        FlagDefault::OnByDefault => {
            !matches!(trimmed, Some(s) if s == "0" || s.eq_ignore_ascii_case("off"))
        }
        FlagDefault::OffByDefault => {
            matches!(trimmed, Some(s) if s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true"))
        }
    }
}

fn resolve_cached(
    cell: &OnceLock<bool>,
    env_name: &str,
    desc: &str,
    default_state: FlagDefault,
) -> bool {
    *cell.get_or_init(|| {
        let raw = pegasus_core::env::var_os(env_name);
        let enabled = evaluate_env(raw.as_deref(), default_state);
        tracing::info!(
            flag = env_name,
            enabled,
            description = desc,
            "pegasus-gpu perf toggle"
        );
        enabled
    })
}

macro_rules! perf_toggle {
    ($fn_name:ident, $env_name:literal, $desc:literal, on) => {
        #[inline]
        pub(crate) fn $fn_name() -> bool {
            static STATE: OnceLock<bool> = OnceLock::new();
            resolve_cached(&STATE, $env_name, $desc, FlagDefault::OnByDefault)
        }
    };
    ($fn_name:ident, $env_name:literal, $desc:literal, off) => {
        #[inline]
        pub(crate) fn $fn_name() -> bool {
            static STATE: OnceLock<bool> = OnceLock::new();
            resolve_cached(&STATE, $env_name, $desc, FlagDefault::OffByDefault)
        }
    };
}

perf_toggle!(
    fast_heap_tables,
    "PEGASUS_FAST_HEAP_TABLES",
    "fast heap table cache",
    on
);
perf_toggle!(
    opt_copy_batch,
    "PEGASUS_OPT_COPY_BATCH",
    "copy-upload batching and coalescing",
    on
);
perf_toggle!(
    opt_view_mirror,
    "PEGASUS_OPT_VIEW_MIRROR",
    "descriptor view mirror fast path",
    on
);
perf_toggle!(
    opt_list_reuse,
    "PEGASUS_OPT_LIST_REUSE",
    "command-list reset and recycle path",
    on
);
perf_toggle!(
    opt_release_held,
    "PEGASUS_OPT_RELEASE_HELD",
    "non-blocking held release and bounded COM reaper",
    on
);
perf_toggle!(
    opt_skip_untouched_lists,
    "PEGASUS_OPT_SKIP_UNTOUCHED_LISTS",
    "leave title command lists that recorded nothing out of submissions",
    on
);
perf_toggle!(
    opt_cl12_async,
    "PEGASUS_CL12_ASYNC",
    "Agility 1.620.2 ID3D12GraphicsCommandList12 batched async copies",
    on
);
perf_toggle!(
    opt_wide_dispatch_1d,
    "PEGASUS_WIDE_DISPATCH_1D",
    "Agility 1.620.2 OPTIONS22 Max1DDispatchSize single-pass 1D dispatches",
    on
);
perf_toggle!(
    opt_coalesce_ecl,
    "PEGASUS_OPT_COALESCE_ECL",
    "coalesce layer lists into ExecuteCommandLists batch",
    on
);
perf_toggle!(
    opt_uav_depth,
    "PEGASUS_UAV_DEPTH",
    "Agility 1.621 native single-plane depth UAVs",
    on
);
perf_toggle!(
    opt_rt_barriers,
    "PEGASUS_OPT_RT_BARRIERS",
    "coalesced RT build barriers and refit skip",
    on
);
perf_toggle!(
    opt_barrier_diet,
    "PEGASUS_OPT_BARRIER_DIET",
    "deduplicate and coalesce global barriers",
    on
);
perf_toggle!(
    opt_bar_heapfeed,
    "PEGASUS_OPT_BAR_HEAPFEED",
    "ReBAR GPU_UPLOAD direct BAR heap feed with automatic fallback",
    on
);
perf_toggle!(
    opt_async_submit,
    "PEGASUS_OPT_ASYNC_SUBMIT",
    "async FIFO ExecuteCommandLists submission pipeline",
    on
);
perf_toggle!(
    opt_fast_record,
    "PEGASUS_OPT_FAST_RECORD",
    "fast standing-table and descriptor recording path",
    on
);
perf_toggle!(
    opt_bar_per_write_sfence,
    "PEGASUS_OPT_BAR_SFENCE",
    "per-write sfence flush on ReBAR BAR writes",
    off
);
perf_toggle!(
    opt_reflex_no_starve,
    "PEGASUS_OPT_REFLEX_NO_STARVE",
    "starvation-free Reflex Boost mode without RAGE main-tick sleep stall",
    on
);
perf_toggle!(
    opt_coalesce_lists,
    "PEGASUS_OPT_COALESCE_LISTS",
    "lazy-close command-list barrier fusion and zero-GPU write-only list skipping",
    on
);
perf_toggle!(
    opt_async_rt,
    "PEGASUS_OPT_ASYNC_RT",
    "opt-in host-side hardware async compute RT structure builds without worker loss",
    off
);

#[cfg(test)]
mod tests {
    use super::{FlagDefault, evaluate_env};
    use std::ffi;

    #[test]
    fn default_on_toggles_stay_active_unless_zero_or_off() {
        for raw in [
            None,
            Some(""),
            Some("1"),
            Some("on"),
            Some("true"),
            Some("yes"),
        ] {
            assert!(evaluate_env(
                raw.map(ffi::OsStr::new),
                FlagDefault::OnByDefault
            ));
        }
        for raw in [
            "0", "off", "OFF", "Off", " 0 ", "off\r\n", "\t0", "0 ", " 0", "off ", "\t0\r\n",
        ] {
            assert!(
                !evaluate_env(Some(ffi::OsStr::new(raw)), FlagDefault::OnByDefault),
                "expected {raw:?} to disable default-on toggle"
            );
        }
    }

    #[test]
    fn default_off_toggles_need_explicit_opt_in() {
        assert!(!evaluate_env(None, FlagDefault::OffByDefault));
        for raw in ["", "0", "off", "false", "disabled", "nope"] {
            assert!(!evaluate_env(
                Some(ffi::OsStr::new(raw)),
                FlagDefault::OffByDefault
            ));
        }
        for raw in ["1", " 1 ", "on", "ON", "true", "True"] {
            assert!(evaluate_env(
                Some(ffi::OsStr::new(raw)),
                FlagDefault::OffByDefault
            ));
        }
    }
}
