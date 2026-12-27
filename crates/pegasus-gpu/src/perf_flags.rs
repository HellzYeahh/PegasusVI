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
    opt_coalesce_v2,
    "PEGASUS_OPT_COALESCE_V2",
    "deferred micro-stream multi-list replay coalescing with redundant state elision",
    on
);
perf_toggle!(
    opt_indirect_coalesce,
    "PEGASUS_OPT_INDIRECT_COALESCE",
    "opt-in consecutive same-state ExecuteIndirect multi-draw coalescing and bind elision",
    off
);
perf_toggle!(
    opt_ring3_wait,
    "PEGASUS_OPT_RING3_WAIT",
    "cross-vendor Ring-3 MWAITX/UMWAIT hybrid submit waiter with Condvar handoff",
    on
);
perf_toggle!(
    opt_async_rt,
    "PEGASUS_OPT_ASYNC_RT",
    "hardware async compute RT 2.0 (super-batched BLAS+TLAS offload, exact-slice snapshots, quantized scratch pool)",
    on
);
perf_toggle!(
    opt_uma_reclaim,
    "PEGASUS_UMA_RECLAIM",
    "post-upload asymmetric UMA DDR5 reclamation on immutable GPU-resident assets",
    on
);
perf_toggle!(
    opt_resident_uplift,
    "PEGASUS_RESIDENT_UPLIFT",
    "bidirectional RAGE streaming pool uplift on high-VRAM GPUs in Resident Mode",
    on
);
perf_toggle!(
    opt_tight_alignment,
    "PEGASUS_TIGHT_ALIGNMENT",
    "Agility 1.621 tight buffer alignment (Tier 1) for placed non-UAV/non-RTAS buffers",
    on
);
perf_toggle!(
    opt_rt_blas_vault,
    "PEGASUS_RT_BLAS_VAULT",
    "content-addressed persistent compacted GDDR7 BLAS vault for static world geometry",
    on
);
perf_toggle!(
    opt_rt_hash_instances,
    "PEGASUS_RT_HASH_INSTANCES",
    "SM 6.6 open-addressed L2 hash-table TLAS instance patcher",
    on
);
perf_toggle!(
    opt_csm_stagger,
    "PEGASUS_OPT_CSM_STAGGER",
    "opt-in selective far-cascade CSM temporal staggering when RT directional shadows are enabled",
    off
);
perf_toggle!(
    opt_rr_bypass_denoise,
    "PEGASUS_OPT_RR_BYPASS_DENOISE",
    "opt-in bypass of RAGE spatial shadow denoisers when DLSS Ray Reconstruction is active",
    off
);
perf_toggle!(
    opt_var_lds_gi,
    "PEGASUS_OPT_VAR_LDS_GI",
    "Agility 1.621 VariableGroupSharedLimits (>32 KB LDS) + FP16 GI compute shader variants",
    on
);
perf_toggle!(
    opt_rt_omm,
    "PEGASUS_RT_OMM",
    "DXR 1.2 conservative 4-state Opacity Micromaps for wind foliage and static BLASes",
    on
);
perf_toggle!(
    opt_rt_force_opaque,
    "PEGASUS_RT_FORCE_OPAQUE",
    "Tier-0 zero-VRAM FORCE_OPAQUE promotion for 100%-opaque alpha-tested geometries",
    on
);
perf_toggle!(
    opt_early_kick,
    "PEGASUS_EARLY_KICK",
    "opt-in progressive ramp-up early ExecuteCommandLists kickoff after idle gaps or in CpuStarved regime (defaults off to avoid single-list p99 jitter)",
    off
);
perf_toggle!(
    opt_fast_indirect,
    "PEGASUS_FAST_INDIRECT",
    "fast-path ExecuteIndirect and empty-dispatch CPU recording diet",
    on
);
perf_toggle!(
    opt_prune_redundant_barriers,
    "PEGASUS_PRUNE_REDUNDANT_BARRIERS",
    "provably-redundant consecutive zero-work global barrier unioning and subsumption",
    on
);
perf_toggle!(
    opt_clwb_ledger,
    "PEGASUS_CLWB_LEDGER",
    "Pass 29C-1 unified CLWB exact-dirty-range ledger for non-fed Shadow buffers",
    on
);
perf_toggle!(
    opt_clwb_verify,
    "PEGASUS_CLWB_VERIFY",
    "Pass 29C-1 self-healing CLWB dirty-range verification oracle against title RAM",
    off
);
perf_toggle!(
    opt_direct_tex_handles,
    "PEGASUS_DIRECT_TEX_HANDLES",
    "Pass 29C-1 O(1) sharded direct HostTextureHandle cache bypassing global texture mutexes",
    on
);

/// Returns `Some(true)` if `PEGASUS_RT_OMM` was explicitly enabled, `Some(false)` if explicitly
/// disabled, or `None` when unset (auto hardware policy).
pub(crate) fn rt_omm_explicit() -> Option<bool> {
    static EXPLICIT: OnceLock<Option<bool>> = OnceLock::new();
    *EXPLICIT.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_RT_OMM")?;
        let trimmed = raw.to_str().map(str::trim).unwrap_or("");
        if trimmed.is_empty() {
            return None;
        }
        Some(evaluate_env(
            Some(raw.as_os_str()),
            FlagDefault::OnByDefault,
        ))
    })
}

/// Optional `PEGASUS_RT_OMM_SUBDIV` override (`2..=4`; `None` = auto by VRAM tier).
pub(crate) fn rt_omm_subdiv_override() -> Option<u32> {
    static SUBDIV: OnceLock<Option<u32>> = OnceLock::new();
    *SUBDIV.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_RT_OMM_SUBDIV")?;
        let parsed = raw
            .to_str()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|v| v.clamp(2, 4));
        if let Some(level) = parsed {
            tracing::info!(
                flag = "PEGASUS_RT_OMM_SUBDIV",
                level,
                "pegasus-gpu perf toggle"
            );
        }
        parsed
    })
}

/// Optional `PEGASUS_RT_OMM_BUDGET_MB` override in MiB (`None` = auto by VRAM tier).
pub(crate) fn rt_omm_budget_mb_override() -> Option<u64> {
    static BUDGET: OnceLock<Option<u64>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_RT_OMM_BUDGET_MB")?;
        let parsed = raw
            .to_str()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|mb| mb.min(2048));
        if let Some(mb) = parsed {
            tracing::info!(
                flag = "PEGASUS_RT_OMM_BUDGET_MB",
                mb,
                "pegasus-gpu perf toggle"
            );
        }
        parsed
    })
}

/// Optional `PEGASUS_OPT_COALESCE_V2_MAX_CMDS` cap on per-list deferred micro-stream
/// commands before auto-materializing directly onto the parallel worker's command list.
/// Defaults to `2048` when Phase 3 `PEGASUS_FG_DAG` is active (enabling full render-pass
/// and compute-wave DAG fusion) or `384` when `PEGASUS_FG_DAG=0`.
#[inline]
pub(crate) fn coalesce_v2_max_cmds() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let dag_on = pegasus_framegraph::dag_enabled();
        let default_cap = if dag_on { 2048 } else { 384 };
        let parsed = pegasus_core::env::var_os("PEGASUS_OPT_COALESCE_V2_MAX_CMDS")
            .and_then(|v| v.to_str().and_then(|s| s.trim().parse::<usize>().ok()))
            .map(|n| n.clamp(32, 8192))
            .unwrap_or(default_cap);
        tracing::info!(
            flag = "PEGASUS_OPT_COALESCE_V2_MAX_CMDS",
            max_cmds = parsed,
            dag = dag_on,
            "pegasus-gpu perf toggle"
        );
        parsed
    })
}

/// Parses `PEGASUS_RT_REFIT_STRIDE` / `PEGASUS_OPT_RT_REFIT_STRIDE`
/// (`1..=4`, default `1` = full-rate `1/1` foliage BLAS refit).
fn parse_rt_refit_stride(raw: Option<&ffi::OsStr>) -> u32 {
    let trimmed = raw.and_then(ffi::OsStr::to_str).map(str::trim);
    match trimmed {
        None | Some("") => 1,
        Some(s) if s.eq_ignore_ascii_case("off") => 1,
        Some(s) => s.parse::<u32>().ok().map_or(1, |v| v.clamp(1, 4)),
    }
}

/// Evaluates a Section 4.5 Omnissiah RT plug-in toggle against the master
/// `PEGASUS_FRAMEGRAPH` switch (strictly default OFF for pure Series X parity).
#[inline]
pub(crate) fn evaluate_fg_rt_plugin(master_on: bool, raw: Option<&ffi::OsStr>) -> bool {
    master_on && evaluate_env(raw, FlagDefault::OffByDefault)
}

/// Section 4.5 Plug-In A: Pure DXR 1.2 RT Water Reflections (`PEGASUS_FG_RT_WATER`,
/// default OFF; opt-in via `=1` or live `F1 -> Graphics` toggle).
#[inline]
pub(crate) fn opt_fg_rt_water() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    *STATE.get_or_init(|| {
        let master = pegasus_framegraph::framegraph_enabled();
        let raw = pegasus_core::env::var_os("PEGASUS_FG_RT_WATER");
        let enabled = evaluate_fg_rt_plugin(master, raw.as_deref());
        tracing::info!(
            flag = "PEGASUS_FG_RT_WATER",
            enabled,
            master,
            description = "Section 4.5 Pure DXR 1.2 RT Water Reflections plug-in (SSR-less twin + water-only budget lift)",
            "pegasus-framegraph toggle"
        );
        enabled
    })
}

/// Section 4.5 Plug-In B: Direct Physical RT Local Lights & Directional RT Shadows
/// (`PEGASUS_FG_RT_LIGHTS`, default OFF; opt-in via `=1` or live `F1 -> Graphics` toggle).
#[inline]
pub(crate) fn opt_fg_rt_lights() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    *STATE.get_or_init(|| {
        let master = pegasus_framegraph::framegraph_enabled();
        let raw = pegasus_core::env::var_os("PEGASUS_FG_RT_LIGHTS");
        let enabled = evaluate_fg_rt_plugin(master, raw.as_deref());
        tracing::info!(
            flag = "PEGASUS_FG_RT_LIGHTS",
            enabled,
            master,
            description =
                "Section 4.5 Full-Rate RT Local Lights & Directional 1/2 RPP HQ Shadows plug-in",
            "pegasus-framegraph toggle"
        );
        enabled
    })
}

/// Evaluates `PEGASUS_FG_RT_SUPERBATCH` against the master `PEGASUS_FRAMEGRAPH` switch.
/// Default ON when `master_on` is true unless explicitly set to `0`/`off`.
#[inline]
pub(crate) fn evaluate_fg_rt_superbatch(master_on: bool, raw: Option<&ffi::OsStr>) -> bool {
    master_on && evaluate_env(raw, FlagDefault::OnByDefault)
}

/// Phase 3D: Omnissiah RT BLAS Super-Batcher (`PEGASUS_FG_RT_SUPERBATCH`, default ON when
/// `PEGASUS_FRAMEGRAPH` is enabled; `0`/`off` disables cleanly).
#[inline]
pub(crate) fn opt_fg_rt_superbatch() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    *STATE.get_or_init(|| {
        let master = pegasus_framegraph::framegraph_enabled();
        let raw = pegasus_core::env::var_os("PEGASUS_FG_RT_SUPERBATCH");
        let enabled = evaluate_fg_rt_superbatch(master, raw.as_deref());
        tracing::info!(
            flag = "PEGASUS_FG_RT_SUPERBATCH",
            enabled,
            master,
            description = "Phase 3D Omnissiah RT BLAS super-batcher (fuses consecutive BLAS builds on the same command list)",
            "pegasus-framegraph toggle"
        );
        enabled
    })
}

/// Distant non-opaque foliage BLAS refit stagger stride (`PEGASUS_RT_REFIT_STRIDE` or
/// `PEGASUS_OPT_RT_REFIT_STRIDE`). Default `1` keeps full-rate `1/1` foliage BVH refit for
/// console visual parity; opt-in `2..=4` updates distant foliage round-robin every Nth frame.
#[inline]
pub(crate) fn rt_refit_stride() -> u32 {
    static STRIDE: OnceLock<u32> = OnceLock::new();
    *STRIDE.get_or_init(|| {
        let non_empty =
            |v: ffi::OsString| v.to_str().is_none_or(|s| !s.trim().is_empty()).then_some(v);
        let (flag, raw) =
            match pegasus_core::env::var_os("PEGASUS_RT_REFIT_STRIDE").and_then(non_empty) {
                Some(v) => ("PEGASUS_RT_REFIT_STRIDE", Some(v)),
                None => match pegasus_core::env::var_os("PEGASUS_OPT_RT_REFIT_STRIDE")
                    .and_then(non_empty)
                {
                    Some(v) => ("PEGASUS_OPT_RT_REFIT_STRIDE", Some(v)),
                    None => ("PEGASUS_RT_REFIT_STRIDE", None),
                },
            };
        let stride = parse_rt_refit_stride(raw.as_deref());
        tracing::info!(flag, stride, "pegasus-gpu perf toggle");
        stride
    })
}

#[cfg(test)]
mod tests {
    use super::{FlagDefault, evaluate_env, parse_rt_refit_stride};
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

    #[test]
    fn rt_refit_stride_parses_and_clamps() {
        assert_eq!(parse_rt_refit_stride(None), 1);
        assert_eq!(parse_rt_refit_stride(Some(ffi::OsStr::new(""))), 1);
        assert_eq!(parse_rt_refit_stride(Some(ffi::OsStr::new("off"))), 1);
        assert_eq!(parse_rt_refit_stride(Some(ffi::OsStr::new("1"))), 1);
        assert_eq!(parse_rt_refit_stride(Some(ffi::OsStr::new("0"))), 1);
        assert_eq!(parse_rt_refit_stride(Some(ffi::OsStr::new("3"))), 3);
        assert_eq!(parse_rt_refit_stride(Some(ffi::OsStr::new("4"))), 4);
        assert_eq!(parse_rt_refit_stride(Some(ffi::OsStr::new("99"))), 4);
        assert_eq!(parse_rt_refit_stride(Some(ffi::OsStr::new("bad"))), 1);
    }

    #[test]
    fn indirect_coalesce_defaults_off_unless_explicitly_enabled() {
        if pegasus_core::env::var_os("PEGASUS_OPT_INDIRECT_COALESCE").is_none() {
            assert!(
                !super::opt_indirect_coalesce(),
                "PEGASUS_OPT_INDIRECT_COALESCE must default off to avoid zero-saving per-draw atomic overhead"
            );
        }
    }

    #[test]
    fn rr_bypass_denoise_defaults_off_to_preserve_sparse_shadow_tiles() {
        if pegasus_core::env::var_os("PEGASUS_OPT_RR_BYPASS_DENOISE").is_none() {
            assert!(
                !super::opt_rr_bypass_denoise(),
                "PEGASUS_OPT_RR_BYPASS_DENOISE must default off so CS_DenoiseShadowMaskPoissonDisc reconstructs sparse 8x8 local RT shadow tiles"
            );
        }
    }

    #[test]
    fn fg_rt_superbatch_defaults_on_and_respects_framegraph_master_kill_switch() {
        assert!(super::evaluate_fg_rt_superbatch(true, None));
        assert!(super::evaluate_fg_rt_superbatch(
            true,
            Some(ffi::OsStr::new("1"))
        ));
        assert!(!super::evaluate_fg_rt_superbatch(
            true,
            Some(ffi::OsStr::new("0"))
        ));
        assert!(!super::evaluate_fg_rt_superbatch(
            true,
            Some(ffi::OsStr::new("off"))
        ));
        // Master PEGASUS_FRAMEGRAPH=0 force-disables even if sub-toggle is explicitly 1.
        assert!(!super::evaluate_fg_rt_superbatch(false, None));
        assert!(!super::evaluate_fg_rt_superbatch(
            false,
            Some(ffi::OsStr::new("1"))
        ));
    }

    #[test]
    fn fg_rt_plugins_default_off_and_respect_framegraph_master_kill_switch() {
        assert!(!super::evaluate_fg_rt_plugin(true, None));
        assert!(!super::evaluate_fg_rt_plugin(
            true,
            Some(ffi::OsStr::new("0"))
        ));
        assert!(!super::evaluate_fg_rt_plugin(
            true,
            Some(ffi::OsStr::new("off"))
        ));
        assert!(super::evaluate_fg_rt_plugin(
            true,
            Some(ffi::OsStr::new("1"))
        ));
        assert!(super::evaluate_fg_rt_plugin(
            true,
            Some(ffi::OsStr::new("on"))
        ));
        assert!(!super::evaluate_fg_rt_plugin(
            false,
            Some(ffi::OsStr::new("1"))
        ));
    }

    #[test]
    fn early_kick_defaults_off_and_pass22_winners_default_on() {
        assert!(!evaluate_env(None, FlagDefault::OffByDefault));
        assert!(evaluate_env(
            Some(ffi::OsStr::new("1")),
            FlagDefault::OffByDefault
        ));
        assert!(!evaluate_env(
            Some(ffi::OsStr::new("0")),
            FlagDefault::OffByDefault
        ));
        assert!(!evaluate_env(
            Some(ffi::OsStr::new("off")),
            FlagDefault::OffByDefault
        ));
        if pegasus_core::env::var_os("PEGASUS_EARLY_KICK").is_none() {
            assert!(!super::opt_early_kick());
        }
        if pegasus_core::env::var_os("PEGASUS_FAST_INDIRECT").is_none() {
            assert!(super::opt_fast_indirect());
        }
        if pegasus_core::env::var_os("PEGASUS_PRUNE_REDUNDANT_BARRIERS").is_none() {
            assert!(super::opt_prune_redundant_barriers());
        }
        if pegasus_core::env::var_os("PEGASUS_CLWB_LEDGER").is_none() {
            assert!(super::opt_clwb_ledger());
        }
        if pegasus_core::env::var_os("PEGASUS_CLWB_VERIFY").is_none() {
            assert!(!super::opt_clwb_verify());
        }
        if pegasus_core::env::var_os("PEGASUS_DIRECT_TEX_HANDLES").is_none() {
            assert!(super::opt_direct_tex_handles());
        }
    }
}
