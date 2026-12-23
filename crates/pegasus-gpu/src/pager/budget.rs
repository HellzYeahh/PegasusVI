//! The streaming budgets: bidirectional scaling across 8–32 GB GPUs and host RAM tiers.
//!
//! The title sets its budgets as constants for the console it runs on
//! (`xmem_set_stream_budgets`: one for the pool and one per category); it never asks the
//! system.
//! - On cards with `< 10 GiB` dedicated VRAM, the pool and category budgets are lowered
//!   proportionally so the title trims mip/LOD caps instead of failing allocations.
//! - On `12–16 GiB` cards, stock Series X pools are preserved (with DDR5 UMA reclamation
//!   relieving system RAM).
//! - On `>= 20 GiB` cards with High-VRAM Resident Mode active (`>= 24 GiB` system RAM and
//!   `PEGASUS_RESIDENT_UPLIFT` enabled), the pool and category budgets are scaled upward
//!   proportionally — bounded by VRAM headroom (`Budget - 2.5 GiB`), DDR5 safety caps, and
//!   the reserved streaming arena VA span (`arena * 7/8`) — so RAGE keeps hot world textures
//!   and geometry resident while driving instead of thrashing.

use super::{PAGE, title};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const GIB: u64 = 1 << 30;

/// The title's streaming categories, each with a budget.
pub(super) const CATEGORIES: usize = 10;

/// Below this much dedicated memory a card gets a reduced budget when the launch named none.
const SMALL_CARD: u64 = 10 * GIB;

/// Minimum installed system RAM required before scaling the virtual streaming pool upward.
const MIN_UPLIFT_RAM: u64 = 24 * GIB;

/// Minimum free Windows virtual commit headroom required at startup before uplifting RAGE's
/// streaming pool above console defaults (`12 GiB`), preventing commit exhaustion on machines
/// with small pagefiles or heavy background memory load.
const MIN_UPLIFT_COMMIT_SPARE: u64 = 12 * GIB;

/// Budgets are whole 64 KiB pages, as the title counts its use.
const WHOLE_PAGES: u64 = !(PAGE as u64 - 1);

/// The pool budget the launch asked for (`pegasus run --stream-budget`), in bytes; 0 for none.
static ASKED: AtomicU64 = AtomicU64::new(0);

pub(super) fn ask(bytes: u64) {
    ASKED.store(bytes, Relaxed);
}

/// The pool budget to give the title, or 0 to keep its own: the launch's where it named one;
/// otherwise, on a card with under 10 GiB of dedicated memory, half of the smaller of that
/// memory and the process's current card budget (keeps Series S near its native ~3.9 GiB pool
/// so streamed mips stay crisp while still downscaling Series X ~41% on 8 GiB cards).
pub(super) fn pool_budget_for(launch: u64, process_budget: u64, dedicated: u64) -> u64 {
    if launch > 0 {
        launch
    } else if dedicated == 0 || dedicated >= SMALL_CARD {
        0
    } else {
        (dedicated.min(process_budget) / 2) & WHOLE_PAGES
    }
}

/// Hardware and policy inputs for bidirectional streaming budget planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BudgetInputs {
    pub(super) launch: u64,
    pub(super) title_pool: u64,
    pub(super) dedicated_vram: u64,
    pub(super) vram_budget: u64,
    pub(super) total_phys_ram: u64,
    pub(super) commit_spare: Option<u64>,
    pub(super) arena_bytes: u64,
    pub(super) resident_requested: bool,
    pub(super) uplift_enabled: bool,
}

/// Planned pool budget change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BudgetPlan {
    /// Keep the title's console-sized pool unchanged.
    KeepTitle,
    /// Scale pool and categories downward or upward to `target` bytes (64 KiB aligned).
    Scale { target: u64, reason: &'static str },
}

/// Computes the bidirectional RAGE streaming pool target across all GPU and host RAM tiers.
pub(super) fn plan_budget(in_: BudgetInputs) -> BudgetPlan {
    if in_.title_pool == 0 {
        return BudgetPlan::KeepTitle;
    }
    let launch = in_.launch & WHOLE_PAGES;
    let arena_cap = if in_.arena_bytes > 0 {
        ((u128::from(in_.arena_bytes) * 7) / 8) as u64 & WHOLE_PAGES
    } else {
        WHOLE_PAGES
    };

    // Explicit CLI override: preserve downscale semantics; allow upscale only when bounded by VA.
    if launch > 0 {
        let clamped = launch.min(arena_cap) & WHOLE_PAGES;
        if clamped == 0 || clamped == in_.title_pool {
            return BudgetPlan::KeepTitle;
        }
        return BudgetPlan::Scale {
            target: clamped,
            reason: "--stream-budget",
        };
    }

    // Small VRAM tier (< 10 GiB): balanced downscale (`eff / 2`, ~3.6 GiB on 8 GiB WDDM
    // cards) so Series S keeps crisp streamed mips while Series X still scales down ~41%
    // and `low_vram` enforces real-time ceiling and WDDM shared-spill protection.
    if in_.dedicated_vram > 0 && in_.dedicated_vram < SMALL_CARD {
        let eff = if in_.vram_budget > 0 {
            in_.dedicated_vram.min(in_.vram_budget)
        } else {
            in_.dedicated_vram
        };
        let target = (eff / 2) & WHOLE_PAGES;
        if target > 0 && target < in_.title_pool {
            return BudgetPlan::Scale {
                target,
                reason: "auto downscale for <= 8 GiB VRAM",
            };
        }
        return BudgetPlan::KeepTitle;
    }

    // High-VRAM Resident Mode bidirectional uplift (>= 20 GiB VRAM & budget, >= 24 GiB RAM).
    let eff_budget = if in_.vram_budget > 0 {
        in_.vram_budget
    } else {
        in_.dedicated_vram
    };
    if in_.resident_requested
        && in_.uplift_enabled
        && crate::resident::hardware_eligible(in_.dedicated_vram, eff_budget)
        && in_.total_phys_ram >= MIN_UPLIFT_RAM
        && in_
            .commit_spare
            .is_none_or(|spare| spare >= MIN_UPLIFT_COMMIT_SPARE)
    {
        // Reserve room for render targets, RT structures, compacted BLAS vault, shadows, kept mips,
        // and Windows WDDM commit backing: scale virtual streaming pool to ~60% of the soft
        // Resident VRAM ceiling (Budget - 2.5 GiB), bounded conservatively by host RAM tier
        // (12 GiB on 32 GB RAM -> +50% over Series X while preserving >= 8 GiB commit headroom,
        // 18 GiB on 64+ GB RAM) and the reserved streaming arena VA span.
        let soft = crate::resident::soft_ceiling(eff_budget);
        let vram_target = ((u128::from(soft) * 60) / 100) as u64;
        let ram_cap = if in_.total_phys_ram >= 48 * GIB {
            18 * GIB
        } else if in_.total_phys_ram >= 30 * GIB {
            12 * GIB
        } else {
            10 * GIB
        };
        let target = vram_target
            .clamp(10 * GIB, 18 * GIB)
            .min(ram_cap)
            .min(arena_cap)
            & WHOLE_PAGES;
        if target > in_.title_pool {
            return BudgetPlan::Scale {
                target,
                reason: "Resident Mode 2.0 high-VRAM uplift",
            };
        }
    }

    // 12–16 GiB cards (or Resident Mode disabled): keep stock Series X streaming pools.
    BudgetPlan::KeepTitle
}

/// Scales the title's pool budget and all category budgets proportionally from `title_pool` to
/// `wanted`, rounding each entry down to 64 KiB pages.
fn write_scaled_budgets(
    addresses: &super::Title,
    title_pool: u64,
    wanted: u64,
    origin: &str,
    arena_bytes: u64,
) {
    let mut changed = [(0u64, 0u64); CATEGORIES];
    for (index, entry) in changed.iter_mut().enumerate() {
        let at = addresses.category_table + index * size_of::<u64>();
        let before = title::read(at);
        let scaled = u128::from(before) * u128::from(wanted) / u128::from(title_pool);
        let after = (scaled as u64) & WHOLE_PAGES;
        title::write(at, after);
        *entry = (before, after);
    }
    title::write(addresses.byte_budget, wanted);
    let list = |pick: fn(&(u64, u64)) -> u64| {
        let megabytes: Vec<String> = changed
            .iter()
            .map(|entry| format!("{:.1}", pick(entry) as f64 / (1u64 << 20) as f64))
            .collect();
        megabytes.join(", ")
    };
    tracing::info!(
        arena_mb = arena_bytes >> 20,
        "streamed memory: pool budget {} MB -> {} MB ({origin}); category budgets [{}] MB -> [{}] MB",
        title_pool >> 20,
        wanted >> 20,
        list(|entry| entry.0),
        list(|entry| entry.1)
    );
}

/// Legacy clamp-down-only entry point preserved for pinned tests (`entry_pins.rs`).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn lower() {
    let launch = ASKED.load(Relaxed) & WHOLE_PAGES;
    let origin = if launch == 0 {
        "auto for this card's memory"
    } else {
        "--stream-budget"
    };
    let dedicated = match crate::host::host() {
        Some(host) => host.card_memory_bytes(),
        None => 0,
    };
    let process = match crate::cardmem::figures() {
        Some(figures) => figures.budget_bytes,
        None => 0,
    };
    let wanted = pool_budget_for(launch, process, dedicated);
    if wanted < 1 {
        return;
    }
    let addresses = title::get();
    let title_pool = title::read(addresses.byte_budget);
    if title_pool == 0 || wanted >= title_pool {
        tracing::warn!(
            asked_mb = wanted >> 20,
            title_mb = title_pool >> 20,
            "streamed memory: the budget asked for ({origin}) is not under the title's own, which \
             is kept"
        );
        return;
    }
    write_scaled_budgets(addresses, title_pool, wanted, origin, 0);
}

/// Applies bidirectional RAGE streaming pool scaling at [`super::open`].
///
/// Queries live adapter VRAM, DXGI process VRAM budget, and installed physical RAM, scaling
/// down on `<= 8 GiB` cards, keeping stock Series X pools on `12–16 GiB` cards, and scaling
/// upward on `>= 20 GiB` cards when High-VRAM Resident Mode and `PEGASUS_RESIDENT_UPLIFT` are
/// active (safely bounded by `arena_bytes * 7 / 8` and DDR5 safety caps).
pub(super) fn apply_budget(arena_bytes: usize) {
    let launch = ASKED.load(Relaxed) & WHOLE_PAGES;
    let host_ref = crate::host::host();
    let dedicated_vram = host_ref.map_or(0, |h| h.card_memory_bytes());
    let vram_budget = crate::cardmem::figures()
        .map(|f| f.budget_bytes)
        .or_else(|| host_ref.and_then(|h| h.video_memory_groups().map(|[local, _]| local[0])))
        .unwrap_or(0);
    let total_phys_ram = crate::host::total_physical_ram().unwrap_or(0);
    let commit_spare = crate::host::commit_status().map(|c| c.spare);
    let addresses = title::get();
    let title_pool = title::read(addresses.byte_budget);

    let inputs = BudgetInputs {
        launch,
        title_pool,
        dedicated_vram,
        vram_budget,
        total_phys_ram,
        commit_spare,
        arena_bytes: arena_bytes as u64,
        resident_requested: crate::resident::is_requested(),
        uplift_enabled: crate::perf_flags::opt_resident_uplift(),
    };
    match plan_budget(inputs) {
        BudgetPlan::KeepTitle => {
            tracing::info!(
                title_pool_mb = title_pool >> 20,
                arena_mb = (arena_bytes as u64) >> 20,
                dedicated_mb = dedicated_vram >> 20,
                vram_budget_mb = vram_budget >> 20,
                phys_ram_mb = total_phys_ram >> 20,
                commit_spare_mb = commit_spare.map_or(0, |s| s >> 20),
                resident_requested = inputs.resident_requested,
                "streamed memory: keeping title pool budget"
            );
        }
        BudgetPlan::Scale { target, reason } => {
            write_scaled_budgets(addresses, title_pool, target, reason, arena_bytes as u64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_inputs(vram_gib: u64, ram_gib: u64, resident: bool) -> BudgetInputs {
        BudgetInputs {
            launch: 0,
            title_pool: 8 * GIB,
            dedicated_vram: vram_gib * GIB,
            vram_budget: vram_gib * GIB,
            total_phys_ram: ram_gib * GIB,
            commit_spare: Some(24 * GIB),
            arena_bytes: 24 * GIB,
            resident_requested: resident,
            uplift_enabled: true,
        }
    }

    #[test]
    fn bidirectional_budget_scales_across_all_vram_and_ram_tiers() {
        // 8 GiB VRAM -> balanced downscale (`eff / 2` = 4 GiB here; ~3.6 GiB on real 90% WDDM).
        match plan_budget(base_inputs(8, 16, false)) {
            BudgetPlan::Scale { target, .. } => {
                assert_eq!(target, (8 * GIB / 2) & WHOLE_PAGES);
                assert!(target < 8 * GIB);
            }
            other => panic!("expected downscale for 8 GiB card, got {other:?}"),
        }

        // Realistic 8 GiB WDDM (7,372 MiB budget): Series S (~3,977 MiB) trims gently to
        // ~3,686 MiB (preserving crisp streamed mips), Series X (~6,236 MiB) downscales -41%,
        // and 6 GiB cards scale cleanly down to ~2,764 MiB.
        const MIB: u64 = 1 << 20;
        let mut series_s_8g = base_inputs(8, 16, false);
        series_s_8g.title_pool = 3_977 * MIB;
        series_s_8g.vram_budget = 7_372 * MIB;
        assert_eq!(
            plan_budget(series_s_8g),
            BudgetPlan::Scale {
                target: (7_372 * MIB / 2) & WHOLE_PAGES,
                reason: "auto downscale for <= 8 GiB VRAM",
            }
        );
        let mut series_x_8g = series_s_8g;
        series_x_8g.title_pool = 6_236 * MIB;
        assert_eq!(
            plan_budget(series_x_8g),
            BudgetPlan::Scale {
                target: (7_372 * MIB / 2) & WHOLE_PAGES,
                reason: "auto downscale for <= 8 GiB VRAM",
            }
        );
        let mut card_6g = base_inputs(6, 16, false);
        card_6g.title_pool = 3_977 * MIB;
        card_6g.vram_budget = 5_529 * MIB;
        assert_eq!(
            plan_budget(card_6g),
            BudgetPlan::Scale {
                target: (5_529 * MIB / 2) & WHOLE_PAGES,
                reason: "auto downscale for <= 8 GiB VRAM",
            }
        );
        assert_eq!(
            pool_budget_for(0, 7_372 * MIB, 8 * GIB),
            (7_372 * MIB / 2) & WHOLE_PAGES
        );

        // 12 GiB & 16 GiB VRAM -> stock Series X pool kept even if Resident requested.
        assert_eq!(
            plan_budget(base_inputs(12, 32, true)),
            BudgetPlan::KeepTitle
        );
        assert_eq!(
            plan_budget(base_inputs(16, 32, true)),
            BudgetPlan::KeepTitle
        );

        // 24 GiB VRAM + 32 GiB RAM + Resident OFF -> stock Series X pool kept.
        assert_eq!(
            plan_budget(base_inputs(24, 32, false)),
            BudgetPlan::KeepTitle
        );

        // 24 GiB VRAM + 16 GiB RAM + Resident ON -> refused by RAM safety cap (< 24 GiB).
        assert_eq!(
            plan_budget(base_inputs(24, 16, true)),
            BudgetPlan::KeepTitle
        );

        // 24 GiB VRAM + 32 GiB RAM + Resident ON -> uplifted safely to 12 GiB (preserving commit).
        match plan_budget(base_inputs(24, 32, true)) {
            BudgetPlan::Scale { target, .. } => {
                assert_eq!(target, 12 * GIB);
            }
            other => panic!("expected 12 GiB uplift on 24 GiB card / 32 GiB RAM, got {other:?}"),
        }

        // 32 GiB VRAM + 32 GiB RAM + Resident ON -> capped safely at 12 GiB by 32 GiB DDR5/commit guard.
        match plan_budget(base_inputs(32, 32, true)) {
            BudgetPlan::Scale { target, .. } => {
                assert_eq!(target, 12 * GIB);
            }
            other => panic!("expected 12 GiB uplift on 32 GiB VRAM / 32 GiB RAM, got {other:?}"),
        }

        // 32 GiB VRAM + 64 GiB RAM + Resident ON -> scales further (~17.7 GiB, <= 18 GiB).
        match plan_budget(base_inputs(32, 64, true)) {
            BudgetPlan::Scale { target, .. } => {
                assert!(
                    target > 16 * GIB && target <= 18 * GIB,
                    "got {}",
                    target >> 20
                );
            }
            other => panic!("expected >16 GiB uplift on 32 GiB VRAM / 64 GiB RAM, got {other:?}"),
        }

        // Low Windows virtual commit spare (< 12 GiB) refuses Resident uplift cleanly.
        let mut tight_commit = base_inputs(32, 32, true);
        tight_commit.commit_spare = Some(8 * GIB);
        assert_eq!(plan_budget(tight_commit), BudgetPlan::KeepTitle);

        // Opt-out PEGASUS_RESIDENT_UPLIFT=0 disables uplift cleanly.
        let mut opt_out = base_inputs(32, 32, true);
        opt_out.uplift_enabled = false;
        assert_eq!(plan_budget(opt_out), BudgetPlan::KeepTitle);

        // Small arena VA span bounds uplift to arena * 7/8 so VA can never exhaust.
        let mut small_arena = base_inputs(32, 64, true);
        small_arena.arena_bytes = 12 * GIB;
        match plan_budget(small_arena) {
            BudgetPlan::Scale { target, .. } => {
                assert_eq!(target, ((12 * GIB * 7) / 8) & WHOLE_PAGES);
            }
            other => panic!("expected arena-clamped uplift, got {other:?}"),
        }
    }
}
