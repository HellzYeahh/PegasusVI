//! The streaming budgets: what the launch asks for, or a share of a small card, in place of the
//! title's console-sized ones.
//!
//! The title sets its budgets as constants for the console it runs on
//! (`xmem_set_stream_budgets`: one for the pool and one per category); it never asks the
//! system. The card memory the layer spends on streamed textures and buffers follows what the
//! title streams, so a card with less memory than the console needs the title to stream less,
//! and the budgets are how the title is told: its fit lowers the level caps of a category's
//! lowest-priority owners while the category is over its budget, and a hand-out past the pool's
//! budget is refused. The category budgets are lowered with the pool's, in the same ratio, so
//! that the fit knows what to thin instead of loads simply being refused.

use super::{PAGE, title};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The title's streaming categories, each with a budget.
pub(super) const CATEGORIES: usize = 10;

/// Below this much dedicated memory a card gets a budget of its own when the launch named none.
const SMALL_CARD: u64 = 10 << 30;

/// Budgets are whole 64 KiB pages, as the title counts its use.
const WHOLE_PAGES: u64 = !(PAGE as u64 - 1);

/// The pool budget the launch asked for (`pegasus run --stream-budget`), in bytes; 0 for none.
static ASKED: AtomicU64 = AtomicU64::new(0);

pub(super) fn ask(bytes: u64) {
    ASKED.store(bytes, Relaxed);
}

/// The pool budget to give the title, or 0 to keep its own: the launch's where it named one;
/// otherwise, on a card with under 10 GiB of dedicated memory, a third of the smaller of that
/// memory and the process's current card budget.
pub(super) fn pool_budget_for(launch: u64, process_budget: u64, dedicated: u64) -> u64 {
    if launch > 0 {
        launch
    } else if dedicated == 0 || dedicated >= SMALL_CARD {
        0
    } else {
        (dedicated.min(process_budget) / 3) & WHOLE_PAGES
    }
}

/// Lowers the title's pool budget and its category budgets in the same ratio, if there is a
/// budget to give and it is under the title's own (never raises them).
///
/// Runs from [`super::open`]: the title's init calls the pager's init right after it has set
/// its budgets, has read the pool's only to pass it there, and hands nothing out before.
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
    // Before and after, per category. The title's init thread is inside the pager's init, and
    // nothing reads these before the first hand-out.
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
        "streamed memory: pool budget {} MB -> {} MB ({origin}); category budgets [{}] MB -> [{}] MB",
        title_pool >> 20,
        wanted >> 20,
        list(|entry| entry.0),
        list(|entry| entry.1)
    );
}
