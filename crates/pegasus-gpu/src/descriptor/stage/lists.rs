//! The order of lists: live draw states hold back the reuse of anything
//! staged that ended after they became live.
//!
//! One mutex guards the serial counter, the set of live serials and the
//! queue of ended items. A state takes it once when it becomes live and once
//! when it stops being live; an ending takes it once. Items become free when
//! their stamp is below every live serial; they are dropped after the lock
//! is released.

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};

use super::bind::Kept;
use super::frames::SetParts;
use super::lock;
use super::report::{Tally, tally};

/// The queue length past which a warning is logged once: some state has
/// stayed live long enough to hold everything back.
const QUEUE_WARN: usize = 1 << 16;

pub(super) struct ListOrder {
    /// Last serial handed out; 0 before the first.
    pub(super) serial: u64,
    /// Serials of the states live now.
    pub(super) live: BTreeSet<u64>,
    /// Ended items with the serial current when they ended, oldest first.
    pub(super) ended: VecDeque<(u64, Retired)>,
}

pub(super) static ORDER: Mutex<ListOrder> = Mutex::new(ListOrder {
    serial: 0,
    live: BTreeSet::new(),
    ended: VecDeque::new(),
});

impl ListOrder {
    /// Removes and returns, front first, the queued items whose stamp is
    /// below the oldest live serial (everything when nothing is live).
    pub(super) fn due(&mut self) -> Vec<Retired> {
        // Nothing live means nothing can still name a queued item.
        let floor = self.live.first().copied().unwrap_or(u64::MAX);
        let held = self.ended.iter().position(|(stamp, _)| *stamp >= floor);
        let free = held.unwrap_or(self.ended.len());
        self.ended.drain(..free).map(|(_, item)| item).collect()
    }
}

/// Something that ended and waits for the lists that may still name it.
pub(super) enum Retired {
    /// A kept view: its slot and resource go when the last `Arc` drops.
    Kept(#[expect(dead_code)] Arc<Kept>),
    /// A per-frame set's slots, views and resources.
    Set(SetParts),
}
// SAFETY: D3D12 resources may be used from any thread.
unsafe impl Send for Retired {}

impl Drop for Retired {
    fn drop(&mut self) {
        if let Retired::Set(parts) = self {
            std::mem::take(parts).give_back();
        }
    }
}

/// Queues `item`, which no new look can find any more (the caller made sure
/// of that first). It is given back once no live list has a serial at or
/// below the stamp taken here, which may be at once. This is the only place
/// a kept view's last reference from the lookup structures is let go.
pub(super) fn retire(item: Retired) {
    retire_all(std::iter::once(item));
}

/// [`retire`] for several items under one acquisition of the lock.
pub(super) fn retire_all(items: impl IntoIterator<Item = Retired>) {
    let freed = {
        let mut order = lock(&ORDER);
        let cutoff = order.serial;
        for item in items {
            tally(match &item {
                Retired::Kept(_) => Tally::EndedViews,
                Retired::Set(_) => Tally::EndedSets,
            });
            order.ended.push_back((cutoff, item));
        }
        let freed = order.due();
        if order.ended.len() > QUEUE_WARN {
            warn_held_back(&order);
        }
        freed
    };
    drop(freed);
}

#[cold]
fn warn_held_back(order: &ListOrder) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    let behind = order.serial - order.live.first().copied().unwrap_or(order.serial);
    WARNED.call_once(|| {
        tracing::warn!(
            queued = order.ended.len(),
            lists = behind,
            "staged views: a list made live that many lists ago is still live; ended views and sets wait for it \
             and their slots are not reused"
        )
    });
}

/// A draw state's place in the order of lists: its serial while live, else
/// 0. It becomes live at its first bind through lists ([`ListLife::start`],
/// before any staged view is looked at) and stops when its submission ran or
/// it is reset or dropped ([`ListLife::finish`]). While live, every staged view
/// `take` or `find` gave it keeps its slot and contents.
#[derive(Default)]
pub(crate) struct ListLife(u64);

impl ListLife {
    /// Its serial, taking the next one now if it is not live.
    #[inline(always)]
    pub(crate) fn start(&mut self) -> u64 {
        if self.0 != 0 {
            return self.0;
        }
        let mut order = lock(&ORDER);
        let issued = order.serial + 1;
        order.serial = issued;
        order.live.insert(issued);
        self.0 = issued;
        issued
    }

    /// Its serial, or 0 when not live.
    #[inline(always)]
    pub(crate) fn number(&self) -> u64 {
        self.0
    }

    /// Stops being live; whatever only it held back is given back.
    pub(crate) fn finish(&mut self) {
        let mine = std::mem::take(&mut self.0);
        if mine == 0 {
            return;
        }
        let freed = {
            let mut order = lock(&ORDER);
            order.live.remove(&mine);
            order.due()
        };
        drop(freed);
    }
}

impl Drop for ListLife {
    fn drop(&mut self) {
        self.finish();
    }
}
