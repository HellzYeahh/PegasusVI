//! How many copies are alive and what they hold, by kind, for the memory
//! and reservation lines. A copy is counted when it is made (`make`,
//! `lookup`) and gives every count back when it is dropped, here.

use std::sync::atomic::{AtomicU64, Ordering};

use super::Shadow;
use super::card::{CARD_LEAST, MAPPED};
use super::facts::LINE;
#[cfg(feature = "diagnostics")]
use super::{LOOSE, buffers};
#[cfg(feature = "diagnostics")]
use std::sync::{Arc, PoisonError};

/// `N` counters at zero, for the statics of this module and its siblings.
pub(super) const fn zeroed<const N: usize>() -> [AtomicU64; N] {
    [const { AtomicU64::new(0) }; N]
}

/// The values of `slots`, each reset to zero.
pub(super) fn drain<const N: usize>(slots: &[AtomicU64; N]) -> [u64; N] {
    slots.each_ref().map(|slot| slot.swap(0, Ordering::Relaxed))
}

/// The values of `slots`, left as they are.
pub(super) fn read<const N: usize>(slots: &[AtomicU64; N]) -> [u64; N] {
    slots.each_ref().map(|slot| slot.load(Ordering::Relaxed))
}

/// Copies of small title buffers (below [`CARD_LEAST`], so kept in the PC's
/// memory) alive (0); then, since the frame line last took them, how many
/// copies were asked for (bound or refreshed) that have a card side (1) or
/// live in the PC's memory only (2).
pub(crate) static SMALL: [AtomicU64; 3] = zeroed();

/// Copies alive (0), including those only a list, a heap pass or a snapshot
/// still holds, and the title bytes they cover (1).
pub(crate) static LIVE: [AtomicU64; 2] = zeroed();

/// Among them, copies of memory the GPU owns ([`Shadow::owned`]): how many
/// (0), their buffers' bytes in the card's memory (1), and how many of them
/// are windows outside buffers (2).
pub(super) static OWNED_LIVE: [AtomicU64; 3] = zeroed();

/// Among those, copies of taken buffers of the write-combined heap: how
/// many (0) and their buffers' bytes in the card's memory (1).
pub(super) static TAKEN_LIVE: [AtomicU64; 2] = zeroed();

/// Copies of buffer objects of `crate::bufobj` ([`Shadow::uploaded_copy`]),
/// counted apart from [`OWNED_LIVE`]: how many (0) and their buffers' bytes
/// in the card's memory (1).
pub(super) static UPLOADED_LIVE: [AtomicU64; 2] = zeroed();

/// [`OWNED_LIVE`], for the reservations' lines.
#[cfg_attr(
    not(feature = "diagnostics"),
    allow(dead_code, reason = "read by diagnostics lines only")
)]
pub(crate) fn owned_copy_counts() -> [u64; 3] {
    read(&OWNED_LIVE)
}

/// [`TAKEN_LIVE`], for the write-combined heap's lines.
#[cfg_attr(
    not(feature = "diagnostics"),
    allow(dead_code, reason = "read by diagnostics lines only")
)]
pub(crate) fn taken_copy_totals() -> [u64; 2] {
    read(&TAKEN_LIVE)
}

/// [`UPLOADED_LIVE`], for the buffer objects' lines.
#[cfg_attr(
    not(feature = "diagnostics"),
    allow(dead_code, reason = "read by diagnostics lines only")
)]
pub(crate) fn object_copy_totals() -> [u64; 2] {
    read(&UPLOADED_LIVE)
}

/// For the alias pool's line (`crate::regions::log_pool`): every copy of
/// memory the GPU owns, other than taken buffers', the fed heap, pieces
/// buffers and buffer objects, that starts in `[first, past)`, once each, as
/// its title start, its length and whether it is a window. Reads only.
#[cfg(feature = "diagnostics")]
pub(crate) fn owned_in(first: u64, past: u64) -> Vec<(u64, u64, bool)> {
    let pooled = |copy: &Arc<Shadow>| {
        let plain_owned = copy.gpu_only && !copy.wc_taken && !copy.heap_fed && !copy.pieces_slots;
        (plain_owned && copy.buffer_object.is_none()).then(|| {
            (
                Arc::as_ptr(copy) as usize,
                (copy.start, copy.len, copy.window),
            )
        })
    };
    // The table first, its lock let go before the windows' is taken.
    let mut picked: Vec<_> = buffers()
        .copies_from(first, past)
        .filter_map(pooled)
        .collect();
    let loose = LOOSE.lock().unwrap_or_else(PoisonError::into_inner);
    picked.extend(
        loose
            .range((first, 0)..(past, 0))
            .filter_map(|(_, copy)| pooled(copy)),
    );
    drop(loose);
    let mut once = std::collections::HashSet::new();
    picked
        .into_iter()
        .filter(|(at, _)| once.insert(*at))
        .map(|(_, found)| found)
        .collect()
}

/// The counters a copy was booked under when it was made, beside the live
/// count and the mapped bytes every copy has.
enum Booked {
    /// A buffer object's copy ([`UPLOADED_LIVE`]).
    Object,
    /// Memory the GPU owns ([`OWNED_LIVE`], and [`TAKEN_LIVE`] if taken).
    Owned { window: bool, taken: bool },
    /// A small title buffer's copy in the PC's memory ([`SMALL`] 0).
    Small,
    /// Nothing more: the fed heap, big or mapped copies, windows.
    Nothing,
}

impl Shadow {
    fn booked(&self) -> Booked {
        if self.buffer_object.is_some() {
            return Booked::Object;
        }
        if self.heap_fed {
            return Booked::Nothing;
        }
        if self.gpu_only {
            return Booked::Owned {
                window: self.window,
                taken: self.wc_taken,
            };
        }
        let in_pc_only = self.card.is_none() && !self.window && !self.bar_mapped;
        match in_pc_only && self.len.next_multiple_of(LINE) < CARD_LEAST {
            true => Booked::Small,
            false => Booked::Nothing,
        }
    }
}

impl Drop for Shadow {
    fn drop(&mut self) {
        // A pieces buffer was never counted at all.
        if self.pieces_slots {
            return;
        }
        let give = |slot: &AtomicU64, by: u64| {
            slot.fetch_sub(by, Ordering::Relaxed);
        };
        give(&LIVE[0], 1);
        give(&LIVE[1], self.len);
        if self.bar_mapped {
            give(&MAPPED[0], self.len);
        }
        let lines = self.len.next_multiple_of(LINE);
        match self.booked() {
            Booked::Object => {
                give(&UPLOADED_LIVE[0], 1);
                give(&UPLOADED_LIVE[1], lines);
            }
            Booked::Owned { window, taken } => {
                give(&OWNED_LIVE[0], 1);
                give(&OWNED_LIVE[1], lines);
                window.then(|| give(&OWNED_LIVE[2], 1));
                taken.then(|| {
                    give(&TAKEN_LIVE[0], 1);
                    give(&TAKEN_LIVE[1], lines);
                });
            }
            Booked::Small => give(&SMALL[0], 1),
            Booked::Nothing => {}
        }
        if let Some(clwb) = &self.clwb {
            super::clwb::unregister_shadow(clwb);
        }
        if let Some(side) = &mut self.card {
            side.release_budget();
        }
    }
}
