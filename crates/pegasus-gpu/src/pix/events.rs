//! PegasusVI multiplexed host-queue PIX scope stack.
//!
//! Several guest queues can share a single host `ID3D12CommandQueue`. This
//! tracker maintains ordered open scopes tagged by guest queue owner ID,
//! unwinding and re-opening interleaved scopes when an inner owner closes or
//! drops, and absorbing excess depth per owner up to bounded table limits.

use std::collections::HashMap;

/// Maximum open PIX scopes tracked per host command queue.
pub(crate) const QUEUE_SCOPE_LIMIT: usize = 1024;

/// Maximum distinct guest queue owners held in the overflow counter table.
const MAX_OVERFLOW_OWNERS: usize = QUEUE_SCOPE_LIMIT;

/// Classification returned when pushing a scope onto [`HostQueueScopeStack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScopePushOutcome {
    Pushed = 0,
    Overflowed = 1,
    Dropped = 2,
}

impl ScopePushOutcome {
    /// Returns true if the tracker now holds state (scope or overflow depth) for this owner.
    #[inline]
    pub(crate) fn holds_state(self) -> bool {
        self != Self::Dropped
    }
}

struct ScopeEntry {
    owner_id: u64,
    scope_text: String,
}

/// Ordered stack of host-queue PIX scopes with bounded per-owner overflow absorption.
#[derive(Default)]
pub(crate) struct HostQueueScopeStack {
    frames: Vec<ScopeEntry>,
    overflow_by_owner: HashMap<u64, u32>,
}

impl HostQueueScopeStack {
    /// Opens a scope for `owner_id`, absorbing into overflow if at cap or already overflowing.
    pub(crate) fn open_scope(
        &mut self,
        owner_id: u64,
        title: &str,
        mut on_begin: impl FnMut(&str),
    ) -> ScopePushOutcome {
        if let Some(excess) = self.overflow_by_owner.get_mut(&owner_id) {
            *excess = excess.saturating_add(1);
            return ScopePushOutcome::Overflowed;
        }
        if self.frames.len() >= QUEUE_SCOPE_LIMIT {
            if self.overflow_by_owner.len() < MAX_OVERFLOW_OWNERS {
                self.overflow_by_owner.insert(owner_id, 1);
                return ScopePushOutcome::Overflowed;
            }
            return ScopePushOutcome::Dropped;
        }
        on_begin(title);
        self.frames.push(ScopeEntry {
            owner_id,
            scope_text: String::from(title),
        });
        ScopePushOutcome::Pushed
    }

    /// Closes the newest scope for `owner_id`, unwinding/re-opening interleaved scopes above it.
    pub(crate) fn close_scope(
        &mut self,
        owner_id: u64,
        mut on_begin: impl FnMut(&str),
        mut on_end: impl FnMut(),
    ) -> bool {
        if let Some(excess) = self.overflow_by_owner.get_mut(&owner_id) {
            if *excess > 1 {
                *excess -= 1;
            } else {
                self.overflow_by_owner.remove(&owner_id);
            }
            return true;
        }
        let Some(target_idx) = self.frames.iter().rposition(|f| f.owner_id == owner_id) else {
            return false;
        };
        if target_idx + 1 == self.frames.len() {
            on_end();
            self.frames.pop();
            return true;
        }
        let unwind_count = self.frames.len() - target_idx;
        for _ in 0..unwind_count {
            on_end();
        }
        let displaced: Vec<ScopeEntry> = self.frames.drain(target_idx + 1..).collect();
        self.frames.pop();
        for frame in displaced {
            on_begin(&frame.scope_text);
            self.frames.push(frame);
        }
        true
    }

    /// Removes all tracked scopes and overflow counters belonging to `owner_id`.
    pub(crate) fn forget_owner(
        &mut self,
        owner_id: u64,
        mut on_begin: impl FnMut(&str),
        mut on_end: impl FnMut(),
    ) -> usize {
        self.overflow_by_owner.remove(&owner_id);
        let Some(first_idx) = self.frames.iter().position(|f| f.owner_id == owner_id) else {
            return 0;
        };
        let suffix_len = self.frames.len() - first_idx;
        for _ in 0..suffix_len {
            on_end();
        }
        if self.frames[first_idx..]
            .iter()
            .all(|f| f.owner_id == owner_id)
        {
            self.frames.truncate(first_idx);
            return suffix_len;
        }
        let drained: Vec<ScopeEntry> = self.frames.drain(first_idx..).collect();
        let mut closed_cnt = 0usize;
        for frame in drained {
            if frame.owner_id == owner_id {
                closed_cnt += 1;
            } else {
                on_begin(&frame.scope_text);
                self.frames.push(frame);
            }
        }
        closed_cnt
    }

    #[cfg(test)]
    pub(crate) fn open_depth(&self) -> usize {
        self.frames.len()
    }

    #[cfg(test)]
    pub(crate) fn innermost(&self) -> Option<(u64, &str)> {
        self.frames
            .last()
            .map(|f| (f.owner_id, f.scope_text.as_str()))
    }

    #[cfg(test)]
    pub(crate) fn overflow_count(&self, owner_id: u64) -> u32 {
        self.overflow_by_owner.get(&owner_id).copied().unwrap_or(0)
    }

    #[cfg(test)]
    pub(crate) fn overflowing_owners(&self) -> usize {
        self.overflow_by_owner.len()
    }
}

#[cfg(test)]
mod tests {
    use super::{HostQueueScopeStack, MAX_OVERFLOW_OWNERS, QUEUE_SCOPE_LIMIT, ScopePushOutcome};
    use std::cell;

    #[test]
    fn interleaved_owners_unwind_and_reopen_in_order() {
        let mut tracker = HostQueueScopeStack::default();
        let trace: cell::RefCell<Vec<(&'static str, String)>> = cell::RefCell::new(Vec::new());
        let push_cb = |s: &str| trace.borrow_mut().push(("BEGIN", s.to_owned()));
        let pop_cb = || trace.borrow_mut().push(("END", String::new()));

        assert_eq!(
            tracker.open_scope(10, "PassA", push_cb),
            ScopePushOutcome::Pushed
        );
        assert_eq!(
            tracker.open_scope(20, "PassB", push_cb),
            ScopePushOutcome::Pushed
        );
        assert!(tracker.close_scope(10, push_cb, pop_cb));

        assert_eq!(
            *trace.borrow(),
            vec![
                ("BEGIN", "PassA".into()),
                ("BEGIN", "PassB".into()),
                ("END", String::new()),
                ("END", String::new()),
                ("BEGIN", "PassB".into()),
            ]
        );
        assert_eq!(tracker.open_depth(), 1);
        assert_eq!(tracker.innermost(), Some((20, "PassB")));

        trace.borrow_mut().clear();
        assert_eq!(
            tracker.open_scope(20, "PassC", push_cb),
            ScopePushOutcome::Pushed
        );
        assert_eq!(
            tracker.open_scope(10, "PassD", push_cb),
            ScopePushOutcome::Pushed
        );
        assert_eq!(tracker.forget_owner(20, push_cb, pop_cb), 2);
        // Owner 20 holds PassB and PassC under owner 10's PassD: all three close on the
        // host, then PassD alone is opened again.
        assert_eq!(
            *trace.borrow(),
            vec![
                ("BEGIN", "PassC".into()),
                ("BEGIN", "PassD".into()),
                ("END", String::new()),
                ("END", String::new()),
                ("END", String::new()),
                ("BEGIN", "PassD".into()),
            ]
        );
        assert_eq!(tracker.open_depth(), 1);
        assert_eq!(tracker.innermost(), Some((10, "PassD")));

        trace.borrow_mut().clear();
        assert!(!tracker.close_scope(999, push_cb, pop_cb));
        assert!(
            trace.borrow().is_empty(),
            "an unknown owner must not reach the host"
        );
        assert_eq!(tracker.forget_owner(10, push_cb, pop_cb), 1);
        assert_eq!(tracker.open_depth(), 0);
        assert_eq!(*trace.borrow(), vec![("END", String::new())]);
    }

    #[test]
    fn single_and_multi_owner_overflow_stay_bounded_and_balanced() {
        let mut tracker = HostQueueScopeStack::default();
        let begins = cell::Cell::new(0usize);
        let ends = cell::Cell::new(0usize);
        let on_b = |_: &str| begins.set(begins.get() + 1);
        let on_e = || ends.set(ends.get() + 1);

        for idx in 0..(QUEUE_SCOPE_LIMIT - 1) {
            assert_eq!(
                tracker.open_scope(1, &format!("s{idx}"), on_b),
                ScopePushOutcome::Pushed
            );
        }
        assert_eq!(
            tracker.open_scope(2, "outer2", on_b),
            ScopePushOutcome::Pushed
        );
        assert_eq!(tracker.open_depth(), QUEUE_SCOPE_LIMIT);

        // Owner 2 overflows at cap, then stays in overflow even if owner 1 pops a slot.
        assert_eq!(
            tracker.open_scope(2, "ov1", on_b),
            ScopePushOutcome::Overflowed
        );
        assert!(tracker.close_scope(1, on_b, on_e));
        assert_eq!(tracker.open_depth(), QUEUE_SCOPE_LIMIT - 1);
        assert_eq!(
            tracker.open_scope(2, "ov2", on_b),
            ScopePushOutcome::Overflowed
        );
        assert_eq!(tracker.overflow_count(2), 2);
        assert_eq!(tracker.innermost(), Some((2, "outer2")));

        assert!(tracker.close_scope(2, on_b, on_e));
        assert!(tracker.close_scope(2, on_b, on_e));
        assert_eq!(tracker.overflow_count(2), 0);
        assert_eq!(
            tracker.innermost(),
            Some((2, "outer2")),
            "overflow ends must not pop real scopes"
        );

        // Fill cap again and exhaust distinct overflow owners.
        assert_eq!(
            tracker.open_scope(1, "refill", on_b),
            ScopePushOutcome::Pushed
        );
        assert_eq!(tracker.open_depth(), QUEUE_SCOPE_LIMIT);
        for oid in 5_000..(5_000 + MAX_OVERFLOW_OWNERS as u64) {
            assert_eq!(
                tracker.open_scope(oid, "x", on_b),
                ScopePushOutcome::Overflowed
            );
        }
        assert_eq!(tracker.overflowing_owners(), MAX_OVERFLOW_OWNERS);

        let dropped = tracker.open_scope(77_777, "excess", on_b);
        assert_eq!(dropped, ScopePushOutcome::Dropped);
        assert!(!dropped.holds_state());
        assert_eq!(tracker.overflowing_owners(), MAX_OVERFLOW_OWNERS);
        assert!(!tracker.close_scope(77_777, on_b, on_e));

        // Dropping an overflowing owner frees a slot.
        assert_eq!(tracker.forget_owner(5_000, on_b, on_e), 0);
        assert_eq!(tracker.overflowing_owners(), MAX_OVERFLOW_OWNERS - 1);
        assert_eq!(
            tracker.open_scope(77_777, "fits", on_b),
            ScopePushOutcome::Overflowed
        );
        assert_eq!(tracker.overflowing_owners(), MAX_OVERFLOW_OWNERS);
        assert_eq!(tracker.forget_owner(77_777, on_b, on_e), 0);
        for oid in 5_001..(5_000 + MAX_OVERFLOW_OWNERS as u64) {
            assert_eq!(tracker.forget_owner(oid, on_b, on_e), 0);
        }
        assert_eq!(tracker.overflowing_owners(), 0);
        assert_eq!(tracker.forget_owner(2, on_b, on_e), 1);
        assert_eq!(tracker.forget_owner(1, on_b, on_e), QUEUE_SCOPE_LIMIT - 1);
        assert_eq!(tracker.open_depth(), 0);
        assert_eq!(begins.get(), ends.get());
    }

    #[test]
    fn one_owner_past_the_cap_counts_overflow_without_touching_real_scopes() {
        let mut tracker = HostQueueScopeStack::default();
        let host_begins = cell::Cell::new(0usize);
        let host_ends = cell::Cell::new(0usize);
        let on_b = |_: &str| host_begins.set(host_begins.get() + 1);
        let on_e = || host_ends.set(host_ends.get() + 1);
        // Checks the tracker and both host counters in one go.
        let expect = |t: &HostQueueScopeStack, depth, top: Option<&str>, excess, ends| {
            assert_eq!(t.open_depth(), depth);
            assert_eq!(t.innermost(), top.map(|name| (1, name)));
            assert_eq!(t.overflow_count(1), excess);
            assert_eq!(host_begins.get(), QUEUE_SCOPE_LIMIT);
            assert_eq!(host_ends.get(), ends);
        };

        for n in 0..QUEUE_SCOPE_LIMIT {
            assert_eq!(
                tracker.open_scope(1, &format!("scope-{n}"), on_b),
                ScopePushOutcome::Pushed
            );
        }
        expect(&tracker, QUEUE_SCOPE_LIMIT, Some("scope-1023"), 0, 0);

        // Two begins past the cap reach neither the host nor the tracked stack.
        assert_eq!(
            tracker.open_scope(1, "past-cap-a", on_b),
            ScopePushOutcome::Overflowed
        );
        assert_eq!(
            tracker.open_scope(1, "past-cap-b", on_b),
            ScopePushOutcome::Overflowed
        );
        expect(&tracker, QUEUE_SCOPE_LIMIT, Some("scope-1023"), 2, 0);
        assert_eq!(tracker.overflowing_owners(), 1);

        // Their ends are absorbed one by one, still without a host call.
        assert!(tracker.close_scope(1, on_b, on_e));
        expect(&tracker, QUEUE_SCOPE_LIMIT, Some("scope-1023"), 1, 0);
        assert_eq!(tracker.overflowing_owners(), 1);
        assert!(tracker.close_scope(1, on_b, on_e));
        expect(&tracker, QUEUE_SCOPE_LIMIT, Some("scope-1023"), 0, 0);
        assert_eq!(tracker.overflowing_owners(), 0);

        // Only now does an end close a real scope.
        assert!(tracker.close_scope(1, on_b, on_e));
        expect(&tracker, QUEUE_SCOPE_LIMIT - 1, Some("scope-1022"), 0, 1);

        for _ in 1..QUEUE_SCOPE_LIMIT {
            assert!(tracker.close_scope(1, on_b, on_e));
        }
        expect(&tracker, 0, None, 0, QUEUE_SCOPE_LIMIT);
        assert!(!tracker.close_scope(1, on_b, on_e));
        assert_eq!(host_ends.get(), QUEUE_SCOPE_LIMIT);
    }
}
