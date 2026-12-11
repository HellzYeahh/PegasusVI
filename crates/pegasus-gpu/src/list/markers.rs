//! PIX events and markers the title records into its lists.
//!
//! With forwarding on (`crate::pix::forward_enabled`) they go on to the
//! host list. The events open on a title list are remembered, so that the
//! host list that goes on after a cut (`split`) opens them again and the
//! capture keeps its nesting. Past `MAX_LIST_EVENT_DEPTH` open events, the
//! extra begins are only counted, and the ends that follow use up that
//! count before they close a real event.

use std::ffi::c_void;

use crate::host::HostList;
use crate::object::This;
use crate::pix::EventKind::{self, BeginEvent, EndEvent, SetMarker};
use crate::pix::{self, DecodedMarker};

use super::{TitleList, unpoisoned};

/// Where the log says the markers come from.
const SOURCE: &str = "list";

/// The PIX events open on a title list.
#[derive(Default)]
pub(super) struct Scopes {
    /// Their names, outermost first.
    pub(super) open: Vec<String>,
    /// Begins past the depth limit not yet ended.
    pub(super) beyond: u32,
}

impl Scopes {
    pub(super) fn clear(&mut self) {
        self.open.clear();
        self.beyond = 0;
    }
}

/// Opens on `next` the events open on title list `list` (with
/// `pix_forward`), for the host list that goes on after a cut.
pub(super) fn reopen(list: &TitleList, next: &HostList, pix_forward: bool) {
    if !pix_forward {
        return;
    }
    let scopes = unpoisoned(list.scopes.lock());
    for name in &scopes.open {
        next.pix_begin_event(name);
    }
}

fn apply(this: This, marker: DecodedMarker) {
    apply_with(this, marker, pix::forward_enabled());
}

/// Logs `marker` and, with `pix_forward`, records it into the host list
/// of `this`.
pub(super) fn apply_with(this: This, marker: DecodedMarker, pix_forward: bool) {
    pix::log_marker(SOURCE, &marker);
    if this.is_null() || !pix_forward {
        return;
    }
    // SAFETY: a live list of ours.
    let list = unsafe { TitleList::at(this) };
    let Some(recording) = list.host.as_ref() else {
        return;
    };
    let DecodedMarker { kind, name, .. } = marker;
    match kind {
        SetMarker => recording.pix_set_marker(&name),
        BeginEvent => {
            let mut scopes = unpoisoned(list.scopes.lock());
            if scopes.open.len() < pix::MAX_LIST_EVENT_DEPTH {
                recording.pix_begin_event(&name);
                scopes.open.push(name);
            } else {
                scopes.beyond = scopes.beyond.saturating_add(1);
            }
        }
        EndEvent => {
            let mut scopes = unpoisoned(list.scopes.lock());
            if scopes.beyond > 0 {
                scopes.beyond -= 1;
            } else if scopes.open.pop().is_some() {
                recording.end_pix_event();
            }
        }
    }
}

/// A marker or event begin whose text the title passes as
/// `(metadata, bytes, size)`.
fn passed_marker(this: This, kind: EventKind, meta: u32, bytes: *const c_void, size: u32) {
    // SAFETY: the title passes `size` readable bytes there (or none) while
    // it records.
    if let Some(marker) = unsafe { pix::decode_marker_ptr(kind, meta, bytes, size) } {
        apply(this, marker);
    }
}

/// `SetMarker(metadata, data, size)`.
pub(super) extern "system" fn set_marker(this: This, meta: u32, bytes: *const c_void, size: u32) {
    passed_marker(this, SetMarker, meta, bytes, size);
}

/// `BeginEvent(metadata, data, size)`.
pub(super) extern "system" fn begin_event(this: This, meta: u32, bytes: *const c_void, size: u32) {
    passed_marker(this, BeginEvent, meta, bytes, size);
}

pub(super) extern "system" fn end_event(this: This) {
    if pix::enabled() {
        apply(this, DecodedMarker::closing());
    }
}

/// Newer lists' `InsertGpuMarker(opcode, data, size)`.
pub(super) extern "system" fn insert_gpu_marker(
    this: This,
    code: u8,
    bytes: *const c_void,
    size: u32,
) {
    // SAFETY: as for `passed_marker`.
    if let Some(marker) = unsafe { pix::decode_gpu_marker_ptr(code, bytes, size) } {
        apply(this, marker);
    }
}

/// Newer lists' `InsertTimingMarker(opcode)`: logged, nothing more.
pub(super) extern "system" fn insert_timing_marker(_this: This, code: u8) {
    if pix::enabled() {
        pix::log_timing_marker(SOURCE, code);
    }
}

#[cfg(test)]
mod tests {
    use super::super::split::{cut_using, write_ends_part};
    use super::super::{TitleList, ValueWait, close, copies, draws, list_methods, test_list};
    use super::*;
    use crate::host::pix_test_support::{FakePixCall as Op, mock_host_list};
    use crate::object::S_OK;
    use crate::pix::{MAX_LIST_EVENT_DEPTH as MOST, MarkerColor};
    use crate::queue::Written;

    /// A marker of `kind` called `name`, with no colour and no time.
    fn titled(kind: EventKind, name: &str) -> DecodedMarker {
        let mut made = DecodedMarker::closing();
        made.kind = kind;
        made.name = name.to_owned();
        made.color = MarkerColor::None;
        made.timestamp = 0;
        made
    }

    fn opened(name: &str) -> Op {
        Op::Begin(name.to_owned())
    }

    fn this_of(list: &mut TitleList) -> This {
        std::ptr::from_mut(list).cast()
    }

    fn depth(list: &TitleList) -> usize {
        list.host.as_ref().unwrap().open_pix_events() as usize
    }

    fn closes(this: This) {
        let result = close(this);
        assert_eq!(result, S_OK);
    }

    #[test]
    fn marker_slots_in_both_layouts() {
        let older: [(usize, *const (), &str); 5] = [
            (56, set_marker as *const (), "SetMarker"),
            (57, begin_event as *const (), "BeginEvent"),
            (58, end_event as *const (), "EndEvent"),
            (59, draws::execute_indirect as *const (), "ExecuteIndirect"),
            (60, copies::copy_memory as *const (), "CopyMemoryToMemoryX"),
        ];
        let table = list_methods(false);
        for (slot, method, what) in older {
            assert_eq!(table[slot], method, "older list, slot {slot}: {what}");
        }
        let newer: [(usize, *const (), &str); 10] = [
            (56, set_marker as *const (), "SetMarker"),
            (57, begin_event as *const (), "BeginEvent"),
            (58, end_event as *const (), "EndEvent"),
            (59, insert_gpu_marker as *const (), "InsertGpuMarker"),
            (60, insert_timing_marker as *const (), "InsertTimingMarker"),
            (61, draws::execute_indirect as *const (), "ExecuteIndirect"),
            (62, copies::copy_memory as *const (), "CopyMemoryToMemoryX"),
            (142, draws::quad_mask as *const (), "the quad sample mask"),
            (
                146,
                copies::barrier_groups as *const (),
                "enhanced barriers",
            ),
            (148, draws::allocate_upload as *const (), "upload memory"),
        ];
        let table = list_methods(true);
        for (slot, method, what) in newer {
            assert_eq!(table[slot], method, "newer list, slot {slot}: {what}");
        }
    }

    #[test]
    fn open_events_go_on_in_the_parts_after_a_cut_and_a_write() {
        let (first, first_ops) = mock_host_list();
        let mut list = test_list(0, Some(first));
        let this = this_of(&mut list);

        apply_with(this, titled(EventKind::BeginEvent, "Frame"), true);
        apply_with(this, titled(EventKind::BeginEvent, "Shadows"), true);
        apply_with(this, titled(EventKind::SetMarker, "Cascade0"), true);

        // Work in the first part, so that the wait cuts the list rather than
        // joining the waits in front of it.
        let mut word = 0u64;
        let at = (&raw mut word) as u64;
        let recording = list.host.as_ref().unwrap();
        recording.defer_write(at as *mut u8, Written::Value(1), 4);

        let (second, second_ops) = mock_host_list();
        let no_wait = ValueWait::pinned(0, 0, 0, None);
        cut_using(this, no_wait, true, |_| Some(second));

        // The first part closed its two events before it closed; the second
        // opened both again, outermost first.
        first_ops.assert_clean();
        assert_eq!(
            *first_ops.ops.lock().unwrap(),
            [
                opened("Frame"),
                opened("Shadows"),
                Op::Marker("Cascade0".to_owned()),
                Op::End,
                Op::End,
                Op::Close,
            ]
        );
        assert_eq!(depth(&list), 2);
        second_ops.assert_clean();
        assert_eq!(
            *second_ops.ops.lock().unwrap(),
            [opened("Frame"), opened("Shadows")]
        );

        // "Shadows" ends and "Lighting" begins in the second part, which a
        // write a queue may wait for then ends.
        apply_with(this, DecodedMarker::closing(), true);
        apply_with(this, titled(EventKind::BeginEvent, "Lighting"), true);
        let (third, third_ops) = mock_host_list();
        write_ends_part(this, at, Written::Value(2), 4, true, |_| Some(third));

        second_ops.assert_clean();
        assert_eq!(
            *second_ops.ops.lock().unwrap(),
            [
                opened("Frame"),
                opened("Shadows"),
                Op::End,
                opened("Lighting"),
                Op::End,
                Op::End,
                Op::Close,
            ]
        );
        assert_eq!(depth(&list), 2);
        third_ops.assert_clean();
        assert_eq!(
            *third_ops.ops.lock().unwrap(),
            [opened("Frame"), opened("Lighting")]
        );

        // The title's close ends the two still open in the third part.
        closes(this);
        assert_eq!(depth(&list), 0);
        third_ops.assert_clean();
        assert_eq!(
            *third_ops.ops.lock().unwrap(),
            [
                opened("Frame"),
                opened("Lighting"),
                Op::End,
                Op::End,
                Op::Close,
            ]
        );
    }

    #[test]
    fn events_past_the_depth_limit_are_counted_not_sent() {
        let (recording, journal) = mock_host_list();
        let mut list = test_list(0, Some(recording));
        let this = this_of(&mut list);
        let open_and_beyond = |list: &TitleList| {
            let scopes = list.scopes.lock().unwrap();
            (scopes.open.len(), scopes.beyond)
        };
        let sent = || journal.ops.lock().unwrap().len();
        let end = || apply_with(this, DecodedMarker::closing(), true);

        // An end with nothing open never reaches the host.
        end();
        assert_eq!(sent(), 0);

        for k in 0..MOST + 8 {
            let name = format!("s-{k}");
            apply_with(this, titled(EventKind::BeginEvent, &name), true);
        }
        assert_eq!(open_and_beyond(&list), (MOST, 8));
        assert_eq!(depth(&list), MOST);
        assert_eq!(sent(), MOST);

        // The first eight ends use up the eight begins past the limit; no
        // end reaches the host.
        (0..8).for_each(|_| end());
        assert_eq!(open_and_beyond(&list), (MOST, 0));
        assert_eq!(depth(&list), MOST);
        assert_eq!(sent(), MOST);

        // The next closes one real event.
        end();
        assert_eq!(open_and_beyond(&list).0, MOST - 1);
        assert_eq!(depth(&list), MOST - 1);
        assert_eq!(journal.ops.lock().unwrap().last(), Some(&Op::End));

        // One more begin reaches the limit, two more go past it, and two
        // ends use those two up.
        for k in 0..3 {
            let name = format!("reopen-{k}");
            apply_with(this, titled(EventKind::BeginEvent, &name), true);
        }
        assert_eq!(open_and_beyond(&list), (MOST, 2));
        assert_eq!(depth(&list), MOST);
        (0..2).for_each(|_| end());
        assert_eq!(open_and_beyond(&list), (MOST, 0));
        assert_eq!(depth(&list), MOST);

        closes(this);
        assert_eq!(depth(&list), 0);
        journal.assert_clean();
        let ops = journal.ops.lock().unwrap();
        let opened = ops.iter().filter(|op| matches!(op, Op::Begin(_))).count();
        let ended = ops.iter().filter(|op| **op == Op::End).count();
        assert_eq!(opened, MOST + 1);
        assert_eq!(opened, ended);
    }
}
