//! What the host puts on its queues for tools rather than for the card:
//! PIX markers and event scopes that title queues ask for, and the queues'
//! clocks.
//!
//! Several title queues of one kind share a host queue, so each host queue
//! keeps a stack of the scopes open on it with the title queue that opened
//! each (`crate::pix::QueueEventStack`): closing or dropping one owner's
//! scopes closes the scopes above them and opens the other owners' again.
//! The stack decides; this file only emits what it asks for. Before
//! anything is put on a queue, the submission thread's queued work goes
//! to the card, so that the mark lands after it.

use windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue;

use super::Host;
use crate::pix::{BeginOutcome, META_UTF16 as UTF16_TEXT, QueueEventStack, with_utf16_nul};

/// Hands `name` to a queue's PIX call as that call takes it: the metadata kind, the text in UTF-16
/// with its terminator, and the text's size in bytes. The runtime copies the text during the call.
fn as_pix_text(name: &str, call: impl FnOnce(u32, *const std::ffi::c_void, u32)) {
    with_utf16_nul(name, |text| {
        call(UTF16_TEXT, text.as_ptr().cast(), size_of_val(text) as u32)
    });
}

/// Opens a scope called `name` on `queue`.
fn open_scope(queue: &ID3D12CommandQueue, name: &str) {
    // SAFETY: a live queue of ours; the text lives through the call.
    as_pix_text(name, |kind, text, bytes| unsafe {
        queue.BeginEvent(kind, Some(text), bytes)
    });
}

/// Closes the newest scope open on `queue`.
fn close_scope(queue: &ID3D12CommandQueue) {
    // SAFETY: a live queue of ours, with a scope open (the stack only asks
    // for a close it has an open scope for).
    unsafe { queue.EndEvent() };
}

impl Host {
    /// Host queue `index`'s clock: what it reads now, on the clock its lists' timestamps are taken
    /// from, and its ticks a second. `None` where either query fails.
    pub(crate) fn queue_clock(&self, index: usize) -> Option<(u64, u64)> {
        let target = &self.queues[index];
        let (mut card_ticks, mut cpu_ticks) = (0u64, 0u64);
        // SAFETY: plain queries of a live queue of ours.
        unsafe {
            target
                .GetClockCalibration(&mut card_ticks, &mut cpu_ticks)
                .ok()?;
            let rate = target.GetTimestampFrequency().ok()?;
            Some((card_ticks, rate))
        }
    }

    /// Runs `emit` on the host queue title queues of `title_kind` run on, with that queue's scope
    /// stack locked, once the submission thread's queued work has gone to the card.
    fn on_marked_queue<R>(
        &self,
        title_kind: u32,
        emit: impl FnOnce(&ID3D12CommandQueue, &mut QueueEventStack) -> R,
    ) -> R {
        crate::pegasus_submit::drain();
        let index = crate::queues::for_kind(title_kind);
        let target = &self.queues[index];
        let mut scopes = self.pix_queue_events[index]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        emit(target, &mut scopes)
    }

    /// A PIX marker called `label_text` on the host queue for `title_kind`; the scope stack stays
    /// locked meanwhile, so no scope opens or closes around it.
    pub(crate) fn queue_pix_set_marker(&self, title_kind: u32, label_text: &str) {
        self.on_marked_queue(title_kind, |target, _| {
            // SAFETY: a live queue of ours; the text lives through the call.
            as_pix_text(label_text, |meta, text, bytes| unsafe {
                target.SetMarker(meta, Some(text), bytes)
            });
        });
    }

    /// Opens a PIX scope called `label_text` for title queue `title_queue` on the host queue for
    /// `title_kind`, as the stack decides: opened, counted past the stack's depth limit without
    /// being opened, or neither.
    pub(crate) fn begin_queue_pix_event(
        &self,
        title_kind: u32,
        title_queue: u64,
        label_text: &str,
    ) -> BeginOutcome {
        self.on_marked_queue(title_kind, |target, scopes| {
            scopes.open_scope(title_queue, label_text, |label| open_scope(target, label))
        })
    }

    /// Closes `title_queue`'s newest scope on the host queue for `title_kind`; an uncounted begin
    /// past the depth limit is ended first.
    pub(crate) fn queue_pix_end_event(&self, title_kind: u32, title_queue: u64) {
        self.on_marked_queue(title_kind, |target, scopes| {
            scopes.close_scope(
                title_queue,
                |label| open_scope(target, label),
                || close_scope(target),
            );
        });
    }

    /// For a title queue `title_queue` that is gone: its scopes on the host queue for `title_kind`
    /// close and its overflow count is forgotten; other owners' scopes stay open.
    pub(crate) fn queue_pix_drop_owner(&self, title_kind: u32, title_queue: u64) {
        self.on_marked_queue(title_kind, |target, scopes| {
            scopes.forget_owner(
                title_queue,
                |label| open_scope(target, label),
                || close_scope(target),
            );
        });
    }
}
