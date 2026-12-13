//! The feed itself: the card buffer, the copies waiting for the next
//! submission, and the upload memory they come from.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::few::{Few, outside};
use super::gate::Gate;
use super::tally::{Tally, faulted, spread, uploads_made};
use super::{BOUNDS, FED_COPY, FeedEvent, WAITING, on};
use crate::host::{Host, SendKind, UploadCopyRef};
use crate::shadow::Shadow;
use crate::staging::{ArenaAsk, MadeUpload, RawPiece, Staging};

/// One copy waiting to go to the card: `len` bytes at `offset` of its
/// upload memory, to byte `at` of the card buffer. The upload memory is
/// either a staging arena (`arena`, an index into the arenas handed out
/// with the copies) or a buffer made for this copy alone (`own_buffer`).
pub(crate) struct QueuedCopy {
    pub(crate) own_buffer: Option<ID3D12Resource>,
    pub(crate) offset: u64,
    pub(super) arena: Option<usize>,
    pub(crate) title_at: u64,
    pub(crate) bytes: u64,
    /// Staging cuts this copy is made of. Neighbouring cuts of one arena
    /// are sent as one copy, and staging is told about every cut.
    pub(super) pieces: u32,
}

impl QueuedCopy {
    /// The upload buffer the copy reads, among `arenas`.
    #[inline]
    pub(crate) fn source<'a>(&'a self, arenas: &'a [Option<ID3D12Resource>]) -> &'a ID3D12Resource {
        if let Some(own) = &self.own_buffer {
            return own;
        }
        let Some(index) = self.arena else {
            panic!("arena copy without index")
        };
        arenas[index].as_ref().expect("live staging arena")
    }

    /// Takes in the next staging cut when it continues this copy exactly:
    /// same arena, and both its upload bytes and its card bytes start where
    /// this copy's end. A buffer of its own never joins anything, since
    /// each is retired on its own.
    #[inline]
    pub(super) fn absorb(&mut self, arena: Option<usize>, offset: u64, at: u64, len: u64) -> bool {
        let Some(index) = arena else { return false };
        if self.arena != Some(index) || self.pieces == u32::MAX {
            return false;
        }
        let continues = self.offset.checked_add(self.bytes) == Some(offset)
            && self.title_at.checked_add(self.bytes) == Some(at);
        if !continues {
            return false;
        }
        match self.bytes.checked_add(len) {
            Some(longer) => {
                self.bytes = longer;
                self.pieces += 1;
                true
            }
            None => false,
        }
    }
}

/// The card buffer and the title range it mirrors.
pub(super) struct Fed {
    /// The heap's title buffer: title memory from `start` up to `end`.
    pub(super) start: usize,
    pub(super) end: usize,
    /// Its fed copy (`Shadow::fed`), which owns the card buffer.
    pub(super) shadow: Arc<Shadow>,
}

/// Title bytes to copy into upload memory once the feed's lock is let go:
/// `bytes` from title address `from` into `into`.
#[derive(Clone, Copy)]
pub(super) struct Fill {
    from: usize,
    into: *mut u8,
    bytes: usize,
    is_bar: bool,
}

/// Everything the feed holds, behind [`FEED`].
///
/// A copy is queued under the lock in the same section that reserves its
/// upload memory, so copies of the same bytes go to the card in the order
/// they were announced. Making new upload memory goes through the device,
/// and every submission takes this lock, so that is done with the lock let
/// go: the announcement gives the lock up, has the memory made, and starts
/// again from where it stopped, working its ranges out afresh.
pub(super) struct FeedState {
    pub(super) fed: Option<Fed>,
    pub(super) copies: Vec<QueuedCopy>,
    pub(super) staged: Staging,
    /// The ranges only the card writes, `[from, to)`, sorted and apart
    /// (`cards_own`).
    pub(super) card_only: Vec<(usize, usize)>,
    pub(super) tally: Tally,
    /// The check's state (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    pub(super) check: super::check::CheckState,
}

impl FeedState {
    pub(super) const fn new() -> FeedState {
        FeedState {
            fed: None,
            copies: Vec::new(),
            staged: Staging::new("upload memory of the fed graphics heap", uploads_made),
            card_only: Vec::new(),
            tally: Tally::zero(),
            #[cfg(feature = "diagnostics")]
            check: super::check::CheckState::new(),
        }
    }

    /// Adds a copy to the queue, or lengthens the last one when it simply
    /// continues it ([`QueuedCopy::absorb`]).
    pub(super) fn enqueue(
        &mut self,
        own_buffer: Option<ID3D12Resource>,
        offset: u64,
        arena_slot: Option<usize>,
        at: u64,
        len: u64,
    ) {
        if let Some(last) = self.copies.last_mut()
            && last.absorb(arena_slot, offset, at, len)
        {
            return;
        }
        let first = self.copies.is_empty();
        self.copies.push(QueuedCopy {
            own_buffer,
            offset,
            arena: arena_slot,
            title_at: at,
            bytes: len,
            pieces: 1,
        });
        if first {
            WAITING.store(true, Ordering::Release);
        }
    }

    /// Cuts upload memory for title bytes `[from, to)` of the heap that
    /// starts at `base`, and queues their copy. What comes back is the
    /// title-to-upload copy still to do, which the caller makes once the
    /// lock is let go. With the check, the bytes go through the model now
    /// and nothing is left to do.
    fn stage(
        &mut self,
        base: usize,
        from: usize,
        to: usize,
        made_ahead: &mut Option<MadeUpload>,
    ) -> Result<Option<Fill>, ArenaAsk> {
        let bytes = to - from;
        let RawPiece {
            own_buffer,
            offset,
            cpu_ptr: data,
            arena_index: arena,
            is_bar,
        } = self.staged.cut_raw_from(bytes as u64, made_ahead)?;
        let card_at = (from - base) as u64;
        #[cfg(feature = "diagnostics")]
        if let Some(model) = self.check.sent_bytes.as_mut() {
            // Title memory into the model, and the model's bytes into the
            // upload memory: write-combined memory is never read back.
            let mirror = &mut model[from - base..to - base];
            take(from, mirror.as_mut_ptr(), bytes);
            // SAFETY: `data` is `bytes` bytes of mapped upload memory, apart
            // from the model.
            unsafe { std::ptr::copy_nonoverlapping(mirror.as_ptr(), data, bytes) };
            if is_bar {
                crate::bar_memory::flush_wc();
            }
            self.enqueue(own_buffer, offset, arena, card_at, bytes as u64);
            return Ok(None);
        }
        self.enqueue(own_buffer, offset, arena, card_at, bytes as u64);
        Ok(Some(Fill {
            from,
            into: data,
            bytes,
            is_bar,
        }))
    }
}

pub(super) static FEED: Mutex<FeedState> = Mutex::new(FeedState::new());

/// Announcements write upload memory inside this gate; a submission shuts
/// it before taking the copies.
pub(super) static GATE: Gate = Gate::new();

pub(super) fn feed() -> MutexGuard<'static, FeedState> {
    FEED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Copies `bytes` bytes of title memory at `from` to `into`, upload memory
/// of ours. The heap's range was wholly shown by the runtime's views when
/// its card buffer was made and stays reserved for the run, so it is read
/// in place; should that fault anyway, the kernel reads it, and what even
/// the kernel cannot read becomes zeros.
pub(super) fn take(from: usize, into: *mut u8, bytes: usize) {
    let source = from as *const u8;
    if crate::safecopy::copy_known(source, into, bytes) {
        return;
    }
    faulted(1);
    // SAFETY: `into` is `bytes` bytes of mapped upload memory that only this
    // thread writes: its range was cut for this copy alone.
    let landing = unsafe { std::slice::from_raw_parts_mut(into, bytes) };
    if !crate::host::read_title(source, landing) {
        landing.fill(0);
    }
}

impl Fill {
    #[inline]
    fn carry_out(self) {
        if self.is_bar {
            if !crate::bar_memory::copy_title_to_bar(self.from as *const u8, self.into, self.bytes)
            {
                faulted(1);
            }
        } else {
            take(self.from, self.into, self.bytes);
        }
    }
}

/// Said once: a range found no upload memory and did not go up.
fn say_no_upload_memory() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            "the fed graphics heap: no upload memory; a range did not go up (said once)"
        );
    });
}

/// Sets the heap up as fed, under the feed's lock: the card buffer, the
/// copy, and then the range, so whoever sees the range sees the copy.
fn publish(state: &mut FeedState, start: usize, end: usize, copy: &Arc<Shadow>) {
    state.fed = Some(Fed {
        start,
        end,
        shadow: Arc::clone(copy),
    });
    let _ = FED_COPY.set(Arc::clone(copy));
    BOUNDS.publish(start as u64, end as u64);
}

/// The fed heap `copy` (`Shadow::fed`) has just been made: its whole title
/// range goes up and it is registered, under the feed's lock, so any
/// announcement lands either before this (and is carried by it) or after
/// (and is queued).
///
/// With a CPU-writable card buffer (ReBAR) the bytes are written straight
/// into it and later announcements are too (`crate::bar_memory`). Otherwise
/// the range goes through upload memory and the copy queue; that memory is
/// made with no lock held ([`FeedState`]), and if another fill won
/// meanwhile what was made is let go unlocked. False when no upload memory
/// could be had (the heap is then not fed) or another fill came first.
pub(crate) fn fill(copy: &Arc<Shadow>) -> bool {
    let (base, len) = copy.span();
    let (start, end) = (base as usize, (base + len) as usize);
    // The check compares against a model in PC memory, which the direct
    // path has no place for.
    #[cfg(feature = "diagnostics")]
    let direct_allowed = !super::checking_feed();
    #[cfg(not(feature = "diagnostics"))]
    let direct_allowed = true;
    if direct_allowed && let Some(bar) = copy.bar_write_ptr() {
        return fill_direct(copy, start, end, bar);
    }
    let mut made_ahead: Option<MadeUpload> = None;
    loop {
        let mut state = feed();
        if state.fed.is_some() {
            drop(state);
            drop(made_ahead);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if super::checking_feed() {
            state.check.sent_bytes = Some(vec![0; end - start]);
        }
        // The whole range at once, its bytes taken under the lock.
        let shortfall = match state.stage(start, start, end, &mut made_ahead) {
            Ok(pending) => {
                if let Some(job) = pending {
                    job.carry_out();
                }
                None
            }
            Err(need) => Some(need),
        };
        if let Some(need) = shortfall {
            #[cfg(feature = "diagnostics")]
            {
                state.check.sent_bytes = None;
            }
            drop(state);
            drop(made_ahead.take());
            let Some(fresh) = need.allocate() else {
                say_no_upload_memory();
                return false;
            };
            made_ahead = Some(fresh);
            continue;
        }
        #[cfg(feature = "diagnostics")]
        if super::checking_feed() {
            tracing::debug!(
                "fed heap check on (PEGASUS_HEAP_CHECK=1): title memory is compared with the uploaded copy \
                 at every flip, and at every list submission over the ranges that list's binds read"
            );
        }
        publish(&mut state, start, end, copy);
        drop(state);
        drop(made_ahead);
        tracing::info!(
            "graphics heap {start:#x}+{len:#x} is fed: a single video-memory buffer, updated from title \
             memory through the copy queue whenever the title announces a write (no comparison, no read \
             back, no page guards)"
        );
        return true;
    }
}

/// [`fill`] over a card buffer the CPU writes directly through `bar`: no
/// staging and no copy queue. The first write of the whole range and the
/// switch-over happen under the feed's lock.
fn fill_direct(copy: &Arc<Shadow>, start: usize, end: usize, bar: *mut u8) -> bool {
    let mut state = feed();
    if state.fed.is_some() {
        return false;
    }
    let faults = crate::bar_memory::write_initial_bar(start, end, bar);
    if faults > 0 {
        faulted(faults as u64);
    }
    let direct = crate::bar_memory::direct_feed();
    direct.set_cards_own(&state.card_only);
    direct.activate(start, end, bar);
    publish(&mut state, start, end, copy);
    drop(state);
    let len = end - start;
    tracing::info!(
        "graphics heap {start:#x}+{len:#x} is fed straight through ReBAR (GPU_UPLOAD memory written by \
         the CPU; no staging buffer, no copy queue)"
    );
    true
}

/// How one pass of an announcement under the feed's lock ended.
enum Pass {
    /// Before the card buffer was made: nothing to do.
    BeforeCard,
    /// Every piece queued.
    Done,
    /// The piece starting at the address given needs upload memory first.
    Short(ArenaAsk, usize),
}

/// One announcement working through the feed.
struct Announcement {
    end: usize,
    bytes: usize,
    kind: FeedEvent,
    /// Whether it is already counted among those refused in part.
    counted_refused: bool,
    /// Whether to time how long it holds the lock.
    timed: bool,
}

impl Announcement {
    /// Under the lock: the bytes from `resume` on are cut to the heap and
    /// around the card's own ranges, and each piece gets upload memory and
    /// its copy queued. The title-to-upload copies to do go into `fills`.
    fn pass(
        &mut self,
        state: &mut FeedState,
        resume: usize,
        made_ahead: &mut Option<MadeUpload>,
        fills: &mut Few<Fill, 4>,
    ) -> Pass {
        let clock = self.timed.then(std::time::Instant::now);
        let Some((base, limit)) = state.fed.as_ref().map(|fed| (fed.start, fed.end)) else {
            Tally::bump(&mut state.tally.dropped, 1, self.bytes as u64);
            return Pass::BeforeCard;
        };
        let from = resume.max(base);
        let to = self.end.min(limit);
        let mut short: Option<(ArenaAsk, usize)> = None;
        if from < to {
            let mut queued_bytes = 0;
            for (lo, hi) in outside(from, to, &state.card_only).into_values() {
                let fill = match state.stage(base, lo, hi, made_ahead) {
                    Ok(fill) => fill,
                    Err(need) => {
                        short = Some((need, lo));
                        break;
                    }
                };
                if let Some(job) = fill {
                    fills.add(job);
                }
                queued_bytes += hi - lo;
                state.tally.copied(self.kind, hi - lo);
                #[cfg(feature = "diagnostics")]
                state.check.announced(lo, hi, self.kind, base);
            }
            // Bytes of the stretch looked at that were not queued lie in the
            // card's own ranges.
            let looked_at = short.as_ref().map_or(to, |s| s.1) - from;
            if queued_bytes < looked_at {
                let times = u64::from(!self.counted_refused);
                self.counted_refused = true;
                Tally::bump(
                    &mut state.tally.refused,
                    times,
                    (looked_at - queued_bytes) as u64,
                );
            }
        }
        if let Some(t0) = clock {
            state.tally.held_us = state
                .tally
                .held_us
                .wrapping_add(t0.elapsed().as_micros() as u64);
        }
        match short {
            Some((need, lo)) => Pass::Short(need, lo),
            None => Pass::Done,
        }
    }
}

/// Title memory `[at, at + bytes)` is final now; `kind` says which of the
/// title's announcements said so. Called from any title thread.
///
/// On the direct path the bytes go straight into the card buffer. Otherwise
/// they are cut to the heap's range and their copy queued, with the bytes
/// as they are now, ahead of the next host submission; bytes in the card's
/// own ranges (`cards_own`) are refused and counted. Before the card buffer
/// exists they are dropped and counted: its first fill carries them.
///
/// Should a piece need upload memory not made yet, the feed's lock is let
/// go while it is made, and the announcement resumes from that piece with
/// the lock taken again and the card's own ranges as they are then. Each
/// piece's upload memory is reserved and its copy queued in one hold of the
/// lock, so of two copies of the same bytes the later holds later bytes.
/// True when a direct ReBAR BAR write for `kind` hands off data across CPU cores
/// or frames and therefore must drain the writing core's x86-64 WC fill buffers.
#[inline]
pub(super) const fn direct_bar_needs_wc_flush(kind: FeedEvent) -> bool {
    matches!(
        kind,
        FeedEvent::HeapWriteBack
            | FeedEvent::FrameFlip
            | FeedEvent::TransientGivenBack
            | FeedEvent::TransientKept
            | FeedEvent::TransientHeld
            | FeedEvent::MaterialConstants
            | FeedEvent::Records
            | FeedEvent::ViewInstances
    )
}

pub fn written(at: usize, bytes: usize, kind: FeedEvent) {
    if bytes == 0 || !on() {
        return;
    }
    let direct = crate::bar_memory::direct_feed();
    if direct.is_active() {
        let outcome = direct.write_range(at, bytes);
        // Drain this core's x86-64 write-combining fill buffers on every
        // cross-thread handoff into ReBAR BAR memory (`_mm_sfence()` only drains
        // the calling core's WC buffers, never the submitting thread's).
        if outcome.written_bytes > 0 && direct_bar_needs_wc_flush(kind) {
            crate::bar_memory::flush_wc();
        }
        if outcome.faulted > 0 {
            faulted(outcome.faulted as u64);
        }
        return;
    }
    let end = at.saturating_add(bytes);
    // Once the range is known, what lies wholly outside it costs no lock.
    if let Some((lo, hi)) = BOUNDS.get()
        && (at as u64 >= hi || end as u64 <= lo)
    {
        return;
    }
    let mut job = Announcement {
        end,
        bytes,
        kind,
        counted_refused: false,
        timed: tracing::enabled!(tracing::Level::DEBUG),
    };
    let mut resume = at;
    let mut made_ahead: Option<MadeUpload> = None;
    loop {
        let inside = GATE.enter();
        let mut fills: Few<Fill, 4> = Few::new();
        let mut state = feed();
        let pass = job.pass(&mut state, resume, &mut made_ahead, &mut fills);
        drop(state);
        if let Pass::BeforeCard = pass {
            drop(inside);
            drop(made_ahead);
            return;
        }
        // The title bytes go into the upload memory reserved for them with
        // the feed's lock let go, so announcing threads write in parallel;
        // being inside the gate keeps a submission from taking the copies
        // before the bytes are there.
        fills.into_values().for_each(Fill::carry_out);
        drop(inside);
        // Memory made for a piece that turned out otherwise goes unlocked.
        drop(made_ahead.take());
        let Pass::Short(need, from) = pass else {
            return;
        };
        let Some(fresh) = need.allocate() else {
            say_no_upload_memory();
            return;
        };
        made_ahead = Some(fresh);
        resume = from;
    }
}

/// What a submission takes: the copies, the arena buffers they read, and
/// the card buffer they write.
type Handover = (Vec<QueuedCopy>, Vec<Option<ID3D12Resource>>, ID3D12Resource);

/// Hands the queued copies over for host submission `submission`: the queue
/// is emptied, staging learns which submission took each cut, and the
/// copies come back with what they need. None when nothing is queued (or,
/// should it happen, no heap is fed).
fn hand_over(submission: u64) -> Option<Handover> {
    let _shut = GATE.shut();
    let mut state = feed();
    WAITING.store(false, Ordering::Release);
    if state.copies.is_empty() {
        return None;
    }
    let copies = std::mem::take(&mut state.copies);
    let arenas = state.staged.arena_buffers();
    for queued in &copies {
        state
            .staged
            .taken_n(queued.arena, queued.pieces, submission);
    }
    let card = state.fed.as_ref()?.shadow.buffer.clone();
    Some((copies, arenas, card))
}

/// The queued copies for submission `number`, for `Host::submit` to send
/// together with its other copies in one `copy_send`.
pub(crate) fn take_for_send(
    number: u64,
) -> Option<(Vec<QueuedCopy>, Vec<Option<ID3D12Resource>>, ID3D12Resource)> {
    let handover = hand_over(number)?;
    let timing = crate::cardzones::times();
    if timing {
        spread(&handover.0);
    }
    Some(handover)
}

/// Before host submission `submission`'s lists: every copy queued so far
/// goes to the copy queue (`Host::copy_send`) in the order queued, and
/// staging learns this submission took their pieces. The submission's own
/// queue waits for them where its lists are sent (`Host::behind_copies`).
pub(crate) fn send(host: &Host, submission: u64) {
    let Some((copies, arenas, card)) = take_for_send(submission) else {
        return;
    };
    // Both ends are borrowed, so building the list costs no COM reference
    // counting per copy.
    let batch: Vec<UploadCopyRef<'_>> = copies
        .iter()
        .map(|q| UploadCopyRef {
            class: SendKind::HeapFeed,
            dest: &card,
            source: q.source(&arenas),
            offset: q.offset,
            dest_at: q.title_at,
            bytes: q.bytes,
        })
        .collect();
    host.copy_send_refs(submission, &batch);
    drop(batch);
    // A buffer of its own lives until this submission has finished, since
    // its queue ran behind the copy; arena pieces are kept by their arena.
    for own in copies.into_iter().filter_map(|q| q.own_buffer) {
        crate::host::retire(own);
    }
}

/// Lets staging give back upload arenas idle since before fence
/// `completed` (`now_ms`: the time in milliseconds). Skipped when the feed
/// is busy.
pub(crate) fn trim_uploads(completed: u64, now_ms: u64) {
    let Ok(mut state) = FEED.try_lock() else {
        return;
    };
    let freed = state.staged.trim(completed, now_ms);
    drop(state);
    let count = freed.len();
    if count > 0 {
        tracing::debug!(
            arenas = count,
            "fed graphics heap: released idle upload arenas"
        );
    }
}

#[cfg(test)]
mod wc_flush_tests {
    use super::direct_bar_needs_wc_flush;
    use crate::heapfeed::FeedEvent;

    #[test]
    fn direct_bar_flushes_wc_on_all_cross_thread_title_handoffs() {
        for kind in [
            FeedEvent::HeapWriteBack,
            FeedEvent::FrameFlip,
            FeedEvent::TransientGivenBack,
            FeedEvent::TransientKept,
            FeedEvent::TransientHeld,
            FeedEvent::MaterialConstants,
            FeedEvent::Records,
            FeedEvent::ViewInstances,
        ] {
            assert!(
                direct_bar_needs_wc_flush(kind),
                "{kind:?} writes cross-thread GPU data and must drain WC fill buffers"
            );
        }
        assert!(!direct_bar_needs_wc_flush(FeedEvent::LayerWrite));
    }
}
