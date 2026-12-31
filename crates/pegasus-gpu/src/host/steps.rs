//! The CPU's side of a list's submission: the steps a recording queued
//! (copies of title memory, fills of upload memory, refreshes of host
//! copies, work of ours), what the list keeps alive until it is reset, and
//! the batch that gathers a submission's refreshes so each host copy is
//! brought up to date once, and wide submissions on several threads.
//!
//! Steps run in the order they were recorded, with the list's step lock
//! held for the whole run. A step that writes title memory first flushes
//! the refreshes gathered so far; a step the submission's plan moved to the
//! card (`plan_card_side`) is handed over there instead.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use pegasus_tracy::Zone;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{
    ALIVE, CARD_COPIES, CARD_ORDER, CARD_PLAN, CardCopy, ClearKeepingRoom, DIRTY_CARD_FILLS,
    FILL_LATE, FastMap, FastSet, HostList, PREPARING, Planned, StepSource, copy_mapped,
};
#[cfg(feature = "diagnostics")]
use crate::askwhy;
use crate::askwhy::Ask;
use crate::askwhy::Who;
use crate::shadow::Shadow;
use crate::vmcalls::{SubmitPhase, enter as phase};

/// Host work queued as a step.
type Work = Box<dyn Fn() + Send>;

/// A refresh job handed to the snapshot threads.
type Job = Box<dyn FnOnce() + Send>;

/// One thing a list does on the CPU when it is submitted, in the order it
/// was recorded.
pub(super) enum Step {
    /// A title buffer copy into title memory: destination, source, bytes,
    /// and which kind of copy. Later refreshes must see what it wrote.
    TitleCopy(usize, usize, usize, StepSource),
    /// Title memory copied into the list's own upload memory: destination,
    /// source, bytes, and which kind of fill.
    UploadFill(usize, usize, usize, StepSource),
    /// A range (address, bytes) of a host copy brought up to date from
    /// title memory: once per submission however many lists ask, until a
    /// `Copy` or `Run` comes between. With who asked (`crate::askwhy`).
    Refresh(Arc<Shadow>, usize, usize, Ask),
    /// Our work that may write title memory anywhere.
    Run(Work),
    /// Our work that writes host memory only.
    Host(Work),
    /// As `Host`, reading title memory `(address, bytes)`.
    HostRead(usize, usize, Work),
    /// The list's shaders write a range (address, bytes) of a host copy.
    GpuWrite(Arc<Shadow>, usize, usize),
    /// A range (address, bytes) of a host copy copied whole from title
    /// memory, asking nothing of the guards: a root view read by the
    /// engine's size (`crate::rootsize`). The checks of submissions sent
    /// ahead (`late`) count it as a read of title memory, as a `Refresh`;
    /// `plan_card_side` never moves it to the card.
    Exact(Arc<Shadow>, usize, usize, Ask),
}

/// Everything a list does or holds for its submission on the CPU side.
/// Emptied when the list is reset ([`Deferred::clear`]).
///
/// The order of the fields is the order they are released in, by a drop
/// or by `clear`.
#[derive(Default)]
pub(super) struct Deferred {
    /// The steps, in recorded order.
    pub(super) copies: Vec<Step>,
    /// Upload buffers the list's commands read.
    pub(super) uploads: Vec<ID3D12Resource>,
    /// Their bytes, counted in [`ALIVE`] while held.
    pub(super) upload_bytes: u64,
    /// Objects of the host the commands name (pipelines, root signatures,
    /// heaps): the title may release its own before it submits.
    pub(super) objects: Vec<windows::core::IUnknown>,
    /// `objects` by interface pointer, so each is kept once.
    pub(super) kept_ids: FastSet<usize>,
    /// Host copies whose card buffer is the layer's, read or written by
    /// the commands, each once by pointer ([`HostList::hold_copy`]).
    pub(super) copies_held: FastMap<usize, Arc<Shadow>>,
    /// Shared batches of heap spans (`crate::draw::State::heap_buffers`):
    /// one reference per list instead of thousands of `copies_held` ones.
    pub(super) held_batches: Vec<Arc<crate::shadow::HeldBatch>>,
    /// Anything else the commands need alive until the list ran (a DLSS
    /// feature it evaluated, `crate::dlss`).
    pub(super) held: Vec<Box<dyn std::any::Any + Send>>,
    /// Refreshes queued since the last title copy (copy, address, bytes):
    /// asked again they would find the same bytes.
    pub(super) refreshed: FastSet<(usize, usize, usize)>,
    /// Textures the list used ([`HostList::first_use`]).
    pub(super) textures: FastSet<usize>,
    /// Bottom-of-pipe writes done after the list ran: address, what, bytes.
    pub(super) writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back, done after the list ran: the buffer the texels
    /// are copied into, the title address they go to, and the row's bytes,
    /// the rows, the title's row pitch.
    pub(super) backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// Textures the list put into a write state, by resource, with their
    /// host copies (`crate::copyback`).
    pub(super) wrote: FastMap<usize, Arc<crate::resource::HostTexture>>,
    /// Copies into textures' readback buffers recorded behind the
    /// submission, counted once it ran (`crate::copyback`).
    pub(super) texture_backs: Vec<crate::copyback::Back>,
    /// Ranges of readback objects declared written, grouped by the copy of
    /// each generation (`crate::copyback`).
    pub(super) readbacks: Vec<crate::copyback::readbacks::WrittenRanges>,
    /// Copies of readback objects recorded behind the submission, landed
    /// once it ran (`crate::copyback`).
    pub(super) readback_backs: Vec<crate::copyback::readbacks::Back>,
    /// The indirect-work budget is already zeroed for this recording.
    pub(super) budget_zeroed: bool,
    /// Bytes of the indirect scratch buffer this recording's clamps used,
    /// from its start ([`HostList::indirect_slot`]).
    pub(super) indirect_used: u64,
    /// Buffer objects (`crate::bufobj`) used while a write lock on them
    /// was open, each once: their bytes go up at the submission.
    pub(super) open_uses: Vec<Arc<crate::bufobj::BufferObject>>,
    /// Fills of table constant views done at the close instead of as steps
    /// (`crate::fillclose`).
    pub(super) at_close: crate::fillclose::CloseWork,
    /// Diagnostics: constants read in the heap view, and their bytes at the
    /// submission (`crate::constcheck`).
    #[cfg(feature = "diagnostics")]
    pub(super) heap_constants: crate::constcheck::Held,
    /// Diagnostics: ranges of the fed heap the binds read, checked at the
    /// submission against what went up (`crate::heapfeed::Reads`).
    #[cfg(feature = "diagnostics")]
    pub(super) fed_reads: crate::heapfeed::ChasedReads,
    /// A queue may wait for the value written by the list's last command
    /// (`crate::list` cuts there), so `Host::submit` signals the host
    /// queue's fence right behind this list.
    pub(super) ends_at_write: bool,
}

impl Deferred {
    /// Keeps `buffer`, `size` bytes of upload memory, until the reset.
    pub(super) fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// Takes the held upload buffers off the [`ALIVE`] counts.
    fn uncount_uploads(&self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }

    /// Empty again, as a new one would be, but keeping each container's
    /// room up to [`super::KEEP_BYTES`] ([`ClearKeepingRoom`]). The counts go first,
    /// as in a drop; then the containers in the order of the struct, which
    /// is the order a drop releases them in. A field added to the struct
    /// is added here too ([`Deferred::every_field_is_cleared`] fails to build until
    /// it is named there).
    pub(super) fn clear(&mut self) {
        self.uncount_uploads();
        self.copies.clear_keeping_room();
        self.uploads.clear_keeping_room();
        self.objects.clear_keeping_room();
        self.kept_ids.clear_keeping_room();
        self.copies_held.clear_keeping_room();
        self.held_batches.clear_keeping_room();
        self.held.clear_keeping_room();
        self.refreshed.clear_keeping_room();
        self.textures.clear_keeping_room();
        self.writes.clear_keeping_room();
        self.backs.clear_keeping_room();
        self.wrote.clear_keeping_room();
        self.texture_backs.clear_keeping_room();
        self.readbacks.clear_keeping_room();
        self.readback_backs.clear_keeping_room();
        self.open_uses.clear_keeping_room();
        self.at_close.clear_for_reuse();
        #[cfg(feature = "diagnostics")]
        {
            self.heap_constants.clear_for_reuse();
            self.fed_reads.clear_for_reuse();
        }
        // The plain values, which release nothing.
        self.upload_bytes = 0;
        self.budget_zeroed = false;
        self.indirect_used = 0;
        self.ends_at_write = false;
    }

    /// Whether the list queued or holds any GPU-side work (excluding CPU-landed
    /// bottom-of-pipe `writes`). Asked before the fills held for the close are run.
    pub(super) fn has_gpu_work(&self) -> bool {
        !self.copies.is_empty()
            || !self.uploads.is_empty()
            || !self.objects.is_empty()
            || !self.copies_held.is_empty()
            || !self.held_batches.is_empty()
            || !self.held.is_empty()
            || !self.textures.is_empty()
            || !self.backs.is_empty()
            || !self.at_close.is_empty()
    }

    /// Whether the list queued or holds anything its submission must see
    /// to. Asked before the fills held for the close are run.
    fn anything(&self) -> bool {
        self.has_gpu_work() || !self.writes.is_empty()
    }
}

/// Names every field of [`Deferred`]: a new field stops the tests from
/// building until it is looked at here and in [`Deferred::clear`].
#[cfg(test)]
impl Deferred {
    #[allow(dead_code)]
    fn every_field_is_cleared(self) {
        let Self {
            copies: _,
            uploads: _,
            upload_bytes: _,
            objects: _,
            kept_ids: _,
            copies_held: _,
            held_batches: _,
            held: _,
            refreshed: _,
            textures: _,
            writes: _,
            backs: _,
            wrote: _,
            texture_backs: _,
            readbacks: _,
            readback_backs: _,
            budget_zeroed: _,
            indirect_used: _,
            open_uses: _,
            at_close: _,
            #[cfg(feature = "diagnostics")]
                heap_constants: _,
            #[cfg(feature = "diagnostics")]
                fed_reads: _,
            ends_at_write: _,
        } = self;
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        self.uncount_uploads();
    }
}

/// Adds `by` to one of the frame line's counters.
fn bump(counter: &AtomicU64, by: u64) {
    counter.fetch_add(by, Ordering::Relaxed);
}

/// A lock that a panic elsewhere does not poison for us.
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The plan's word for a step, looked up by the step's address.
fn plan_for<R>(step: &Step, pick: impl FnOnce(Option<&Planned>) -> R) -> R {
    let at = std::ptr::from_ref(step) as usize;
    CARD_PLAN.with(|plan| pick(plan.borrow().get(&at)))
}

/// Whether a step's time is measured: the CPU's copies and fills and our
/// own work. Most steps are refreshes and declared writes, thousands a
/// frame, and a clock read for each showed in profiles.
fn timed(step: &Step) -> bool {
    matches!(
        step,
        Step::TitleCopy(..)
            | Step::UploadFill(..)
            | Step::Run(_)
            | Step::Host(_)
            | Step::HostRead(..)
    )
}

/// The profiler's zone of one step, when fine zones are on.
fn step_zone(step: &Step) -> Zone {
    if !pegasus_tracy::fine() {
        return Zone::off();
    }
    use pegasus_tracy::location;
    let place = match step {
        Step::TitleCopy(..) => location!("list step: title copy"),
        Step::UploadFill(..) => location!("list step: upload fill"),
        Step::Refresh(..) => location!("list step: host copy refresh"),
        Step::Exact(..) => location!("list step: exact host copy refresh"),
        Step::Run(_) => location!("list step: our work on title memory"),
        Step::Host(_) | Step::HostRead(..) => location!("list step: our work on host memory"),
        Step::GpuWrite(..) => location!("list step: declared shader write"),
    };
    Zone::at(place)
}

/// Diagnostics: a copy or fill step's count and bytes.
#[cfg(feature = "diagnostics")]
fn count_copy(len: usize) {
    use crate::copystat::{C, add};
    add(C::Copies, 1);
    add(C::CopyBytes, len as u64);
}

/// Diagnostics: a refresh step's count and bytes.
#[cfg(feature = "diagnostics")]
fn count_refresh(len: usize) {
    use crate::copystat::{C, add};
    add(C::Refreshes, 1);
    add(C::RefreshBytes, len as u64);
}

impl HostList {
    /// Does the list's steps for its submission. Refreshes are gathered in
    /// `batch` rather than done one by one: most lists of a submission read
    /// the title's big buffers (one of 174 MB), through many ranges.
    ///
    /// Runs the list's deferred steps and returns whether anything was queued
    /// or held (including CPU-landed bottom-of-pipe writes).
    #[cfg(test)]
    pub(super) fn run_deferred(&self, batch: &mut Batch) -> bool {
        self.run_deferred_classified(batch).0
    }

    /// Returns `(had_deferred, has_gpu_deferred)`, looked at
    /// before the fills held for a close are run (which empties them).
    pub(super) fn run_deferred_classified(&self, batch: &mut Batch) -> (bool, bool) {
        let _zone = pegasus_tracy::zone!("list steps at submission");
        #[cfg(feature = "diagnostics")]
        crate::texlevels::submitted(std::ptr::from_ref(self) as usize, super::started_through());
        let (anything, has_gpu_work) = self.settle_close_work();
        // Diagnostics: the pass recorder's executions on the list learn
        // their submission (`crate::passrec`).
        #[cfg(feature = "diagnostics")]
        crate::passrec::submitted(self);
        // What an earlier submission of the list moved to the card is not
        // this one's.
        locked(&self.card_declared).clear();
        locked(&self.card_closed).clear();
        if !anything {
            return (false, false);
        }
        // Check once per list whether `CARD_PLAN` has any entries so thousands of `Step::Refresh`,
        // `UploadFill`, and `TitleCopy` steps avoid per-step TLS HashMap lookups when empty.
        let has_card_plan = CARD_PLAN.with(|plan| !plan.borrow().is_empty());
        // The step lock stays held across every step.
        let queued = self.deferred();
        for step in queued.copies.iter() {
            let _zone = step_zone(step);
            let timer = timed(step).then(Instant::now);
            let micros = || timer.map_or(0, |at| at.elapsed().as_micros() as u64);
            let cpu_bytes = match step {
                &Step::TitleCopy(into, from, bytes, kind) => {
                    self.title_copy(step, into, from, bytes, kind, batch, has_card_plan)
                }
                &Step::UploadFill(into, from, bytes, kind) => {
                    self.upload_fill(step, into, from, bytes, kind, batch, has_card_plan)
                }
                Step::Refresh(copy, address, bytes, ask) => {
                    self.refresh_step(step, copy, *address, *bytes, *ask, batch, has_card_plan);
                    None
                }
                Step::Exact(copy, address, bytes, ask) => {
                    #[cfg(feature = "diagnostics")]
                    count_refresh(*bytes);
                    batch.add_exact(copy, *address, *bytes, *ask);
                    None
                }
                Step::Run(work) => {
                    run_work(true, work, batch);
                    #[cfg(feature = "diagnostics")]
                    count_work(micros());
                    None
                }
                Step::Host(work) | Step::HostRead(.., work) => {
                    run_work(false, work, batch);
                    #[cfg(feature = "diagnostics")]
                    count_work(micros());
                    None
                }
                Step::GpuWrite(copy, address, bytes) => {
                    shader_write(copy, *address, *bytes, batch);
                    None
                }
            };
            // Copies and fills done here on the CPU count as preparing.
            if let Some(bytes) = cpu_bytes {
                bump(&PREPARING[0], micros());
                bump(&PREPARING[1], bytes as u64);
            }
        }
        // Single boundary WC flush covering any ReBAR `GPU_UPLOAD` writes performed in this batch.
        crate::bar_memory::flush_wc();
        (true, has_gpu_work)
    }

    /// The part of a submission's steps that comes before them: whether
    /// anything is queued or held (and whether any of it is GPU work), then
    /// the fills held for a close that did not come; with diagnostics, also
    /// the checks that belong to the moment of submitting.
    fn settle_close_work(&self) -> (bool, bool) {
        let mut queued = self.deferred();
        let has_gpu_work = queued.has_gpu_work();
        let anything = queued.anything();
        queued.at_close.run(false);
        #[cfg(feature = "diagnostics")]
        {
            // The fills done at the close, against their sources now.
            queued.at_close.check_fills();
            // The constants read in the heap view, as a fill done now
            // would copy them.
            queued.heap_constants.snapshot_at_submit();
            // What the binds read in the fed heap against what went up,
            // before this submission's copies are sent.
            queued.fed_reads.compare_model();
        }
        (anything, has_gpu_work)
    }

    /// A title buffer copy. Moved to the card behind the flights when the
    /// plan says so (`copies_on_card`), else done now through the kernel after
    /// the gathered refreshes. The bytes copied on the CPU, if it was.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "diagnostics"), expect(unused_variables))]
    fn title_copy(
        &self,
        step: &Step,
        into: usize,
        from: usize,
        len: usize,
        kind: StepSource,
        refreshes: &mut Batch,
        has_card_plan: bool,
    ) -> Option<usize> {
        #[cfg(feature = "diagnostics")]
        count_copy(len);
        let on_card = if has_card_plan {
            plan_for(step, |planned| match planned {
                Some(Planned::Copy(origin, target, _, _, others)) => {
                    Some((origin.clone(), target.clone(), others.clone()))
                }
                _ => None,
            })
        } else {
            None
        };
        if let Some((origin, target, others)) = on_card {
            self.copy_on_card(&origin, &target, into, from, len, refreshes);
            bump(&CARD_ORDER[0], 1);
            bump(&CARD_ORDER[1], len as u64);
            // Other host copies over destination bytes that the submission
            // refreshes after the copy get the same bytes on the card.
            for (other, low, high) in &others {
                self.copy_on_card(
                    &origin,
                    other,
                    *low,
                    from + (low - into),
                    high - low,
                    refreshes,
                );
                bump(&CARD_ORDER[8], 1);
            }
            #[cfg(feature = "diagnostics")]
            crate::safecopy::count_step(kind, crate::safecopy::how::CARD, len);
            return None;
        }
        refreshes.title_written();
        let _phase = phase(SubmitPhase::StepRun);
        let reading = crate::safecopy::begin_step();
        copy_mapped(into as *mut u8, from as *const u8, len, true);
        #[cfg(feature = "diagnostics")]
        crate::safecopy::count_step(kind, reading.first_read(), len);
        let _ = reading;
        // The submission's one write-watch asking learns of it.
        crate::watch::wrote(into, len);
        Some(len)
    }

    /// A fill of the list's upload memory from title memory. Done on the
    /// card in the list's prelude when the plan says so (`fills_on_card`),
    /// after the copy's title bytes go up; else copied now. The bytes
    /// copied on the CPU, if it was.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "diagnostics"), expect(unused_variables))]
    fn upload_fill(
        &self,
        step: &Step,
        into: usize,
        from: usize,
        len: usize,
        kind: StepSource,
        refreshes: &mut Batch,
        has_card_plan: bool,
    ) -> Option<usize> {
        #[cfg(feature = "diagnostics")]
        count_copy(len);
        let on_card = if has_card_plan {
            plan_for(step, |planned| match planned {
                Some(Planned::Fill(copy, chunk, offset, from, ..)) => {
                    Some((copy.clone(), chunk.clone(), *offset, *from))
                }
                _ => None,
            })
        } else {
            None
        };
        if let Some((copy, chunk, offset, at)) = on_card {
            // The title's bytes there go up first (the refresh leaves what
            // shaders are writing alone), ahead of the lists.
            refreshes.add(&copy, from, len, Ask::sized(Who::Fill, len as u64));
            {
                let mut fills = locked(&self.card_fills);
                fills.push((chunk, offset, copy, at, len as u64));
                self.mark_dirty(DIRTY_CARD_FILLS);
            }
            bump(&FILL_LATE[0], 1);
            bump(&FILL_LATE[4], len as u64);
            #[cfg(feature = "diagnostics")]
            crate::safecopy::count_step(kind, crate::safecopy::how::CARD, len);
            return None;
        }
        let _phase = phase(SubmitPhase::StepRun);
        // The source is read in place where views the runtime mapped show
        // it (`crate::safecopy::read`).
        let reading = crate::safecopy::begin_step();
        copy_mapped(into as *mut u8, from as *const u8, len, false);
        #[cfg(feature = "diagnostics")]
        crate::safecopy::count_step(kind, reading.first_read(), len);
        let _ = reading;
        Some(len)
    }

    /// A refresh of a host copy, gathered in the batch. Where the plan has
    /// other copies' shader writes copied into it on the card
    /// (`refreshes_on_card`), those bytes are first closed to this copy's
    /// refreshes until the flight lands, and the card copies are queued.
    #[allow(clippy::too_many_arguments)]
    fn refresh_step(
        &self,
        step: &Step,
        copy: &Arc<Shadow>,
        address: usize,
        bytes: usize,
        asked: Ask,
        refreshes: &mut Batch,
        has_card_plan: bool,
    ) {
        #[cfg(feature = "diagnostics")]
        count_refresh(bytes);
        if has_card_plan {
            plan_for(step, |planned| {
                let Some(Planned::Refresh(pieces)) = planned else {
                    return;
                };
                for (writer, low, high) in pieces {
                    let (Some(from), Some(to)) =
                        (writer.offset_in(*low as u64), copy.offset_in(*low as u64))
                    else {
                        continue;
                    };
                    let piece = high - low;
                    {
                        let _phase = phase(SubmitPhase::Declaring);
                        copy.closing(*low, piece);
                    }
                    locked(&self.card_closed).push((copy.clone(), *low, piece, writer.clone()));
                    let queued = CardCopy {
                        src: writer.clone(),
                        from,
                        dst: copy.clone(),
                        to,
                        len: piece as u64,
                    };
                    CARD_COPIES.with(|copies| copies.borrow_mut().push(queued));
                    bump(&CARD_ORDER[4], piece as u64);
                }
                bump(&CARD_ORDER[3], 1);
                if !copy.carded() {
                    bump(&CARD_ORDER[9], 1);
                }
            });
        }
        refreshes.add(copy, address, bytes, asked);
    }
}

/// Diagnostics: one step of our own work and its time.
#[cfg(feature = "diagnostics")]
fn count_work(micros: u64) {
    use crate::copystat::{C, add};
    add(C::Runs, 1);
    add(C::RunUs, micros);
}

/// Our own work as a step. Work that may write title memory flushes the
/// gathered refreshes first, and afterwards ends the submission's one
/// write-watch asking: where it wrote is not known, so later refreshes ask
/// anew.
fn run_work(writes_title: bool, work: &Work, refreshes: &mut Batch) {
    if writes_title {
        refreshes.title_written();
    }
    {
        let _phase = phase(SubmitPhase::StepRun);
        work();
    }
    if writes_title {
        crate::watch::ask_once_end();
    }
}

/// The list's shaders will write a range of `copy`: its own gathered
/// refresh is done first (the shaders start from the title's bytes), then
/// the range is declared. Other copies wait for the next full flush:
/// flushing everything at every declared write cost thousands of
/// write-watch askings a frame.
fn shader_write(copy: &Arc<Shadow>, address: usize, bytes: usize, refreshes: &mut Batch) {
    if refreshes.has(copy) {
        let _phase = phase(SubmitPhase::RefreshSingle);
        refreshes.flush_one(copy);
    }
    #[cfg(feature = "diagnostics")]
    let declared_at = Instant::now();
    let _phase = phase(SubmitPhase::Declaring);
    copy.writing(address, bytes);
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::GpuWrites, 1);
        add(C::SnapshotUs, declared_at.elapsed().as_micros() as u64);
    }
}

/// From this many host copies in one flush, their refreshes are spread
/// over the snapshot threads (`crate::shadow::wide`), one copy per job.
///
/// A submission brings some sixty copies up to date, each by asking which
/// pages the title wrote and reading them through the kernel. Done one
/// after another on the submitting thread that cost 45-50 ms a frame, yet
/// the copies are independent: each refresh writes only its own copy and
/// notes and reads title memory, and the write watch and the guards have
/// locks of their own.
const SPREAD_FROM_COPIES: usize = 4;

/// Since the last frame-rate line, of flushes spread over threads: how
/// many, their wall time (us), their jobs, the jobs' summed time, the
/// longest job of each summed, and the time the submitting thread spent
/// in jobs itself.
pub(super) static WIDE_REFRESH: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission's refreshes not done yet, one entry per host copy, in the
/// order the copies were first asked for. Flushed before a step that
/// writes title memory or hands a range to shaders, and before the lists
/// go to the card.
#[derive(Default)]
pub(super) struct Batch {
    pending: Vec<Owed>,
    /// Each copy's place in `pending`, by pointer: the list that readies
    /// the heap's buffers alone adds some 4,100 copies, and a search per
    /// refresh was tens of millions of comparisons a frame.
    place: FastMap<usize, usize>,
}

/// What a batch holds for one host copy.
struct Owed {
    copy: Arc<Shadow>,
    /// The span covering its plain refreshes, `[low, high)`; `low > high`
    /// while none was asked ([`Owed::span`]). Two plain words rather than
    /// an `Option`: the entry stays 48 bytes, and [`ClearKeepingRoom`] weighs a
    /// batch's room by the bytes of its entries.
    low: usize,
    high: usize,
    /// Ranges (address, end) to take exactly (`Step::Exact`).
    exact_ranges: Vec<(usize, usize)>,
    /// With `PEGASUS_ASK_WHY=1`: each plain and exact refresh as asked
    /// (address, bytes, who), in order (`crate::askwhy`).
    #[cfg(feature = "diagnostics")]
    asked: Vec<(usize, usize, Ask)>,
    #[cfg(feature = "diagnostics")]
    asked_exact: Vec<(usize, usize, Ask)>,
}

fn key_of(copy: &Arc<Shadow>) -> usize {
    Arc::as_ptr(copy) as usize
}

impl Batch {
    /// `copy`'s entry, added at the end if it has none.
    fn slot(&mut self, copy: &Arc<Shadow>) -> &mut Owed {
        let next = self.pending.len();
        let at = *self.place.entry(key_of(copy)).or_insert(next);
        if at == next {
            self.pending.push(Owed {
                copy: copy.clone(),
                low: usize::MAX,
                high: 0,
                exact_ranges: Vec::new(),
                #[cfg(feature = "diagnostics")]
                asked: Vec::new(),
                #[cfg(feature = "diagnostics")]
                asked_exact: Vec::new(),
            });
        }
        &mut self.pending[at]
    }

    /// A plain refresh of `[address, address + bytes)` of `copy`.
    #[cfg_attr(not(feature = "diagnostics"), expect(unused_variables))]
    pub(super) fn add(&mut self, copy: &Arc<Shadow>, address: usize, bytes: usize, asked: Ask) {
        let end = address + bytes;
        let entry = self.slot(copy);
        entry.low = entry.low.min(address);
        entry.high = entry.high.max(end);
        #[cfg(feature = "diagnostics")]
        if askwhy::on() {
            entry.asked.push((address, bytes, asked));
        }
    }

    /// An exact refresh of `[address, address + bytes)` of `copy`, as a
    /// `Step::Exact` asks.
    #[cfg_attr(not(feature = "diagnostics"), expect(unused_variables))]
    pub(super) fn add_exact(
        &mut self,
        copy: &Arc<Shadow>,
        address: usize,
        bytes: usize,
        asked: Ask,
    ) {
        let entry = self.slot(copy);
        entry.exact_ranges.push((address, address + bytes));
        #[cfg(feature = "diagnostics")]
        if askwhy::on() {
            entry.asked_exact.push((address, bytes, asked));
        }
    }

    /// Whether anything is gathered for `copy`.
    pub(super) fn has(&self, copy: &Arc<Shadow>) -> bool {
        self.place.contains_key(&key_of(copy))
    }

    /// Does `copy`'s gathered refreshes now and leaves the others pending.
    /// The last entry moves into the freed place.
    pub(super) fn flush_one(&mut self, copy: &Arc<Shadow>) {
        let Some(at) = self.place.remove(&key_of(copy)) else {
            return;
        };
        let entry = self.pending.swap_remove(at);
        if let Some(moved) = self.pending.get(at) {
            self.place.insert(key_of(&moved.copy), at);
        }
        entry.bring_up_to_date();
    }

    /// A step is about to write title memory: everything gathered is done
    /// before it.
    pub(super) fn title_written(&mut self) {
        self.flush();
    }

    /// Does everything gathered: on several threads from
    /// [`SPREAD_FROM_COPIES`] copies, else here. With more than one copy,
    /// one write-watch asking covers all of them first, unless the
    /// submission's single asking already does (`crate::watch::snapshot_active`).
    pub(super) fn flush(&mut self) {
        let _zone = pegasus_tracy::zone!("batch of refreshes flushed");
        self.place.clear();
        let spread = self.pending.len() >= SPREAD_FROM_COPIES;
        let _phase = phase(if spread {
            SubmitPhase::RefreshMany
        } else {
            SubmitPhase::RefreshFew
        });
        let mut prefetched = false;
        if self.pending.len() > 1 && !crate::watch::snapshot_active() {
            let asked_at = Instant::now();
            let mut spans = Vec::new();
            for p in &self.pending {
                if let Some((lo, hi)) = p
                    .span()
                    .filter(|_| !p.copy.unwatched() && !p.copy.clwb_covered())
                {
                    let pending = p.copy.writes_pending();
                    if !pending && p.copy.skip_partial_prefetch(lo, hi) {
                        continue;
                    }
                    // Exact-only and CLWB-only batches need no scratch allocation.
                    if spans.is_empty() {
                        spans.reserve(self.pending.len());
                    }
                    crate::direct_native::clip_watch_ask_span(lo, hi, !pending, &mut spans);
                }
            }
            if !spans.is_empty() {
                prefetched = crate::watch::ask_ahead(&spans);
                bump(&PREPARING[0], asked_at.elapsed().as_micros() as u64);
            }
        }
        if spread {
            self.flush_spread();
        } else {
            for entry in self.pending.drain(..) {
                entry.bring_up_to_date();
            }
        }
        if prefetched {
            crate::watch::ask_ahead_done();
        }
    }

    /// One job per copy on the snapshot threads. What counts as preparing
    /// is the wall time of the flush, not the jobs' sum.
    fn flush_spread(&mut self) {
        let began = Instant::now();
        let preparing_before = PREPARING[0].load(Ordering::Relaxed);
        let submitter = std::thread::current().id();
        // [summed job time, longest job, time of jobs run by the submitter]
        let tally = Arc::new([const { AtomicU64::new(0) }; 3]);
        let job_count = self.pending.len() as u64;
        let mut jobs: Vec<Job> = Vec::with_capacity(self.pending.len());
        for entry in self.pending.drain(..) {
            let tally = tally.clone();
            jobs.push(Box::new(move || {
                let job_began = Instant::now();
                entry.bring_up_to_date();
                let us = job_began.elapsed().as_micros() as u64;
                tally[0].fetch_add(us, Ordering::Relaxed);
                tally[1].fetch_max(us, Ordering::Relaxed);
                if std::thread::current().id() == submitter {
                    tally[2].fetch_add(us, Ordering::Relaxed);
                }
            }));
        }
        crate::shadow::wide_run(jobs);
        let wall = began.elapsed().as_micros() as u64;
        let [summed, longest, mine] = [0, 1, 2].map(|i| tally[i].load(Ordering::Relaxed));
        for (counter, value) in WIDE_REFRESH
            .iter()
            .zip([1, wall, job_count, summed, longest, mine])
        {
            bump(counter, value);
        }
        let added = PREPARING[0]
            .load(Ordering::Relaxed)
            .saturating_sub(preparing_before);
        PREPARING[0].fetch_sub(
            added.saturating_sub(began.elapsed().as_micros() as u64),
            Ordering::Relaxed,
        );
    }

    /// Ready for the next submission: emptied, room kept up to
    /// [`super::KEEP_BYTES`].
    pub(super) fn recycle(&mut self) {
        self.pending.clear_keeping_room();
        self.place.clear_keeping_room();
    }

    /// The gathered entries as (copy, span low, span high, exact ranges),
    /// a span not asked for reading `(usize::MAX, 0)`.
    #[cfg(test)]
    pub(super) fn gathered_for_test(&self) -> Vec<(usize, usize, usize, Vec<(usize, usize)>)> {
        let shown = |p: &Owed| {
            let (low, high) = p.span().unwrap_or((usize::MAX, 0));
            (key_of(&p.copy), low, high, p.exact_ranges.clone())
        };
        self.pending.iter().map(shown).collect()
    }

    /// Drops what is gathered without doing it.
    #[cfg(test)]
    pub(super) fn forget_for_test(&mut self) {
        self.pending.clear();
        self.place.clear();
    }
}

#[test]
fn d47_watch_exact_batch_does_not_open_or_close_a_prefetch() {
    use super::fake_resource::key_copy;

    let a = key_copy(0x50_0000, 0x1_0000);
    let b = key_copy(0x60_0000, 0x1_0000);
    let mut batch = Batch::default();
    let ask = Ask::sizeless(Who::Fill);
    batch.add_exact(&a, 0x50_0000, 8, ask);
    batch.add_exact(&b, 0x60_0000, 8, ask);
    crate::watch::EXPECT_NO_WATCH_LOCKS.set(true);
    batch.flush();
    crate::watch::EXPECT_NO_WATCH_LOCKS.set(false);
    assert!(!batch.has(&a) && !batch.has(&b));
}

impl Owed {
    /// The span of its plain refreshes, if any was asked.
    fn span(&self) -> Option<(usize, usize)> {
        (self.low <= self.high).then_some((self.low, self.high))
    }

    /// Brings the copy up to date: the plain span, then the exact ranges,
    /// each timed into the preparing counts.
    fn bring_up_to_date(self) {
        if let Some((low, high)) = self.span() {
            #[cfg(feature = "diagnostics")]
            let explain = !self.asked.is_empty();
            #[cfg(feature = "diagnostics")]
            if explain {
                askwhy::unit_opens();
            }
            let began = Instant::now();
            let taken = self.copy.update(low, high - low);
            let us = began.elapsed().as_micros() as u64;
            #[cfg(feature = "diagnostics")]
            {
                if explain {
                    askwhy::unit_closes(
                        &self.copy,
                        low,
                        high,
                        &self.asked,
                        askwhy::UnitPath::ViaWatch,
                    );
                }
                crate::copystat::range(low, high - low, us, 0);
            }
            bump(&PREPARING[0], us);
            bump(&PREPARING[1], taken as u64);
        }
        if self.exact_ranges.is_empty() {
            return;
        }
        let began = Instant::now();
        let outcome = self.copy.take_exact(&self.exact_ranges);
        let us = began.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        {
            let (ranges, taken, busy) = outcome;
            crate::rootsize::taken_exact(ranges, taken as u64, busy as u64, us);
            if !self.asked_exact.is_empty() {
                let low = self.exact_ranges.iter().map(|r| r.0).min().unwrap_or(0);
                let high = self.exact_ranges.iter().map(|r| r.1).max().unwrap_or(0);
                askwhy::unit_closes(
                    &self.copy,
                    low,
                    high,
                    &self.asked_exact,
                    askwhy::UnitPath::TakenBySize,
                );
            }
        }
        bump(&PREPARING[0], us);
        bump(&PREPARING[1], outcome.1 as u64);
    }
}
