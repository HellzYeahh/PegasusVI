//! What a host list tells about itself beside its commands: the marker
//! commands and their texts for device-removed data, the title's PIX
//! events, the bits a submission sets on it (repeat, hudless copy, title
//! list), whether it holds any work, and the pipelines it binds.

use std::borrow::Cow;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

#[cfg(feature = "diagnostics")]
use windows::Win32::Graphics::Direct3D12::D3D12_QUERY_TYPE_TIMESTAMP;

#[cfg(feature = "diagnostics")]
use super::TIMESTAMP_SLOTS;
use super::steps::Deferred;
use super::{
    DIRTY_BARRIER_BUFFERS, DIRTY_CARD_FILLS, DIRTY_CARD_READS, DIRTY_CONST_EPOCHS, DIRTY_NAMED,
    DIRTY_NOTES, DIRTY_PENDING_TLAS_READS, DIRTY_PIPELINES, DIRTY_SCRATCH, DIRTY_TLAS_BUILDS,
    DIRTY_TWINS, HostList, ResubmitMarks, dred_on,
};

/// The guard of `cell`, also when a thread panicked while holding it (what
/// it guards is plain bookkeeping, whole between statements).
pub(super) fn locked<T>(cell: &Mutex<T>) -> MutexGuard<'_, T> {
    cell.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The bits of [`HostList::repeat`]'s byte.
const SYNCS: u8 = 1;
const AGAIN: u8 = 2;
const WORKED: u8 = 4;

impl ResubmitMarks {
    fn packed(self) -> u8 {
        let mut bits = 0;
        for (on, bit) in [
            (self.waits_first, SYNCS),
            (self.resubmitted, AGAIN),
            (self.did_work, WORKED),
        ] {
            if on {
                bits |= bit;
            }
        }
        bits
    }

    fn unpacked(bits: u8) -> ResubmitMarks {
        let has = |bit: u8| bits & bit == bit;
        ResubmitMarks {
            waits_first: has(SYNCS),
            resubmitted: has(AGAIN),
            did_work: has(WORKED),
        }
    }
}

/// Whether the list's deferred work holds nothing that runs, is held or
/// is brought back at its submission. Its bookkeeping (ranges refreshed,
/// ids seen, budget and indirect places) is not work.
fn holds_nothing(work: &Deferred) -> bool {
    let to_run = work.copies.is_empty()
        && work.uploads.is_empty()
        && work.at_close.is_empty()
        && work.writes.is_empty();
    let to_hold = work.objects.is_empty()
        && work.copies_held.is_empty()
        && work.held_batches.is_empty()
        && work.held.is_empty();
    let to_bring = work.textures.is_empty() && work.backs.is_empty();
    to_run && to_hold && to_bring
}

impl HostList {
    /// Diagnostics with timing on: a timestamp before the command that
    /// becomes note `at`, while there is a place for it (the last place is
    /// the list's end).
    #[cfg(feature = "diagnostics")]
    fn stamp_before(&self, at: usize) {
        let Some((heap, _)) = self.stamps() else {
            return;
        };
        let at = at as u32;
        if at >= TIMESTAMP_SLOTS - 1 {
            return;
        }
        // SAFETY: the list is open and the heap is the list's.
        unsafe {
            self.d3d_list()
                .EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at)
        };
    }

    /// Diagnostics: tells the capture what the next command does and, with
    /// device-removed data, sets a marker before it whose text the list
    /// keeps. The fault report matches the breadcrumbs' markers to the
    /// texts one by one to name the commands the card stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, text: impl FnOnce() -> String) {
        self.note(text, None);
    }

    /// [`HostList::note_op`] for a copy reading `span` (host GPU address,
    /// bytes), so that the report can tell whether a faulting address
    /// falls inside that copy's source.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, text: impl FnOnce() -> String, span: (u64, u64)) {
        self.note(text, Some(span));
    }

    /// Without device-removed data the capture alone hears of the command.
    /// With it: a timestamp before it, the capture, the marker, and the
    /// time this took counted.
    #[cfg(feature = "diagnostics")]
    fn note(&self, text: impl FnOnce() -> String, span: Option<(u64, u64)>) {
        let list_key = std::ptr::from_ref(self) as usize;
        if !dred_on() {
            crate::capture::op(list_key, text);
            return;
        }
        let began = std::time::Instant::now();
        let next = locked(&self.notes).len();
        self.stamp_before(next);
        let text = text();
        crate::capture::op(list_key, || text.clone());
        self.marker(text, span);
        let spent = began.elapsed().as_nanos() as u64;
        crate::copystat::add(crate::copystat::C::NoteNs, spent);
    }

    /// The counterpart of [`HostList::note_op`] in builds without
    /// diagnostics: with device-removed data on, a marker naming the
    /// program of the title's next draw or dispatch (its kind and pipeline
    /// name, from `text`), set at the same call sites so both reports read
    /// alike. The layer's own commands get none.
    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn note_program(&self, text: impl FnOnce() -> String) {
        if !dred_on() {
            return;
        }
        self.marker(text(), None);
    }

    /// Records a marker command carrying `text` and keeps the text: the
    /// runtime's history of a list holds the marker commands without their
    /// texts, so marker k of the history is note k here.
    pub(super) fn marker(&self, text: String, span: Option<(u64, u64)>) {
        self.materialize_stream();
        // UTF-16 with its terminating zero; metadata 0 says so.
        let mut wide: Vec<u16> = text.encode_utf16().collect();
        wide.push(0);
        let bytes = (wide.len() * 2) as u32;
        // SAFETY: the list is open; the runtime copies the text as it
        // records the marker.
        unsafe { self.list.SetMarker(0, Some(wide.as_ptr().cast()), bytes) };
        let mut notes = locked(&self.notes);
        notes.push((text, span));
        self.mark_dirty(DIRTY_NOTES);
    }

    /// The title's PIX marker `label`, as UTF-16 ending in a zero. With
    /// device-removed data (`PEGASUS_D3D12_DRED`) it becomes a note too,
    /// so the notes keep counting the history's marker commands.
    pub(crate) fn pix_set_marker(&self, label: &str) {
        self.materialize_stream();
        // With device-removed data, the notes stay locked from before the
        // marker to its note, so that no other note comes between.
        let mut notes = if dred_on() {
            Some(locked(&self.notes))
        } else {
            None
        };
        let text: Cow<'_, str> = match &notes {
            None => Cow::Borrowed(label),
            Some(_kept) => {
                #[cfg(feature = "diagnostics")]
                self.stamp_before(_kept.len());
                Cow::Owned(format!("pix: {label}"))
            }
        };
        crate::pix::with_utf16_nul(&text, |units| {
            let size = (units.len() * 2) as u32;
            let unicode = crate::pix::META_UTF16;
            // SAFETY: the list is open; the runtime copies the text as it
            // records the marker.
            unsafe {
                self.list
                    .SetMarker(unicode, Some(units.as_ptr().cast()), size)
            };
        });
        if let Some(kept) = notes.as_mut() {
            kept.push((text.into_owned(), None));
            self.mark_dirty(DIRTY_NOTES);
        }
    }

    /// The title's PIX event `label` opened on the list, counted so that
    /// the close can end what is left open.
    pub(crate) fn pix_begin_event(&self, label: &str) {
        self.materialize_stream();
        crate::pix::with_utf16_nul(label, |units| {
            let size = (units.len() * 2) as u32;
            let unicode = crate::pix::META_UTF16;
            // SAFETY: the list is open; the runtime copies the text as it
            // records the event.
            unsafe {
                self.list
                    .BeginEvent(unicode, Some(units.as_ptr().cast()), size)
            };
        });
        self.open_events.fetch_add(1, Relaxed);
    }

    /// The title's PIX event end, recorded only while one of its events
    /// is open on the list; an unmatched end is dropped.
    pub(crate) fn end_pix_event(&self) {
        let open = &self.open_events;
        if open
            .try_update(Relaxed, Relaxed, |depth| depth.checked_sub(1))
            .is_err()
        {
            return;
        }
        let list = self.d3d_list();
        // SAFETY: the list is open and holds the event this ends.
        unsafe { list.EndEvent() };
    }

    #[cfg(test)]
    pub(crate) fn open_pix_events(&self) -> u32 {
        self.open_events.load(Relaxed)
    }

    /// Set by the submission that takes the list: what its title list
    /// holds that the host list does not show.
    pub(crate) fn mark(&self, holding: ResubmitMarks) {
        self.repeat_bits.store(holding.packed(), Relaxed);
    }

    /// The marks the submission set ([`HostList::mark`]).
    pub(super) fn repeat(&self) -> ResubmitMarks {
        ResubmitMarks::unpacked(self.repeat_bits.load(Relaxed))
    }

    /// `crate::hudless` (`before_target_draw`) recorded a copy of the
    /// colour target without the interface into the list; `copy` names
    /// it, and the submission takes it.
    pub(crate) fn mark_hudless(&self, copy: u64) {
        self.hudless_copy.store(copy, Relaxed);
    }

    /// The hudless copy the list recorded, 0 for none.
    pub(crate) fn hudless_copy(&self) -> u64 {
        self.hudless_copy.load(Relaxed)
    }

    /// [`HostList::hudless_copy`], leaving 0 in its place.
    pub(crate) fn hudless_taken(&self) -> u64 {
        self.hudless_copy.swap(0, Relaxed)
    }

    /// The list belongs to a title command list (`crate::list`): a
    /// submission may leave it out when it holds no work.
    pub(crate) fn mark_for_title(&mut self) {
        self.for_title = true;
        if !self.coalesce.is_host_closed() {
            self.coalesce.mark_opened(self.should_capture_stream());
        }
    }

    /// Whether [`HostList::mark_for_title`] was said.
    pub(crate) fn records_for_title(&self) -> bool {
        self.for_title
    }

    /// A barrier of a buffer, or a global one, went into the list.
    pub(crate) fn barrier_recorded(&self) {
        self.has_barrier.store(true, Relaxed);
    }

    /// Marks this list as carrying non-coalesceable GPU commands (legacy barriers,
    /// `barriers::wait`, `barriers::sync_wait`, depth-twin passes, etc.).
    pub(crate) fn mark_non_pure_barrier(&self) {
        self.coalesce.mark_non_pure_barrier();
    }

    /// Shadow-captures a `barriers::title_groups` batch for potential submit-time folding.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn capture_coalesce_barriers(
        &self,
        globals: &[crate::barriers::GlobalBarrier],
        textures: &[crate::barriers::TextureBarrier],
    ) {
        self.coalesce.capture_barriers(globals, textures);
    }

    /// Shadow-captures a `barriers::title_groups` batch including owned scoped
    /// `D3D12_BUFFER_BARRIER`s for submit-time Coalesce 1.0 folding.
    pub(crate) fn capture_coalesce_barriers_all(
        &self,
        globals: &[crate::barriers::GlobalBarrier],
        buffer_hosts: &[windows::Win32::Graphics::Direct3D12::ID3D12Resource],
        buffers: &[crate::barriers::BufferBarrier],
        textures: &[crate::barriers::TextureBarrier],
    ) {
        self.coalesce
            .capture_barriers_all(globals, buffer_hosts, buffers, textures);
    }

    /// Marks this list as consuming host RT structures, positions pool, or
    /// post-build compacted sizes (requires `MAIN` to wait on pending async RT).
    #[inline]
    pub(crate) fn mark_reads_rt(&self) {
        self.async_rt.mark_reads_rt();
    }

    /// Whether this list consumes host RT outputs.
    #[inline]
    pub(super) fn reads_rt(&self) -> bool {
        self.async_rt.reads_rt()
    }

    /// Notes a GPU write to a `Shadow` resource byte range for async-RT read/write hazard sync.
    #[inline]
    pub(crate) fn note_gpu_write(&self, res_raw: usize, start: usize, end: usize) {
        self.async_rt.note_gpu_write(res_raw, start, end);
    }

    /// Records that this list builds a top-level acceleration structure at card address `gpu`.
    pub(crate) fn note_tlas_build(&self, gpu: u64) {
        if gpu == 0 {
            return;
        }
        let mut builds = locked(&self.tlas_builds);
        if !builds.contains(&gpu) {
            builds.push(gpu);
        }
        self.mark_dirty(DIRTY_TLAS_BUILDS);
    }

    /// Returns `true` if this list has already recorded a TLAS build targeting `gpu`.
    pub(crate) fn has_tlas_build(&self, gpu: u64) -> bool {
        gpu != 0 && self.is_dirty(DIRTY_TLAS_BUILDS) && locked(&self.tlas_builds).contains(&gpu)
    }

    /// Returns all TLAS GPU addresses built on this list.
    pub(super) fn tlas_builds(&self) -> Vec<u64> {
        if !self.is_dirty(DIRTY_TLAS_BUILDS) {
            return Vec::new();
        }
        let builds = locked(&self.tlas_builds);
        if builds.is_empty() {
            Vec::new()
        } else {
            builds.clone()
        }
    }

    /// Records that this list reads a live title TLAS at `gpu` that was not yet confirmed
    /// GPU-built at record time, keeping its backing buffer and sparse hold alive for init.
    pub(crate) fn note_pending_tlas_read(
        &self,
        gpu: u64,
        buffer: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        mapping: Option<Arc<crate::sparse::ChunkHold>>,
    ) {
        if gpu == 0 {
            return;
        }
        let mut reads = locked(&self.pending_tlas_reads);
        if !reads.iter().any(|(addr, _, _)| *addr == gpu) {
            reads.push((gpu, buffer, mapping));
        }
        self.mark_dirty(DIRTY_PENDING_TLAS_READS);
    }

    /// Returns all pending live title TLAS reads recorded on this list.
    #[allow(clippy::type_complexity)]
    pub(crate) fn pending_tlas_reads(
        &self,
    ) -> Vec<(
        u64,
        windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        Option<Arc<crate::sparse::ChunkHold>>,
    )> {
        if !self.is_dirty(DIRTY_PENDING_TLAS_READS) {
            return Vec::new();
        }
        let reads = locked(&self.pending_tlas_reads);
        if reads.is_empty() {
            Vec::new()
        } else {
            reads.clone()
        }
    }

    /// True when zero direct GPU commands (draws, dispatches, barriers, copies,
    /// clears, resolves, queries, twins, hudless) have been recorded onto
    /// `self.list` — ignoring pure lifetime holds (`keep`/`hold`/`copies_held`)
    /// and `Step::Refresh` / `Step::Host` / `deferred.writes` placed on `self`
    /// by offloaded `self.async_rt` work.
    pub(crate) fn is_direct_gpu_empty(&self) -> bool {
        // Strictly monotonic fields: dirty bit guarantees non-empty without locking.
        const MONOTONIC_NON_EMPTY: u16 =
            DIRTY_PIPELINES | DIRTY_TWINS | DIRTY_CARD_READS | DIRTY_NAMED | DIRTY_CONST_EPOCHS;
        if self.has_barrier.load(Relaxed)
            || self.coalesce.is_non_pure_barrier()
            || self.coalesce.has_pending_barriers()
            || self.coalesce.has_stream_gpu_cmds()
            || self.occlusion.needs_close()
            || self.any_moved.load(Relaxed)
            || self.plane_pass_left.load(Relaxed)
            || self.hudless_copy.load(Relaxed) != 0
            || self.is_dirty(MONOTONIC_NON_EMPTY)
        {
            return false;
        }
        {
            let d = self.deferred();
            if !d.uploads.is_empty()
                || !d.textures.is_empty()
                || !d.backs.is_empty()
                || !d.at_close.is_empty()
                || !d.readbacks.is_empty()
                || !d.open_uses.is_empty()
                || !d.wrote.is_empty()
                || d.budget_zeroed
                || d.indirect_used != 0
                || d.copies.iter().any(|s| {
                    matches!(
                        s,
                        super::Step::TitleCopy(..)
                            | super::Step::UploadFill(..)
                            | super::Step::GpuWrite(..)
                            | super::Step::Exact(..)
                    )
                })
            {
                return false;
            }
        }
        // `card_fills` can be drained by `prelude()`, so inspect under lock when dirty.
        if self.is_dirty(DIRTY_CARD_FILLS) && !locked(&self.card_fills).is_empty() {
            return false;
        }
        true
    }

    /// True when this list recorded zero GPU commands (ignoring CPU-landed `deferred.writes`).
    pub(super) fn is_gpu_empty(&self) -> bool {
        // Strictly monotonic fields: dirty bit guarantees non-empty without locking.
        const MONOTONIC_NON_EMPTY: u16 = DIRTY_TWINS
            | DIRTY_PIPELINES
            | DIRTY_CARD_READS
            | DIRTY_SCRATCH
            | DIRTY_NAMED
            | DIRTY_CONST_EPOCHS;
        if self.has_barrier.load(Relaxed)
            || self.coalesce.is_non_pure_barrier()
            || self.coalesce.has_pending_barriers()
            || self.coalesce.has_stream_gpu_cmds()
            || self.async_rt.has_recording()
            || self.occlusion.needs_close()
            || self.any_moved.load(Relaxed)
            || self.plane_pass_left.load(Relaxed)
            || self.hudless_copy.load(Relaxed) != 0
            || self.is_dirty(MONOTONIC_NON_EMPTY)
        {
            return false;
        }
        {
            let d = self.deferred();
            if d.has_gpu_work()
                || !d.readbacks.is_empty()
                || !d.open_uses.is_empty()
                || !d.wrote.is_empty()
                || d.budget_zeroed
                || d.indirect_used != 0
            {
                return false;
            }
        }
        if self.is_dirty(DIRTY_CARD_FILLS) && !locked(&self.card_fills).is_empty() {
            return false;
        }
        true
    }

    /// True iff this title command list recorded ONLY shadow-captured pure
    /// `barriers::title_groups` enhanced barriers (and zero draws, dispatches, copies,
    /// clears, twins, queries, or uploads), making it legal to fold onto the tail of an
    /// open preceding command list at `Host::submit`.
    pub(super) fn is_pure_barrier_only(&self) -> bool {
        // Strictly monotonic disqualifiers (`DIRTY_NAMED` is allowed for texture barriers).
        const MONOTONIC_DISQUALIFIERS: u16 =
            DIRTY_TWINS | DIRTY_PIPELINES | DIRTY_CARD_READS | DIRTY_SCRATCH | DIRTY_CONST_EPOCHS;
        if !self.coalesce.has_pending_barriers()
            || self.coalesce.is_non_pure_barrier()
            || self.async_rt.has_recording()
            || self.occlusion.needs_close()
            || self.any_moved.load(Relaxed)
            || self.plane_pass_left.load(Relaxed)
            || self.hudless_copy.load(Relaxed) != 0
            || self.is_dirty(MONOTONIC_DISQUALIFIERS)
        {
            return false;
        }
        {
            let d = self.deferred();
            if d.has_gpu_work()
                || !d.readbacks.is_empty()
                || !d.open_uses.is_empty()
                || !d.wrote.is_empty()
                || d.budget_zeroed
                || d.indirect_used != 0
            {
                return false;
            }
        }
        if self.is_dirty(DIRTY_CARD_FILLS) && !locked(&self.card_fills).is_empty() {
            return false;
        }
        true
    }

    /// Whether the list holds no work since it was opened: no draw or
    /// dispatch (those hold their pipeline), copy, clear, upload or resolve
    /// (those defer a step or name a texture), texture barrier or
    /// bottom-of-pipe write. Bound state alone is not work.
    pub(crate) fn untouched(&self) -> bool {
        if self.is_dirty(DIRTY_NAMED | DIRTY_BARRIER_BUFFERS) {
            return false;
        }
        holds_nothing(&self.deferred())
    }

    /// Whether the submission may leave the list out: besides holding no
    /// work ([`HostList::untouched`]), it has no buffer or global barrier
    /// and no occlusion query. Asked by [`Host::submit`] once the steps have
    /// run, beside what they told of the deferred work, so `deferred` is
    /// not locked again here.
    pub(super) fn skippable_after_steps(&self) -> bool {
        if self.has_barrier.load(Relaxed) || self.occlusion.needs_close() {
            return false;
        }
        self.names_no_texture()
    }

    #[inline]
    fn names_no_texture(&self) -> bool {
        !self.is_dirty(DIRTY_NAMED)
    }

    /// Names a pipeline the list binds, once, for the report of a slow
    /// submission (the layer's own passes, by their fixed names).
    pub(crate) fn used_pipeline(&self, label: &str) {
        let mut bound = locked(&self.pipelines);
        if bound.iter().all(|known| &**known != label) {
            bound.push(Arc::from(label));
        }
        self.mark_dirty(DIRTY_PIPELINES);
    }

    /// As [`HostList::used_pipeline`] for a pipeline's own name
    /// (`HostPipeline::name`): known by its allocation, so nothing is
    /// allocated or compared byte by byte.
    pub(crate) fn used_pipeline_arc(&self, label: &Arc<str>) {
        let mut bound = locked(&self.pipelines);
        if bound.iter().all(|known| !Arc::ptr_eq(known, label)) {
            bound.push(Arc::clone(label));
        }
        self.mark_dirty(DIRTY_PIPELINES);
    }
}
