//! The work a host list's recording leaves for its submission and for
//! after it has run: copies and fills of title memory, refreshes of host
//! copies, runs of the layer's own code, writes of values, ranges the
//! card writes that go back to title memory, and read backs.
//!
//! Each call appends to `HostList::deferred` under its lock. A step that
//! may change title memory (a title copy, a run) empties the set of
//! ranges already refreshed and moves `refresh_epoch`, so that a later
//! refresh of the same range is asked again.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, MutexGuard};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::list_notes::locked;
use super::steps::{Deferred, Step};
use super::{HostList, StepSource};
use crate::askwhy::Ask;
use crate::copyback::readbacks::WrittenRanges;
use crate::shadow::Shadow;

/// Marks a key of `Deferred::refreshed` as an exact refresh's, apart from
/// a plain one of the same range.
const EXACT: usize = 1 << 63;

/// The key of a refresh of `bytes` bytes at `address` of `copy`.
fn refresh_of(copy: &Arc<Shadow>, address: usize, bytes: usize) -> (usize, usize, usize) {
    (Arc::as_ptr(copy) as usize, address, bytes)
}

// A single keep batch may acquire deferred at most once. Only the
// observing test thread enables this check, before any blocking lock.
#[cfg(test)]
thread_local! {
    pub(super) static KEEP_LOCKS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

impl HostList {
    /// The list's deferred work, locked.
    pub(super) fn deferred(&self) -> MutexGuard<'_, Deferred> {
        #[cfg(test)]
        if let Some(n) = KEEP_LOCKS.get() {
            assert_eq!(n, 0, "a keep batch tried to lock deferred twice");
            KEEP_LOCKS.set(Some(n + 1));
        }
        locked(&self.deferred)
    }

    /// Appends a step that may change title memory: what was refreshed
    /// before it must be refreshed again after it.
    fn push_changing(&self, step: Step) {
        let mut work = self.deferred();
        work.copies.push(step);
        work.refreshed.clear();
        self.refresh_epoch.fetch_add(1, Relaxed);
    }

    /// The title's copy of `bytes` bytes from `source` to `into`, done
    /// when the list is submitted.
    ///
    /// The submission copies through the kernel, which reports a missing
    /// page instead of faulting (`copy_mapped`) and tells the write watch
    /// and the guards; the copy also ends the refreshes gathered so far.
    /// That is a kernel call for some 480 bytes, 14,042 times a frame in
    /// one run (6.8 MB; "moves 19 ms" with the refreshes' own reads).
    pub(crate) fn defer_copy(
        &self,
        into: *mut u8,
        source: *const u8,
        bytes: usize,
        why: StepSource,
    ) {
        self.push_changing(Step::TitleCopy(into as usize, source as usize, bytes, why));
    }

    /// Fills `bytes` bytes of the list's upload memory at `into` from title
    /// memory at `source` at the submission, or at the list's close on the
    /// recording thread when `crate::fillclose` holds it (a table's
    /// constant view whose source is in the transient pool).
    pub(crate) fn defer_fill(
        &self,
        into: *mut u8,
        source: *const u8,
        bytes: usize,
        why: StepSource,
    ) {
        // A piece's address is no memory to read: its system copy is.
        let reader = crate::pieces::PieceReader::Fill;
        let source = crate::pieces::readable(source as u64, bytes as u64, reader) as usize;
        let target = into as usize;
        let mut work = self.deferred();
        if !work.at_close.hold(target, source, bytes, why) {
            work.copies
                .push(Step::UploadFill(target, source, bytes, why));
        }
    }

    /// Diagnostics (`crate::constcheck`): a bind of `pipeline` has the card
    /// read `bytes` bytes of constants at title address `at` through the
    /// heap's view.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn heap_constants(&self, at: u64, bytes: u32, pipeline: usize) {
        let mut work = self.deferred();
        work.heap_constants.note(at, bytes, pipeline);
    }

    /// Diagnostics, with the fed heap checked (`crate::heapfeed::Reads`):
    /// a bind reads `bytes` bytes of the fed heap at title address `address`.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn fed_read(&self, address: u64, bytes: u64, why: crate::askwhy::Ask) {
        let mut work = self.deferred();
        work.fed_reads.note(address, bytes, why);
    }

    /// Brings `[address, address + len)` of host copy `copy` up to date at
    /// the submission, asked once until title memory may have changed, and
    /// holds the copy until the list is reset.
    pub(crate) fn defer_refresh(&self, copy: &Arc<Shadow>, address: usize, len: usize, why: Ask) {
        let mut work = self.deferred();
        if work.refreshed.insert(refresh_of(copy, address, len)) {
            work.copies
                .push(Step::Refresh(Arc::clone(copy), address, len, why));
        }
    }

    /// [`HostList::defer_refresh`] copying the range whole, exactly as
    /// asked (`Step::Exact`).
    pub(crate) fn defer_exact(&self, copy: &Arc<Shadow>, address: usize, len: usize, why: Ask) {
        let mut work = self.deferred();
        if work
            .refreshed
            .insert(refresh_of(copy, address, len | EXACT))
        {
            work.copies
                .push(Step::Exact(Arc::clone(copy), address, len, why));
        }
    }

    /// The list's shaders write `[address, address + len)` of host copy
    /// `copy`: back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(&self, copy: &Arc<Shadow>, address: usize, len: usize) {
        let step = Step::GpuWrite(Arc::clone(copy), address, len);
        self.deferred().copies.push(step);
    }

    /// Once the list has run, `rows` rows of `row` bytes go from `buffer`
    /// (256-byte pitched, `PlacedFootprint::host_rows`) to title memory at
    /// `dst`, `pitch` bytes apart. The list holds the buffer until its
    /// reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, shape: [usize; 3]) {
        let target = dst as usize;
        self.deferred().backs.push((buffer, target, shape));
    }

    /// For `crate::copyback`: by resource, the textures and their host
    /// copies that the list has moved into a write state since its reset.
    pub(crate) fn wrote(&self) -> Vec<(usize, Arc<crate::resource::HostTexture>)> {
        let work = self.deferred();
        work.wrote
            .iter()
            .map(|(&texture, copy)| (texture, Arc::clone(copy)))
            .collect()
    }

    /// For `crate::copyback`: texture copies into readback buffers that
    /// run behind this submission, counted once it has run (`read_backs`).
    pub(crate) fn defer_texture_backs(&self, copies: Vec<crate::copyback::Back>) {
        self.deferred().texture_backs.extend(copies);
    }

    /// For `crate::copyback`: the list writes `[start, start + len)` of
    /// the readback object whose host copy is `copy` (by shaders or by a
    /// copy into it), to be copied back behind its submission. Ranges of
    /// one object are kept merged.
    pub(crate) fn note_readback(&self, copy: &Arc<Shadow>, start: usize, len: usize) {
        let end = start.saturating_add(len);
        if end == start {
            return;
        }
        let mut work = self.deferred();
        let known = work
            .readbacks
            .iter_mut()
            .find(|object| Arc::ptr_eq(&object.shadow, copy));
        if let Some(object) = known {
            object.insert(start, end);
            return;
        }
        let first = WrittenRanges {
            shadow: Arc::clone(copy),
            spans: vec![(start, end)],
        };
        work.readbacks.push(first);
    }

    /// For `crate::copyback`: what [`HostList::note_readback`] gathered
    /// since the reset.
    pub(crate) fn readback_writes(&self) -> Vec<WrittenRanges> {
        let work = self.deferred();
        work.readbacks.to_vec()
    }

    /// For `crate::copyback`: readback objects' copies that run behind
    /// this submission, landed once it has run (`read_backs`).
    pub(crate) fn defer_readback_backs(&self, copies: Vec<crate::copyback::readbacks::Back>) {
        self.deferred().readback_backs.extend(copies);
    }

    #[cfg(test)]
    pub(crate) fn land_readbacks_now_for_test(&self) {
        super::write_back::read_backs(self);
    }

    /// Writes `what` (`bytes` bytes of it) to `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        let target = dst as usize;
        self.deferred().writes.push((target, what, bytes));
    }

    /// The list ends with a bottom-of-pipe value write that a queue may
    /// wait for (`crate::list` cuts it there): its submission signals the
    /// host queue's fence right behind it, and the write counts from there.
    pub(crate) fn close_at_write(&self) {
        let mut work = self.deferred();
        work.ends_at_write = true;
    }

    /// Whether [`HostList::close_at_write`] was said since the reset.
    pub(crate) fn closes_at_write(&self) -> bool {
        let work = self.deferred();
        work.ends_at_write
    }

    /// Runs `work` at the submission, in its place among the copies. It
    /// may write title memory, so refreshes after it copy again.
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        self.push_changing(Step::Run(Box::new(work)));
    }

    /// [`HostList::defer`] for work that writes host memory only.
    #[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        let step = Step::Host(Box::new(work));
        self.deferred().copies.push(step);
    }

    /// [`HostList::defer_host`] for work that reads title memory
    /// `[src, src + len)`: the late line and the relay wait for flights'
    /// writes there before it runs.
    pub(crate) fn defer_host_read(
        &self,
        src: *const u8,
        len: usize,
        work: impl Fn() + Send + 'static,
    ) {
        let step = Step::HostRead(src as usize, len, Box::new(work));
        self.deferred().copies.push(step);
    }
}
