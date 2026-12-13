//! What a command list asks of a copy while it is recorded: bring a range
//! up to date at submission, take a range by the engine's size, note that
//! shaders write a range, or only hold the copy. The work itself is
//! deferred to the list (`HostList`); here the ask is cut to the copy and
//! sent the right way for the copy's sort.

use std::sync::Arc;

use super::Shadow;
use crate::askwhy::Ask;
use crate::host::HostList;

/// How a list brings a range of a mirrored copy up to date.
#[derive(Clone, Copy)]
enum Take {
    /// The pages the title wrote since they were last copied.
    ByWatch,
    /// All of it, with nothing asked of guards or the write watch
    /// ([`Shadow::take_exact`]).
    Entire,
}

impl Shadow {
    /// `bytes` from `at`, no further than the copy's last byte. `at` lies in
    /// the copy.
    fn up_to_end(&self, at: u64, bytes: u64) -> u64 {
        bytes.min(self.start + self.len - at)
    }

    /// Notes that a window was used now, so that [`super::let_go_idle`]
    /// waits its idle time from this use. Called when the bind path reuses
    /// an answer of [`super::find`] it kept.
    pub(crate) fn reused_answer(&self) {
        self.window.then(|| crate::host::note_used(&self.used));
    }

    /// `list` uses `len` bytes at `address` again, having asked for them
    /// already with nothing emptied since (`HostList::refresh_epoch_key`). The
    /// list already holds and refreshes the copy, so all that is left is
    /// the window's use ([`Shadow::reused_answer`]) and, for a buffer object,
    /// noting a use made while a write lock on it is open: a lock can open
    /// between two uses.
    pub(crate) fn used_by(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: Ask) {
        self.reused_answer();
        self.open_lock_use(list, address, len, || self.up_to_end(address, len), ask);
    }

    /// For a buffer object's copy: a use by `list` of `asked` bytes at `at`
    /// while a write lock on the object is open is counted once per list,
    /// and in diagnostics told to the watched rings with the bytes the copy
    /// holds (`held`, worked out only there).
    fn open_lock_use(
        &self,
        list: &HostList,
        at: u64,
        asked: u64,
        held: impl FnOnce() -> u64,
        asker: Ask,
    ) {
        let Some(object) = &self.buffer_object else {
            return;
        };
        let counted = object.write_locked() && list.note_open_use(object);
        #[cfg(feature = "diagnostics")]
        if counted {
            crate::bufobj::rings::used(object, at, asked, held(), asker.asker_name());
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (counted, at, asked, held, asker);
    }

    /// When `list` is submitted, `len` bytes at `address` are brought up to
    /// date from title memory; the list keeps the copy alive until reset.
    /// `ask` says who asked and what the title declared (diagnostics,
    /// `crate::askwhy`).
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: Ask) {
        let _profiled = pegasus_tracy::zone_fine!("mirror: refresh asked");
        self.defer_take(list, address, len, ask, Take::ByWatch);
    }

    /// As [`Shadow::refresh`], but the range is taken whole, exactly as
    /// long as asked: a root view the engine sized (`crate::rootsize`).
    pub(crate) fn refresh_exact(
        self: &Arc<Self>,
        list: &HostList,
        address: u64,
        len: u64,
        asker: Ask,
    ) {
        let _profiled = pegasus_tracy::zone_fine!("mirror: exact refresh asked");
        self.defer_take(list, address, len, asker, Take::Entire);
    }

    /// Hands a refresh to `list`; a copy whose card buffer is the layer's is
    /// only held ([`Shadow::owned_use`]).
    fn defer_take(self: &Arc<Self>, list: &HostList, at: u64, bytes: u64, ask: Ask, mode: Take) {
        if self.only_held() {
            self.owned_use(list, at, bytes, ask);
            return;
        }
        let (from, count) = (at as usize, self.up_to_end(at, bytes) as usize);
        match mode {
            Take::ByWatch => list.defer_refresh(self, from, count, ask),
            Take::Entire => list.defer_exact(self, from, count, ask),
        }
    }

    /// Diagnostics for the bind path's repeat check (`crate::draw`): would a
    /// [`Shadow::refresh`] of these bytes add nothing to `list` now? Yes when
    /// the list asked for them since it last emptied its refreshes, or holds
    /// this copy whose card buffer is the layer's.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(self: &Arc<Self>, list: &HostList, at: u64, bytes: u64) -> bool {
        match self.gpu_only {
            true => list.holds_copy(self),
            false => list.refresh_asked(self, at as usize, self.up_to_end(at, bytes) as usize),
        }
    }

    /// `list` asks for `asked` bytes at `address` of a copy whose card
    /// buffer is the layer's ([`Shadow::only_held`]): nothing is refreshed,
    /// the list holds the copy until reset and its submission counts it as
    /// read (`HostList::hold_copy`). Returns whether this was the list's
    /// first hold. A buffer object also notes uses under an open write lock
    /// (`crate::bufobj::lock_epoch`); with its check on, the fed heap tells the
    /// list what was read; diagnostics note the rest as kept regions.
    pub(crate) fn owned_use(
        self: &Arc<Self>,
        list: &HostList,
        address: u64,
        asked: u64,
        asker: Ask,
    ) -> bool {
        let reach = self.up_to_end(address, asked);
        let first_hold = list.hold_copy(self);
        match (self.buffer_object.is_some(), self.heap_fed) {
            (true, _) => self.open_lock_use(list, address, asked, || reach, asker),
            #[cfg(feature = "diagnostics")]
            (false, true) => {
                crate::heapfeed::checking_feed().then(|| list.fed_read(address, reach, asker));
            }
            #[cfg(not(feature = "diagnostics"))]
            (false, true) => {}
            (false, false) => {
                #[cfg(feature = "diagnostics")]
                crate::regions::kept(address as usize, reach as usize);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (reach, asker);
        first_hold
    }

    /// Shaders recorded in `list` may write `len` bytes at `address`
    /// (unordered access). For a mirrored copy the range is deferred to the
    /// list: refreshes leave it alone until the submission ran and what the
    /// shaders wrote went back to title memory. Call after the refresh that
    /// gave the shaders their input.
    ///
    /// The card-only sorts keep what shaders write where it is, and the list
    /// only holds them: the fed heap as it is; a buffer object leaves its
    /// class (shader writes break its rule; it is mirrored from its next
    /// lookup); memory the GPU owns tells the pieces table, and a readback
    /// object's range is noted to be read back behind the submission.
    ///
    /// shortcut: a mirrored copy finds what shaders wrote by comparing
    /// against a snapshot taken per declared range and submission; a dirty
    /// mask kept on the GPU would spare that if big ranges make it slow.
    #[track_caller]
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let _profiled = pegasus_tracy::zone_fine!("mirror: shader writes declared");
        let bytes = self.left(address).min(len);
        let (from, count) = (address as usize, bytes as usize);
        if crate::pegasus_async::is_active() && count > 0 {
            use windows::core::Interface;
            list.note_gpu_write(
                self.buffer.as_raw() as usize,
                from,
                from.saturating_add(count),
            );
        }
        if self.mirrored() {
            list.defer_gpu_write(self, from, count);
            return;
        }
        // Card-only sorts: what the shaders write stays in the card buffer
        // and the list holds the copy.
        let object = self.buffer_object.as_ref();
        match (object, self.heap_fed) {
            (Some(leaving), _) => leaving.leave(crate::bufobj::Demotion::ShaderWrites),
            (None, true) => {}
            // Called here, not in a closure: it counts by its caller's place.
            (None, false) if self.pieces_slots => crate::pieces::gpu_written(address, bytes),
            (None, false) => {}
        }
        list.hold_copy(self);
        if self.heap_fed || object.is_some() {
            return;
        }
        self.copyback
            .is_some()
            .then(|| list.note_readback(self, from, count));
        #[cfg(feature = "diagnostics")]
        crate::regions::unbacked(from, count);
    }
}
