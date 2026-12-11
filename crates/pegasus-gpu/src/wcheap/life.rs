//! A heap buffer's creation and release: its final ranges, the takes over
//! its memory, and the `crate::bufobj` objects there.

use std::sync::atomic::Ordering::Relaxed;

use crate::finals::{self, EndReason, FinalKind};

use super::{BORROWED_WATCHED, LOST_RELEASES, TitleResource, allocated, birth};

/// What a freshly created heap buffer is, for its final ranges.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fate {
    /// The GPU's: nothing refreshes its copy, so nothing is final.
    GpuOwned,
    /// A `crate::bufobj` object: likewise.
    ClassObject,
    /// Filled with initial data: final from now on.
    MadeFinal,
    /// A bare allocation: whatever was final there belonged to an older
    /// buffer (whose release should already have ended it).
    Bare,
}

/// `gbuf_create_resource` returned true for `buffer` after allocating its
/// memory; `filled`: it copied initial data in.
pub fn created(buffer: TitleResource, filled: bool) {
    let object_here = birth::object_at_return(&buffer);
    let own_take = hand_back_stale_takes(&buffer);
    let (base, size) = (buffer.address, buffer.bytes);
    if base == 0 || size == 0 || !buffer.from_this_heap() {
        return;
    }
    let Some(limit) = base.checked_add(size) else {
        return;
    };
    if !crate::regions::in_wc_heap(base, size) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    super::tally::forget_ended(base, limit);
    let gpu = own_take.is_some() && crate::regions::in_taken(base, size);
    let fate = match (gpu, object_here, filled) {
        (true, _, _) => Fate::GpuOwned,
        (false, true, _) => Fate::ClassObject,
        (false, false, true) => Fate::MadeFinal,
        (false, false, false) => Fate::Bare,
    };
    #[cfg(feature = "diagnostics")]
    note_creation(&buffer, limit, filled, gpu);
    if fate == Fate::MadeFinal {
        let how = "a creation with initial data";
        finals::make(FinalKind::WriteCombined, base, limit, base, how);
    } else {
        finals::end(base, limit, EndReason::FreshBuffer);
    }
    #[cfg(feature = "diagnostics")]
    {
        let tally = &super::tally::TALLY;
        match fate {
            Fate::MadeFinal => {
                tally.made_by_creation[0].fetch_add(1, Relaxed);
                tally.made_by_creation[1].fetch_add(size as u64, Relaxed);
            }
            Fate::Bare => {
                tally.bare_creations.fetch_add(1, Relaxed);
            }
            Fate::GpuOwned | Fate::ClassObject => {}
        }
    }
}

/// Diagnostics: the new buffer enters the registry; a taken ring member's
/// title bytes are hashed as the creation leaves them.
#[cfg(feature = "diagnostics")]
fn note_creation(buffer: &TitleResource, limit: usize, filled: bool, gpu: bool) {
    let member = birth::ring_member();
    use crate::writers::caller_chain;
    super::book::enter(buffer.address, limit, || super::BookEntry {
        bytes: buffer.bytes,
        bind_flags: buffer.bind_flags,
        had_initial_data: filled,
        gpu_owned: gpu,
        in_ring: member,
        creator: caller_chain(),
        ..Default::default()
    });
    if gpu && member {
        super::check::hash_now(buffer.address);
    }
}

/// At the return of a creation that allocated `buffer`'s memory (bit 2 of
/// mem_flags is set only then), in either heap: the start of the take
/// this creation made, if any.
///
/// Takes live only in the two heaps (taken buffers and readback objects in
/// the write-combined one, readback objects in the coherent ones), and the
/// title only allocates memory no live buffer holds. So any other take
/// still standing over the new memory lost its release: the title reused
/// the memory, and the take is handed back (counted; expected never). A
/// creation that did not allocate can rightly lie over a take, since its
/// memory is the caller's; it is left alone.
fn hand_back_stale_takes(buffer: &TitleResource) -> Option<usize> {
    let own = birth::own_take();
    if buffer.address == 0 || buffer.bytes == 0 || !allocated(buffer.memory_flags) {
        return own;
    }
    let found = crate::regions::taken_meeting(buffer.address, buffer.bytes);
    for old in found.into_iter().filter(|&old| Some(old) != own) {
        // A readback object's entry goes with its take, as at a release.
        crate::copyback::readbacks::released(old);
        crate::regions::untake(old);
        crate::shadow::let_go_taken(old as u64);
        let earlier = LOST_RELEASES.fetch_add(1, Relaxed);
        if earlier == 0 {
            stale_take_said(old, buffer);
        }
    }
    own
}

fn stale_take_said(old: usize, new: &TitleResource) {
    const TEXT: &str = concat!(
        "a buffer was created over a buffer the GPU owns whose release was not seen: ",
        "the old one is given back (said once; counted)",
    );
    tracing::warn!(
        taken = format_args!("{old:#x}"),
        memory = format_args!("{:#x}", new.address),
        len = new.bytes,
        bind = format_args!("{:#x}", new.bind_flags),
        "{TEXT}"
    );
}

/// `gbuf_release_parts` is about to return the buffer memory at `memory`
/// (cpu_kind `kind`) to its heap: its final ranges end.
pub fn released(memory: usize, kind: u8) {
    let Some(base) = std::num::NonZeroUsize::new(memory).map(|m| m.get()) else {
        return;
    };
    // A `crate::bufobj` object in either heap goes, in its class or not,
    // however it was registered.
    if let Some(gone_object) = crate::bufobj::released(base) {
        crate::shadow::let_go_object(&gone_object);
    }
    #[cfg(feature = "diagnostics")]
    crate::bufobj::seen::gone(base, false);
    // A readback object in either heap stops being the GPU's.
    let readback = crate::copyback::readbacks::released(base);
    if readback {
        crate::regions::untake(base);
        crate::shadow::let_go_taken(base as u64);
        #[cfg(feature = "diagnostics")]
        super::registry().remove(&base);
        return;
    }
    if kind >= 2 {
        return;
    }
    let was_taken = crate::regions::untake(base);
    if was_taken {
        crate::shadow::let_go_taken(base as u64);
    }
    #[cfg(feature = "diagnostics")]
    {
        if was_taken {
            super::tally::TALLY.taken_released.fetch_add(1, Relaxed);
        }
        super::registry().remove(&base);
        super::tally::TALLY.releases.fetch_add(1, Relaxed);
        super::tally::forget_ended_of(base);
    }
    finals::end_origin(FinalKind::WriteCombined, base, EndReason::BufferFreed);
}

/// The hook that reports [`buffer_releasing`] is in place.
pub fn release_hook_installed() {
    BORROWED_WATCHED.store(true, Relaxed);
}

/// `gbuf_release(buffer)` is about to run for `buffer`. Memory the
/// creation did not allocate never reaches `gbuf_release_parts`, so the
/// `crate::bufobj` object on such borrowed memory goes here.
pub fn buffer_releasing(buffer: TitleResource) {
    let base = buffer.address;
    if base == 0 || allocated(buffer.memory_flags) {
        return;
    }
    if let Some(borrowed_object) = crate::bufobj::released_borrowed(base) {
        crate::shadow::let_go_object(&borrowed_object);
    }
    #[cfg(feature = "diagnostics")]
    crate::bufobj::seen::gone(base, true);
}
