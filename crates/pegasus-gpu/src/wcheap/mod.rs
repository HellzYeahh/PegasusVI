//! Buffers in the title's write-combined heap, as the title's own buffer
//! functions describe them.
//!
//! Where the memory comes from: `gbuf_create_resource` (0x14006DC20) gets a
//! buffer's memory through `xmem_alloc_gpu_memory` (0x142474690), which
//! serves cpu_kind 0 and 1 (the low two bits of mem_flags) from
//! `xmem_alloc_from_wc_heap`; mem_flags bit 2 records that the creation
//! did the allocating. The memory goes back through `gbuf_release_parts`
//! (0x144FAFE10), which is given its address.
//!
//! When the CPU writes it: always inside a window that `tex_unlock`
//! (0x144E8ABE0) closes. The window is a `gbuf_ring_lock_write`
//! (0x145121550) or a `tex_lock` (0x145121690), or the copy of initial
//! data inside the creation itself. The unlock is handed the whole lock
//! (its pointer and size, which cover the buffer); the title never fills
//! in a narrower written range.
//!
//! What we do with that. `pegasus_game::hooks` detours those functions per
//! build and calls in here:
//! - [`locked`]: a lock that may write ends the heap's final ranges under
//!   it (`crate::finals`, class `Class::WcHeap`) and opens a window.
//! - [`unlocking`]: when the last opener of a write lock (mode 2) closes,
//!   the locked part of the buffer turns final under a new generation.
//! - [`created`]: initial data makes the buffer final; a bare allocation
//!   ends what was final there, as does [`released`].
//!
//! Only ranges inside the heap's reservation
//! (`crate::regions::in_wc_heap`) are touched; nothing changes for memory
//! the title never told us about.
//!
//! Buffers the GPU owns ("taken"). A buffer that `gbuf_create_resource`
//! allocates here with an unordered-access bind (0x80) or a copy
//! destination bind (0x104, 0x108) belongs to the GPU from its creation to
//! its release, like the alias pool (`crate::regions::take`). It is left
//! to title memory when it is a readback ring (`(mem_flags >> 3) & 2`) or
//! a member of a ring that `gbuf_ring_fill` (0x1424959D0) builds, with
//! three exceptions ([`taken_rings_making`]): the shallow-water rings
//! (`sub_145D158A0`, never written or locked by the CPU after creation),
//! the ray-tracing instance rings (`gbuf_rtobj_create_instance_rings_q`),
//! and the rings of `gbuf_ring_create_rw_uav3_q` (ring 14AB1A5A8+0x10 and
//! the per-view record writer's ring). The CPU fills those under the ring
//! lock and unlocks before the reading work is recorded; shaders update
//! them in place and the CPU never reads them back. Members of the rec64
//! ring (`gbuf_rec64_ring_create`, bind 0x108, written whole by the CPU,
//! only read by the GPU) are `crate::bufobj` objects instead
//! ([`object_rings_making`]).
//!
//! The decision is made when the layer registers the buffer's resource
//! inside the creation ([`creating`] first, then [`registering`] from
//! `crate::shadow::register`), before any copy or view of it exists. Its
//! card copy is never refreshed, snapshotted, compared or written back;
//! the initial data and the whole buffer at every write unlock go up from
//! title memory before the next submission (`crate::shadow::owned_sends`).
//! The release hands the range back and lets the copy go.
//!
//! Diagnostics builds also keep a registry of the heap's buffers
//! ([`registry`], read by `crate::askwhy`), count every event for the frame
//! lines ([`report`]) and hash the taken ring members' title bytes at each
//! of their events and once a frame between them ([`check`]); a hash that
//! moves without an event is a CPU write we did not see.
//! `PEGASUS_WCHEAP_FINAL_CHECK=1` makes `crate::finals` verify that final
//! bytes stay put.

use std::sync::atomic::{AtomicBool, AtomicU64};

mod birth;
#[cfg(any(test, feature = "diagnostics"))]
mod book;
mod life;
mod window;

#[cfg(feature = "diagnostics")]
pub(crate) mod check;
#[cfg(feature = "diagnostics")]
mod tally;

#[cfg(test)]
mod pins;

#[cfg(feature = "diagnostics")]
pub(crate) use birth::creation_under_way;
pub(crate) use birth::registering;
pub use birth::{create_ended, created_borrowed, creating};
pub use birth::{current_ring_context, object_rings_making, ring_filling, taken_rings_making};
#[cfg(feature = "diagnostics")]
pub(crate) use book::seen_any;
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) use book::{BookEntry, meeting, registry};
pub use life::{buffer_releasing, created, release_hook_installed, released};
#[cfg(feature = "diagnostics")]
pub(crate) use tally::{ended_by_us, refresh, report, states};
pub use window::{locked, unlocking};

/// The unordered-access bind flag: shaders write the buffer.
const UAV_BIND: u16 = 0x80;

/// A title buffer object (`rage_gpu_buffer`) read at a hook: mem_flags at
/// +0x10, the memory pointer at +0x18, element count at +8 times stride at
/// +0xC for the length, bind flags at +0xE.
#[derive(Clone, Copy, Debug)]
pub struct TitleResource {
    pub memory_flags: u16,
    /// Bind flags; 0x80 is unordered access. Only the diagnostics read it
    /// (`crate::askwhy`).
    pub bind_flags: u16,
    pub address: usize,
    /// Count times stride, in bytes.
    pub bytes: usize,
}

impl TitleResource {
    /// The format field (`memory_flags & 0x1F80`, format << 7) says texture;
    /// `tex_lock` and `tex_unlock` branch on the same test.
    fn is_texture(&self) -> bool {
        texture_format(self.memory_flags)
    }

    /// The creation allocated this memory (bit 2) and took it from this
    /// heap (cpu_kind 0 or 1).
    #[allow(clippy::wrong_self_convention)]
    fn from_this_heap(&self) -> bool {
        allocated(self.memory_flags) && cpu_kind(self.memory_flags) < 2
    }
}

/// A title lock record (`rage_tex_lock`: pointer +0, size +0x18, resource
/// +0x30, mode +0x3C) as a hook sees it.
#[derive(Clone, Copy, Debug)]
pub struct TitleLock {
    pub address: usize,
    pub bytes: usize,
    /// The title's lock mode: read 1, write 2, read-write 3, discard 4,
    /// no-overwrite 5.
    pub mode: u8,
    /// `None` when the lock names no resource.
    pub locked_resource: Option<TitleResource>,
}

/// Where the ring functions find their per-thread inputs in the title, for
/// the diagnostic that watches the two rings locked across the render
/// frame (`crate::bufobj`, diagnostics builds).
#[derive(Clone, Copy, Debug)]
pub struct RingInputs {
    /// Slot of the thread's TLS array that holds the title's static TLS
    /// block, as `pegasus_loader::title_tls_index` gives it.
    pub tls_slot: Option<u32>,
    /// Offset of the thread's flags byte in that block (+0x12D8) and the
    /// bits the ring functions test (6 picks the snapshot counter over the
    /// live one).
    pub flags_offset: usize,
    pub flags_bits: u8,
    /// Addresses of the live game tick count (a dword) and of the pointer
    /// to the snapshot count.
    pub live_tick_at: usize,
    pub snapshot_tick_at: usize,
}

fn cpu_kind(flags: u16) -> u16 {
    flags & 0b11
}

fn allocated(flags: u16) -> bool {
    flags & 0b100 != 0
}

/// Bit 4 of mem_flags: bit 2 of the GPU kind (`mem_flags >> 3`), a
/// readback buffer.
fn readback_mark(flags: u16) -> bool {
    flags & 0x10 != 0
}

fn texture_format(flags: u16) -> bool {
    flags & 0x1F80 == 0x980
}

/// Binds that let the GPU write the buffer: unordered access, or one of
/// the two copy-destination binds the title uses.
fn gpu_write_bind(binds: u16) -> bool {
    matches!(binds, 0x104 | 0x108) || binds & UAV_BIND != 0
}

/// `r` lies wholly in one range the GPU took.
fn gpu_owned(r: &TitleResource) -> bool {
    r.bytes != 0
        && crate::regions::touches_taken(r.address, r.bytes)
        && crate::regions::in_taken(r.address, r.bytes)
}

/// Read locks seen on buffers the GPU owns since the start; expected 0.
static TAKEN_READ_LOCKS: AtomicU64 = AtomicU64::new(0);

/// Creations over a take whose release never came, since the start;
/// expected 0 ([`created`] hands the old take back).
static LOST_RELEASES: AtomicU64 = AtomicU64::new(0);

/// Set once the hook on `gbuf_release` is in place: only then are
/// buffers on borrowed memory registered ([`buffer_releasing`]).
static BORROWED_WATCHED: AtomicBool = AtomicBool::new(false);

/// Called once, before the title runs: where the open-lock diagnostic
/// reads the title's thread state.
pub fn watch_rings(config: RingInputs) {
    #[cfg(feature = "diagnostics")]
    crate::bufobj::rings::watch(config);
    #[cfg(not(feature = "diagnostics"))]
    {
        let _unused = config;
    }
}

/// Diagnostics: `gbuf_ring_lock_write` succeeded on one of the two watched
/// rings. `global` is the image offset of its global, `ring_at` the ring,
/// `index` the locked member's index among the `members` members whose
/// memory is in `memory` (if it is one of them), and `after` the ring's
/// counter (ring+0x20) once locked.
pub fn watched_ring_locked(
    global: usize,
    ring_at: usize,
    index: Option<u8>,
    memory: [usize; 3],
    members: u8,
    after: u64,
) {
    #[cfg(feature = "diagnostics")]
    crate::bufobj::rings::opened(global, ring_at, index, memory, members, after);
    #[cfg(not(feature = "diagnostics"))]
    {
        let _unused = (global, ring_at, index, memory, members, after);
    }
}

/// `crate::shadow::register` found another title buffer still registered
/// over one being taken and dropped it; `had_copy` says it had a card copy.
pub(crate) fn stale_entry(had_copy: bool) {
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        let [dropped, with_copy] = &tally::TALLY.stale_entries;
        dropped.fetch_add(1, Relaxed);
        with_copy.fetch_add(u64::from(had_copy), Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _unused = had_copy;
    }
}
