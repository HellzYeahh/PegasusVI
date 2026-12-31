//! The shader-visible descriptor heaps the host binds in place of the
//! title's (decision 0007, step 3).
//!
//! A view heap keeps the title's slots at the title's indices: host slot
//! `i` is made from whatever the title wrote to its slot `i`, when it writes
//! it (view creation, descriptor copies), so that an index a shader
//! computes into the heap finds the same view. Past the title's slots come
//! the host's own: one null slot, the single slots lists take (`ring`), the
//! staged views (`super::stage`), and null slots up to the clamp shaders
//! apply (`layout`). A sampler heap keeps the title's samplers likewise and
//! is filled up to the most a shader can index.
//!
//! The parts:
//! - `layout`: how big a view heap is and where its regions begin;
//! - `create`: making a heap and filling it with nulls;
//! - `ring`: the dynamic slots lists take and give back;
//! - `slots`: per-slot bookkeeping, the side tables shaders read, the raw
//!   views of the host's own slots;
//! - `mirror`: making a title slot from the title's record;
//! - `make`, `bufview`, `texview`, `nulls`: the host descriptor a view
//!   becomes, buffers, textures and nulls;
//! - `classify`: which views are of buffers and how their elements count.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize};

use windows::Win32::Graphics::Direct3D12::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

mod bufview;
mod classify;
mod create;
mod layout;
mod make;
mod mirror;
mod nulls;
mod ring;
mod slots;
mod texview;

#[cfg(feature = "diagnostics")]
pub(crate) mod drawstat;

#[cfg(test)]
mod pins;
#[cfg(test)]
mod regressions;

#[cfg(feature = "diagnostics")]
pub(super) use bufview::shifts_line;
pub(super) use bufview::{NotFed, fed_bytes, write_shift};
pub(crate) use bufview::{
    ShiftTable, buffer_copy, buffer_copy_and_watch, buffer_copy_by, buffer_range,
};
pub(crate) use classify::{PromotedTextureCheck, classify_promoted_texture, is_texture_view};
pub(crate) use layout::{PORTABLE_VIEWS, UNCAPPED_VIEWS, near_heaps, probe_view_limit, title_end};
pub(super) use make::make;
pub(crate) use make::{ClearUavTarget, make_clear_uav};
pub(super) use nulls::null_for;
#[cfg(feature = "diagnostics")]
pub(crate) use texview::kept_texture_check;
pub(crate) use texview::{
    TextureHostObjects, TextureInUse, in_texture, placed_texture, texture_use, view_words,
};

/// On whose behalf a title slot's host slot is being made
/// ([`HostHeap::mirror_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MirrorCause {
    /// The title's own write of the slot's record (a device call that makes
    /// or copies a view), on the writing thread.
    Write,
    /// A draw that reads the slot through a table, or a pass made for one.
    Draw,
    /// The drain at submission time, once the fills queued ahead of that
    /// submission's lists have been sent (`super::mirror_now`).
    Drain,
}

/// Since the start: buffer views left null because the host would refuse
/// them (`bufview`).
pub(crate) static REFUSED_VIEWS: AtomicU64 = AtomicU64::new(0);

/// Since the start: title view slots written with a view the title placed
/// over a texture's memory, and with a view of a texture object
/// (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: view slots the title gave back to its
/// pool ([`HostHeap::buffer_slot_freed`]), then those of them that held a
/// buffer view.
pub(crate) static FREED_SLOTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Diagnostics: one past the highest title slot a device call wrote (0
/// when none was), then how many writes fell at or past the host's title
/// slots.
#[cfg(feature = "diagnostics")]
pub(crate) static DEVICE_WRITES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the host device has been removed, with its reason: lets a pass
/// that makes many views name the one after which the device went.
pub(crate) fn device_removed() -> Option<String> {
    let device = &host()?.device;
    // SAFETY: a query with no arguments.
    let state = unsafe { device.GetDeviceRemovedReason() };
    state.err().map(|error| error.to_string())
}

/// How many lock stripes guard the per-slot records; a power of two
/// (`crate::pegasus_record::made_stripe_index`). An earlier performance
/// pass measured this count: recording threads on different slots almost
/// never meet.
const STRIPES: usize = 512;

/// One stripe lock on a cache line of its own, so that neighbouring
/// stripes taken by different threads do not share a line.
#[repr(align(64))]
struct Stripe(Mutex<()>);

/// Where a heap lies: its first CPU handle, its first shader-visible
/// handle, and the bytes from one slot to the next.
struct HeapPlace {
    cpu: usize,
    gpu: u64,
    step: u32,
}

/// What each title slot was last made from, behind the stripe locks.
struct Records {
    stripes: Box<[Stripe]>,
    /// Per title slot, the key (generation over view index) of the record
    /// it was last built from. 0 means null or deferred; [`mirror::MOVED_ON`]
    /// means a hold keeps it on a view the record has since stopped naming.
    made: Box<[AtomicU64]>,
    /// The null the slot holds now (`nulls::kind`), so that writing the
    /// same null again costs no driver call.
    null: Box<[AtomicU8]>,
}

impl Records {
    /// The stripe lock that guards slot `index`.
    fn stripe(&self, index: u32) -> &Mutex<()> {
        &self.stripes[crate::pegasus_record::made_stripe_index(index, STRIPES)].0
    }
}

/// Number of non-overlapping slot-range stripes guarding [`BufferSlots`].
const BUFFER_STRIPES: usize = 4;

/// One cache-line-aligned slot-range stripe of [`BufferSlots`].
#[repr(align(64))]
#[derive(Default)]
struct BufferStripe {
    /// The buffer-view slots in this stripe's ascending slot range.
    set: Mutex<std::collections::BTreeSet<u32>>,
    /// Slots in this stripe that changed since [`HostHeap::buffer_changes`].
    changed: Mutex<std::collections::HashSet<u32>>,
    /// Lock-free hint of whether `changed` is non-empty.
    changed_count: AtomicUsize,
}

/// The title slots holding buffer views, for shaders that pick buffers out
/// of the whole heap: such a view gets its host slot (and its memory a host
/// copy) only when something reads it.
struct BufferSlots {
    /// Width of each stripe in title slots (non-overlapping ascending ranges).
    stripe_width: u32,
    stripes: [BufferStripe; BUFFER_STRIPES],
    /// One bit per title slot mirroring `set`, read without a lock, so
    /// that writing a slot that never held a buffer view takes no lock.
    bits: Box<[AtomicU64]>,
}

impl BufferSlots {
    fn new(title_slots: u32) -> Self {
        Self {
            stripe_width: title_slots.div_ceil(BUFFER_STRIPES as u32).max(1),
            stripes: std::array::from_fn(|_| BufferStripe::default()),
            bits: (0..title_slots.div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect(),
        }
    }

    #[inline]
    fn stripe(&self, slot: u32) -> &BufferStripe {
        let idx = ((slot / self.stripe_width) as usize).min(BUFFER_STRIPES - 1);
        &self.stripes[idx]
    }
}

/// The tables shaders read beside a view heap, both of
/// `pegasus_shader::emit::SLOT_STRIDES_COUNT` dwords in memory the CPU
/// writes and the card reads.
#[derive(Default)]
struct SideTables {
    /// The bytes per element of the buffer view in each title slot
    /// (`pegasus_shader::emit::SLOT_STRIDES`): the buffer, its GPU address
    /// and the address of its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// What each dword of `strides` holds, in ordinary memory, so that a
    /// write of the value already there does not touch write-combined
    /// memory (empty when the view mirror's fast path is off).
    strides_held: Box<[AtomicU32]>,
    /// The bytes by which the raw buffer view in each host slot begins
    /// before the title's view it stands for
    /// (`pegasus_shader::emit::SLOT_SHIFTS`): the buffer, its GPU address
    /// and the table's writer.
    shifts: Option<(ID3D12Resource, u64, std::sync::Arc<ShiftTable>)>,
}

/// A view heap's heap view: one raw view of the title's graphics heap as it
/// is fed in the card's memory (`crate::heapfeed`), made once at the first
/// dynamic slot ([`HostHeap::heap_view`]).
#[derive(Default)]
struct HeapView {
    /// The title addresses it shows: start, then end. The end is written
    /// last and read first; 0 there means not made yet, and `u64::MAX` as
    /// the start that it never will be.
    range: [AtomicU64; 2],
    /// Under this lock: whether making it was tried.
    tried: Mutex<bool>,
}

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    place: HeapPlace,
    pub(in super::super) sampler: bool,
    /// Stable identifier of the owning title [`super::Heap`] (`0` if standalone).
    title_heap_id: usize,
    /// Paired CPU-only (`D3D12_DESCRIPTOR_HEAP_FLAG_NONE`) shadow descriptor heap
    /// holding `count` title slots so hardware `CopyDescriptorsSimple` transfers
    /// remain 100% D3D12-legal on all hardware (NVIDIA, AMD, Intel Arc, Debug Layer).
    shadow: Option<(ID3D12DescriptorHeap, usize)>,
    /// Stage `43B` multi-vendor lock-free native heap mapping (`None` if disabled).
    pub(crate) native_map: Option<std::sync::Arc<crate::native_desc::NativeHeapMapping>>,
    /// Title slots this heap mirrors: the title's own count, cut to the
    /// host's title region when the host caps heap sizes.
    count: u32,
    records: Records,
    /// The host resource each slot shows, held for as long as it does:
    /// shaders index heaps directly, so a slot the title has not written
    /// since it released a resource may still be read, and a released host
    /// resource read on the card is a page fault (the console reads stale
    /// memory instead). Title slots, then the dynamic ones.
    kept: Vec<Mutex<Option<ID3D12Resource>>>,
    ring: ring::SlotRing,
    tables: SideTables,
    buffers: BufferSlots,
    heap_view: HeapView,
    /// Diagnostics: per slot (title, then dynamic), why the view it was last
    /// made from reads nothing (`crate::nullviews`; 0 when it reads).
    #[cfg(feature = "diagnostics")]
    null_why: Vec<AtomicU8>,
}

impl Drop for HostHeap {
    fn drop(&mut self) {
        if self.title_heap_id != 0 {
            crate::native_desc::unregister_heap(self.title_heap_id);
        }
    }
}

/// Reason codes for a buffer view's host slot reading nothing, in the
/// numbering `crate::nullviews` uses (they start at 10, after the texture
/// reasons). In order: the memory has no host copy; a typed view that does
/// not line up with the elements of a copy that is its own buffer; the same
/// inside the fed heap where no buffer holds those bytes on the element's
/// grid (`crate::shadow::Shadow::on_element`); a typed view in a typeless
/// format; zero elements; no element inside the copy; a raw view the host
/// rejects; any other view the host rejects (format, stride); unordered
/// access to a copy shaders cannot write. Two more never come out of
/// [`super::make`]: a view kept structured because its bytes do not start
/// on a 16-byte boundary of the copy (not null, but read through raw
/// handles, `crate::nullviews::MISMATCH`), and a root view off 16 bytes
/// whose program does not bias its offsets (`crate::draw`, root SRVs).
pub(crate) mod buffer_null_notes {
    const FIRST: u8 = 10;
    pub(crate) const NO_COPY: u8 = FIRST;
    pub(crate) const OFF_ELEMENT: u8 = FIRST + 1;
    pub(crate) const OFF_ELEMENT_NO_ALIAS: u8 = FIRST + 2;
    pub(crate) const TYPELESS: u8 = FIRST + 3;
    pub(crate) const EMPTY_RANGE: u8 = FIRST + 4;
    pub(crate) const PAST_END: u8 = FIRST + 5;
    pub(crate) const RAW_REFUSED: u8 = FIRST + 6;
    pub(crate) const REFUSED: u8 = FIRST + 7;
    pub(crate) const NOT_WRITABLE: u8 = FIRST + 8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const STRUCTURED_OFF_16: u8 = FIRST + 9;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ROOT_OFF_16: u8 = FIRST + 10;
}
