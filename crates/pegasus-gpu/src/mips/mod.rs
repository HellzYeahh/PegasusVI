//! Streamed mip levels, held on the card behind handles instead of in title
//! memory.
//!
//! The title streams a texture's levels into a range of its memory, keeps
//! the range's address in the texture's memory field (+0x18) and in a job
//! entry, and builds its views at that address. The front end replaces
//! those functions whole (the `mips.rs` of the `pegasus` app) and asks this
//! module for a handle wherever they asked the pager for a range. The bytes
//! pass through a transient buffer of ours while they are read
//! ([`landing`]), are detiled into upload memory and copied into a host
//! texture ([`detile`]), and the title's views of the texture become views
//! of the handle's texture.
//!
//! There are three kinds of handle. [`RangeKind::Whole`]: one level set loaded
//! whole into a range of its own, one handle per load. [`RangeKind::InPlace`]: a
//! texture's in-place memory from its first residency to its release, with
//! the level set moving underneath ([`set_levels`]). And loaded handles, for
//! textures placed whole with their resource ([`loaded`]). A piece of a
//! range is named by its offset from the value the memory field held; the
//! handle itself is never offset.
//!
//! Every function may run on any thread and none calls into the title or
//! takes a title lock. The title's mip functions call in from the stream
//! tick's thread under `g_tex_mip_lock`; view writers call from wherever a
//! texture is made or viewed.
//!
//! How a handle's levels change, and in what order, is in [`changes`]; the
//! store of finished textures and its memory ceiling in [`store`].
//!
//! **Order on the card.** Uploads, card copies and swaps go out as one list
//! in the order queued (`Host::texture_send`, ahead of the submission's own
//! lists). A change's uploads come before its swap, and its swap after the
//! swap of the change before it, so a card copy always follows its source's
//! uploads. Until the drain sends a new texture's copies, a slot made to
//! show the handle still finds the previous texture, whose copies went
//! ahead of everything since; a slot rebuilt for the new texture is held on
//! the old one until the new copies run ahead of every list that can read
//! it (`hold` in `crate::texevents`).
//!
//! **Locks.** One lock covers handles, buffers and the store. It is taken
//! before the registry's and the ops queue's locks, never under them.
//! Detiling runs with no lock held; its results are queued under the
//! handles' lock together with any finish they allow.
//!
//! **Release.** A released handle's state goes at once, and its registry
//! entry with it (`crate::texevents::handle_released`). Slots still showing
//! its texture keep it until their lists finish (`crate::texevents::linger`),
//! and the texture is retired once no list, slot or queued copy holds it
//! (`crate::host::retire`). Buffers of a released handle wait for their
//! bytes and are then dropped.
//!
//! **Doubts.** What the design takes from the title and might be wrong is
//! counted and logged once per kind in every build ([`report`]).

pub(crate) mod ahead;
mod changes;
mod decommit;
mod detile;
mod given_up;
mod gpu_detile;
mod handle;
mod landing;
mod loaded;
#[cfg(test)]
mod pins;
mod report;
mod stock;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{D3D12_PLACED_SUBRESOURCE_FOOTPRINT, ID3D12Resource};

pub(crate) use ahead::trim_to_pressure as trim_ahead_pool;
pub(crate) use changes::{HyperionCheckPair, JobGateGuard, hyperion_filled};
pub use changes::{
    begin_residency_job, cpu_image, finish_residency_job, hand_out, issued, reads_pending, release,
    set_levels, wants_reads,
};
pub(crate) use detile::{Piece, content_hash, copyable, layers};
pub use handle::{HANDLE, is_handle};
pub(crate) use handle::{RECORD_BITS, from_record, to_record};
pub use landing::{BufferClaim, ReadTarget, destination, landed, not_read, read_into};
pub(crate) use loaded::{
    HandleObject, arena_texture, given_up, object_asked, object_gone, object_mapped,
    placed_arena_textures, placed_pages, returned_bytes, sent,
};
pub use loaded::{
    LoadedPlacement, field_names, hand_out_loaded, is_loaded, level_image, memory_start,
    placed_row_prefix,
};
pub(crate) use report::{line, remade};
pub(crate) use stock::{
    kept_check as kept_check_active, stock_telemetry, store_check, store_idle_bytes,
};

use crate::{descriptor::View, texevents::RegistryTexture};
use changes::HandleState;
use report::{Doubt, Tally, doubt, tally};

/// The kind of range behind a handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeKind {
    /// A level set read whole into a fresh range: the levels from `first`,
    /// laid out from offset 0.
    Whole,
    /// The in-place memory of a texture: all levels where the full layout
    /// puts them, slice after slice; those from `first` on are resident.
    InPlace,
}

/// A range the title requests.
#[derive(Clone, Copy, Debug)]
pub struct RangeAsk {
    pub kind: RangeKind,
    /// The title's texinfo address, used only as a label.
    pub texinfo_label: usize,
    /// The class key (first qword of the class table entry).
    pub class_key: u64,
    /// The console description of the class's full texture, written by
    /// `tex_desc_to_d3d_desc_thunk` called with (class + 8, bind 8, swizzle
    /// allowed); the title's views carry the same.
    pub console_desc: [u32; 14],
    /// The first title level the range holds once its reads land.
    pub first_level: u32,
    /// Bytes the title asked its allocator for.
    pub size: u64,
    /// The title's CPU reads level 0 ([`cpu_image`]): a plain copy of it is
    /// kept when it is detiled.
    pub cpu_reads_level0: bool,
    /// A whole range holding the description's image as if it began at
    /// level `first` (each side halved `first` times, `first` fewer levels)
    /// instead of a prefix of the full image. The title's cube view of a
    /// whole range (`desc_rewrite_texture_srv_mip_range`, 0x144ECC6C6)
    /// expects its faces one such image apart.
    pub starts_at_first: bool,
    /// What names the content apart from the first level; none when the
    /// front end found no file record for the texinfo.
    pub content_name: Option<ContentName>,
    /// Global 64-bit texture identity hash (`rt.texinfo_name_hash`, matching
    /// `ETPF` `entry_hash` in `.pgtx` packs); `0` when unknown.
    pub name_hash: u64,
}

/// A mip texture's content apart from its first level: the hash of its mip
/// file's path (file record +36) and the texinfo's index in that file.
#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
pub struct ContentName {
    pub path_hash: u32,
    pub index: u32,
}

/// A plain image of one level of a texture: tight rows (of blocks, for a
/// compressed format), slices in order.
#[derive(Clone, Debug)]
pub struct PlainLevel {
    pub bytes: Arc<[u8]>,
    /// Width and height in texels, and the depth (of a volume) or slices.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Bytes per row in `bytes`, and rows per slice.
    pub row_len: u32,
    pub rows: u32,
}

/// Work for the drain (`Host::texture_send`), in queue order.
pub(crate) enum DrainStep {
    /// Detiled levels for a texture: each subresource's footprint in
    /// `buffer`. One destination texture per op.
    Upload {
        into: Arc<RegistryTexture>,
        buffer: ID3D12Resource,
        footprints: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    },
    /// Levels a change keeps, copied from the texture shown so far:
    /// (source subresource, destination subresource).
    Copy {
        from: Arc<RegistryTexture>,
        into: Arc<RegistryTexture>,
        subresources: Vec<(u32, u32)>,
    },
    /// From here `hosted` is `handle`'s texture: the copies before it go
    /// ahead of the submission whose drain takes it, and the handle's slots
    /// are rebuilt after them.
    Swap {
        handle: u64,
        hosted: Arc<RegistryTexture>,
    },
}

// SAFETY: Direct3D 12 resources may be used from any thread.
unsafe impl Send for DrainStep {}

static DRAIN: Mutex<Vec<DrainStep>> = Mutex::new(Vec::new());
/// Lock-free item count mirroring [`DRAIN`] so idle frames skip the mutex completely.
static DRAIN_LEN: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(super) fn push_drain(step: DrainStep) {
    let mut queue = DRAIN.lock().unwrap_or_else(|e| e.into_inner());
    queue.push(step);
    DRAIN_LEN.store(queue.len(), Ordering::Release);
}

#[inline]
pub(super) fn lock_drain_and_append(before_append: impl FnOnce(), ops: &mut Vec<DrainStep>) {
    let mut queue = DRAIN.lock().unwrap_or_else(|e| e.into_inner());
    before_append();
    queue.append(ops);
    DRAIN_LEN.store(queue.len(), Ordering::Release);
}

/// Everything queued for the submission about to start, in order.
/// Takes zero locks on idle ticks when nothing is queued.
pub(crate) fn take_queued() -> Vec<DrainStep> {
    if DRAIN_LEN.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut queue = DRAIN.lock().unwrap_or_else(|e| e.into_inner());
    DRAIN_LEN.store(0, Ordering::Release);
    std::mem::take(&mut *queue)
}

/// The handles, their transient buffers (by address), the store, and
/// deferred mip-shrink retention tracking.
#[derive(Default)]
struct Layer {
    table: handle::Table<HandleState>,
    pending: BTreeMap<usize, landing::Pending>,
    store: stock::Stock,
    given_up: given_up::GivenUpTracker,
}

impl Layer {
    /// The state of `handle` when it is a mip handle; [`Doubt::OtherKind`]
    /// for a loaded one.
    fn mip(&mut self, handle: u64) -> Result<&mut HandleState, Doubt> {
        let held = self.table.get(handle)?;
        if held.loaded.is_some() {
            return Err(Doubt::OtherKind);
        }
        Ok(held)
    }

    /// A handle for `held`; [`HANDLE`] itself (naming nothing) when every
    /// slot is taken.
    fn admit(&mut self, held: HandleState) -> u64 {
        match self.table.admit(held) {
            Ok(handle) => handle,
            Err(held) => {
                doubt(Doubt::Unknown, || {
                    "all handle slots are taken; giving out a handle that names nothing".to_owned()
                });
                changes::drop_users(&mut self.store, &held);
                HANDLE
            }
        }
    }

    /// `handle` is gone: its slot is free and any later use is stale. Its
    /// registry entry goes under this lock, so a change finishing on a worker
    /// finds no state and shows nothing at the handle again.
    fn evict(&mut self, gone: u64) {
        self.given_up.cancel(gone);
        self.table.evict(gone);
        crate::texevents::handle_released(gone);
    }
}

static LAYER: Mutex<Option<Layer>> = Mutex::new(None);
/// Set when [`trim_given_up`] fires from `resident::apply_state` while the calling
/// thread (or a concurrent thread) already holds [`LAYER`] — e.g. when `with_layer`
/// queries `cardmem::figures()` inside `Stock::unified_ceiling()` or `Stock::look()`.
/// Drained cleanly right before releasing [`LAYER`] in [`with_layer`] so re-entrant
/// pressure transitions can never self-deadlock.
static PENDING_GIVEN_UP_TRIM: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn with_layer<T>(work: impl FnOnce(&mut Layer) -> T) -> T {
    let mut guard = LAYER.lock().unwrap_or_else(|e| e.into_inner());
    let layer = guard.get_or_insert_with(Layer::default);
    let out = work(layer);
    let deferred_jobs = if PENDING_GIVEN_UP_TRIM.swap(false, std::sync::atomic::Ordering::AcqRel) {
        let ceiling = layer.store.unified_ceiling();
        changes::collect_overflow_shrink_jobs(layer, ceiling, 16)
    } else {
        Vec::new()
    };
    stock::sync_idle_mirrors(
        &layer.store,
        layer.given_up.len(),
        layer.given_up.total_bytes(),
    );
    drop(guard);
    if !deferred_jobs.is_empty() {
        given_up::dispatch_async_shrinks(deferred_jobs);
    }
    out
}

/// Evaluates the unified retention cap (`Stock` + `given_up`) under current VRAM
/// pressure and dispatches asynchronous shrink jobs off `LAYER` lock if over cap.
///
/// Uses `try_lock()` because `resident::apply_state()` can invoke this re-entrantly
/// from inside `cardmem::figures()` while the same thread already holds `LAYER`
/// (e.g. inside `mips::changes::issued()` -> `Stock::unified_ceiling()` or `Stock::look()`).
/// If `LAYER` is busy, records `PENDING_GIVEN_UP_TRIM` for immediate drain before the
/// active `with_layer` call releases `LAYER`.
pub(crate) fn trim_given_up() {
    let jobs = match LAYER.try_lock() {
        Ok(mut guard) => {
            let layer = guard.get_or_insert_with(Layer::default);
            let ceiling = layer.store.unified_ceiling();
            let jobs = changes::collect_overflow_shrink_jobs(layer, ceiling, 16);
            stock::sync_idle_mirrors(
                &layer.store,
                layer.given_up.len(),
                layer.given_up.total_bytes(),
            );
            jobs
        }
        Err(std::sync::TryLockError::Poisoned(e)) => {
            let mut guard = e.into_inner();
            let layer = guard.get_or_insert_with(Layer::default);
            let ceiling = layer.store.unified_ceiling();
            let jobs = changes::collect_overflow_shrink_jobs(layer, ceiling, 16);
            stock::sync_idle_mirrors(
                &layer.store,
                layer.given_up.len(),
                layer.given_up.total_bytes(),
            );
            jobs
        }
        Err(std::sync::TryLockError::WouldBlock) => {
            PENDING_GIVEN_UP_TRIM.store(true, std::sync::atomic::Ordering::Release);
            return;
        }
    };
    if !jobs.is_empty() {
        given_up::dispatch_async_shrinks(jobs);
    }
}

/// Snapshot of deferred mip-shrink retention counters.
#[allow(dead_code)]
pub(crate) fn given_up_telemetry() -> given_up::GivenUpTelemetry {
    with_layer(|layer| layer.given_up.telemetry())
}

/// (live handles, buffers awaiting bytes), for the periodic line.
#[cfg(feature = "diagnostics")]
fn census_of_handles() -> (usize, usize) {
    with_layer(|layer| (layer.table.live(), layer.pending.len()))
}

/// The title's view write for a texture whose memory field holds a handle:
/// the arguments of the console's device method 0x230 as the title's view
/// writer built them: `texture` is the texture's description, `words` the
/// view's (the handle sits in words 10 and 11 in place of an address), and
/// `target` the descriptor slot. The slot is written at the next submission
/// after the texture's copies; a handle without a texture yet, or one this
/// layer does not know, gets a null descriptor.
///
/// # Safety
/// Both descriptions must be readable for the call, and `target` must be a
/// descriptor slot of the title's or 0.
pub unsafe extern "system" fn view(
    texture: *const [u32; 14],
    words: *const [u32; 16],
    target: u64,
) {
    let (resource, desc, slot) = (texture, words, target);
    if desc.is_null() || resource.is_null() {
        doubt(Doubt::Unknown, || {
            "a view of a handle came without a description".to_owned()
        });
        return;
    }
    // SAFETY: readable for the call, by the caller's promise.
    let (texture, words) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    view_of(&texture, &words, slot, false);
}

/// [`view`]; also reached through device method 0x230 called with a handle
/// (`via_device`: a view writer the front end leaves alone; counted).
pub(crate) fn view_of(texture: &[u32; 14], words: &[u32; 16], target: u64, via_device: bool) {
    let _zone = pegasus_tracy::zone_fine!("mips: viewing a handle");
    let (resource, desc, slot) = (texture, words, target);
    let handle = u64::from(desc[11]) << 32 | u64::from(desc[10]);
    tally(
        if via_device {
            Tally::DeviceViews
        } else {
            Tally::ViewsWritten
        },
        1,
    );
    let first = crate::resource::first_mip(desc);
    with_layer(|layer| {
        let held = match layer.table.get(handle) {
            Ok(state) => state,
            Err(why) => return doubt(why, || format!("view of {handle:#x} into slot {slot:#x}")),
        };
        if crate::resource::placed_desc_key(resource) != held.key {
            let (texinfo, class, own) = (held.range.texinfo_label, held.range.class_key, held.key);
            doubt(Doubt::OtherDesc, || {
                format!(
                    "view of handle {handle:#x} (texinfo {texinfo:#x}, class {class:#x}) described as {resource:x?} \
                     rather than {own:x?}"
                )
            });
        }
        // The title moved to levels below those shown that a change still
        // in flight brings: their reads have not all landed.
        let shown = held.showing.as_ref().map(|s| s.first);
        if let Some(shown) = shown
            && shown > first
            && held.open_changes.iter().any(|c| c.first <= first)
        {
            doubt(Doubt::Unlanded, || {
                format!(
                    "view of handle {handle:#x} from level {first} before its reads landed (shown from {shown})"
                )
            });
        }
    });
    if target != 0 {
        crate::descriptor::write_mip_view(target, View::Placed(false, *texture, *words));
    }
}

#[cfg(test)]
mod trim_reentrancy_tests {
    use super::*;

    #[test]
    fn trim_given_up_reentrant_inside_with_layer_never_deadlocks_and_drains_on_exit() {
        PENDING_GIVEN_UP_TRIM.store(false, std::sync::atomic::Ordering::SeqCst);
        with_layer(|_layer| {
            // Simulates `Stock::unified_ceiling()` / `Stock::look()` -> `cardmem::figures()`
            // -> `resident::apply_state()` -> `mips::trim_given_up()` while this thread
            // already holds `LAYER`. Must NOT deadlock; must defer via `PENDING_GIVEN_UP_TRIM`.
            trim_given_up();
            assert!(
                PENDING_GIVEN_UP_TRIM.load(std::sync::atomic::Ordering::Acquire),
                "re-entrant trim_given_up must arm deferred trim flag instead of deadlocking"
            );
        });
        assert!(
            !PENDING_GIVEN_UP_TRIM.load(std::sync::atomic::Ordering::Acquire),
            "with_layer must drain deferred trim flag before returning"
        );
    }
}
