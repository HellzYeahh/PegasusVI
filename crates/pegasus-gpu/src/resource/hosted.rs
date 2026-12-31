//! A title texture's host side: its host copy (and a depth texture's
//! twin), made on the texture's first use, and what is known of where its
//! contents come from.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::*;

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
pub(crate) type Made = (Arc<HostTexture>, Option<Arc<Twin>>);

/// How many title textures have had a copy made on the host so far (for
/// the memory line).
pub(crate) static HOST_COPIES_MADE: AtomicU64 = AtomicU64::new(0);

// What [`HostSide::notes`] can say of a texture.
/// Making its copy failed once; it is not tried again.
const REFUSED: u8 = 1;
/// `texture_at` made it, for views the title placed in memory.
const PLACED: u8 = 2;
/// The title's events (`crate::texevents`) say when its contents change.
/// Its copy is uploaded whole from title memory when made (the memory holds
/// what the last event left) and again at every event (an Unmap after a
/// write lock, the video write-back). Set when the title creates a texture
/// object it fills, and for textures `texture_at` makes over such an
/// object's memory.
const EVENTED: u8 = 4;
/// A copy or resolve on the host wrote it (`crate::texture::host_written`),
/// so what it holds lives on the card and not in title memory.
const HOST_WRITTEN: u8 = 8;
/// The title wrote it through a lock even though its contents are the
/// host's (by its flags, or [`HOST_WRITTEN`]). From that Unmap on, its lock
/// writes count as its content events (`crate::texevents` `lock_written`),
/// and a copy made later is uploaded from its memory. Without one it stays
/// the host's.
const LOCKED: u8 = 16;

/// A title texture's side on the host. The copy waits for the texture's
/// first use instead of being made with it: before its world drew a first
/// frame the title had created 3,871 textures (9.2 GB on the host), of
/// which a frame's lists use a few hundred, on a 12 GB card. The texture's
/// memory is the title's either way; its copy costs the card's.
pub(super) struct HostSide {
    /// The copy (and twin), once made; removed only when the title
    /// releases the resource.
    pub(super) made: Mutex<Option<crate::native_book::book::Binding<Made>>>,
    /// The layout the title created the texture in (a
    /// `D3D12_BARRIER_LAYOUT`; a legacy state is turned into its layout),
    /// and the clear value it gave.
    layout: u32,
    clear: Option<[u32; 5]>,
    /// [`REFUSED`], [`PLACED`], [`EVENTED`], [`HOST_WRITTEN`], [`LOCKED`].
    notes: Notes,
    /// The formats of the castable list the title gave (device method
    /// 0x3f8, `create_committed3`); the copy is made castable to these as
    /// well (`crate::formatviews`).
    pub(super) casts: Box<[u32]>,
}

impl HostSide {
    /// Nothing made yet, for a texture created in `layout` with the clear
    /// value at `clear` (5 words: a format, then colour or depth and
    /// stencil; or null) and the title's castable formats `title_casts`.
    pub(super) fn waiting(layout: u32, clear: *const c_void, title_casts: &[u32]) -> HostSide {
        // SAFETY: the title passes a whole clear value or null.
        let clear =
            (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() });
        HostSide {
            made: Mutex::new(None),
            layout,
            clear,
            notes: Notes::none(),
            casts: title_casts.into(),
        }
    }

    /// The texture was made for views placed in memory (`texture_at`).
    pub(super) fn mark_placed(&self) {
        self.notes.set(PLACED);
    }

    /// Its contents come from the title's events from now on.
    pub(super) fn mark_evented(&self) {
        self.notes.set(EVENTED);
    }

    /// Whether it was made for views placed in memory.
    pub(super) fn placed(&self) -> bool {
        self.notes.has(PLACED)
    }

    /// The host wrote it (an object at a loaded handle, from its making).
    pub(super) fn mark_host_written(&self) {
        self.notes.set(HOST_WRITTEN);
    }

    /// The copy, if it was made; asking does not make it.
    fn copy(&self) -> Option<Arc<HostTexture>> {
        let side = self.made.lock().unwrap_or_else(|e| e.into_inner());
        side.as_ref()
            .map(|binding| Arc::clone(&binding.get(false).0))
    }
}

/// Where a title texture comes from, for the counts the texture events
/// keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MadeBy {
    /// Created by the title at an address of its own (device method 0x428);
    /// it has tiled the first contents there before calling.
    Address,
    /// Committed (method 0x3f8): our memory, all zeros until the title
    /// writes it after a Map.
    Committed,
    /// In one of our heaps.
    Heap,
    /// Made by `texture_at` for views placed over an object's memory.
    PlacedView,
}

impl MadeBy {
    pub(crate) fn slot(self) -> usize {
        usize::from(self as u8)
    }

    /// How a report line names it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn words(self) -> &'static str {
        const WORDS: [&str; 4] = [
            "the title's object at an address",
            "committed",
            "placed in a heap",
            "made for placed views at an object's memory",
        ];
        WORDS[self.slot()]
    }
}

/// Where texture `object` comes from.
pub(crate) fn creation(object: This) -> MadeBy {
    let entry = resource(object);
    match &entry.backing {
        Backing::Committed(_) => MadeBy::Committed,
        Backing::Placed { .. } => MadeBy::Heap,
        Backing::Address(_) if entry.host.placed() => MadeBy::PlacedView,
        // An object at a loaded handle stands where the title's object at
        // its texture would; it has neither memory nor events.
        Backing::Address(_) | Backing::Handle(_) => MadeBy::Address,
    }
}

/// Whether the title's texture events say when `object`'s contents change
/// ([`EVENTED`]).
pub(crate) fn evented(object: This) -> bool {
    !object.is_null() && resource(object).host.notes.has(EVENTED)
}

/// Whether `object` is a texture object the title created at an address
/// itself (`ADDRESSED`): `textures_at` its address lists what its events
/// reach.
pub(crate) fn addressed(object: This) -> bool {
    if object.is_null() {
        return false;
    }
    let entry = resource(object);
    matches!(entry.backing, Backing::Address(_)) && !entry.host.placed()
}

/// The title created texture `this` (by `kind`). If it fills the texture
/// itself, the title's events tell its contents from now on ([`EVENTED`]).
/// For an object at an address, the textures `texture_at` already made for
/// views placed inside its memory follow the same events; this creation is
/// the first event, so those of them with a copy are uploaded now.
pub(super) fn evented_from_creation(object: This, kind: MadeBy) {
    if object.is_null() || !resource(object).is_texture() {
        return;
    }
    let entry = resource(object);
    crate::texevents::object_created(object, kind);
    if !fills(&entry.desc) {
        return;
    }
    entry.host.mark_evented();
    if !matches!(kind, MadeBy::Address) {
        return;
    }
    let reach = footprint(&entry.desc).map_or(0, |f| f.size);
    for view in placed::placed_at(entry.data() as u64)
        .into_iter()
        .map(|p| p as This)
    {
        if !within(view, reach) {
            continue;
        }
        resource(view).host.mark_evented();
        if let Some(copy) = host_copy_made(view) {
            crate::texevents::object_made(view, &copy);
        }
    }
}

/// Whether placed texture `view` fits in the first `size` bytes from where
/// it starts.
pub(super) fn within(view: This, size: u64) -> bool {
    footprint(&resource(view).desc).is_some_and(|own| own.size <= size)
}

/// Whether `texture_at` made `object` for views placed in memory, rather
/// than the title making it as an object.
pub(crate) fn made_for_views(object: This) -> bool {
    !object.is_null() && resource(object).host.placed()
}

/// Whether the contents of a texture described by `desc` come from title
/// memory: the host neither renders to it nor writes it (none of the
/// target, depth and unordered access flags). Such a copy can always be
/// made again from the memory; any other texture's contents live only on
/// the host.
pub(super) fn fills(desc: &ResourceDesc) -> bool {
    const GPU_WRITTEN: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & GPU_WRITTEN == 0
}

/// Whether the title itself fills texture `this` ([`fills`]).
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// The title wrote `object`, a texture whose contents are the host's,
/// through a lock: from now on its lock writes are content events
/// ([`LOCKED`]). Returns whether this was the first such write.
pub(crate) fn follow_locks(object: This) -> bool {
    !object.is_null() && !resource(object).host.notes.set(LOCKED)
}

/// If a lock's write of texture `this` cannot reach its copy, why: it is a
/// depth texture (the host copies depth only as whole subresources, and a
/// depth texture shaders write has a twin such a copy would miss; the
/// title locks none of them to write), or it has several samples (a copy
/// from a buffer cannot reach those).
pub(crate) fn lock_excluded(object: This) -> Option<&'static str> {
    const DEPTH: u32 = 0x2;
    let asked = &resource(object).desc;
    match (asked.flags & DEPTH != 0, asked.sample_count > 1) {
        (true, _) => Some("depth"),
        (false, true) => Some("multisampled"),
        (false, false) => None,
    }
}

/// Texture `object`'s description in the words a log line uses:
/// dimension, width x height x depth or layers, levels, format, flags,
/// samples.
pub(crate) fn shape(object: This) -> String {
    // Host dimensions 2, 3 and 4 are the 1D, 2D and 3D textures.
    const FIRST_TEXTURE: u32 = 2;
    const NAMES: [&str; 3] = ["1D", "2D", "3D"];
    let asked = &resource(object).desc;
    let kind = asked
        .dimension
        .checked_sub(FIRST_TEXTURE)
        .and_then(|at| NAMES.get(at as usize).copied())
        .unwrap_or("?");
    let (wide, tall, layers, levels) = (
        asked.width,
        asked.height,
        asked.depth_or_array_size,
        asked.mip_levels,
    );
    format!(
        "{kind} {wide}x{tall}x{layers} levels {levels} format {} flags {:#x} samples {}",
        asked.format, asked.flags, asked.sample_count
    )
}

/// Whether `this` is a texture still without a copy that may yet get one
/// (copies are made on first use). A descriptor slot given a view of such a
/// texture waits for it (`crate::descriptor::make_waiting`).
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    r.is_texture()
        && !r.host.notes.has(REFUSED)
        && r.host
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
/// The making happens under the side's lock, so a thread that asks finds
/// the copy fed once its upload is queued.
pub(super) fn hosted(this: This, make: bool) -> Option<Made> {
    let r = resource(this);
    if !r.is_texture() {
        return None;
    }
    let mut side = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if side.is_none() {
        if !make || r.host.notes.has(REFUSED) {
            return None;
        }
        let Some(fresh) = make_host_side(this, r) else {
            r.host.notes.set(REFUSED);
            return None;
        };
        // When the title's events (or, for a texture the host writes, the
        // title's lock writes) say what it holds, the new copy is uploaded
        // whole from title memory now, before the next submission, and
        // kept fed after that.
        if r.host.notes.has(EVENTED) || r.host.notes.has(LOCKED) {
            crate::texevents::object_made(this, &fresh.0);
        }
        let handle = *r.native_texture.lock().unwrap_or_else(|e| e.into_inner());
        *side = Some(crate::native_book::book::Binding::new(
            crate::native_book::book::Kind::Texture,
            0,
            fresh,
            handle,
        ));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    side.as_ref().map(|binding| binding.get(make).clone())
}

/// The host copy of title texture `this` (`r`) and its twin, made in the
/// layout the title created the texture in, as the host has that layout
/// (`crate::barriers`): the title's barriers of it start there.
fn make_host_side(this: This, r: &Resource) -> Option<Made> {
    let clear = r.host.clear.as_ref().map_or(std::ptr::null(), |value| {
        std::ptr::from_ref(value).cast::<c_void>()
    });
    let twinned = depth_access(&r.desc) == DepthAccess::Twin;
    let layout = crate::barriers::made_in(r.host.layout, twinned);
    // A title's object at an address may be a member of the alias pool,
    // placed in its heap (`crate::poolheap`).
    let pool_member = match r.backing {
        Backing::Address(at) if !r.host.placed() => at as usize,
        _ => 0,
    };
    let (texture, casts, pooled) =
        host_texture(&r.desc, layout, clear, Some(&r.host.casts), pool_member)?;
    // A better name than `host_texture` gave: which title object it copies,
    // and the name the title gave that, for reports of faults on the card.
    crate::host::name(&texture, || {
        let titled = crate::object::title_name(this)
            .map(|n| format!(" \"{n}\""))
            .unwrap_or_default();
        let asked = &r.desc;
        format!(
            "title texture {this:p} {}x{} f{} flags {:#x}{titled}",
            asked.width, asked.height, asked.format, asked.flags
        )
    });
    let twin = twin_texture(&r.desc, &texture);
    // A line for each depth texture with unordered access, with the address
    // that target dumps and captured frames' command lists name.
    if asks_depth_and_unordered(&r.desc) {
        tracing::debug!(
            resource = ?this,
            desc = ?r.desc,
            twin = twin.is_some(),
            "depth textures: made one that also has unordered access"
        );
    }
    let copy = HostTexture::of_title(texture, layout, fills(&r.desc), pooled, casts);
    HOST_COPIES_MADE.fetch_add(1, Relaxed);
    Some((Arc::new(copy), twin))
}

/// The title stated that texture `stated`'s memory was written while it had
/// no copy (`crate::texevents` `feed`), or a slot made during a
/// submission's drain found it without one (`crate::descriptor`
/// `stated_late`). If slots are waiting for its copy, the copy is made now
/// and filled from that memory. Returns whether it was made. `stated` may
/// already be gone (whoever found it does not hold it), so it is looked up
/// under the lock of the table of textures, which a texture leaves before
/// it is freed.
pub(crate) fn host_copy_stated(stated: This) -> bool {
    let key = stated as usize;
    with_live_texture(key, || {
        crate::descriptor::waits(key) && host_waits(stated) && hosted(stated, true).is_some()
    })
    .unwrap_or(false)
}

/// `this`'s host side, if `this` is not null; made now if `make`.
fn side_of(this: This, make: bool) -> Option<Made> {
    if this.is_null() {
        None
    } else {
        hosted(this, make)
    }
}

/// The copy of title texture `this`, if it was made, without making it:
/// for diagnostics, whose looking must not count as a use.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_made<'a>(this: This) -> Option<&'a ID3D12Resource> {
    let (copy, _) = side_of(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&copy.texture) })
}

/// The host card's copy of a title resource, if it has one, made now if
/// this is the texture's first use ([`HostSide`]). Asking counts as a use;
/// what must not, asks `host_made`.
pub(crate) fn host_resource<'a>(this: This) -> Option<&'a ID3D12Resource> {
    let (copy, _) = side_of(this, true)?;
    // SAFETY: the resource keeps its copy until the title releases it, and
    // lists and slots that use the texture keep it alive past that.
    Some(unsafe { &*std::ptr::from_ref(&copy.texture) })
}

/// A title texture's copy, shared, for a list to hold.
pub(crate) fn host_copy(this: This) -> Option<Arc<HostTexture>> {
    side_of(this, true).map(|(copy, _)| copy)
}

/// A title texture's copy and twin together, made now if this is its first
/// use ([`hosted`]), so that one use can pass both to the steps that need
/// them. Asking counts as a use.
pub(crate) fn host_side(object: This) -> Option<Made> {
    side_of(object, true)
}

/// A title texture's copy if it was made; asking does not make it.
pub(crate) fn host_copy_made(this: This) -> Option<Arc<HostTexture>> {
    side_of(this, false).map(|(copy, _)| copy)
}

/// Whether a copy or resolve on the host wrote texture `object`
/// ([`HOST_WRITTEN`]). `object` is alive.
pub(crate) fn host_wrote(object: This) -> bool {
    !object.is_null() && resource(object).host.notes.has(HOST_WRITTEN)
}

/// A copy or resolve on the host writes texture `object`; returns whether
/// none had before.
pub(crate) fn note_host_written(object: This) -> bool {
    !object.is_null() && !resource(object).host.notes.set(HOST_WRITTEN)
}

/// Diagnostics: whether the title's events feed a texture's copy (`None`
/// if it has none), without the asking counting as a use.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_copy_fed(object: This) -> Option<bool> {
    match object.is_null() {
        true => None,
        false => fed_if_made(object),
    }
}

/// Whether the title's events feed `this`'s copy, asked under its side's
/// lock (`None`: no copy); looking is no use.
#[cfg(feature = "diagnostics")]
pub(super) fn fed_if_made(this: This) -> Option<bool> {
    let side = resource(this)
        .host
        .made
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    side.as_ref()
        .map(|binding| binding.get(false).0.event_fed())
}

/// The copy of `this` if made, looked at under its side's lock only
/// (`textures_at`, `describe_at`: looking is no use).
pub(super) fn copy_if_made(this: This) -> Option<Arc<HostTexture>> {
    resource(this).host.copy()
}
