//! The tables that find title textures after the fact: every texture
//! alive, the textures the host writes by the address of their memory, and
//! the title's own texture objects by the address it created them at. A
//! texture leaves every table, under the table's lock, before it is freed:
//! whoever looks at a texture through a table does so under that lock.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use super::*;

/// The keys (addresses of the objects) of the textures in a table.
type Keys = BTreeSet<usize>;

/// Every title texture alive (not buffers): for the statements that find a
/// texture by its key after the fact ([`host_copy_stated`]) and the memory
/// line.
static TEXTURES: Mutex<Keys> = Mutex::new(BTreeSet::new());

/// Fast-reject count of live title buffer `Resource` objects in [`BUFFERS`].
static BUFFER_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Every live title buffer `Resource` object, keyed by object pointer (`usize`),
/// storing `(guest_va, total_bytes)`. Allows barrier resolution to look up a
/// buffer's address span without dereferencing arbitrary title pointers.
static BUFFERS: RwLock<Option<HashMap<usize, (u64, u64)>>> = RwLock::new(None);

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). The
/// last one made at an address is the one found there.
static TARGETS_AT: Mutex<BTreeMap<u64, usize>> = Mutex::new(BTreeMap::new());

/// The texture objects the title made at addresses of its own
/// ([`create_at_address`]), keyed by that address.
pub(super) static ADDRESSED: Mutex<BTreeMap<u64, Vec<usize>>> = Mutex::new(BTreeMap::new());

/// The objects the title made at `address`, in the locked table
/// `addressed`.
fn objects_in(addressed: &BTreeMap<u64, Vec<usize>>, address: u64) -> &[usize] {
    addressed.get(&address).map_or(&[], Vec::as_slice)
}

/// A table, locked; a panic of another holder does not keep it.
fn locked<T>(table: &Mutex<T>) -> MutexGuard<'_, T> {
    table.lock().unwrap_or_else(|e| e.into_inner())
}

/// Every title texture alive, locked.
pub(super) fn textures() -> MutexGuard<'static, Keys> {
    locked(&TEXTURES)
}

/// Title texture `r` was made: into the table of textures and, if the
/// host writes it, the table of those by address.
pub(super) fn enter_texture(r: &Resource) {
    textures().insert(r.key());
    if !fills(&r.desc) {
        let start = r.data() as u64;
        locked(&TARGETS_AT).insert(start, r.key());
        answer_changed(start);
    }
}

/// Title buffer `r` was made: record its `(guest_va, bytes)` span for safe
/// non-dereferencing lookup by barrier translation.
pub(super) fn enter_buffer(r: &Resource) {
    let mut guard = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    map.insert(r.key(), (r.data() as u64, r.desc.width));
    BUFFER_COUNT.store(map.len(), Ordering::Release);
    crate::shadow::bump_barrier_epoch();
}

/// Title buffer `key` is being freed: remove it from [`BUFFERS`].
pub(super) fn leave_buffer(key: usize) {
    let mut guard = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut() {
        if map.remove(&key).is_some() {
            BUFFER_COUNT.store(map.len(), Ordering::Release);
            crate::shadow::bump_barrier_epoch();
        }
    }
}

/// Safe non-dereferencing lookup of a live title buffer's `(guest_va, total_bytes)`
/// by its opaque COM pointer key (`object: usize`). Returns `None` if `object`
/// is zero, unknown, a texture, or already released.
#[inline]
pub(crate) fn buffer_span_safe(object: usize) -> Option<(u64, u64)> {
    if object == 0 || BUFFER_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let guard = BUFFERS.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.get(&object).copied()
}

/// The title created texture object `object` at `address` itself.
pub(super) fn enter_addressed(address: u64, object: usize) {
    locked(&ADDRESSED).entry(address).or_default().push(object);
    answer_changed(address);
}

/// Title texture `r` is being freed: out of every table first (and its
/// events' bookkeeping told between the first and the others).
pub(super) fn leave(r: &Resource) {
    let key = r.key();
    textures().remove(&key);
    crate::texevents::object_released(std::ptr::from_ref(r).cast());
    if !fills(&r.desc) {
        let mut targets = locked(&TARGETS_AT);
        let start = r.data() as u64;
        // (Another texture made there since owns the address now.)
        if targets.get(&start) == Some(&key) {
            targets.remove(&start);
            answer_changed(start);
        }
    }
    // One the title created at an address (those `texture_at` makes are
    // marked placed).
    if let Backing::Address(start) = r.backing
        && !r.host.placed()
    {
        let start = start as u64;
        let mut addressed = locked(&ADDRESSED);
        let now_empty = addressed.get_mut(&start).is_some_and(|there| {
            there.retain(|&o| o != key);
            there.is_empty()
        });
        if now_empty {
            addressed.remove(&start);
            answer_changed(start);
        }
    }
}

/// For `this`, a texture `texture_at` made for a view the title placed in
/// memory: the title texture the host writes that occupies the same memory,
/// if it has the same size, levels and layers and texels of the same width.
/// On the console the view simply reads that texture. The title packs
/// light as R9G9B9E5 into R32_UINT textures from compute shaders (which
/// cannot write R9G9B9E5) and samples them through R9G9B9E5 views placed at
/// the same addresses: the sky, the sky and light probes, the bounced light
/// the lighting pass adds. On the host those are two textures, the shaders'
/// output is in only one, and the other holds title memory nothing writes,
/// so everything read through such a view came out black. Textures of
/// several levels or layers are included: the screen probes' light atlas
/// has four levels, the camera's sky light cache six layers, the cloud and
/// sky tables are volumes. At first only single-level, single-layer ones
/// were matched, and the passes reading the others saw unwritten memory
/// (the sky light cache's second stage wrote zeros from a first stage that
/// held light). With `crate::formatviews`, a view whose format pair the
/// table casts becomes a view of the written texture itself ([`cast_view_at`])
/// and gets no texture of its own.
pub(crate) fn alias_of(this: This) -> Option<This> {
    if this.is_null() {
        return None;
    }
    let view = resource(this);
    if !view.host.placed() || !fills(&view.desc) || !counted_single_sample(&view.desc) {
        return None;
    }
    // The written texture is looked at under the table's lock.
    let targets = locked(&TARGETS_AT);
    let found = *targets.get(&(view.data() as u64))? as This;
    same_shape(&resource(found).desc, &view.desc).then_some(found)
}

/// Whether `asked` is a texture with a stated number of levels and layers
/// and a single sample. (0 levels means a full chain, which is left out.)
fn counted_single_sample(asked: &ResourceDesc) -> bool {
    asked.dimension != BUFFER
        && asked.mip_levels > 0
        && asked.depth_or_array_size > 0
        && asked.sample_count < 2
}

/// Whether `drawn`, a texture the host writes, and `viewed`, the texture of
/// a view placed in its memory, agree in dimension, size, levels and layers
/// and have uncompressed texels of the same width ([`alias_of`],
/// [`cast_view_at`]).
fn same_shape(drawn: &ResourceDesc, viewed: &ResourceDesc) -> bool {
    const DEPTH: u32 = 0x2;
    // Cheapest first: the format questions are asked only of a match.
    counted_single_sample(drawn)
        && (drawn.dimension, drawn.width, drawn.height)
            == (viewed.dimension, viewed.width, viewed.height)
        && (drawn.mip_levels, drawn.depth_or_array_size)
            == (viewed.mip_levels, viewed.depth_or_array_size)
        && drawn.flags & DEPTH == 0
        && target_format(drawn.format) == drawn.format
        && element(drawn.format)
            .is_some_and(|texel| texel.1 == 1 && Some(texel) == element(viewed.format))
}

/// Why a view placed over a texture the host writes, in a format the pair
/// table casts that texture to (`crate::formatviews`), still goes through
/// the copy ([`cast_view_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViaCopy {
    /// The shapes differ in a way [`alias_of`] would not accept either.
    ShapeDiffers,
    /// The texture's copy cannot be viewed in that format: made before the
    /// rule, without the host's say, or refused.
    NoCast,
}

/// For a view placed at `address` over a texture described by the words
/// `view_words`, in the view's format `format`: the texture the host writes
/// at that address, provided the pair table casts its format to `format`
/// (`crate::formatviews`). `Ok` gives that texture and its copy (made now if
/// needed, since only then is it known whether the copy is castable),
/// castable to `format` and shaped as [`alias_of`] wants, so the view is
/// made of it. `Err` says why the view stays with the copy. `None`: there is
/// no such pair at the address.
pub(crate) fn cast_view_at(
    address: u64,
    view_words: &[u32; 14],
    format: u32,
) -> Option<Result<(This, Arc<HostTexture>), ViaCopy>> {
    // SAFETY: 56 bytes in the description's layout.
    let viewed = unsafe { view_words.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let judged = {
        let targets = locked(&TARGETS_AT);
        let there = *targets.get(&address)? as This;
        let own = &resource(there).desc;
        if !crate::formatviews::pair(own.format, format) {
            return None;
        }
        let fitting = fills(&viewed) && counted_single_sample(&viewed) && same_shape(own, &viewed);
        if fitting {
            Ok(there)
        } else {
            Err(ViaCopy::ShapeDiffers)
        }
    };
    let drawn = match judged {
        Ok(there) => there,
        Err(why) => return Some(Err(why)),
    };
    // shortcut: like `alias_of`'s answer, the texture is used after the
    // table's lock is released. That holds because the title releases a
    // texture only once the lists using it have run, and places new views
    // over it after.
    let castable = hosted(drawn, true)
        .map(|(copy, _)| copy)
        .filter(|copy| copy.cast_formats().contains(&format));
    Some(castable.map(|copy| (drawn, copy)).ok_or(ViaCopy::NoCast))
}

/// A title texture whose memory begins at a given address
/// ([`textures_at`]).
pub(crate) struct TextureAt {
    /// The resource: an object the title made there, or one `texture_at`
    /// made for views placed there. Only a key once the lock it was found
    /// under is released.
    pub(crate) resource: This,
    /// Whether `texture_at` made it (otherwise it is the title's object).
    pub(crate) for_views: bool,
    pub(crate) desc: ResourceDesc,
    /// Its copy, if one exists (looking does not make one).
    pub(crate) host: Option<Arc<HostTexture>>,
}

/// The textures whose memory begins at `address` and which the title fills
/// ([`fills`]): the objects it made there, and the textures views placed
/// there go through (`texture_at`, one per description). The video planes'
/// write-back (`crate::texevents`) needs the latter, since draws sample a
/// plane through a view placed at its address.
pub(crate) fn textures_at(start: u64) -> Vec<TextureAt> {
    let entry_for = |key: usize, for_views: bool| {
        let object = key as This;
        TextureAt {
            resource: object,
            for_views,
            desc: resource(object).desc,
            host: copy_if_made(object),
        }
    };
    // Those for placed views are kept for the run (`placed::placed_at`).
    let mut found: Vec<TextureAt> = placed::placed_at(start)
        .into_iter()
        .map(|key| entry_for(key, true))
        .collect();
    {
        let addressed = locked(&ADDRESSED);
        let objects = objects_in(&addressed, start);
        found.extend(objects.iter().map(|&key| entry_for(key, false)));
    }
    found.retain(|one| fills(&one.desc));
    found
}

/// Which kind of texture object [`object_at`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectThere {
    /// A texture the host writes.
    HostTarget,
    /// An object the title made at that address.
    TitleObject,
}

/// Which title texture object, if any, has its memory at `address`: one the
/// host writes (target, depth or unordered access) wherever its memory
/// lies, else one the title made there ([`create_at_address`]). A view
/// placed over that memory shows the object's contents, and its events are
/// the object's (`crate::texevents`).
pub(crate) fn object_at(start: u64) -> Option<ObjectThere> {
    // The two tables are asked one after the other, never both locked.
    if locked(&TARGETS_AT).contains_key(&start) {
        return Some(ObjectThere::HostTarget);
    }
    locked(&ADDRESSED)
        .contains_key(&start)
        .then_some(ObjectThere::TitleObject)
}

/// [`object_at`] may answer differently for `address` from now on (with
/// the title's texture events, and with `crate::formatviews` a view there
/// in another format may now show another texture or none), so a staged
/// view of a placed texture there (`crate::descriptor::stage`) is remade at
/// its next use.
fn answer_changed(start: u64) {
    crate::descriptor::stage::changed(start, start + 1);
}

/// Diagnostics: everything known about the textures whose memory begins at
/// `address`, and about `viewed`, the resource a slot's view names: the
/// title's objects there, a texture the host writes there, and the
/// textures made for views placed there; for each its description, where
/// it came from, whether the title's events feed it and its copy, whether
/// the host wrote it, and its maps and unmaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_at(start: u64, viewed: Option<This>) -> String {
    use std::fmt::Write;
    let about = |this: This| {
        let asked = &resource(this).desc;
        let copy = fed_if_made(this).map_or("none", |fed| ["not fed", "fed"][usize::from(fed)]);
        let (wide, tall, layers) = (asked.width, asked.height, asked.depth_or_array_size);
        let (format, levels, flags) = (asked.format, asked.mip_levels, asked.flags);
        let filled_by = if fills(asked) {
            "the title fills it"
        } else {
            "the host writes it"
        };
        let events = if evented(this) {
            "from the title's events"
        } else {
            "not from the title's events"
        };
        let came = creation(this).words();
        let host_wrote = crate::texture::host_wrote(this as usize);
        let mapped = crate::texevents::seen(this);
        format!(
            "{this:?} {wide}x{tall}x{layers} format {format} levels {levels} flags {flags:#x} ({came}; {filled_by}), \
             contents {events}, host copy {copy}, the host wrote it {host_wrote}, {mapped}"
        )
    };
    let mut text = String::from(match object_at(start) {
        Some(ObjectThere::TitleObject) => "the title's object lies there",
        Some(ObjectThere::HostTarget) => "a texture the host writes lies there",
        _none => "no texture object lies there",
    });
    let not_viewed = |key: usize| Some(key as This) != viewed;
    // The viewed texture and the title's objects under their tables' locks;
    // the textures for placed views are kept for the run.
    if let Some(slot) = viewed {
        let alive = textures();
        if alive.contains(&(slot as usize)) {
            let _ = write!(text, "; the slot's view names {}", about(slot));
        }
    }
    {
        let addressed = locked(&ADDRESSED);
        let objects = objects_in(&addressed, start);
        for &key in objects.iter().filter(|&&key| not_viewed(key)) {
            let _ = write!(text, "; object {}", about(key as This));
        }
    }
    for key in placed::placed_at(start)
        .into_iter()
        .filter(|&key| not_viewed(key))
    {
        let _ = write!(text, "; for placed views {}", about(key as This));
    }
    text
}
