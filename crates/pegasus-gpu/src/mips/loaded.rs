//! Loaded handles: textures the title places whole (`tex_init_loaded_q`,
//! replaced in the front end) rather than streams level by level.
//!
//! Their bytes arrive with the resource's physical chunk, read into the
//! arena before the place, so the handle is created with them: they are
//! detiled right away on the placing thread with the description's full
//! layout, the upload is queued together with the handle's swap, and the
//! handle never changes its levels (mip-handle calls refuse it, counted).
//! The texture rests in shader-read plus copy-source, so views and copies
//! out of it need no transition (`crate::texevents::RegistryTexture::for_loaded`).
//!
//! The handle lives while something names it: the texture's memory field
//! (as the front end reports, [`field_names`]) or a resource object of this
//! layer made at the handle ([`object_asked`] to [`object_gone`]). If
//! nothing names it when the field is first reported, it goes at once.
//!
//! A CPU reader's level image ([`level_image`]) is made on demand: from the
//! upload memory while the upload is still queued, else by a card copy into
//! a read-back buffer the asking thread waits on. A texture with a resource
//! object is refused, as its state between lists belongs to the title.
//!
//! The arena pages holding only loaded textures' bytes are given back to
//! the system when the place ends ([`placed_pages`]).

use std::cell::RefCell;
use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

use pegasus_formats::texture::Dimension;
use windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT as Footprint;
use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DIMENSION_TEXTURE3D, ID3D12Resource};

use super::changes::{HandleState, Showing};
use super::detile::{
    ALIGN, Read, Target, Wants, detile_read, host_sub, layers, layout_layers, span_of,
};
use super::report::{Doubt, Tally, doubt, tally};
use super::{
    DrainStep, HANDLE, PlainLevel, RangeAsk, RangeKind, lock_drain_and_append, with_layer,
};
use crate::texevents::{FirstNeed, LevelShape, RegistryTexture};

/// A loaded texture at its place: what [`hand_out_loaded`] takes.
#[derive(Clone, Copy, Debug)]
pub struct LoadedPlacement {
    /// The title's texture object (an address used as a label).
    pub texture_object: usize,
    /// The console description at resource creation, its level count cut
    /// to what the bytes hold.
    pub console_desc: [u32; 14],
    /// The texture's bytes in title memory (all there: chunks are read
    /// before the place) and how many.
    pub bytes_at: usize,
    pub size: u64,
    /// How much of the start of the bytes the title's CPU row reader can
    /// reach for this width.
    pub cpu_row_reach: usize,
}

/// The loaded part of a handle's state.
pub(super) struct LoadedState {
    /// Whether the memory field names the handle, and whether the front end
    /// has reported it yet (until then the title is still creating the
    /// resource, and the handle lives regardless).
    field_named: bool,
    reported: bool,
    /// Live resource objects of this layer at the handle.
    live_objects: u32,
    /// The bytes as placed, tile padding included, which no read-back can
    /// give; dropped once a resource object may start changing the texture.
    prefix: Option<Arc<[u8]>>,
    /// The upload memory while the drain has not sent it.
    awaiting_send: Option<UploadWait>,
    /// The drain sent the upload and the swap; the texture rests from now.
    drained: bool,
}

/// A loaded texture's upload memory, kept until its upload is sent.
struct UploadWait {
    _keep: ID3D12Resource,
    /// Mapping start; footprint offsets count from here.
    mapping: *const u8,
    placed: Vec<(u32, Footprint)>,
}

// SAFETY: a mapping of a live upload buffer that the card only reads, read
// under the handles' lock.
unsafe impl Send for UploadWait {}

thread_local! {
    /// Loaded textures handed out on this thread since its last place ended:
    /// (handle, address, bytes).
    static PLACED_HERE: RefCell<Vec<(u64, usize, usize)>> = const { RefCell::new(Vec::new()) };
}

/// A handle for loaded texture `tex`, finished on the spot: its bytes are
/// detiled here into upload memory with the full layout of `tex.desc`
/// (`crate::texevents::handle_shape`), the upload is queued for the next
/// drain, and the handle shows that texture with a fixed level set. Its
/// range is noted for this thread's place ([`placed_pages`]). Never 0.
pub fn hand_out_loaded(tex: &LoadedPlacement) -> u64 {
    let _zone = pegasus_tracy::zone!("mips: handing out a loaded texture");
    tally(Tally::LoadedOut, 1);
    let key = crate::resource::placed_desc_key(&tex.console_desc);
    let form = crate::texevents::handle_shape(&key, 0);
    let host_tex = form
        .as_ref()
        .and_then(|planned| RegistryTexture::for_loaded(planned));
    let bytes: &[u8] = if tex.bytes_at == 0 || tex.size == 0 {
        &[]
    } else {
        // SAFETY: the title's storage read filled this range before the place.
        unsafe { std::slice::from_raw_parts(tex.bytes_at as *const u8, tex.size as usize) }
    };
    let reach = tex.cpu_row_reach.min(bytes.len());
    let prefix = (reach != 0).then(|| Arc::<[u8]>::from(&bytes[..reach]));
    let whole_load = RangeAsk {
        kind: RangeKind::Whole,
        texinfo_label: tex.texture_object,
        class_key: 0,
        console_desc: tex.console_desc,
        first_level: 0,
        size: tex.size,
        cpu_reads_level0: false,
        starts_at_first: false,
        content_name: None,
        name_hash: 0,
    };
    let state = LoadedState {
        field_named: false,
        reported: false,
        live_objects: 0,
        prefix,
        awaiting_send: None,
        drained: false,
    };
    let mut held = HandleState::new(whole_load, key, Some(Box::new(state)));
    let texture = tex.texture_object;
    // What goes to the drain once the handle has a number: the upload, if
    // any, and the swap that shows the texture.
    let mut for_drain: Vec<DrainStep> = Vec::new();
    let usable = match (&form, &host_tex) {
        (Some(planned), Some(made_for)) if !bytes.is_empty() => Some((planned, made_for)),
        _ => None,
    };
    let Some((planned, made_for)) = usable else {
        doubt(Doubt::Misplaced, || {
            format!(
                "loaded texture {texture:#x}: no console layout for its description, or no bytes; not uploaded"
            )
        });
        return admit_loaded(held, key, &form, &host_tex, for_drain, tex);
    };
    let laid = planned.layout();
    let levels = laid.desc.mips;
    let made = detile_read(
        Target {
            shape: planned,
            hosted: made_for,
            levels: (0, levels),
        },
        Read {
            offset: 0,
            bytes,
            image: None,
        },
        Wants {
            level0: false,
            hashes: false,
            bytes_to: Tally::LoadedBytes,
        },
    );
    let expected = (levels * layout_layers(laid)) as usize;
    let missing = expected - made.pieces.len().min(expected);
    let mut filled_mask = 0u32;
    let slice_count = layout_layers(laid);
    for level in 0..levels.min(32) {
        if (0..slice_count).all(|slice| made.pieces.contains(&(level, slice))) {
            filled_mask |= 1u32 << level;
        }
    }
    made_for.record_filled_levels(filled_mask);
    if made.misplaced || missing > 0 {
        let (size, laid) = (tex.size, laid.size);
        doubt(Doubt::Misplaced, || {
            format!(
                "loaded texture {texture:#x}: {missing} pieces are not where the layout puts them in its \
                 {size:#x} bytes (layout {laid:#x}); not uploaded"
            )
        });
    }
    if let (
        Some(DrainStep::Upload {
            buffer,
            footprints: copies,
            ..
        }),
        Some(state),
    ) = (&made.upload, held.loaded.as_mut())
    {
        state.awaiting_send = Some(UploadWait {
            _keep: buffer.clone(),
            mapping: made.base,
            placed: copies.clone(),
        });
    }
    for_drain.extend(made.upload);
    for_drain.push(DrainStep::Swap {
        hosted: Arc::clone(made_for),
        handle: NUMBER_LATER,
    });
    held.showing = Some(Showing {
        first: 0,
        form: Arc::clone(planned),
        texture: Arc::clone(made_for),
        name: None,
        whole: false,
        hashes: None,
    });
    admit_loaded(held, key, &form, &host_tex, for_drain, tex)
}

/// The handle number in a queued swap until the handle is admitted.
const NUMBER_LATER: u64 = 0;

/// Admits a loaded handle's state and, with a texture, publishes it and
/// queues `for_drain` in one step under the queue's lock (as a finished
/// change does), so a drain sees both or neither. Notes the range for this
/// thread's place and returns the handle.
fn admit_loaded(
    held: HandleState,
    desc_key: [u32; 14],
    form: &Option<Arc<LevelShape>>,
    host_tex: &Option<Arc<RegistryTexture>>,
    mut for_drain: Vec<DrainStep>,
    tex: &LoadedPlacement,
) -> u64 {
    let given = with_layer(|layer| {
        let number = layer.admit(held);
        if number == HANDLE {
            return number;
        }
        if let (Some(planned), Some(made_for), Some(DrainStep::Swap { handle: slot, .. })) =
            (form, host_tex, for_drain.last_mut())
        {
            *slot = number;
            lock_drain_and_append(
                || {
                    crate::texevents::handle_shows(
                        number,
                        desc_key,
                        0,
                        Arc::clone(planned),
                        Arc::clone(made_for),
                    );
                },
                &mut for_drain,
            );
        }
        number
    });
    if given == HANDLE {
        return given;
    }
    PLACED_HERE.with_borrow_mut(|placed| placed.push((given, tex.bytes_at, tex.size as usize)));
    given
}

/// Whether `handle` is a live loaded handle.
pub fn is_loaded(id: u64) -> bool {
    with_layer(|layer| layer.table.get(id).is_ok_and(|held| held.loaded.is_some()))
}

/// The front end's report on whether the texture's memory field names
/// loaded handle `handle`: true once `tex_create_d3d_resource` returned
/// with it there, false when it did not (it kept 0, or went committed) and
/// from the replaced `tex_release`. When neither the field nor an object
/// names the handle any more it is released; one unnamed at the first
/// report is counted. Repeats are harmless; other handles are ignored.
pub fn field_names(id: u64, names: bool) {
    let handle = id;
    with_layer(|layer| {
        let Ok(held) = layer.table.get(handle) else {
            return;
        };
        let Some(state) = held.loaded.as_mut() else {
            return;
        };
        let first_report = !state.reported;
        state.reported = true;
        state.field_named = names;
        if state.field_named || state.live_objects != 0 {
            return;
        }
        if first_report {
            tally(Tally::Unnamed, 1);
        }
        tally(Tally::LoadedReleased, 1);
        layer.evict(handle);
    });
}

/// The answer to a resource object requested at a handle
/// (`crate::resource` `create_at_address`, device method 0x428).
pub(crate) enum HandleObject {
    /// A mip handle or an unknown one: the call succeeds and makes no
    /// object, as it always did.
    NoObject,
    /// A loaded handle: an object over its texture, resting in this host
    /// resource state.
    Object(ID3D12Resource, u32),
    /// Turned down (the reason is logged).
    Declined,
}

/// Initial layouts that write (render target, unordered access, depth
/// write, copy and resolve destination, and the queue-specific unordered
/// access and copy destination ones).
const WRITING_LAYOUTS: [u32; 9] = [2, 3, 4, 8, 10, 20, 23, 26, 29];

/// A resource object of description `words`, in title barrier layout
/// `layout`, requested at `handle`. At a loaded handle the object names the
/// handle until [`object_gone`], which runs at once when its texture
/// cannot be had.
pub(crate) fn object_asked(at: u64, words: &[u32; 14], layout: u32) -> HandleObject {
    let handle = at;
    let outcome = with_layer(|layer| {
        let held = match layer.table.get(handle) {
            Ok(found) => found,
            Err(why) => {
                tally(Tally::ObjectsAsked, 1);
                doubt(why, || {
                    format!("a resource object requested at {handle:#x}")
                });
                return Err(HandleObject::NoObject);
            }
        };
        let Some(state) = held.loaded.as_mut() else {
            tally(Tally::ObjectsAsked, 1);
            return Err(HandleObject::NoObject);
        };
        let texinfo = held.range.texinfo_label;
        // Word 11 says how the memory is tiled. Where the place chose, the
        // title leaves it 0: in the place's tracked path
        // (`tex_create_d3d_resource`, description made with no swizzle
        // allowed, 0x14193E066) and when promoting a placed texture
        // (`tex_ensure_d3d_resource_at_address` 0x1456F7FC0). The object has
        // the same texels the handle's texture holds detiled, so 0 there
        // means the handle's own.
        let mut wanted = crate::resource::placed_desc_key(words);
        if wanted[11] == 0 {
            wanted[11] = held.key[11];
        }
        if wanted != held.key {
            let own = held.key;
            doubt(Doubt::OtherDesc, || {
                format!(
                    "object requested at loaded handle {handle:#x} (texture {texinfo:#x}) as {words:x?}, not {own:x?}; refused"
                )
            });
            return Err(HandleObject::Declined);
        }
        if WRITING_LAYOUTS.contains(&layout) {
            doubt(Doubt::WritingLayout, || {
                format!(
                    "object requested at loaded handle {handle:#x} (texture {texinfo:#x}) in writing layout {layout}"
                )
            });
        }
        let Some(showing) = &held.showing else {
            doubt(Doubt::Misplaced, || {
                format!(
                    "object requested at loaded handle {handle:#x}, which has no texture; refused"
                )
            });
            return Err(HandleObject::Declined);
        };
        state.live_objects += 1;
        Ok(Arc::clone(&showing.texture))
    });
    let shown = match outcome {
        Ok(shown) => shown,
        Err(reply) => return reply,
    };
    // Created outside the lock; the object already names the handle, so the
    // handle cannot go meanwhile.
    let Some(made) = shown.texture(FirstNeed::SlotMaking) else {
        doubt(Doubt::Misplaced, || {
            format!(
                "object requested at loaded handle {handle:#x}, whose texture the host never made; refused"
            )
        });
        object_gone(at);
        return HandleObject::Declined;
    };
    // The placed bytes stop being the truth before the object is published,
    // even when it starts out read-only.
    with_layer(|layer| {
        if let Ok(held) = layer.table.get(handle)
            && let Some(state) = held.loaded.as_mut()
        {
            state.prefix = None;
        }
    });
    tally(Tally::ObjectsMade, 1);
    let resting = shown.resting_state().0 as u32;
    HandleObject::Object(made.clone(), resting)
}

/// This layer's object at loaded handle `handle` is gone (its last Release,
/// or a refusal) and names the handle no more.
pub(crate) fn object_gone(at: u64) {
    let handle = at;
    with_layer(|layer| {
        let Ok(held) = layer.table.get(handle) else {
            return;
        };
        let Some(state) = held.loaded.as_mut() else {
            return;
        };
        state.live_objects = state.live_objects.saturating_sub(1);
        let named = !state.reported || state.field_named || state.live_objects != 0;
        if named {
            return;
        }
        tally(Tally::LoadedReleased, 1);
        layer.evict(handle);
    });
}

/// The title mapped the object at loaded handle `handle`, and got the handle
/// value, which faults wherever it is used as an address.
pub(crate) fn object_mapped(at: u64) {
    doubt(Doubt::Mapped, || {
        format!("the object at loaded handle {at:#x} was mapped; the title got the handle")
    });
}

/// Distinct (view?, description) pairs in resource chunks logged in detail.
const ARENA_LOGGED: usize = 64;
static ARENA_DESCRIBED: Mutex<BTreeSet<(bool, [u32; 14])>> = Mutex::new(BTreeSet::new());

/// Arena textures one thread notes at most before its next place ends;
/// beyond that the oldest go (a thread that never places stays bounded).
const ARENA_NOTE_LIMIT: usize = 256;

thread_local! {
    /// Arena textures seen on this thread since its last place ended that
    /// were not in a placed chunk: (address, view?, description).
    static ARENA_SEEN_HERE: RefCell<VecDeque<(u64, bool, [u32; 14])>> = const { RefCell::new(VecDeque::new()) };
}

/// A title texture view or object of description `desc` at `address` in the
/// streaming arena. Inside a resource's chunk there should be none: loaded
/// textures live at their handles. The title's kind-3 external allocations
/// (video planes, composed sets, render targets) also sit in the arena with
/// textures at their own address, and no place covers them. So only a
/// texture in a resource's physical chunk is a problem: one already placed
/// (a streamed final range, `crate::streamed::placed`) is reported now; one
/// the current place on this thread is building is known only when the
/// place ends ([`placed_arena_textures`]), so it is noted until then.
pub(crate) fn arena_texture(at: u64, view: bool, desc: &[u32; 14]) {
    let address = at;
    if crate::finals::in_class(crate::finals::FinalKind::StreamedChunk, at as usize) {
        in_resource_chunk(at, view, desc);
        return;
    }
    ARENA_SEEN_HERE.with(|seen| {
        let mut seen = seen.borrow_mut();
        if seen.len() >= ARENA_NOTE_LIMIT {
            seen.pop_front();
        }
        seen.push_back((address, view, *desc));
    });
}

/// When a place on this thread ends (`crate::streamed::placed`, with its
/// physical chunks): reports the noted arena textures inside one of them,
/// and forgets all notes.
pub(crate) fn placed_arena_textures(placed_chunks: &[(usize, usize)]) {
    let noted = ARENA_SEEN_HERE.with(|seen| std::mem::take(&mut *seen.borrow_mut()));
    for (where_, view, desc) in noted {
        let spot = where_ as usize;
        if placed_chunks
            .iter()
            .any(|&(start, len)| spot >= start && spot - start < len)
        {
            in_resource_chunk(where_, view, &desc);
        }
    }
}

fn in_resource_chunk(address: u64, view: bool, desc: &[u32; 14]) {
    let what = if view { "view" } else { "object" };
    doubt(Doubt::InChunk, || {
        format!("texture {what} at {address:#x} inside a resource chunk, description {desc:x?}")
    });
    let mut described = ARENA_DESCRIBED.lock().unwrap_or_else(|e| e.into_inner());
    if described.len() >= ARENA_LOGGED || !described.insert((view, *desc)) {
        return;
    }
    tracing::debug!(
        "mip handles: texture {what} inside a resource chunk with a new description (#{} of at most \
         {ARENA_LOGGED} logged): at {address:#x}, description {desc:x?}",
        described.len()
    );
}

/// The drain sent what was queued ahead of `handle`'s swap
/// (`Host::mips_send`, after its list went to the graphics queue): a loaded
/// handle's levels are read from the card from now on, and its upload
/// memory is let go.
pub(crate) fn sent(id: u64) {
    with_layer(|layer| {
        if let Ok(held) = layer.table.get(id)
            && let Some(state) = held.loaded.as_mut()
        {
            state.awaiting_send = None;
            state.drained = true;
        }
    });
}

/// How one level is read back: a subresource per slice and its footprint
/// packed into a buffer of `total` bytes, rows per depth slice and the
/// unpadded row size, and the level's size.
struct LevelCopy {
    pieces: Vec<(u32, Footprint)>,
    total: u64,
    row_count: u32,
    row_len: u32,
    size: (u32, u32, u32),
}

impl LevelCopy {
    fn for_level(shape: &LevelShape, hosted: &RegistryTexture, level: u32) -> Option<LevelCopy> {
        let host = crate::host::host()?;
        let desc = hosted.host_description();
        let volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let slices = layers(desc);
        let mut pieces: Vec<(u32, Footprint)> = Vec::with_capacity(slices as usize);
        let (mut total, mut row_count, mut row_len) = (0u64, 0u32, 0u64);
        for slice in 0..slices {
            let sub = host_sub(shape, hosted, level, slice)?;
            total = total.next_multiple_of(ALIGN);
            let (mut print, mut size) = (Footprint::default(), 0u64);
            // SAFETY: out-pointers for one subresource.
            unsafe {
                host.device.GetCopyableFootprints(
                    desc,
                    sub,
                    1,
                    total,
                    Some(&mut print),
                    Some(&mut row_count),
                    Some(&mut row_len),
                    Some(&mut size),
                );
            }
            if size == 0 || size == u64::MAX {
                return None;
            }
            total += size;
            pieces.push((sub, print));
        }
        let down = level.checked_sub(shape.top_and_first_read().0)?;
        let depth = if volume {
            (u32::from(desc.DepthOrArraySize) >> down).max(1)
        } else {
            slices
        };
        let row_len = u32::try_from(row_len).ok()?;
        let wide = u32::try_from((desc.Width >> down).max(1)).ok()?;
        let size = (wide, (desc.Height >> down).max(1), depth);
        Some(LevelCopy {
            pieces,
            total,
            row_count,
            row_len,
            size,
        })
    }

    fn image(&self, gathered: Vec<u8>) -> PlainLevel {
        let (width, height, depth) = self.size;
        PlainLevel {
            bytes: gathered.into(),
            width,
            height,
            depth,
            row_len: self.row_len,
            rows: self.row_count,
        }
    }
}

/// Copies `parts` (footprints counted from `src`) into one tight image:
/// for each part and depth slice, `rows` rows of `row_len` bytes.
///
/// # Safety
/// `src` must hold every footprint.
unsafe fn gather(src: *const u8, parts: &[(u32, Footprint)], rows: u32, row_len: u32) -> Vec<u8> {
    let tight = row_len as usize;
    let rows_in = |print: &Footprint| print.Footprint.Depth as usize * rows as usize;
    let total: usize = parts.iter().map(|(_, print)| rows_in(print) * tight).sum();
    let mut out = Vec::with_capacity(total);
    for (_, print) in parts {
        let pitch = print.Footprint.RowPitch as usize;
        for row in 0..rows_in(print) {
            let from = print.Offset as usize + row * pitch;
            // SAFETY: inside the footprint, by the caller's promise.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(src.add(from), tight) });
        }
    }
    out
}

/// A CPU reader's tight image of title level `level` of loaded handle
/// `handle` (rows of blocks, slices in order). From the upload memory while
/// the drain has not sent the upload; afterwards copied on the card into a
/// read-back buffer by a list of this layer's on the graphics queue, behind
/// the upload, with its own fence that this thread waits on
/// (`Host::read_level_back`). The texture is in its resting state, which a copy
/// reads, since no list moves a texture that has no object. None (logged)
/// for a handle that is not a live loaded one, a texture with a resource
/// object, or a level it does not hold.
pub fn level_image(id: u64, level: u32) -> Option<PlainLevel> {
    let _zone = pegasus_tracy::zone!("mips: imaging a loaded level");
    let handle = id;
    enum Answer {
        Ready(PlainLevel),
        FromGpuUpload(LevelCopy, ID3D12Resource, Vec<(u32, Footprint)>),
        FromCard(LevelCopy, Arc<RegistryTexture>),
    }
    let source = with_layer(|layer| {
        let held = match layer.table.get(handle) {
            Ok(found) => found,
            Err(why) => {
                doubt(why, || format!("level_image({handle:#x}, {level})"));
                return None;
            }
        };
        let texinfo = held.range.texinfo_label;
        let Some(state) = held.loaded.as_ref() else {
            doubt(Doubt::OtherKind, || {
                format!("level_image({handle:#x}, {level}) on a mip handle")
            });
            return None;
        };
        if state.live_objects != 0 {
            doubt(Doubt::ReadObject, || {
                format!(
                    "level {level} of loaded texture {texinfo:#x} (handle {handle:#x}) wanted while it has a resource object"
                )
            });
            return None;
        }
        let Some(showing) = &held.showing else {
            doubt(Doubt::NotRead, || {
                format!("level {level} of loaded handle {handle:#x} wanted; it has no texture")
            });
            return None;
        };
        let Some(plan) = LevelCopy::for_level(&showing.form, &showing.texture, level) else {
            doubt(Doubt::NotRead, || {
                format!("level {level} of loaded handle {handle:#x} wanted; not held")
            });
            return None;
        };
        let Some(queued) = &state.awaiting_send else {
            if state.drained {
                return Some(Answer::FromCard(plan, showing.texture.clone()));
            }
            doubt(Doubt::NotRead, || {
                format!(
                    "level {level} of loaded handle {handle:#x} wanted; it never had upload memory"
                )
            });
            return None;
        };
        // Find where the detiling put each piece.
        let mut placed = Vec::with_capacity(plan.pieces.len());
        for (sub, _) in plan.pieces.iter().copied() {
            let Some(&(_, fp)) = queued.placed.iter().find(|(s, _)| *s == sub) else {
                doubt(Doubt::NotRead, || {
                    format!(
                        "level {level} of loaded handle {handle:#x} wanted; subresource {sub} was never detiled"
                    )
                });
                return None;
            };
            placed.push((sub, fp));
        }
        if queued.mapping.is_null() {
            return Some(Answer::FromGpuUpload(plan, queued._keep.clone(), placed));
        }
        // SAFETY: the mapping holds every footprint, and the buffer is kept
        // alive under the lock held here.
        let bytes = unsafe { gather(queued.mapping, &placed, plan.row_count, plan.row_len) };
        tally(Tally::ImagesFromUpload, 1);
        Some(Answer::Ready(plan.image(bytes)))
    })?;
    let (hosted, plan) = match source {
        Answer::Ready(image) => return Some(image),
        Answer::FromGpuUpload(plan, gpu_buf, mut placed) => {
            let min_off = placed.iter().map(|(_, fp)| fp.Offset).min().unwrap_or(0);
            let max_end = placed
                .iter()
                .map(|(_, fp)| {
                    let rows = u64::from(fp.Footprint.Depth) * u64::from(plan.row_count);
                    let span = rows
                        .saturating_sub(1)
                        .saturating_mul(u64::from(fp.Footprint.RowPitch))
                        .saturating_add(u64::from(plan.row_len));
                    fp.Offset.saturating_add(span)
                })
                .max()
                .unwrap_or(min_off);
            let span_len = max_end.saturating_sub(min_off);
            let started = std::time::Instant::now();
            let read = super::gpu_detile::readback_gpu_upload(&gpu_buf, min_off, span_len);
            tally(Tally::WaitMicros, started.elapsed().as_micros() as u64);
            let Some(back) = read else {
                doubt(Doubt::NotRead, || {
                    format!(
                        "level {level} of loaded handle {handle:#x} could not be read back from GPU detile buffer"
                    )
                });
                return None;
            };
            for (_, fp) in &mut placed {
                fp.Offset -= min_off;
            }
            tally(Tally::ImagesFromCard, 1);
            // SAFETY: `back` holds every rebased footprint in `placed`.
            let bytes = unsafe { gather(back.as_ptr(), &placed, plan.row_count, plan.row_len) };
            return Some(plan.image(bytes));
        }
        Answer::FromCard(plan, hosted) => (hosted, plan),
    };
    let started = std::time::Instant::now();
    let read = match (crate::host::host(), hosted.created_texture()) {
        (Some(host), Some(texture)) => host.read_level_back(texture, &plan.pieces, plan.total),
        _ => None,
    };
    tally(Tally::WaitMicros, started.elapsed().as_micros() as u64);
    let Some(back) = read else {
        doubt(Doubt::NotRead, || {
            format!(
                "level {level} of loaded handle {handle:#x} could not be read back from the card"
            )
        });
        return None;
    };
    tally(Tally::ImagesFromCard, 1);
    // SAFETY: the read-back bytes hold every footprint.
    let bytes = unsafe { gather(back.as_ptr(), &plan.pieces, plan.row_count, plan.row_len) };
    plan.image(bytes).into()
}

/// The original placed bytes at the start of the texture when they cover
/// `len` (or the whole placement, for a small texture). A resource object
/// ends this for good, even after its last Release. Readers keep their own
/// reference.
pub fn placed_row_prefix(id: u64, len: usize) -> Option<Arc<[u8]>> {
    with_layer(|layer| {
        let held = layer.table.get(id).ok()?;
        let size = held.range.size as usize;
        let prefix = held.loaded.as_ref()?.prefix.as_ref()?;
        (prefix.len() >= len.min(size)).then(|| prefix.clone())
    })
}

/// The first `len` bytes of loaded handle `id`'s memory as the title
/// placed them (fewer for a smaller texture), for title code that reads a
/// texture's memory without a layout object (`rows_from_memory` in the
/// front end's `mips.rs`): the level images ([`level_image`]) of the levels
/// starting there, each tiled back with the layout the bytes came in
/// (`pegasus_formats::texture::Layout::tile`); gaps between levels are
/// zero. None (logged) for a handle that is not a live loaded one, a level
/// image that cannot be had, or a layout with no address for an element.
pub fn memory_start(id: u64, len: usize) -> Option<Vec<u8>> {
    let _zone = pegasus_tracy::zone!("mips: rebuilding a loaded texture's memory");
    let handle = id;
    let found_layout = with_layer(|layer| {
        let held = layer.table.get(handle).ok()?;
        held.loaded.as_ref()?;
        held.showing.as_ref().map(|s| s.form.layout().clone())
    });
    let Some(layout) = found_layout else {
        doubt(Doubt::NotRead, || {
            format!("memory of loaded handle {handle:#x} wanted; it has no texture")
        });
        return None;
    };
    let want = len.min(layout.size as usize);
    let volume = layout.desc.dimension == Dimension::Tex3d;
    let mut tiled: Vec<u8> = vec![0; layout.size as usize];
    let level_count = layout.desc.mips.min(layout.mips.len() as u32);
    for level in 0..level_count {
        let mut image: Option<PlainLevel> = None;
        for slice in 0..layout_layers(&layout) {
            if span_of(&layout, level, slice).0 >= want as u64 {
                continue;
            }
            let plain = match image.take() {
                Some(have) => have,
                None => level_image(handle, level)?,
            };
            let plain = &*image.insert(plain);
            let plane = plain.rows as usize * plain.row_len as usize;
            let rows = if volume {
                plain.bytes.get(..)
            } else {
                plain.bytes.get(plane * slice as usize..)
            };
            let result = rows.map(|rows| {
                layout.tile(
                    &mut tiled,
                    level,
                    slice,
                    rows,
                    plain.row_len as usize,
                    plane,
                )
            });
            if !matches!(result, Some(Ok(()))) {
                doubt(Doubt::NotRead, || {
                    format!(
                        "memory of loaded handle {handle:#x} wanted; level {level}, slice {slice} cannot be tiled back ({result:?})"
                    )
                });
                return None;
            }
        }
    }
    tiled.truncate(want);
    tiled.into()
}

/// When a place on this thread ends (`crate::streamed::placed`, with its
/// chunks): the 4 KiB pages of the streaming arena lying wholly inside the
/// loaded textures handed out on this thread since its last place, with
/// touching ranges merged, sorted and disjoint. A range counts only while
/// its handle lives and when it lies inside one chunk and the arena. The
/// thread's notes are cleared either way.
pub(crate) fn placed_pages(placed_chunks: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let from_here = PLACED_HERE.with(|placed| std::mem::take(&mut *placed.borrow_mut()));
    if from_here.is_empty() {
        return Vec::new();
    }
    let alive: Vec<bool> = with_layer(|layer| {
        from_here
            .iter()
            .map(|&(handle, ..)| {
                layer
                    .table
                    .get(handle)
                    .is_ok_and(|held| held.loaded.is_some())
            })
            .collect()
    });
    let mut live_textures: Vec<(usize, usize)> = Vec::with_capacity(from_here.len());
    for (&(_, at, len), alive) in from_here.iter().zip(alive) {
        if !crate::pager::in_arena(at, usize::max(len, 1)) {
            tally(Tally::OutsideArena, 1);
            tally(Tally::OutsideBytes, len as u64);
            continue;
        }
        let in_chunk = placed_chunks.iter().any(|&(start, size)| {
            at >= start && at.checked_add(len).is_some_and(|e| e <= start + size)
        });
        if !alive || !in_chunk {
            tally(Tally::NotesUnused, 1);
            continue;
        }
        live_textures.push((at, len));
    }
    let plan = super::decommit::plan_post_place_reclaim(
        super::decommit::is_enabled(),
        &live_textures,
        placed_chunks,
    );
    tally(Tally::SharedBytes, plan.shared_boundary_bytes);

    let mut fallback = plan.fallback_runs;
    if !plan.decommit_runs.is_empty() {
        // SAFETY: `plan.decommit_runs` contains only strictly interior 4 KiB-aligned
        // whole pages inside exclusively-owned `>= 61,442 B` arena buddy blocks whose
        // loaded textures are already detiled; `MEM_DECOMMIT` preserves `MEM_RESERVE`.
        let (decommitted, failed) =
            unsafe { super::decommit::execute_decommit_runs(&plan.decommit_runs) };
        if decommitted != 0 {
            RETURNED.fetch_add(decommitted, Relaxed);
            tally(Tally::DiscardedBytes, decommitted);
        }
        if !failed.is_empty() {
            fallback.extend(failed);
            fallback.sort_unstable();
        }
    }
    fallback
}

/// Bytes of loaded textures' pages given back since the start, every build.
static RETURNED: AtomicU64 = AtomicU64::new(0);

/// The pages from [`placed_pages`] went back to the system: `discarded`
/// bytes through `DiscardVirtualMemory`, `reset` through `MEM_RESET`,
/// `refused` through neither (logged once).
pub(crate) fn given_up(dropped: u64, zeroed: u64, kept: u64) {
    RETURNED.fetch_add(dropped + zeroed, Relaxed);
    tally(Tally::DiscardedBytes, dropped);
    tally(Tally::ResetBytes, zeroed);
    if kept != 0 {
        doubt(Doubt::NotGiven, || {
            format!("{kept:#x} bytes of loaded textures' pages were not taken back")
        });
    }
}

/// [`RETURNED`].
pub(crate) fn returned_bytes() -> u64 {
    RETURNED.load(Relaxed)
}
