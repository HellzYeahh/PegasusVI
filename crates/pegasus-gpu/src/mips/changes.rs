//! A handle's level set and the changes that move it.
//!
//! Every change of the levels a handle holds (the hand-out's first, then
//! each [`set_levels`]) gets its own host texture of the levels from its
//! first one down. Changes finish strictly in the order they were opened,
//! each once it was [`issued`] and all its reads were detiled. Finishing
//! copies the levels it keeps on the card from the texture shown so far,
//! then makes its texture the one shown; the drain rebuilds the slots that
//! show the handle after those copies. This order is what keeps streamed
//! levels from popping: do not let a later change overtake an earlier one.

use std::collections::VecDeque;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::detile::{Detiled, Piece, copyable, host_sub, layout_layers};
use super::loaded::LoadedState;
use super::report::{Doubt, Tally, doubt, tally};
use super::stock::{Hashes, Name, Stock, kept_check};
use super::{
    DrainStep, Layer, PlainLevel, RangeAsk, RangeKind, lock_drain_and_append, push_drain,
    with_layer,
};
use crate::texevents::{self, LevelShape, RegistryTexture};

/// The texture a handle shows now, and what the store knows of it.
pub(super) struct Showing {
    pub(super) first: u32,
    pub(super) form: Arc<LevelShape>,
    pub(super) texture: Arc<RegistryTexture>,
    /// The store's name for it while the handle counts as one of its users.
    pub(super) name: Option<Name>,
    /// Every piece of its levels was filled.
    pub(super) whole: bool,
    pub(super) hashes: Option<Arc<Hashes>>,
}

/// Where a change's texture comes from.
enum Origin {
    /// Its own reads, with their content hashes (only under the check).
    Reads(Hashes),
    /// A texture of the store, with the hashes it was filled with.
    Stored(Option<Arc<Hashes>>),
}

pub(super) struct Change {
    pub(super) number: u64,
    /// The first title level held once it finishes.
    pub(super) first: u32,
    /// Levels the handle lacked before, `[from, to)`: empty for a drop.
    pub(super) brings: (u32, u32),
    /// None when no layout is known or the host makes no texture.
    pub(super) texture: Option<(Arc<LevelShape>, Arc<RegistryTexture>)>,
    /// Reads not yet landed and detiled.
    pub(super) outstanding: u32,
    pub(super) all_asked: bool,
    filled: BTreeSet<Piece>,
    pub(super) name: Option<Name>,
    origin: Origin,
}

impl Change {
    pub(super) fn found(&self) -> bool {
        matches!(self.origin, Origin::Stored(_))
    }

    pub(super) fn stored_hashes(&self) -> Option<Arc<Hashes>> {
        match &self.origin {
            Origin::Stored(hashes) => hashes.clone(),
            Origin::Reads(_) => None,
        }
    }
}

/// Level 0 for a texture the title's CPU reads.
#[derive(Default)]
pub(super) struct Level0 {
    slices: BTreeMap<u32, Vec<u8>>,
    image: Option<PlainLevel>,
}

/// Everything known about one live handle.
pub(super) struct HandleState {
    pub(super) range: RangeAsk,
    /// `range.desc` reduced to the words views are compared on
    /// (`placed_desc_key` in `crate::resource`).
    pub(super) key: [u32; 14],
    pub(super) showing: Option<Showing>,
    /// First level of the newest change.
    aim: u32,
    /// Changes not finished, oldest first.
    pub(super) open_changes: VecDeque<Change>,
    numbered: u64,
    level0: Level0,
    /// Only for a loaded handle.
    pub(super) loaded: Option<Box<LoadedState>>,
}

impl HandleState {
    pub(super) fn new(asked: RangeAsk, key: [u32; 14], loaded: Option<Box<LoadedState>>) -> Self {
        Self {
            aim: asked.first_level,
            range: asked,
            key,
            showing: None,
            open_changes: VecDeque::with_capacity(2),
            numbered: 0,
            level0: Level0::default(),
            loaded,
        }
    }

    fn waiting_on_reads(&self) -> bool {
        self.open_changes.iter().any(|c| c.outstanding > 0)
    }
}

/// The texture for a change the store did not answer. Under test, when
/// [`super::pins::UNHOSTED`] is on, a texture that is only described.
fn fresh_texture(shape: &LevelShape) -> Option<Arc<RegistryTexture>> {
    #[cfg(test)]
    if super::pins::UNHOSTED.with(std::cell::Cell::get) {
        return Some(RegistryTexture::unhosted(shape));
    }
    RegistryTexture::for_handle(shape)
}

/// Opens a change of `held` to the levels from `first`, bringing `brings`;
/// answered from the store when it has the texture by name.
fn open(store: &mut Stock, held: &mut HandleState, first: u32, brings: (u32, u32)) {
    let shape = crate::texevents::handle_shape(&held.key, first);
    let name = match held.range.content_name {
        Some(content) if !held.range.cpu_reads_level0 => Some(Name {
            path: content.path_hash,
            index: content.index,
            first,
        }),
        _ => None,
    };
    let stored = match (&shape, name) {
        (Some(_), Some(name)) => store.take_user(name, &held.key, held.range.texinfo_label),
        _ => None,
    };
    let (hosted, origin) = match stored {
        Some((hosted, hashes)) => (Some(hosted), Origin::Stored(hashes)),
        None => (
            shape.as_deref().and_then(fresh_texture),
            Origin::Reads(Hashes::new()),
        ),
    };
    let known_layout = shape.is_some();
    if !known_layout {
        let (texinfo, class) = (held.range.texinfo_label, held.range.class_key);
        doubt(Doubt::Misplaced, || {
            format!(
                "no console layout for texinfo {texinfo:#x} (class {class:#x}); its levels are never uploaded"
            )
        });
    }
    held.numbered += 1;
    held.aim = first;
    held.open_changes.push_back(Change {
        number: held.numbered - 1,
        first,
        brings,
        texture: shape.zip(hosted),
        outstanding: 0,
        all_asked: false,
        filled: BTreeSet::new(),
        name,
        origin,
    });
}

/// A new handle for `range`, its first change filling a host texture and
/// open until [`issued`]. Never 0.
pub fn hand_out(asked: &RangeAsk) -> u64 {
    tally(
        if asked.kind == RangeKind::InPlace {
            Tally::InPlaceOut
        } else {
            Tally::WholeOut
        },
        1,
    );
    let key = crate::resource::placed_desc_key(&asked.console_desc);
    if !asked.cpu_reads_level0 && asked.content_name.is_none() {
        let label = asked.texinfo_label;
        doubt(Doubt::KeptUnnamed, || {
            format!("texinfo {label:#x} has no content name; its textures are never kept")
        });
    }
    let mut held = HandleState::new(*asked, key, None);
    let levels = crate::texevents::handle_shape(&key, 0).map_or(0, |s| s.layout().desc.mips);
    let first = asked.first_level;
    with_layer(|layer| {
        open(
            &mut layer.store,
            &mut held,
            first,
            (first, levels.max(first)),
        );
        layer.admit(held)
    })
}

/// Moves the in-place handle's level set to the levels from `first`: fewer
/// levels than now is a growth whose reads follow, more is a drop with no
/// reads. Until the change finishes the handle shows what it showed; an
/// earlier change may still be waiting, and they finish in order.
pub fn set_levels(id: u64, first: u32) {
    let handle = id;
    with_layer(|layer| {
        let held = match layer.mip(handle) {
            Ok(found) => found,
            Err(why) => return doubt(why, || format!("set_levels({handle:#x}, {first})")),
        };
        let was = held.aim;
        tally(
            if first < was {
                Tally::Grown
            } else {
                Tally::Shrunk
            },
            1,
        );
        let Ok(held) = layer.table.get(handle) else {
            return;
        };
        open(&mut layer.store, held, first, (first, was.max(first)));
    });
}

/// Whether the front end should read for the handle's waiting change. Not
/// when the store answered it, unless the check wants the bytes anyway. An
/// unknown handle reads (and [`super::read_into`] logs it).
pub fn wants_reads(id: u64) -> bool {
    with_layer(|layer| {
        let Ok(held) = layer.mip(id) else { return true };
        let answered = held
            .open_changes
            .back()
            .is_some_and(|c| c.found() && !c.all_asked);
        !answered || kept_check()
    })
}

/// All reads of the handle's newest unissued change have been requested;
/// it finishes once they land (now, if there were none).
pub fn issued(id: u64) {
    let handle = id;
    with_layer(|layer| {
        if let Err(reason) = layer.mip(handle) {
            return doubt(reason, || format!("issued({handle:#x})"));
        }
        let Ok(held) = layer.table.get(handle) else {
            return;
        };
        let Some(change) = held.open_changes.iter_mut().rev().find(|c| !c.all_asked) else {
            return doubt(Doubt::NoChange, || {
                format!("issued({handle:#x}) with nothing waiting")
            });
        };
        change.all_asked = true;
        settle(&mut layer.store, handle, held);
    });
}

/// Whether a read into the handle has yet to land. The title's
/// `tex_mip_release_ready_q` and `tex_mip_drop_ready_q` answer true when
/// this is false.
pub fn reads_pending(id: u64) -> bool {
    with_layer(|layer| match layer.mip(id) {
        Ok(held) => held.waiting_on_reads(),
        Err(reason) => {
            doubt(reason, || format!("reads_pending({id:#x})"));
            false
        }
    })
}

/// The title gave the handle up. Its texture goes once no submission in
/// flight and no slot uses it.
pub fn release(id: u64) {
    let handle = id;
    with_layer(|layer| {
        let early = match layer.mip(handle) {
            Ok(held) => held.waiting_on_reads(),
            Err(why) => return doubt(why, || format!("release({handle:#x})")),
        };
        if early {
            doubt(Doubt::Unlanded, || {
                format!("handle {handle:#x} released before its reads landed; they are dropped")
            });
        }
        tally(Tally::ReleasedMips, 1);
        if let Ok(held) = layer.table.get(handle) {
            drop_users(&mut layer.store, held);
        }
        layer.evict(handle);
    });
}

/// `held` stops using the store's textures: those of its answered changes
/// and the one it shows.
pub(super) fn drop_users(store: &mut Stock, held: &HandleState) {
    for change in &held.open_changes {
        if let (true, Some(name), Some((_, hosted))) =
            (change.found(), change.name, &change.texture)
        {
            store.drop_user(name, hosted);
        }
    }
    if let Some(shown) = &held.showing
        && let Some(name) = shown.name
    {
        store.drop_user(name, &shown.texture);
    }
}

/// Level 0 as a plain image, for a handle given out with
/// [`RangeAsk::cpu_reads_level0`]; none until every slice of it was detiled.
pub fn cpu_image(id: u64) -> Option<PlainLevel> {
    with_layer(|layer| match layer.mip(id) {
        Ok(held) => held.level0.image.clone(),
        Err(reason) => {
            doubt(reason, || format!("cpu_image({id:#x})"));
            None
        }
    })
}

/// A buffer of change `number` of `owner` was detiled into `made`: queue
/// its upload, keep its level-0 image, and let the change move on. The
/// upload is queued under the handles' lock, ahead of any finish it allows.
pub(super) fn filled(
    layer: &mut Layer,
    handle: u64,
    number: u64,
    form: &LevelShape,
    made: Detiled,
    origin: (RangeKind, bool),
) {
    let Ok(held) = layer.table.get(handle) else {
        return;
    };
    if let Some(upload) = made.upload {
        push_drain(upload);
    }
    held.level0.slices.extend(made.level0);
    if held.range.cpu_reads_level0 && held.level0.image.is_none() {
        held.level0.image = level0_image(&mut held.level0.slices, form.layout());
    }
    let Some(change) = held.open_changes.iter_mut().find(|c| c.number == number) else {
        return;
    };
    change.filled.extend(made.pieces);
    if let Origin::Reads(hashes) = &mut change.origin {
        hashes.extend(
            made.hashes
                .into_iter()
                .map(|(piece, hash)| (piece, (hash, origin.0, origin.1))),
        );
    }
    change.outstanding -= 1;
    settle(&mut layer.store, handle, held);
}

/// Level 0 is ready once each array layer (one for a volume) has arrived.
fn level0_image(
    slices: &mut BTreeMap<u32, Vec<u8>>,
    laid: &pegasus_formats::texture::Layout,
) -> Option<PlainLevel> {
    let layers = layout_layers(laid);
    if (slices.len() as u32) < layers {
        return None;
    }
    let top = laid.mips.first()?;
    // Slices are keyed by index, so their values come out in slice order.
    let joined: Vec<u8> = std::mem::take(slices).into_values().flatten().collect();
    let image = PlainLevel {
        bytes: joined.into(),
        width: laid.desc.width,
        height: laid.desc.height,
        depth: top.depth.max(layers),
        row_len: laid.desc.element_bytes * top.width,
        rows: top.height,
    };
    Some(image)
}

#[cfg(test)]
#[test]
fn cpu_top_of_volume_is_one_piece_with_all_depth_planes() {
    use pegasus_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
    let texture = Texture::new(&TextureDesc {
        dimension: Dimension::Tex3d,
        width: 32,
        height: 64,
        depth_or_array: 32,
        mips: 1,
        format: 10,
        samples: 1,
        swizzle: Swizzle::SW_64KB_S,
    })
    .unwrap();
    let layout = &texture.planes[0].layout;
    let mut tiled = vec![0; layout.size as usize];
    for z in 0..32 {
        tiled[layout.offset(0, 3, 5, z).unwrap() as usize] = (z + 1) as u8;
    }
    let plain = super::detile::tight_level0(layout, &tiled, 0).unwrap();
    let mut slices = BTreeMap::from([(0, plain)]);
    let image = level0_image(&mut slices, layout).unwrap();
    assert_eq!((image.row_len, image.rows, image.depth), (256, 64, 32));
    assert_eq!(image.bytes.len(), 256 * 64 * 32);
    for z in 0..32 {
        assert_eq!(image.bytes[(z * 64 + 5) * 256 + 3 * 8], (z + 1) as u8);
    }
}

/// Finishes `held`'s changes from the oldest while they are ready; stops at
/// the first that is not.
pub(super) fn settle(store: &mut Stock, handle: u64, held: &mut HandleState) {
    loop {
        let can_finish = matches!(
            held.open_changes.front(),
            Some(oldest) if oldest.all_asked && oldest.outstanding == 0
        );
        if !can_finish {
            break;
        }
        let Some(change) = held.open_changes.pop_front() else {
            break;
        };
        finish(store, handle, held, change);
    }
}

/// Change `change` of `handle` is ready. The levels it keeps are copied on
/// the card from the shown texture into its own, which is then shown; the
/// drain rebuilds the handle's slots after those copies. A texture with
/// every piece filled joins the store; the one shown before is let go. A
/// change the store answered just shows its texture.
fn finish(store: &mut Stock, handle: u64, held: &mut HandleState, change: Change) {
    let Some((shape, hosted)) = change.texture else {
        return;
    };
    if let Origin::Stored(hashes) = change.origin {
        let Some(name) = change.name else { return };
        let already = held
            .showing
            .as_ref()
            .is_some_and(|s| Arc::ptr_eq(&s.texture, &hosted));
        if already {
            store.drop_user(name, &hosted);
            return;
        }
        show(handle, held.key, change.first, &shape, &hosted, Vec::new());
        replace_showing(
            store,
            held,
            Showing {
                first: change.first,
                form: shape,
                texture: hosted,
                name: Some(name),
                whole: true,
                hashes,
            },
        );
        return;
    }
    let Origin::Reads(mut hashes) = change.origin else {
        return;
    };
    let laid = shape.layout();
    let layers = layout_layers(laid);
    let (from, to) = change.brings;
    let mut unfilled = 0usize;
    for level in from..to.min(laid.desc.mips) {
        unfilled += (0..layers)
            .filter(|&slice| !change.filled.contains(&(level, slice)))
            .count();
    }
    if unfilled > 0 {
        doubt(Doubt::Misplaced, || {
            format!(
                "handle {handle:#x}: {unfilled} pieces of levels {from}..{to} were in no read whole; not uploaded"
            )
        });
    }
    // Same levels as shown and nothing new: nothing to do.
    let same = held
        .showing
        .as_ref()
        .is_some_and(|s| s.first == change.first);
    if from == to && same {
        return;
    }
    let mut complete = unfilled == 0;
    let mut filled_mask = 0u32;
    for level in from..to.min(laid.desc.mips).min(32) {
        if (0..layers).all(|slice| change.filled.contains(&(level, slice))) {
            filled_mask |= 1u32 << level;
        }
    }
    let mut before_swap: Vec<DrainStep> = Vec::new();
    let keeps: Vec<u32> = (change.first..laid.desc.mips)
        .filter(|level| !(from..to).contains(level))
        .collect();
    if !keeps.is_empty() {
        match &held.showing {
            None => {
                complete = false;
                doubt(Doubt::Misplaced, || {
                    format!(
                        "handle {handle:#x} keeps levels {keeps:?} it never had (its first change brought none)"
                    )
                });
            }
            Some(old) => {
                complete &= old.whole;
                let old_mask = old.texture.filled_levels();
                let mut pairs = Vec::new();
                let mut absent = 0;
                let mut copy_bytes = 0u64;
                for &level in &keeps {
                    let mut level_ok = true;
                    for slice in 0..layers {
                        let src = host_sub(&old.form, &old.texture, level, slice);
                        let dst = host_sub(&shape, &hosted, level, slice);
                        let (Some(src), Some(dst)) = (src, dst) else {
                            absent += 1;
                            level_ok = false;
                            continue;
                        };
                        pairs.push((src, dst));
                        copy_bytes += copyable(hosted.host_description(), dst).map_or(0, |c| c.3);
                        if let Some(&known) =
                            old.hashes.as_ref().and_then(|h| h.get(&(level, slice)))
                        {
                            hashes.insert((level, slice), known);
                        }
                    }
                    if level_ok
                        && level < 32
                        && (old_mask == 0 || (old_mask & (1u32 << level)) != 0)
                    {
                        filled_mask |= 1u32 << level;
                    }
                }
                if absent > 0 {
                    complete = false;
                    doubt(Doubt::Misplaced, || {
                        format!(
                            "handle {handle:#x}: {absent} kept pieces are missing from its texture"
                        )
                    });
                }
                tally(Tally::CardCopies, pairs.len() as u64);
                tally(Tally::CardBytes, copy_bytes);
                if !pairs.is_empty() {
                    before_swap.push(DrainStep::Copy {
                        from: old.texture.clone(),
                        into: hosted.clone(),
                        subresources: pairs,
                    });
                }
            }
        }
    }
    hosted.record_filled_levels(filled_mask);
    show(handle, held.key, change.first, &shape, &hosted, before_swap);
    let shared = kept_check().then(|| Arc::new(hashes));
    let indexed = match change.name {
        Some(name) if complete && store.index(name, held.key, &hosted, shared.clone()) => {
            Some(name)
        }
        _ => None,
    };
    replace_showing(
        store,
        held,
        Showing {
            first: change.first,
            form: shape,
            texture: hosted,
            name: indexed,
            whole: complete,
            hashes: shared,
        },
    );
}

/// `next` is shown from now on; the store hears that the old one lost a user.
fn replace_showing(store: &mut Stock, held: &mut HandleState, next: Showing) {
    let Some(previous) = held.showing.replace(next) else {
        return;
    };
    if let Some(name) = previous.name {
        store.drop_user(name, &previous.texture);
    }
}

/// Makes `texture` (shape `form`, from title level `first`) the texture of
/// `handle` once `ops` ran. The registry entry and the ops change under the
/// ops queue's lock together, so a drain sees both or neither. A texture no
/// drain has sent yet waits behind the handle's current entry until the
/// drain that sends these ops (`crate::texevents::handle_shows`).
pub(super) fn show(
    handle: u64,
    desc_key: [u32; 14],
    first: u32,
    form: &Arc<LevelShape>,
    texture: &Arc<RegistryTexture>,
    mut ops: Vec<DrainStep>,
) {
    tally(Tally::Exchanged, 1);
    ops.push(DrainStep::Swap {
        hosted: Arc::clone(texture),
        handle,
    });
    lock_drain_and_append(
        || {
            texevents::handle_shows(
                handle,
                desc_key,
                first,
                Arc::clone(form),
                Arc::clone(texture),
            );
        },
        &mut ops,
    );
}
