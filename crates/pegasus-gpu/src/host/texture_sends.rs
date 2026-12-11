//! The texture work the host sends ahead of a submission, on the graphics
//! queue: the mip handles' uploads and card copies (`crate::mips`), the
//! texture events' uploads into streamed textures (`crate::texevents`) and
//! their uploads into the title's texture objects (the video planes).
//!
//! Each kind is one short list (`Host::send_list`), riding in the
//! submission's own call where the submission gathers them, else sent
//! alone (`Host::send_off`).
//!
//! Buffer-to-texture copies go through the Agility SDK's batched
//! `CopyTextureRegions` where the list takes it, with at most one copy per
//! destination texture in a batch: NVIDIA 621.47 (Agility 1.620.2)
//! corrupts earlier subresources when one batch writes two subresources of
//! the same texture ([`OnePerTexture`]). A mip upload, which writes several
//! subresources of one texture, keeps to `CopyTextureRegion`.

use std::collections::BTreeSet;
use std::hash::Hash;
use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATES, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::core::Interface as _;

use super::send_lists::Ahead;
use super::{FastSet, Host, finished_through, keep_small, retire, transition};
use crate::agility12::{CommandList12, D3D12_TEXTURE_COPY_DESC, buf_to_tex_desc};
use crate::queues::{MAIN, SEND_EVENT_TEXTURES, SEND_MIP_HANDLES, SEND_OBJECT_TEXTURES};
use crate::texevents::{self, FirstNeed, RegistryTexture};
use crate::{descriptor, mips, slotfree};

/// Subresource `index` of `texture` as a copy names it. No reference is
/// taken: `texture` outlives the location.
fn subresource_of(texture: &ID3D12Resource, index: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: the pointer is copied without a reference, and the
        // location never releases it.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    }
}

/// The bytes `footprint` lays out in `buffer`, as a copy names them. No
/// reference is taken.
fn footprint_in(
    buffer: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as in `subresource_of`.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
    }
}

/// Records one copy from `from` to `to`, with no box.
///
/// # Safety
/// `list` is open; both locations name live resources.
unsafe fn copy_region(
    list: &ID3D12GraphicsCommandList,
    to: &D3D12_TEXTURE_COPY_LOCATION,
    from: &D3D12_TEXTURE_COPY_LOCATION,
) {
    // SAFETY: promised by the caller.
    unsafe { list.CopyTextureRegion(to, 0, 0, 0, from, None) };
}

/// Batches of copy descriptions with each destination at most once per
/// batch: a description whose destination the open batch already writes
/// sends that batch first and starts the next.
pub(super) struct OnePerTexture<'b, K, D> {
    batch: &'b mut Vec<D>,
    in_batch: FastSet<K>,
}

impl<'b, K: Eq + Hash + Copy, D> OnePerTexture<'b, K, D> {
    pub(super) fn new(batch: &'b mut Vec<D>) -> Self {
        Self {
            batch,
            in_batch: FastSet::default(),
        }
    }

    /// Adds `desc`, writing `texture`; `send` takes a full batch.
    pub(super) fn add(&mut self, texture: K, desc: D, mut send: impl FnMut(&[D])) {
        if !self.in_batch.insert(texture) {
            send(self.batch);
            self.batch.clear();
            self.in_batch.clear();
            // The new batch opens with this texture's description.
            self.in_batch.insert(texture);
        }
        self.batch.push(desc);
    }

    /// Sends what is left, if anything.
    pub(super) fn finish(self, mut send: impl FnMut(&[D])) {
        if !self.batch.is_empty() {
            send(self.batch);
        }
    }
}

/// [`OnePerTexture`] on a list's batched texture copies.
fn send_batch(fast: &CommandList12) -> impl FnMut(&[D3D12_TEXTURE_COPY_DESC]) + '_ {
    // SAFETY: the list is open; every description names live resources
    // the caller keeps until its submission has finished.
    move |descs| unsafe { fast.copy_texture_regions(descs) }
}

/// A texture a mip list touches, and the state the list leaves it in so
/// far.
struct Touched {
    owner: Arc<RegistryTexture>,
    resource: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    state: D3D12_RESOURCE_STATES,
}

/// The textures of one mip list, in the order first touched.
#[derive(Default)]
struct MipTextures(Vec<Touched>);

impl MipTextures {
    /// The place of `hosted`'s texture. One first touched here is made if
    /// it was not yet, starting in its resting state where a drain sent it
    /// and in the copy destination state otherwise; `None` where the host
    /// had no memory for it (no copy, no state).
    fn place(&mut self, hosted: &Arc<RegistryTexture>) -> Option<usize> {
        if let Some(at) = self
            .0
            .iter()
            .position(|seen| Arc::ptr_eq(&seen.owner, hosted))
        {
            return Some(at);
        }
        let texture = hosted.texture(FirstNeed::DrainUpload)?.clone();
        let state = if hosted.has_drained() {
            hosted.resting_state()
        } else {
            D3D12_RESOURCE_STATE_COPY_DEST
        };
        self.0.push(Touched {
            owner: Arc::clone(hosted),
            resource: texture,
            state,
        });
        Some(self.0.len() - 1)
    }

    /// Moves texture `at` to `state`, adding the transition to `moves`
    /// where it is elsewhere.
    fn move_to(
        &mut self,
        at: usize,
        state: D3D12_RESOURCE_STATES,
        moves: &mut Vec<D3D12_RESOURCE_BARRIER>,
    ) {
        let touched = &mut self.0[at];
        if touched.state != state {
            moves.push(transition(&touched.resource, touched.state, state));
            touched.state = state;
        }
    }

    fn texture(&self, at: usize) -> &ID3D12Resource {
        &self.0[at].resource
    }
}

/// Records `moves`'s transitions, if any, and empties it.
///
/// # Safety
/// `list` is open; the transitions name live textures.
unsafe fn flush_barriers(
    list: &ID3D12GraphicsCommandList,
    moves: &mut Vec<D3D12_RESOURCE_BARRIER>,
) {
    if !moves.is_empty() {
        // SAFETY: promised by the caller.
        unsafe { list.ResourceBarrier(&std::mem::take(moves)) };
    }
}

impl Host {
    /// Ahead of submission `submission`'s lists, what waits in
    /// `crate::texevents` and `crate::mips`, in this order: the mip
    /// handles' copies ([`Host::mips_send`]); the events' drain
    /// ([`Host::texture_drain`]); the slots due to be made again; last, so
    /// that a slot held on a released texture is flipped first, the slots
    /// whose released texture no list reads any more are made null.
    pub(super) fn texture_send(&self, submission: u64, mut gathered: Ahead<'_>) {
        let _span = pegasus_tracy::zone!("texture_send");
        self.mips_send(submission, gathered.as_deref_mut());
        if let Some(drain) = texevents::take_for_submission() {
            self.texture_drain(submission, drain, gathered);
        }
        let flips = texevents::held_slots_due();
        if !flips.is_empty() {
            let flips_began = std::time::Instant::now();
            for slot in flips {
                descriptor::mirror_now(slot);
                texevents::tried(slot);
            }
            texevents::flips_took(flips_began.elapsed().as_micros() as u64);
        }
        for (slot, hosted) in texevents::lingers_expired(finished_through()) {
            // A slot shows only a texture that was made.
            let Some(shown) = hosted.created_texture() else {
                continue;
            };
            if descriptor::unmake_shown(slot, shown) {
                slotfree::nulled(
                    slot,
                    false,
                    || String::from("a released texture of the registry"),
                    || String::from("by the end of a linger"),
                );
                texevents::count_slot_nulled();
            }
        }
    }

    /// [`Host::texture_send`]'s drain of the events' queue. Slots showing a
    /// texture whose memory was released keep it for the lists that may
    /// still read them (`texevents::linger`). One list moves every
    /// uploaded texture once into the copy destination state (those a
    /// drain sent before; a new one is there already), makes every upload
    /// and moves each to the shader-read state, where it stays. Then the
    /// slots the events wrote are made, but those held on what they showed
    /// (`texevents::hold`).
    fn texture_drain(&self, submission: u64, drain: texevents::DrainTake, mut gathered: Ahead<'_>) {
        for (slot, hosted) in drain.slots_to_null {
            texevents::linger(slot, hosted, submission);
        }
        if !drain.copies.is_empty() {
            // The title's streamed textures, named by views in heaps: not
            // tracked per flight.
            self.graphics_send(SEND_EVENT_TEXTURES, |_| false);
            let resting = texevents::resting_shader_read();
            let small = self.send_list(
                gathered.is_some(),
                "layer: texture uploads",
                "no host list for the texture events' uploads",
            );
            let list = &small.1;
            // Each texture once, made here if neither the texture thread
            // nor a slot needed it yet; one the host had no memory for has
            // no copy and no state.
            let mut once = BTreeSet::new();
            let mut textures: Vec<(&RegistryTexture, &ID3D12Resource)> = Vec::new();
            for queued in &drain.copies {
                let hosted: &RegistryTexture = &queued.target;
                if !once.insert(std::ptr::from_ref(hosted) as usize) {
                    continue;
                }
                if let Some(texture) = hosted.texture(FirstNeed::DrainUpload) {
                    textures.push((hosted, texture));
                }
            }
            let into_copy: Vec<D3D12_RESOURCE_BARRIER> = textures
                .iter()
                .filter(|(hosted, _)| hosted.has_drained())
                .map(|&(_, texture)| transition(texture, resting, D3D12_RESOURCE_STATE_COPY_DEST))
                .collect();
            let out_of_copy: Vec<D3D12_RESOURCE_BARRIER> = textures
                .iter()
                .map(|&(_, texture)| transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, resting))
                .collect();
            // SAFETY: the list's last submission has finished; the textures
            // and upload buffers are live (the buffers retired below), the
            // footprints lie inside them.
            unsafe {
                if !into_copy.is_empty() {
                    list.ResourceBarrier(&into_copy);
                }
                match CommandList12::from_list(list) {
                    Some(fast) => crate::agility12::with_texture_batch(|descs| {
                        let mut batches = OnePerTexture::new(descs);
                        for queued in &drain.copies {
                            let Some((buffer, copies)) = queued.copies() else {
                                continue;
                            };
                            let Some(texture) = queued.target.created_texture() else {
                                continue;
                            };
                            let key = texture.as_raw() as usize;
                            for (index, footprint) in copies {
                                batches.add(
                                    key,
                                    buf_to_tex_desc(buffer, texture, index, footprint),
                                    send_batch(&fast),
                                );
                            }
                        }
                        batches.finish(send_batch(&fast));
                    }),
                    None => {
                        for queued in &drain.copies {
                            let Some((buffer, copies)) = queued.copies() else {
                                continue;
                            };
                            let Some(texture) = queued.target.created_texture() else {
                                continue;
                            };
                            for (index, footprint) in copies {
                                copy_region(
                                    list,
                                    &subresource_of(texture, index),
                                    &footprint_in(buffer, footprint),
                                );
                            }
                        }
                    }
                }
                if !out_of_copy.is_empty() {
                    list.ResourceBarrier(&out_of_copy);
                }
            }
            let alone = self.send_off(
                list,
                &mut gathered,
                "the texture events' uploads could not be sent",
            );
            for (hosted, _) in &textures {
                hosted.set_sent(submission);
            }
            keep_small(submission, small, Vec::new());
            if alone {
                self.card_sent(MAIN);
            }
        }
        // Kept until this submission has finished.
        for queued in drain.copies {
            if let Some(staging) = queued.upload_buffer() {
                retire(staging);
            }
        }
        for slot in drain.slots_to_make {
            descriptor::mirror_now(slot);
        }
    }

    /// For [`Host::texture_send`], the mip handles' work (`crate::mips`)
    /// in one list: uploads and card copies in the order they were queued,
    /// each texture moved to the copy state the op needs from the
    /// state the last op left it in, and every texture of the list to its
    /// resting state at its end. A texture that became a handle's is
    /// recorded as copied ahead of this submission, becomes the handle's
    /// entry if it waited behind it (`texevents::handle_sent`), and
    /// the slots showing the handle are made again
    /// (`texevents::hold` keeps each on its old texture until the
    /// new one's copies run before every list that can read it).
    fn mips_send(&self, submission: u64, mut gathered: Ahead<'_>) {
        use mips::DrainStep;
        // Once per submission: the kept textures check the card's memory.
        mips::store_check();
        let steps = mips::take_queued();
        if steps.is_empty() {
            return;
        }
        let _span = pegasus_tracy::zone!("mips: the handles' copies");
        self.graphics_send(SEND_MIP_HANDLES, |_| false);
        let small = self.send_list(
            gathered.is_some(),
            "layer: mip handles' copies",
            "no host list for the mip handles' copies",
        );
        let list = &small.1;
        let mut touched = MipTextures::default();
        let mut shown: Vec<(u64, Arc<RegistryTexture>)> = Vec::new();
        let mut held_uploads: Vec<ID3D12Resource> = Vec::new();
        // SAFETY: the list's last submission has finished; the textures and
        // upload buffers are live (the buffers retired below), footprints
        // and subresources inside them.
        unsafe {
            let fast = CommandList12::from_list(list);
            let mut moves: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
            for step in &steps {
                match step {
                    DrainStep::Upload {
                        into: target_mip,
                        buffer,
                        footprints: copies,
                    } => {
                        held_uploads.push(buffer.clone());
                        let Some(at) = touched.place(target_mip) else {
                            continue;
                        };
                        touched.move_to(at, D3D12_RESOURCE_STATE_COPY_DEST, &mut moves);
                        flush_barriers(list, &mut moves);
                        // Several subresources of one texture: one copy each.
                        for &(index, footprint) in copies {
                            copy_region(
                                list,
                                &subresource_of(touched.texture(at), index),
                                &footprint_in(buffer, footprint),
                            );
                        }
                    }
                    DrainStep::Copy {
                        from,
                        into: copy_target,
                        subresources,
                    } => {
                        let (Some(source), Some(target)) =
                            (touched.place(from), touched.place(copy_target))
                        else {
                            continue;
                        };
                        touched.move_to(source, D3D12_RESOURCE_STATE_COPY_SOURCE, &mut moves);
                        touched.move_to(target, D3D12_RESOURCE_STATE_COPY_DEST, &mut moves);
                        flush_barriers(list, &mut moves);
                        match fast.as_ref().filter(|_| subresources.len() > 1) {
                            Some(fast) => crate::agility12::with_texture_batch(|descs| {
                                descs.extend(subresources.iter().map(|&(read, write)| {
                                    crate::agility12::tex_to_tex_desc(
                                        touched.texture(target),
                                        write,
                                        touched.texture(source),
                                        read,
                                    )
                                }));
                                fast.copy_texture_regions(descs);
                            }),
                            None => {
                                for &(read, write) in subresources {
                                    let to = subresource_of(touched.texture(target), write);
                                    copy_region(
                                        list,
                                        &to,
                                        &subresource_of(touched.texture(source), read),
                                    );
                                }
                            }
                        }
                    }
                    DrainStep::Swap {
                        handle,
                        hosted: newly,
                    } => {
                        // Touched for its resting state at the end.
                        let _ = touched.place(newly);
                        shown.push((*handle, newly.clone()));
                    }
                }
            }
            drop(fast);
            for at in 0..touched.0.len() {
                let rest = touched.0[at].owner.resting_state();
                touched.move_to(at, rest, &mut moves);
            }
            if !moves.is_empty() {
                list.ResourceBarrier(&moves);
            }
        }
        let alone = self.send_off(
            list,
            &mut gathered,
            "the mip handles' copies could not be sent",
        );
        for entry in &touched.0 {
            entry.owner.mark_drained();
        }
        for (handle, hosted) in &shown {
            hosted.set_sent(submission);
            // A texture swapped in while no drain had copied it was queued
            // behind the handle's current one; it takes that place now,
            // ahead of the slots being made again further down.
            texevents::handle_sent(*handle, hosted);
            // Whatever is sent after this point runs behind the handle's
            // upload (`crate::mips::level_image`).
            mips::sent(*handle);
        }
        keep_small(submission, small, Vec::new());
        if alone {
            self.card_sent(MAIN);
        }
        // Kept until this submission has finished.
        for held in held_uploads {
            retire(held);
        }
        drop(touched);
        drop(steps);
        for (handle, _) in shown {
            let showing = texevents::slots_showing(handle);
            mips::remade(showing.len() as u64);
            for slot in showing {
                descriptor::remake(slot, descriptor::host::MirrorCause::Drain);
            }
        }
    }

    /// Ahead of submission `submission`'s lists: the texture events' uploads
    /// into title texture objects' host copies (the video planes). One
    /// list takes each texture from the layouts the lists submitted so far
    /// left it in to the copy destination layout, where those do not hold a
    /// copy's write (`crate::barriers::bracket`), makes every upload in
    /// event order, and takes each back.
    pub(super) fn object_send(&self, submission: u64, mut gathered: Ahead<'_>) {
        let _span = pegasus_tracy::zone!("object_send");
        let video_ups = texevents::object_uploads_waiting();
        if video_ups.is_empty() {
            return;
        }
        let key = |queued: &texevents::TitleObjectUpload| Arc::as_ptr(&queued.host) as usize;
        self.graphics_send(SEND_OBJECT_TEXTURES, |touch| {
            video_ups
                .iter()
                .any(|queued| touch.textures.contains_key(&key(queued)))
        });
        // Each texture is taken to the copy layout once and back once.
        let mut once = BTreeSet::new();
        let mut into_copy = Vec::new();
        let mut out_again = Vec::new();
        for queued in video_ups.iter().filter(|queued| once.insert(key(queued))) {
            let (there, from_there) =
                crate::barriers::bracket(&queued.host, crate::barriers::ACCESS_COPY_DEST);
            into_copy.extend(there);
            out_again.extend(from_there);
        }
        let small = self.send_list(
            gathered.is_some(),
            "layer: uploads into texture objects",
            "no host list for the texture events' uploads into texture objects",
        );
        let list = &small.1;
        crate::barriers::record_textures(list, &into_copy);
        // SAFETY: the list's last submission has finished; the textures and
        // upload buffers are live (retired below), with every footprint
        // inside its buffer.
        unsafe {
            match CommandList12::from_list(list) {
                Some(fast) => crate::agility12::with_texture_batch(|descs| {
                    let mut batches = OnePerTexture::new(descs);
                    for queued in &video_ups {
                        let texture = &queued.host.texture;
                        for &(index, footprint) in &queued.copies {
                            let desc = buf_to_tex_desc(&queued.buffer, texture, index, footprint);
                            batches.add(texture.as_raw() as usize, desc, send_batch(&fast));
                        }
                    }
                    batches.finish(send_batch(&fast));
                }),
                None => {
                    for queued in &video_ups {
                        for &(index, footprint) in &queued.copies {
                            let to = subresource_of(&queued.host.texture, index);
                            copy_region(list, &to, &footprint_in(&queued.buffer, footprint));
                        }
                    }
                }
            }
        }
        crate::barriers::record_textures(list, &out_again);
        let alone = self.send_off(
            list,
            &mut gathered,
            "the texture events' uploads into texture objects could not be sent",
        );
        keep_small(submission, small, Vec::new());
        if alone {
            self.card_sent(MAIN);
        }
        // Kept until this submission has finished.
        for queued in video_ups {
            retire(queued.buffer);
            retire(queued.host);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::OnePerTexture;

    /// Feeds `(texture, desc)` pairs and returns the batches sent.
    fn batches(feed: &[(u32, char)]) -> Vec<Vec<char>> {
        let mut sent = Vec::new();
        let mut scratch = Vec::new();
        let mut batch = OnePerTexture::new(&mut scratch);
        for &(texture, desc) in feed {
            batch.add(texture, desc, |full| sent.push(full.to_vec()));
        }
        batch.finish(|rest| sent.push(rest.to_vec()));
        sent
    }

    #[test]
    fn distinct_textures_share_one_batch() {
        assert_eq!(
            batches(&[(1, 'a'), (2, 'b'), (3, 'c')]),
            vec![vec!['a', 'b', 'c']]
        );
    }

    #[test]
    fn a_texture_written_twice_starts_a_new_batch_at_its_second_copy() {
        let sent = batches(&[(1, 'a'), (2, 'b'), (1, 'c'), (2, 'd'), (2, 'e')]);
        assert_eq!(sent, vec![vec!['a', 'b'], vec!['c', 'd'], vec!['e']]);
    }

    #[test]
    fn one_texture_written_thrice_is_three_batches() {
        assert_eq!(
            batches(&[(7, 'a'), (7, 'b'), (7, 'c')]),
            vec![vec!['a'], vec!['b'], vec!['c']]
        );
    }

    #[test]
    fn nothing_fed_sends_nothing() {
        assert!(batches(&[]).is_empty());
    }
}
