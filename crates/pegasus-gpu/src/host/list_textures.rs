//! What a host list does with textures: the title's textures it names
//! (for the order between the host queues and for the copy back), the
//! layouts the title's barriers leave them in, the layer's own textures it
//! moves out of their resting state and back, and the colour twins of
//! depth textures it copies into and out of.
//!
//! The list records no layout change for a title texture: the title's
//! barriers already have it where a use needs it (`crate::barriers`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Once};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_STATES};

use super::{
    DIRTY_AWAY, DIRTY_ENTRIES, DIRTY_NAMED, DIRTY_TWINS, HostList, TextureUse, WRITE_STATES,
    legal_for, record_plane_pass, record_twin_copy, transition, use_class,
};
use crate::dlssfg::FgProvider;
use crate::resource::{HostTexture, Twin};

/// Legacy resource states (`D3D12_RESOURCE_STATE_*`) named here.
const UNORDERED_ACCESS: u32 = 0x8;
const PIXEL_SHADER_RESOURCE: u32 = 0x80;
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;
/// The legacy states of the graphics pipeline, which a compute-type list
/// cannot move a resource into or out of.
const GRAPHICS_ONLY: u32 = 0x2 | 0x4 | 0x10 | 0x20 | 0x80 | 0x100 | 0x1000 | 0x2000 | 0x100_0000;

/// `lock` taken, taken over if a panicking holder poisoned it.
fn held<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The key a texture's host copy is filed under: its address.
fn key_of<T>(shared: &Arc<T>) -> usize {
    Arc::as_ptr(shared) as usize
}

// Debug evidence travels with the recording, including detached lists.
// A reset discards it with the other holds. Never key it by a guest pointer.
struct DepthCheck {
    texture: Arc<HostTexture>,
    provider: FgProvider,
    checked: AtomicBool,
}

static WATCHING: AtomicU64 = AtomicU64::new(0);
// Recorded, first submissions, replays, discarded before submission, incompatible.
static ORDERED: [[AtomicU64; 5]; 3] = [const { [const { AtomicU64::new(0) }; 5] }; 3];

impl Drop for DepthCheck {
    fn drop(&mut self) {
        if !self.checked.load(Ordering::Relaxed) {
            ORDERED[self.provider.slot()][3].fetch_add(1, Ordering::Relaxed);
        }
        WATCHING.fetch_sub(1, Ordering::Relaxed);
    }
}

// Mirror HostTexture's Layouts::set. A zero mip count encodes a flat
// subresource index (or ALL). Otherwise each axis must include zero.
fn layout_at_zero(ranges: impl DoubleEndedIterator<Item = ([u32; 6], u32)>) -> Option<u32> {
    ranges
        .rev()
        .find_map(|([mip, mips, slice, slices, plane, planes], layout)| {
            let covers = if mips == 0 {
                mip == u32::MAX || mip == 0
            } else {
                mip == 0 && slice == 0 && slices > 0 && plane == 0 && planes > 0
            };
            covers.then_some(layout)
        })
}

#[cfg(test)]
#[test]
fn subresource_zero_follows_only_covering_barriers() {
    let all = (crate::barriers::WHOLE, 1);
    let zero = ([0; 6], 2);
    let other = ([1, 0, 0, 0, 0, 0], 3);
    let ranged = ([0, 3, 0, 1, 0, 2], 4);
    let unrelated = [
        other,
        ([1, 3, 0, 1, 0, 1], 5),
        ([0, 1, 1, 1, 0, 1], 6),
        ([0, 1, 0, 1, 1, 1], 7),
        ([0, 1, 0, 0, 0, 1], 8),
        ([0, 1, 0, 1, 0, 0], 9),
    ];
    assert_eq!(layout_at_zero(unrelated.into_iter()), None);
    let submitted = [zero, other];
    let layout = |local: &[_]| layout_at_zero(submitted.iter().chain(local).copied());
    assert_eq!(layout(&unrelated), Some(2));
    assert_eq!(layout(&[all, ranged, other]), Some(4));
    assert_eq!(layout(&[ranged, all]), Some(1));
    assert_eq!(layout(&[all, zero, other]), Some(2));
}

impl TextureUse {
    /// The list uses the texture as `kind` (see [`use_class`]) needing
    /// legacy states `asked`, writing it if `writes`. Returns the class of
    /// its use before, and whether this use asks for a state the uses of
    /// the same class since the last change did not (or, with no state
    /// asked, whether the class changed).
    fn meet(&mut self, kind: u32, asked: u32, writes: bool) -> (u32, bool) {
        let previous = std::mem::replace(&mut self.last, kind);
        let kind_changed = previous != kind;
        if kind_changed {
            self.seen = 0;
        }
        let new_state = (self.seen & asked) != asked;
        let fresh = new_state || (asked == 0 && kind_changed);
        self.seen |= asked;
        self.write |= writes;
        (previous, fresh)
    }
}

impl HostList {
    /// Runs `with` on the list's entry for the title texture `copy`,
    /// making the entry on first sight; the `named` lock is held for that
    /// time only.
    fn on_named<R>(&self, copy: &Arc<HostTexture>, with: impl FnOnce(&mut TextureUse) -> R) -> R {
        let mut named = held(&self.named);
        let result = with(
            named
                .entry(key_of(copy))
                .or_insert_with(|| TextureUse::of(copy)),
        );
        self.mark_dirty(DIRTY_NAMED);
        result
    }

    /// A title command about to be recorded uses title texture `resource`,
    /// host copy `host_copy`, needing legacy state `needs` (a target, a depth
    /// target read or written, a shader's read or unordered access, a side
    /// of a copy or resolve). Noted: that the list names the texture and
    /// whether it writes it ([`super::QueueReach`]), and a write for the copy
    /// back (`crate::copyback`). A texture of the layer's own is moved for
    /// the use ([`HostList::move_own`]). Diagnostics check the use against
    /// the title's barriers (`crate::barriers::used`).
    ///
    /// Returns whether the use differs from the list's last use of the
    /// texture: a write after a read or another write, a read after a
    /// write, or the first use ([`TextureUse::last`]).
    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn uses(
        &self,
        resource: crate::object::This,
        host_copy: &Arc<HostTexture>,
        needs: u32,
    ) -> bool {
        let allowed = legal_for(host_copy.bind_flags(), needs);
        self.mark_non_pure_barrier();
        if host_copy.resting_state().is_some() {
            self.move_own(host_copy, needs);
        }
        if crate::copyback::writes(allowed) {
            let mut on_steps = self.deferred();
            on_steps
                .wrote
                .entry(resource as usize)
                .or_insert_with(|| Arc::clone(host_copy));
            drop(on_steps);
            // Diagnostics: the card writes a texture whose CPU lock writes
            // land in its host copy (`crate::texevents`, `lock_written`).
            #[cfg(feature = "diagnostics")]
            host_copy.list_wrote();
        }
        // Judged by what the title asks: unordered access to a depth
        // texture, which its host copy's flags rule out, writes its twin.
        let writes = needs & WRITE_STATES != 0;
        let kind = use_class(needs);
        let (before, _fresh) = self.on_named(host_copy, |entry| entry.meet(kind, needs, writes));
        // Diagnostics: where the title's barriers have the texture at this
        // use. (Unordered access asked of a depth texture is its twin's;
        // the title has the texture in that layout all the same.)
        #[cfg(feature = "diagnostics")]
        if _fresh && host_copy.resting_state().is_none() {
            let checked = if needs == UNORDERED_ACCESS {
                needs
            } else {
                allowed
            };
            crate::barriers::used(
                self,
                resource as usize,
                checked,
                std::panic::Location::caller(),
            );
        }
        if kind == before {
            return false;
        }
        self.use_changes.fetch_add(1, Ordering::Relaxed);
        // A texture's first use in the list follows no draw of the list
        // that made it readable, so it is not counted.
        if writes && before != 0 {
            self.writes_begun.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    /// How many times a texture the list names went from another use to a
    /// writing one (a target, unordered access, a copy or resolve
    /// destination, a clear). While this and [`HostList::id`] hold still,
    /// what a draw did to make a texture readable to its shaders still
    /// stands (`crate::draw`, `Seen`).
    pub(crate) fn texture_write_turns(&self) -> u64 {
        self.writes_begun.load(Ordering::Relaxed)
    }

    /// The list's last use of `copy` ([`HostList::uses`]), if any, for the
    /// diagnostics that read a texture within the list.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn last_use(&self, copy: &Arc<HostTexture>) -> Option<u32> {
        if !self.is_dirty(DIRTY_NAMED) {
            return None;
        }
        let named = held(&self.named);
        let last = named.get(&key_of(copy))?.last;
        (last != 0).then_some(last)
    }

    /// The list's number and the count of changes of a named texture's
    /// last use: while both are unchanged, every texture's last use is the
    /// one it had when they were read.
    pub(crate) fn texture_use_key(&self) -> (u64, u64) {
        let number = self.id();
        (number, self.use_changes.load(Ordering::Relaxed))
    }

    /// A title barrier just read for this list leaves subresources `range` of
    /// host texture `host_copy` in host layout `layout` (`crate::barriers`,
    /// `title_groups`); `title_writes` when the title writes the texture in that
    /// layout. The list names the texture (as written if so) for the order
    /// between the host queues, and keeps the entry until it is submitted
    /// (see [`HostList::layouts_submitted`]).
    pub(crate) fn stated(
        &self,
        host_copy: &Arc<HostTexture>,
        range: [u32; 6],
        layout: u32,
        title_writes: bool,
    ) {
        self.on_named(host_copy, |entry| entry.write |= title_writes);
        let mut entries = held(&self.entries);
        entries.push((Arc::clone(host_copy), range, layout));
        self.mark_dirty(DIRTY_ENTRIES);
    }

    /// The SR binding must have named this exact copy as a shader read.
    pub(crate) fn fg_shader_read(&self, texture: &Arc<HostTexture>) -> bool {
        const SRV: u32 = 0x40;
        legal_for(texture.bind_flags(), SRV) == SRV
            && self.is_dirty(DIRTY_NAMED)
            && held(&self.named).get(&key_of(texture)).is_some_and(|use_| {
                Arc::ptr_eq(&use_._copy, texture)
                    && use_.last == super::TEXTURE_READ
                    && use_.seen & SRV != 0
            })
    }

    pub(crate) fn verify_fg_depth(&self, texture: &Arc<HostTexture>, provider: FgProvider) {
        static DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*DEBUG.get_or_init(|| pegasus_core::switch::on("PEGASUS_D3D12_DEBUG")) {
            return;
        }
        WATCHING.fetch_add(1, Ordering::Relaxed);
        ORDERED[provider.slot()][0].fetch_add(1, Ordering::Relaxed);
        self.hold(Box::new(DepthCheck {
            texture: texture.clone(),
            provider,
            checked: AtomicBool::new(false),
        }));
    }

    pub(crate) fn fg_depth_totals(provider: FgProvider) -> [u64; 5] {
        std::array::from_fn(|i| ORDERED[provider.slot()][i].load(Ordering::Relaxed))
    }

    #[cold]
    fn check_incoming_depth(&self) {
        let work = self.deferred();
        for check in work
            .held
            .iter()
            .filter_map(|item| item.downcast_ref::<DepthCheck>())
        {
            // There was no covering barrier before the copy. At this point
            // all preceding lists, including folded barriers, have published.
            let layout = layout_at_zero(check.texture.barrier_ranges().into_iter());
            let replay = check.checked.swap(true, Ordering::Relaxed);
            let counts = &ORDERED[check.provider.slot()];
            counts[1 + usize::from(replay)].fetch_add(1, Ordering::Relaxed);
            if !crate::dlssfg::copy_layout(layout, self.is_compute_type())
                && counts[4].fetch_add(1, Ordering::Relaxed) == 0
            {
                crate::dlssfg::ordered_depth_failure(
                    check.provider,
                    format!(
                        "FG ordered depth BLOCKER: list={} layout={layout:?} compute={} replay={replay}",
                        self.id(),
                        self.is_compute_type()
                    ),
                );
            }
        }
    }

    /// At the list's submission, in the title's order: each texture takes
    /// the layouts the list's barriers leave it in
    /// (`crate::resource::HostTexture::stated`), with the entries locked
    /// the whole time.
    pub(super) fn layouts_submitted(&self) {
        if WATCHING.load(Ordering::Relaxed) != 0 {
            self.check_incoming_depth();
        }
        if !self.is_dirty(DIRTY_ENTRIES) {
            return;
        }
        let entries = held(&self.entries);
        for (host_copy, range, layout) in entries.iter() {
            host_copy.stated(*range, *layout);
        }
    }

    /// The host layout `host_copy` has at this point of the recording: where
    /// the lists submitted so far left it
    /// ([`crate::resource::HostTexture::barrier_ranges`]), then this list's own
    /// barrier entries for it in order. Only for a texture of a single
    /// subresource (a presented frame); `None` for others.
    pub(crate) fn layout_now(&self, host_copy: &Arc<HostTexture>) -> Option<u32> {
        if host_copy.extent() != [1, 1, 1] {
            return None;
        }
        let submitted = host_copy.barrier_ranges().first()?.1;
        if !self.is_dirty(DIRTY_ENTRIES) {
            return Some(submitted);
        }
        let entries = held(&self.entries);
        let own = entries
            .iter()
            .rfind(|(texture, _, _)| Arc::ptr_eq(texture, host_copy));
        Some(own.map_or(submitted, |&(_, _, layout)| layout))
    }

    /// Only an ordered barrier in this recording proves the local before-layout
    /// for a corrective SR transition. Earlier lists may still await submission.
    pub(crate) fn layout_zero_local(&self, host_copy: &Arc<HostTexture>) -> Option<u32> {
        if !self.is_dirty(DIRTY_ENTRIES) {
            return None;
        }
        let entries = held(&self.entries);
        layout_at_zero(entries.iter().filter_map(|(texture, range, layout)| {
            Arc::ptr_eq(texture, host_copy).then_some((*range, *layout))
        }))
    }

    /// Effective mip/slice/plane zero layout and whether it is local.
    pub(crate) fn layout_zero_with_source(
        &self,
        host_copy: &Arc<HostTexture>,
    ) -> (Option<u32>, bool) {
        match self.layout_zero_local(host_copy) {
            Some(layout) => (Some(layout), true),
            None => (
                layout_at_zero(host_copy.barrier_ranges().into_iter()),
                false,
            ),
        }
    }

    pub(crate) fn layout_zero_now(&self, host_copy: &Arc<HostTexture>) -> Option<u32> {
        self.layout_zero_with_source(host_copy).0
    }

    /// One of the layer's own textures (`crate::resource::HostTexture::resting_state`)
    /// is about to be used needing legacy state `needs`: it is moved there
    /// from the state the list has it in, unless its resting state holds
    /// the use. [`HostList::return_own_textures`] returns it to rest before the close,
    /// so each list finds it resting. A compute-type list skips (and warns
    /// once about) a move into or out of a graphics-only state.
    pub(super) fn move_own(&self, host_copy: &Arc<HostTexture>, needs: u32) {
        let Some(resting) = host_copy.resting_state() else {
            return;
        };
        let on_compute = self.is_compute_type();
        let mut needed = legal_for(host_copy.bind_flags(), needs);
        if on_compute {
            needed &= !GRAPHICS_ONLY;
        }
        let target = match needed & !resting {
            0 => resting,
            _ => needed,
        };
        let mut away = held(&self.away);
        let place = away
            .iter()
            .position(|(texture, _)| Arc::ptr_eq(texture, host_copy));
        let current = match place {
            Some(at) => away[at].1,
            None => resting,
        };
        if current == target {
            return;
        }
        if on_compute && (current | target) & GRAPHICS_ONLY != 0 {
            static WARNED: Once = Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    from = format_args!("{current:#x}"),
                    to = format_args!("{target:#x}"),
                    "own texture: a graphics-only state change skipped on a compute-type list"
                )
            });
            return;
        }
        match place {
            None => {
                away.push((Arc::clone(host_copy), target));
                self.any_moved.store(true, Ordering::Relaxed);
                self.mark_dirty(DIRTY_AWAY);
            }
            Some(at) if target == resting => {
                away.swap_remove(at);
            }
            Some(at) => away[at].1 = target,
        }
        drop(away);
        let states = |raw: u32| D3D12_RESOURCE_STATES(raw as i32);
        let moved = transition(&host_copy.texture, states(current), states(target));
        // SAFETY: the list is open and the texture alive (its host copy is held).
        unsafe { self.d3d_list().ResourceBarrier(&[moved]) };
    }

    /// Before the close: every texture of the layer's own that the list
    /// has out of its resting state goes back to it, in one barrier call.
    /// With list reuse on, nothing is looked at unless one was moved.
    pub(super) fn return_own_textures(&self) {
        if !self.is_dirty(DIRTY_AWAY) {
            self.any_moved.store(false, Ordering::Relaxed);
            return;
        }
        let nothing_moved = || !self.any_moved.swap(false, Ordering::Relaxed);
        if crate::perf_flags::opt_list_reuse() && nothing_moved() {
            return;
        }
        let moved = std::mem::take(&mut *held(&self.away));
        let mut back: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        for (copy, state) in moved.iter() {
            if let Some(rest) = copy.resting_state() {
                let from = D3D12_RESOURCE_STATES(*state as i32);
                back.push(transition(
                    &copy.texture,
                    from,
                    D3D12_RESOURCE_STATES(rest as i32),
                ));
            }
        }
        if back.is_empty() {
            return;
        }
        // SAFETY: the list is open and the textures alive (`moved`).
        unsafe { self.d3d_list().ResourceBarrier(&back) };
    }

    /// A command of the list names a depth texture's twin (through a view,
    /// or a copy): the twin is held until the list is reset, whatever the title
    /// releases meanwhile.
    pub(crate) fn keep_twin(&self, twin: &Arc<Twin>) {
        let mut twins = held(&self.twins);
        twins
            .entry(key_of(twin))
            .or_insert_with(|| Arc::clone(twin));
        self.mark_dirty(DIRTY_TWINS);
    }

    /// Records the copy of subresources `range` of depth texture `depth` into
    /// its colour twin (`into_twin`), or the twin's back into the texture; the
    /// texture stays in the common layout (`crate::barriers`), the twin is
    /// moved from rest for the copy and left in unordered access. A range of
    /// a depth texture with a stencil plane is refused (its planes' twins
    /// are copied whole): false, counted, said once.
    fn copy_with_twin(
        &self,
        depth: &Arc<HostTexture>,
        twin: &Arc<Twin>,
        range: [u32; 6],
        into_twin: bool,
    ) -> bool {
        let partial = range != crate::barriers::WHOLE;
        if partial && twin.through.is_some() {
            #[cfg(feature = "diagnostics")]
            crate::barriers::tallies::add(crate::barriers::tallies::TWINS_NOT, 1);
            static WARNED: Once = Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    sub = ?range,
                    "title barrier moves part of a depth texture with a stencil plane into or out \
                     of unordered access; plane twins are only copied whole, so this part is not \
                     (warned once, counted)"
                );
            });
            return false;
        }
        self.coalesce.note_mixed_work();
        self.mark_non_pure_barrier();
        self.keep_twin(twin);
        if !into_twin {
            self.on_named(depth, |entry| entry.write = true);
        }
        crate::cardzones::own(self, "layer: depth textures and their twins");
        let copy_side = match into_twin {
            true => COPY_DEST,
            false => COPY_SOURCE,
        };
        self.move_own(&twin.colour, copy_side);
        record_twin_copy(self.d3d_list(), depth, twin, range, into_twin);
        self.move_own(&twin.colour, UNORDERED_ACCESS);
        true
    }

    /// Behind a title barrier taking subresources `sub` of depth texture
    /// `depth` into unordered access: its twin, which shaders write and
    /// read from now on, gets the texture's contents.
    pub(crate) fn twin_in(&self, depth: &Arc<HostTexture>, twin: &Arc<Twin>, sub: [u32; 6]) {
        let copied = self.copy_with_twin(depth, twin, sub, true);
        #[cfg(feature = "diagnostics")]
        if copied {
            crate::barriers::tallies::add(crate::barriers::tallies::TWINS_IN, 1);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = copied;
    }

    /// Ahead of a title barrier taking subresources `sub` of depth texture
    /// `depth` out of unordered access: the texture gets what shaders wrote
    /// to its twin. A depth plane's twin is then drawn into the plane by a
    /// pass ([`record_plane_pass`]) outside the title's occlusion queries
    /// whenever a shader actually requested a depth-plane UAV
    /// (`twin.plane_uav_used`), the whole texture taken to depth write and
    /// back around it; that pass leaves its own state on the list, which the
    /// next draw or dispatch replaces ([`HostList::take_plane_pass_state_left`]).
    /// Compute-type lists cannot draw: the pass is skipped there, counted and
    /// warned about once.
    pub(crate) fn twin_out(&self, depth: &Arc<HostTexture>, twin: &Arc<Twin>, sub: [u32; 6]) {
        if !self.copy_with_twin(depth, twin, sub, false) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        crate::barriers::tallies::add(crate::barriers::tallies::TWINS_OUT, 1);
        let Some(plane) = twin
            .plane
            .as_ref()
            .filter(|_| twin.plane_uav_used.load(Ordering::Acquire))
        else {
            return;
        };
        if self.is_compute_type() {
            crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
            static WARNED: Once = Once::new();
            WARNED.call_once(|| {
                tracing::warn!("depth plane twin pass skipped: the list is a compute-type list");
            });
            return;
        }
        crate::query::outside(self, || {
            let [to_depth_write, to_common] = crate::barriers::depth_written(depth);
            crate::barriers::record_textures(self.d3d_list(), &[to_depth_write]);
            self.move_own(plane, PIXEL_SHADER_RESOURCE);
            record_plane_pass(self.d3d_list(), &depth.texture, &plane.texture);
            self.move_own(plane, UNORDERED_ACCESS);
            crate::barriers::record_textures(self.d3d_list(), &[to_common]);
        });
        self.plane_pass_left.store(true, Ordering::Release);
    }

    /// Non-destructive peek: whether the list still holds the internal GPU
    /// state left by [`HostList::twin_out`] (`record_plane_pass`). Fast-path
    /// guards (`capture_mega_draw`, `FastIndirectBindStamp`, `PendingIndirect`,
    /// `last_indirect`) MUST call this peek so they never consume the flag
    /// before [`crate::draw::State::bind`] runs `forget_host_state`.
    #[inline]
    pub(crate) fn has_plane_pass_state_left(&self) -> bool {
        self.plane_pass_left.load(Ordering::Acquire)
    }

    /// Destructive consume — ONLY called by [`crate::draw::State::bind`]
    /// immediately before `forget_host_state(list)` restores title heaps,
    /// root signatures, targets, viewports, scissors, and topology.
    #[inline]
    pub(crate) fn take_plane_pass_state_left(&self) -> bool {
        if !self.plane_pass_left.load(Ordering::Acquire) {
            return false;
        }
        self.plane_pass_left.swap(false, Ordering::AcqRel)
    }
}

#[cfg(test)]
mod plane_pass_flag_tests {
    use std::sync::atomic::Ordering;

    #[test]
    fn has_plane_pass_state_left_is_non_destructive_and_take_consumes_once() {
        let (list, _journal) = super::super::pix_test_support::mock_host_list();
        assert!(!list.has_plane_pass_state_left());
        assert!(!list.take_plane_pass_state_left());

        // Simulate `HostList::twin_out` leaving `PlaneDrawer` state on the list.
        list.plane_pass_left.store(true, Ordering::Release);

        // Multiple fast-path guards (`capture_mega_draw`, `FastIndirectBindStamp`,
        // `PendingIndirect`, `last_indirect`) peeking must NOT clear the flag.
        assert!(list.has_plane_pass_state_left());
        assert!(list.has_plane_pass_state_left());
        assert!(list.has_plane_pass_state_left());

        // Sole consumer (`State::bind`) takes the flag exactly once before
        // `forget_host_state(list)` restores title heaps and roots.
        assert!(list.take_plane_pass_state_left());
        assert!(!list.has_plane_pass_state_left());
        assert!(!list.take_plane_pass_state_left());
    }
}
