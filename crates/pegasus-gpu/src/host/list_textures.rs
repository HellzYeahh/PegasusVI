//! What a host list does with textures: the title's textures it names
//! (for the order between the host queues and for the copy back), the
//! layouts the title's barriers leave them in, the layer's own textures it
//! moves out of their resting state and back, and the colour twins of
//! depth textures it copies into and out of.
//!
//! The list records no layout change for a title texture: the title's
//! barriers already have it where a use needs it (`crate::barriers`).

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, Once};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_STATES};

use super::{
    HostList, TextureUse, WRITE_STATES, legal_for, record_plane_pass, record_twin_copy, transition,
    use_class,
};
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
        with(
            named
                .entry(key_of(copy))
                .or_insert_with(|| TextureUse::of(copy)),
        )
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
        held(&self.entries).push((Arc::clone(host_copy), range, layout));
    }

    /// At the list's submission, in the title's order: each texture takes
    /// the layouts the list's barriers leave it in
    /// (`crate::resource::HostTexture::stated`), with the entries locked
    /// the whole time.
    pub(super) fn layouts_submitted(&self) {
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
        let entries = held(&self.entries);
        let own = entries
            .iter()
            .filter(|(texture, _, _)| Arc::ptr_eq(texture, host_copy))
            .last();
        Some(own.map_or(submitted, |&(_, _, layout)| layout))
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
    /// pass ([`record_plane_pass`]) outside the title's occlusion queries,
    /// the whole texture taken to depth write and back around it; that
    /// pass leaves its own state on the list, which the next draw or
    /// dispatch replaces ([`HostList::plane_pass_state_left`]). Compute-type
    /// lists cannot draw: the pass is skipped there, counted and warned
    /// about once.
    pub(crate) fn twin_out(&self, depth: &Arc<HostTexture>, twin: &Arc<Twin>, sub: [u32; 6]) {
        if !self.copy_with_twin(depth, twin, sub, false) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        crate::barriers::tallies::add(crate::barriers::tallies::TWINS_OUT, 1);
        let Some(plane) = twin.plane.as_ref() else {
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
        self.plane_pass_left.store(true, Ordering::Relaxed);
    }

    /// Before a draw or dispatch sets anything: whether the list holds the
    /// state the depth plane pass left ([`HostList::twin_out`]), which the
    /// caller then replaces with the title's. Answers yes once per pass.
    pub(crate) fn plane_pass_state_left(&self) -> bool {
        if !self.plane_pass_left.load(Ordering::Relaxed) {
            return false;
        }
        self.plane_pass_left.swap(false, Ordering::Relaxed)
    }
}
