//! Render targets and the depth target.
//!
//! The title sets them by descriptor handle. What a handle names is looked
//! up once, at the set: the title may rewrite the descriptor afterwards,
//! and a host list that takes over from this one (a cut, or after a foreign
//! recorder) must get the views as they were then ([`State::targets_again`]).
//! Host views of those are set on the host list at once. Each draw then
//! notes the textures' uses on the list (render target, depth written or
//! only tested), skipping the note while nothing the note depends on has
//! changed ([`State::note_targets_used`]).

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DSV_FLAG_READ_ONLY_DEPTH,
    D3D12_DSV_FLAG_READ_ONLY_STENCIL, D3D12_RESOURCE_STATE_DEPTH_READ,
    D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_RENDER_TARGET,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D32_FLOAT};

use crate::descriptor::RtvRecord;
#[cfg(feature = "diagnostics")]
use crate::descriptor::host::drawstat::{
    self as stat, TARGETS_COMPARED, TARGETS_DIFFERENT, TARGETS_NOTED, TARGETS_SKIPPED,
};
use crate::host::HostList;
use crate::object::This;

/// The uses a draw notes for its textures (`crate::list::uses`), as legacy
/// resource states.
const AS_TARGET: u32 = D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32;
pub(super) const DEPTH_WRITTEN: u32 = D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32;
pub(super) const DEPTH_TESTED: u32 = D3D12_RESOURCE_STATE_DEPTH_READ.0 as u32;

/// One list's targets.
#[derive(Default)]
pub(super) struct Targets {
    /// Whether the title set targets on this list at all; then the handles
    /// it passed and the views they named at that moment.
    chosen: bool,
    handles: Vec<u64>,
    depth_handle: u64,
    views: Vec<RtvRecord>,
    depth_view: Option<RtvRecord>,
    /// The title resources behind the host views now set (null views
    /// left out), for their uses.
    pub(super) colour: Vec<usize>,
    /// The depth texture's title resource; 0 for none.
    pub(super) depth: usize,
    /// What the depth view does to its texture: [`DEPTH_WRITTEN`] or
    /// [`DEPTH_TESTED`].
    pub(super) depth_use: u32,
    /// The set as one number, naming its zone of the card's time
    /// (`crate::cardzones::mark`).
    pub(super) zone: u64,
    /// The list's uses key (`HostList::texture_use_key`) and the depth use after
    /// the last note of these targets; a draw that finds both unchanged
    /// notes nothing.
    noted: Option<((u64, u64), u32)>,
    /// Room for the host views handed to the list, reused set after set.
    host_views: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
}

impl Targets {
    /// Back to a list that has set nothing, keeping modest room.
    pub(super) fn forget(&mut self) {
        self.chosen = false;
        crate::host::ClearKeepingRoom::clear_keeping_room(&mut self.handles);
        self.depth_handle = 0;
        crate::host::ClearKeepingRoom::clear_keeping_room(&mut self.views);
        self.depth_view = None;
        crate::host::ClearKeepingRoom::clear_keeping_room(&mut self.colour);
        crate::host::ClearKeepingRoom::clear_keeping_room(&mut self.host_views);
        (self.depth, self.depth_use, self.zone, self.noted) = (0, 0, 0, None);
    }

    /// Diagnostics: the set as the title chose it, hashed, so barrier
    /// checks can tell passes apart.
    #[cfg(feature = "diagnostics")]
    pub(super) fn chosen_hash(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (&self.handles, self.depth_handle).hash(&mut hasher);
        hasher.finish()
    }
}

impl super::State {
    /// The title sets render targets `handles` and depth target `depth`.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        self.flush_pending_with(
            list,
            crate::omnissiah_mega_indirect::FlushReason::RenderTarget,
        );
        self.bump_state_epoch();
        let t = &mut self.targets;
        t.chosen = true;
        t.handles.clear();
        t.handles.extend_from_slice(handles);
        t.depth_handle = depth;
        t.views.clear();
        for &handle in handles {
            if let Some(view) = crate::descriptor::rtv_record(handle) {
                t.views.push(view);
            } else {
                once!(
                    handle = format_args!("{handle:#x}"),
                    "render target: handle with no recorded view"
                );
            }
        }
        t.depth_view = crate::descriptor::dsv_record(depth);
        // While Ray Reconstruction or Section 4.5 frame-graph hooks are active,
        // a set of six targets may be the deferred G-buffer (`crate::rr`, `omnissiah_rt_plugins`).
        let rr_on = crate::rr::following();
        let fg_hooks = pegasus_framegraph::has_hooks();
        if handles.len() == 6 && (rr_on || fg_hooks) {
            if rr_on {
                crate::rr::note(&t.views);
            }
            if fg_hooks {
                crate::omnissiah_rt_plugins::note_gbuffer_targets(&t.views, t.depth_view);
            }
        }
        if t.depth_view
            .is_some_and(|view| crate::resource::depth_and_unordered(view.resource))
        {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.show_targets(list);
    }

    /// Gives a host list that takes over from this one the targets the
    /// title chose, or clears whatever targets the list has if it chose
    /// none (the depth target of the layer's pass that draws a twin into a
    /// depth plane must not stay).
    pub(super) fn targets_again(&mut self, list: &HostList) {
        match (list.is_compute_type(), self.targets.chosen) {
            (true, _) => {}
            (false, true) => self.show_targets(list),
            (false, false) => put_targets(list, &[], None),
        }
    }

    /// Makes host views of the chosen views and sets them on `list`.
    fn show_targets(&mut self, list: &HostList) {
        let Some(host) = crate::host::host().filter(|_| !list.is_compute_type()) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        super::probe::forget_cells();
        let t = &mut self.targets;
        t.noted = None;
        t.colour.clear();
        let out_views = &mut t.host_views;
        out_views.clear();
        let capturing = list.coalesce.is_stream_capturing();
        let mut rtv_specs: Vec<(
            Option<&windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
            Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC>,
        )> = if capturing {
            Vec::with_capacity(t.views.len())
        } else {
            Vec::new()
        };
        for view in &t.views {
            let slot = out_views.len() as u32;
            match crate::resource::host_resource(view.resource) {
                Some(host_texture) => {
                    t.colour.push(view.resource as usize);
                    #[cfg(feature = "diagnostics")]
                    crate::capture::note_target(view.resource);
                    let desc = view.desc();
                    if capturing {
                        rtv_specs.push((Some(host_texture), desc));
                    } else {
                        out_views.push(host.rtv(slot, Some(host_texture), desc.as_ref()));
                    }
                }
                None => {
                    if let Some(desc) = view
                        .desc()
                        .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0)
                    {
                        if capturing {
                            rtv_specs.push((None, Some(desc)));
                        } else {
                            out_views.push(host.rtv(slot, None, Some(&desc)));
                        }
                    }
                }
            }
        }
        t.depth = 0;
        t.depth_use = DEPTH_WRITTEN;
        let mut dsv_spec = None;
        let dsv = match t.depth_view {
            Some(view) => crate::resource::host_resource(view.resource).map(|texture| {
                let desc = view.depth_desc();
                t.depth = view.resource as usize;
                t.depth_use = depth_use(texture, desc.as_ref());
                if crate::diag_snapshot::is_recording()
                    && let Some(copy) = crate::resource::host_copy_made(view.resource)
                {
                    // SAFETY: live host texture held by `Arc`.
                    let res_desc = unsafe { copy.texture.GetDesc() };
                    if res_desc.Dimension
                        == windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        && res_desc.DepthOrArraySize == 1
                        && res_desc.SampleDesc.Count == 1
                    {
                        if crate::diag_snapshot::targets::is_csm_atlas_dims(
                            res_desc.Width,
                            res_desc.Height,
                        ) {
                            crate::diag_snapshot::targets::note_csm_atlas(copy);
                        } else if res_desc.Width >= 512 && res_desc.Height >= 256 {
                            crate::diag_snapshot::targets::note_fallback_depth(copy);
                        }
                    }
                }
                #[cfg(feature = "diagnostics")]
                crate::capture::note_target(view.resource);
                if capturing {
                    dsv_spec = Some((texture, desc));
                    D3D12_CPU_DESCRIPTOR_HANDLE::default()
                } else {
                    host.dsv(texture, desc.as_ref())
                }
            }),
            None => None,
        };
        let mixed = t.colour.iter().fold(t.depth as u64, |acc, &texture| {
            acc.rotate_left(17) ^ texture as u64
        });
        t.zone = mixed << 2 | 2;
        if capturing {
            if list
                .coalesce
                .push_render_targets(list, &rtv_specs, dsv_spec)
            {
                return;
            }
            // Stream exceeded max commands and auto-materialized: materialize views now.
            out_views.clear();
            for (slot, (res, desc)) in rtv_specs.iter().enumerate() {
                out_views.push(host.rtv(slot as u32, *res, desc.as_ref()));
            }
            let dsv_mat = dsv_spec.map(|(tex, desc)| host.dsv(tex, desc.as_ref()));
            put_targets(list, &t.host_views, dsv_mat.as_ref());
            return;
        }
        put_targets(list, &t.host_views, dsv.as_ref());
    }

    /// The bound targets in words, naming a zone (`crate::cardzones`): the
    /// size of the first target's texture (the depth texture's if there is
    /// none) and how many there are.
    pub(super) fn targets_name(&self) -> std::borrow::Cow<'static, str> {
        let t = &self.targets;
        let first = t
            .colour
            .first()
            .copied()
            .or((t.depth != 0).then_some(t.depth));
        let Some(texture) =
            first.and_then(|resource| crate::resource::host_resource(resource as This))
        else {
            return std::borrow::Cow::Borrowed("draws, no target");
        };
        // SAFETY: the host texture is alive.
        let desc = unsafe { texture.GetDesc() };
        let (w, h) = (desc.Width, desc.Height);
        let with_depth = if t.depth != 0 { " and depth" } else { "" };
        let text = match t.colour.len() {
            0 => format!("draws {w}x{h}, depth only"),
            1 => format!("draws {w}x{h}, 1 target{with_depth}"),
            count => format!("draws {w}x{h}, {count} targets{with_depth}"),
        };
        text.into()
    }

    /// Notes on `list` that the draw uses its targets as targets and its
    /// depth texture as its depth view says (`HostList::uses`: the title's
    /// barriers put them in those layouts), unless the list's uses are
    /// still what the last note left.
    pub(super) fn note_targets_used(&mut self, list: &HostList) {
        let t = &mut self.targets;
        let depth_use = if t.depth != 0 { t.depth_use } else { 0 };
        if t.noted == Some((list.texture_use_key(), depth_use)) {
            #[cfg(feature = "diagnostics")]
            {
                stat::add(TARGETS_SKIPPED, 1);
                self.check_targets(list, AS_TARGET, depth_use);
            }
            return;
        }
        for &texture in &t.colour {
            crate::list::uses(list, texture as This, AS_TARGET);
        }
        if t.depth != 0 {
            crate::list::uses(list, t.depth as This, depth_use);
        }
        t.noted = Some((list.texture_use_key(), depth_use));
        #[cfg(feature = "diagnostics")]
        stat::add(TARGETS_NOTED, 1);
    }

    /// Diagnostics, when a note was skipped: looks each target up in the
    /// list's last uses and counts any whose last use differs from the
    /// draw's, logging the first 16.
    #[cfg(feature = "diagnostics")]
    fn check_targets(&self, list: &HostList, target_use: u32, depth_use: u32) {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        let t = &self.targets;
        let depth = (t.depth != 0).then_some((t.depth, depth_use));
        for (texture, wanted_use) in t.colour.iter().map(|&c| (c, target_use)).chain(depth) {
            let Some(copy) = crate::resource::host_copy_made(texture as This) else {
                continue;
            };
            stat::add(TARGETS_COMPARED, 1);
            let wanted =
                crate::host::use_class(crate::host::legal_for(copy.bind_flags(), wanted_use));
            let last = list.last_use(&copy);
            if last == Some(wanted) {
                continue;
            }
            stat::add(TARGETS_DIFFERENT, 1);
            if LOGGED.fetch_add(1, Relaxed) < 16 {
                tracing::warn!(
                    texture = format_args!("{texture:#x}"),
                    wanted = format_args!("{wanted:#x}"),
                    last = ?last,
                    uses_key = ?list.texture_use_key(),
                    "target check: a draw skipped noting its targets though one was last used otherwise (first 16 \
                     logged)"
                );
            }
        }
    }
}

/// Sets render target views `out_views` and depth view `dsv` on `list`, an
/// open graphics list; the views live in the host's view heaps.
fn put_targets(
    list: &HostList,
    out_views: &[D3D12_CPU_DESCRIPTOR_HANDLE],
    dsv: Option<&D3D12_CPU_DESCRIPTOR_HANDLE>,
) {
    if out_views.is_empty() && dsv.is_none() && list.coalesce.push_render_targets(list, &[], None) {
        return;
    }
    let first = (!out_views.is_empty()).then_some(out_views.as_ptr());
    // SAFETY: as above; `out_views` and `dsv` are read during the call.
    unsafe {
        list.d3d_list_direct().OMSetRenderTargets(
            out_views.len() as u32,
            first,
            false,
            dsv.map(std::ptr::from_ref),
        )
    };
}

/// What a depth view does to its texture: [`DEPTH_TESTED`] when the view
/// is read-only in every plane its format has (the title's read-only
/// flags, which the host view is made with), else [`DEPTH_WRITTEN`].
fn depth_use(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
) -> u32 {
    let Some(desc) = desc else {
        return DEPTH_WRITTEN;
    };
    let format = match desc.Format.0 {
        // SAFETY: a live texture. A view without a format of its own has
        // the format of its texture.
        0 => unsafe { texture.GetDesc() }.Format,
        _ => desc.Format,
    };
    let has_stencil = format != DXGI_FORMAT_D16_UNORM && format != DXGI_FORMAT_D32_FLOAT;
    let read_only = desc.Flags.0 & D3D12_DSV_FLAG_READ_ONLY_DEPTH.0 != 0
        && (!has_stencil || desc.Flags.0 & D3D12_DSV_FLAG_READ_ONLY_STENCIL.0 != 0);
    if read_only {
        DEPTH_TESTED
    } else {
        DEPTH_WRITTEN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_uses_are_the_legacy_state_values() {
        assert_eq!((AS_TARGET, DEPTH_WRITTEN, DEPTH_TESTED), (0x4, 0x10, 0x20));
        assert_eq!((DXGI_FORMAT_D16_UNORM.0, DXGI_FORMAT_D32_FLOAT.0), (55, 40));
    }

    #[test]
    fn a_list_without_targets_has_nothing_to_name_or_note() {
        let mut list_state = Box::<super::super::State>::default();
        assert!(!list_state.targets.chosen);
        assert_eq!(
            (
                list_state.targets.depth,
                list_state.targets.depth_use,
                list_state.targets.zone
            ),
            (0, 0, 0)
        );
        list_state.targets.noted = Some(((1, 2), 3));
        list_state.targets.chosen = true;
        list_state.wipe();
        assert!(!list_state.targets.chosen);
        assert!(list_state.targets.noted.is_none());
    }
}
