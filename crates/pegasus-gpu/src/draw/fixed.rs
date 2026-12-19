//! Fixed-function state: primitive topology, viewports, scissor rectangles,
//! blend factor, stencil reference and depth bounds.
//!
//! None of it needs translating, so each value goes onto the host list the
//! moment the title sets it. A copy stays in [`Fixed`] for two reasons: a
//! value equal to the one the host list already holds is not sent again
//! (the title repeats most of these between draws), and a host list that
//! takes over from another (a cut at a wait, or after a foreign recorder
//! such as NGX) must be given everything again ([`Fixed::resend`]).
//! Compute lists have no fixed-function state and take none of these calls.

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::{
    D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
};
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use crate::host::HostList;

/// Console primitive topologies D3D12 has no equivalent for, by the number
/// the title passes. Rectangle lists are expanded into triangles at draw
/// time (`crate::primitive`); the rest are drawn as plain triangle lists.
pub(super) const TOPOLOGY_FAN: u32 = 6;
pub(super) const TOPOLOGY_RECTS: u32 = 17;
pub(super) const TOPOLOGY_LINE_LOOP: u32 = 18;
pub(super) const TOPOLOGY_QUADS: u32 = 19;
pub(super) const TOPOLOGY_QUAD_STRIP: u32 = 20;

/// The fixed-function values the host list was last given.
#[derive(Default)]
pub(super) struct Fixed {
    /// Unset until the title picks a topology on this list.
    topology: Option<u32>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    /// Minimum, maximum.
    depth_bounds: Option<[f32; 2]>,
}

/// The bit patterns of some floats. Cached values are compared by bits, not
/// by `==`: a change between 0.0 and -0.0 must still reach the driver, and a
/// NaN that was already sent need not be sent again.
fn bits<const N: usize>(values: [f32; N]) -> [u32; N] {
    values.map(f32::to_bits)
}

fn viewport_bits(v: &D3D12_VIEWPORT) -> [u32; 6] {
    bits([
        v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth,
    ])
}

fn rect_corners(r: &RECT) -> [i32; 4] {
    [r.left, r.top, r.right, r.bottom]
}

/// Whether `a` and `b` hold equal elements in the same order, element
/// equality being equality of `key`.
fn same_list<T, K: PartialEq>(a: &[T], b: &[T], key: impl Fn(&T) -> K) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| key(x) == key(y))
}

/// Puts `wanted` into `kept`, reusing its room, and says whether the host
/// list needs the call. An empty set is always passed on: an empty cache
/// can only mean "nothing sent yet" or "the title cleared them", and the
/// two must not be told apart by guessing.
fn keep_list<T: Copy, K: PartialEq>(
    kept: &mut Vec<T>,
    wanted: &[T],
    key: impl Fn(&T) -> K,
) -> bool {
    if !wanted.is_empty() && same_list(kept, wanted, key) {
        return false;
    }
    kept.clear();
    kept.extend_from_slice(wanted);
    true
}

impl Fixed {
    /// The title's topology number, 0 if it has set none.
    pub(super) fn topology(&self) -> u32 {
        self.topology.unwrap_or(0)
    }

    pub(super) fn first_viewport(&self) -> Option<&D3D12_VIEWPORT> {
        self.viewports.first()
    }

    pub(super) fn first_scissor(&self) -> Option<&RECT> {
        self.scissors.first()
    }

    /// The title's most recently requested stencil reference, or `None` if unset.
    pub(super) fn stencil(&self) -> Option<u32> {
        self.stencil
    }

    // Each `note_*` stores the value and answers whether it differs from
    // what the host list already holds (whether the call is needed).

    pub(super) fn note_topology(&mut self, topology: u32) -> bool {
        self.topology.replace(topology) != Some(topology)
    }

    pub(super) fn note_viewports(&mut self, wanted: &[D3D12_VIEWPORT]) -> bool {
        keep_list(&mut self.viewports, wanted, viewport_bits)
    }

    pub(super) fn note_scissors(&mut self, wanted: &[RECT]) -> bool {
        keep_list(&mut self.scissors, wanted, rect_corners)
    }

    /// A factor of none (D3D12's default of all ones) is always sent.
    pub(super) fn note_blend(&mut self, factor: Option<&[f32; 4]>) -> bool {
        let unchanged =
            matches!((self.blend, factor), (Some(had), Some(new)) if bits(had) == bits(*new));
        self.blend = factor.copied();
        !unchanged
    }

    pub(super) fn note_stencil(&mut self, reference: u32) -> bool {
        self.stencil.replace(reference) != Some(reference)
    }

    pub(super) fn note_depth_bounds(&mut self, min: f32, max: f32) -> bool {
        let wanted = [min, max];
        let unchanged = self
            .depth_bounds
            .is_some_and(|had| bits(had) == bits(wanted));
        self.depth_bounds = Some(wanted);
        !unchanged
    }

    /// Gives a fresh host list everything the title has set, in the order
    /// topology, viewports, scissors, blend factor, stencil reference,
    /// depth bounds. What the title never set is left at the list's
    /// defaults.
    pub(super) fn resend(&self, list: &HostList) {
        if let Some(topology) = self.topology {
            send_topology(list, topology);
        }
        if !self.viewports.is_empty() {
            viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            scissors(list, &self.scissors);
        }
        if let Some(factor) = &self.blend {
            blend_factor(list, Some(factor));
        }
        if let Some(reference) = self.stencil {
            stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            depth_bounds(list, min, max);
        }
    }
}

impl Fixed {
    /// Back to a list that has set nothing, keeping modest room.
    pub(super) fn forget(&mut self) {
        self.topology = None;
        crate::host::ClearKeepingRoom::clear_keeping_room(&mut self.viewports);
        crate::host::ClearKeepingRoom::clear_keeping_room(&mut self.scissors);
        (self.blend, self.stencil, self.depth_bounds) = (None, None, None);
    }
}

/// Action taken on title `OMSetStencilRef` depending on whether the value changed
/// and whether legacy `pending_indirect` or Phase 4 `mega_collector` has pending draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StencilUpdateAction {
    /// Identical to cached `fixed.stencil`: no-op (elide flush and D3D12 call).
    Noop,
    /// Legacy `pending_indirect` is active: flush it before emitting `OMSetStencilRef`.
    FlushLegacyThenEmit,
    /// Phase 4 `mega_collector` has buffered draws: update logical `fixed.stencil` only
    /// and defer emitting `OMSetStencilRef` until bucket emission / post-flush restore.
    DeferForMega,
    /// No pending batch: emit `OMSetStencilRef` immediately onto `list`.
    EmitNow,
}

#[inline]
const fn decide_stencil_update(
    changed: bool,
    has_pending_legacy: bool,
    mega_empty: bool,
) -> StencilUpdateAction {
    if !changed {
        StencilUpdateAction::Noop
    } else if has_pending_legacy {
        StencilUpdateAction::FlushLegacyThenEmit
    } else if !mega_empty {
        StencilUpdateAction::DeferForMega
    } else {
        StencilUpdateAction::EmitNow
    }
}

impl super::State {
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        if self.fixed.note_topology(topology) {
            // Pure mesh-shader buckets ignore Input Assembler primitive topology.
            if self.mega_collector.has_ia_draws() || self.pending_indirect.is_some() {
                self.flush_pending_with(
                    list,
                    crate::omnissiah_mega_indirect::FlushReason::FixedTopology,
                );
            }
            self.bump_state_epoch();
            send_topology(list, topology);
        } else if !self.mega_collector.is_empty() {
            crate::omnissiah_mega_indirect::note_noop_flush_elided();
        }
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, wanted: &[D3D12_VIEWPORT]) {
        if self.fixed.note_viewports(wanted) {
            self.flush_pending_with(
                list,
                crate::omnissiah_mega_indirect::FlushReason::FixedViewport,
            );
            self.bump_state_epoch();
            viewports(list, wanted);
        } else if !self.mega_collector.is_empty() {
            crate::omnissiah_mega_indirect::note_noop_flush_elided();
        }
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, wanted: &[RECT]) {
        if self.fixed.note_scissors(wanted) {
            self.flush_pending_with(
                list,
                crate::omnissiah_mega_indirect::FlushReason::FixedScissor,
            );
            self.bump_state_epoch();
            scissors(list, wanted);
        } else if !self.mega_collector.is_empty() {
            crate::omnissiah_mega_indirect::note_noop_flush_elided();
        }
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        if self.fixed.note_blend(factor) {
            // Pure unblended opaque draws ignore `OMSetBlendFactor`.
            if self.mega_collector.has_blended_draws() || self.pending_indirect.is_some() {
                self.flush_pending_with(
                    list,
                    crate::omnissiah_mega_indirect::FlushReason::FixedBlend,
                );
            }
            self.bump_state_epoch();
            blend_factor(list, factor);
        } else if !self.mega_collector.is_empty() {
            crate::omnissiah_mega_indirect::note_noop_flush_elided();
        }
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        let changed = self.fixed.note_stencil(reference);
        match decide_stencil_update(
            changed,
            self.pending_indirect.is_some(),
            self.mega_collector.is_empty(),
        ) {
            StencilUpdateAction::Noop => {
                if !self.mega_collector.is_empty() {
                    crate::omnissiah_mega_indirect::note_noop_flush_elided();
                }
            }
            StencilUpdateAction::FlushLegacyThenEmit => {
                self.flush_pending_with(
                    list,
                    crate::omnissiah_mega_indirect::FlushReason::FixedStencil,
                );
                self.bump_state_epoch();
                stencil_ref(list, reference);
                self.host_stencil = Some(reference);
            }
            StencilUpdateAction::DeferForMega => {
                // Phase 4B: keep buffered draws in one flush — each bucket carries its
                // exact `stencil_ref` inside `MegaBucketKey`, and `MegaDrawCollector`
                // restores `self.fixed.stencil()` once at the end of the flush.
                self.bump_state_epoch();
            }
            StencilUpdateAction::EmitNow => {
                self.bump_state_epoch();
                stencil_ref(list, reference);
                self.host_stencil = Some(reference);
            }
        }
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        if self.fixed.note_depth_bounds(min, max) {
            self.flush_pending_with(
                list,
                crate::omnissiah_mega_indirect::FlushReason::FixedDepthBounds,
            );
            self.bump_state_epoch();
            depth_bounds(list, min, max);
        } else if !self.mega_collector.is_empty() {
            crate::omnissiah_mega_indirect::note_noop_flush_elided();
        }
    }
}

// The calls themselves, on a list open for recording. A compute list has
// no fixed-function state and is passed over.

/// `list` if it can draw.
fn drawing(list: &HostList) -> Option<&HostList> {
    (!list.is_compute_type()).then_some(list)
}

pub(crate) fn viewports(list: &HostList, wanted: &[D3D12_VIEWPORT]) {
    let Some(target) = drawing(list) else { return };
    if target.coalesce.push_viewports(target, wanted) {
        return;
    }
    // SAFETY: an open graphics list.
    unsafe { target.d3d_list().RSSetViewports(wanted) };
}

pub(crate) fn scissors(list: &HostList, wanted: &[RECT]) {
    let Some(target) = drawing(list) else { return };
    if target.coalesce.push_scissors(target, wanted) {
        return;
    }
    // SAFETY: an open graphics list.
    unsafe { target.d3d_list().RSSetScissorRects(wanted) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    const DEFAULT_BLEND: [f32; 4] = [1.0; 4];
    let Some(target) = drawing(list) else { return };
    if target.coalesce.push_blend_factor(target, factor.copied()) {
        return;
    }
    // SAFETY: an open graphics list; pass explicit `[1.0; 4]` when `None` to avoid
    // NULL-pointer dereference in NVIDIA `nvwgf2umx.dll`.
    unsafe {
        target
            .d3d_list()
            .OMSetBlendFactor(Some(factor.unwrap_or(&DEFAULT_BLEND)))
    };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    let Some(target) = drawing(list) else { return };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(target) as usize, || {
        format!("STENCIL REF {reference:#x}")
    });
    if target.coalesce.push_stencil_ref(target, reference) {
        return;
    }
    // SAFETY: an open graphics list.
    unsafe { target.d3d_list().OMSetStencilRef(reference) };
}

/// Devices without the depth-bounds test get no call: the bounds only let
/// the card skip work, they change no result.
pub(crate) fn depth_bounds(list: &HostList, low: f32, high: f32) {
    let Some(target) = drawing(list) else { return };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(target) as usize, || {
        format!("DEPTH BOUNDS {low}..{high}")
    });
    let device_tests_bounds = crate::host::host().is_some_and(crate::host::Host::depth_bounds);
    if device_tests_bounds {
        if target.coalesce.push_depth_bounds(target, low, high) {
            return;
        }
        // SAFETY: an open list, through its version 7 interface, on a device
        // with the test.
        unsafe { target.d3d_list_v7().OMSetDepthBounds(low, high) };
    }
}

/// Sets the host topology for the title's `topology`. The console-only
/// ones become triangle lists: rectangle lists by design (the draw expands
/// them), the others as a known gap, reported once.
fn send_topology(list: &HostList, topology: u32) {
    let Some(target) = drawing(list) else { return };
    let host = match topology {
        TOPOLOGY_RECTS => D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        TOPOLOGY_FAN | TOPOLOGY_LINE_LOOP | TOPOLOGY_QUADS | TOPOLOGY_QUAD_STRIP => {
            once!(
                console = topology,
                "topology: console-only topology drawn as a triangle list"
            );
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
        }
        same => D3D_PRIMITIVE_TOPOLOGY(same as i32),
    };
    if target.coalesce.push_topology(target, host.0) {
        return;
    }
    // SAFETY: an open graphics list.
    unsafe { target.d3d_list().IASetPrimitiveTopology(host) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::State;

    fn viewport(width: f32, height: f32) -> D3D12_VIEWPORT {
        D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: width,
            Height: height,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }
    }

    fn rect(right: i32, bottom: i32) -> RECT {
        RECT {
            left: 0,
            top: 0,
            right,
            bottom,
        }
    }

    #[test]
    fn floats_compare_by_their_bits() {
        assert_eq!(bits([0.0, 1.0, -0.0, 2.5]), bits([0.0, 1.0, -0.0, 2.5]));
        assert_ne!(bits([0.0, 1.0]), bits([-0.0, 1.0]));
        assert_eq!(bits([f32::NAN]), bits([f32::NAN]));
    }

    #[test]
    fn viewport_lists_compare_by_length_and_every_field() {
        let vp = viewport(3840.0, 2160.0);
        assert!(same_list(&[vp], &[vp], viewport_bits));
        assert!(!same_list(&[vp], &[vp, vp], viewport_bits));
        let neg_zero = D3D12_VIEWPORT {
            TopLeftX: -0.0,
            ..vp
        };
        assert!(!same_list(&[vp], &[neg_zero], viewport_bits));
        let other_depth = D3D12_VIEWPORT {
            MaxDepth: 0.5,
            ..vp
        };
        assert!(!same_list(&[vp], &[other_depth], viewport_bits));
        assert!(same_list(&[rect(4, 4)], &[rect(4, 4)], rect_corners));
        assert!(!same_list(&[rect(4, 4)], &[rect(4, 5)], rect_corners));
    }

    #[test]
    fn empty_viewport_and_scissor_sets_always_reach_the_list() {
        let mut f = Fixed::default();
        let (vp, sc) = (viewport(1920.0, 1080.0), rect(1920, 1080));
        let f = &mut f;

        assert!(f.note_viewports(&[]));
        assert!(f.note_viewports(&[]));
        assert!(f.note_scissors(&[]));
        assert!(f.note_scissors(&[]));

        assert!(f.note_viewports(&[vp]));
        assert!(!f.note_viewports(&[vp]));
        assert!(f.note_scissors(&[sc]));
        assert!(!f.note_scissors(&[sc]));

        let neg_vp = D3D12_VIEWPORT {
            TopLeftX: -0.0,
            ..vp
        };
        assert!(f.note_viewports(&[neg_vp]));
        assert!(!f.note_viewports(&[neg_vp]));

        // An empty set after a real one is sent, empties the cache, and the
        // next real one is sent again.
        assert!(f.note_viewports(&[]));
        assert!(f.note_viewports(&[]));
        assert!(f.note_viewports(&[vp]));

        assert!(f.note_scissors(&[]));
        assert!(f.note_scissors(&[]));
        assert!(f.note_scissors(&[sc]));
    }

    #[test]
    fn a_pipeline_set_keeps_the_cache_and_a_reset_empties_it() {
        let mut list_state = Box::<State>::default();
        let (vp, sc) = (viewport(2560.0, 1440.0), rect(2560, 1440));
        let factor = [1.0, 0.5, 0.25, 1.0];
        let all_new = |f: &mut Fixed| {
            [
                f.note_topology(4),
                f.note_viewports(&[vp]),
                f.note_scissors(&[sc]),
                f.note_blend(Some(&factor)),
                f.note_stencil(0x7f),
                f.note_depth_bounds(0.1, 0.9),
            ]
        };

        assert_eq!(all_new(&mut list_state.fixed), [true; 6]);
        list_state.set_pipeline(0xdead_beef as crate::object::This);
        assert_eq!(
            all_new(&mut list_state.fixed),
            [false; 6],
            "a pipeline set changes no fixed state"
        );
        list_state.wipe();
        assert_eq!(
            all_new(&mut list_state.fixed),
            [true; 6],
            "a reset forgets what the list had"
        );
    }

    #[test]
    fn blend_and_topology_edges() {
        let mut f = Fixed::default();
        assert_eq!(f.topology(), 0);
        assert!(f.note_topology(0), "the first set is sent even if it is 0");
        assert!(!f.note_topology(0));
        assert_eq!(f.topology(), 0);
        assert!(f.note_topology(TOPOLOGY_RECTS));
        assert_eq!(f.topology(), TOPOLOGY_RECTS);
        assert!(f.note_blend(None));
        assert!(f.note_blend(None), "a cleared factor is always sent");
        assert!(f.note_blend(Some(&[0.0; 4])));
        assert!(!f.note_blend(Some(&[0.0; 4])));
        assert!(f.note_blend(Some(&[-0.0, 0.0, 0.0, 0.0])));
        assert!(f.note_blend(None));
        assert!(f.note_blend(Some(&[-0.0, 0.0, 0.0, 0.0])));
    }

    #[test]
    fn stencil_update_defers_for_mega_and_elides_noop_fixed_state_changes() {
        // Decision matrix for Phase 4B deferred `OMSetStencilRef`.
        assert_eq!(
            decide_stencil_update(false, false, false),
            StencilUpdateAction::Noop
        );
        assert_eq!(
            decide_stencil_update(false, true, false),
            StencilUpdateAction::Noop
        );
        assert_eq!(
            decide_stencil_update(true, false, true),
            StencilUpdateAction::EmitNow
        );
        assert_eq!(
            decide_stencil_update(true, false, false),
            StencilUpdateAction::DeferForMega
        );
        assert_eq!(
            decide_stencil_update(true, true, true),
            StencilUpdateAction::FlushLegacyThenEmit
        );
        assert_eq!(
            decide_stencil_update(true, true, false),
            StencilUpdateAction::FlushLegacyThenEmit
        );

        // Identical stencil_ref, viewport, scissor, topology, blend, and depth bounds
        // return `false` so no mid-pass MegaIndirect flush occurs.
        let mut f = Fixed::default();
        assert_eq!(f.stencil(), None);
        assert!(f.note_stencil(0x14));
        assert_eq!(f.stencil(), Some(0x14));
        assert!(
            !f.note_stencil(0x14),
            "identical stencil_ref must elide flush"
        );
        assert!(f.note_stencil(0x28));
        assert_eq!(f.stencil(), Some(0x28));

        let vp = viewport(2560.0, 1440.0);
        let sc = rect(2560, 1440);
        assert!(f.note_viewports(&[vp]));
        assert!(!f.note_viewports(&[vp]), "identical viewport must elide");
        assert!(f.note_scissors(&[sc]));
        assert!(!f.note_scissors(&[sc]), "identical scissor must elide");
        assert!(f.note_depth_bounds(0.0, 1.0));
        assert!(
            !f.note_depth_bounds(0.0, 1.0),
            "identical depth bounds must elide"
        );
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_fixed_state_cache() {
        const ROUNDS: usize = 12_000;
        let mut f = Fixed::default();
        let (vp_a, vp_b) = (viewport(2560.0, 1440.0), viewport(1280.0, 720.0));
        let (rect_a, rect_b) = (rect(2560, 1440), rect(1280, 720));

        let start = std::time::Instant::now();
        let mut sent = 0usize;
        for step in 0..ROUNDS {
            // About one call in nine changes something, as in a frame.
            let other = step % 9 == 0 && (step / 9) % 2 == 1;
            let (vp, sc) = if other {
                (vp_b, rect_b)
            } else {
                (vp_a, rect_a)
            };
            sent += usize::from(f.note_topology(if other { 3 } else { 4 }));
            sent += usize::from(f.note_viewports(std::hint::black_box(&[vp])));
            sent += usize::from(f.note_scissors(std::hint::black_box(&[sc])));
            sent += usize::from(f.note_stencil(u32::from(other)));
            sent += usize::from(f.note_depth_bounds(0.0, if other { 0.5 } else { 1.0 }));
        }
        let us = start.elapsed().as_secs_f64() * 1e6;
        println!(
            "fixed state cache: {} checks in {us:.1} us ({:.2} ns each), {sent} sent",
            ROUNDS * 5,
            us * 1e3 / (ROUNDS * 5) as f64
        );
    }
}
