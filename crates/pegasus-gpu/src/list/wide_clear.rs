//! Phase 4A `wide-clear`: skip redundant effects visibility target clears and
//! downstream tile-sort / tile-shading dispatches whenever prior-frame effect
//! draw counts are zero.
//!
//! # Safety Invariants
//! - **Per-Target Isolation:** Every registered effects visibility target tracks
//!   its own `known_zero`, `prior_frame_draws`, `current_frame_draws`, and
//!   `last_frame` independently. Zero-clearing target A NEVER marks target B
//!   known-zero!
//! - **Cold-Start Safe:** A target never skips before at least one full-surface
//!   zero clear has established its all-zero state (`known_zero == true`).
//! - **UAV-Write & Multi-List Safe:** Any graphics/mesh draw targeting a
//!   registered surface, any compute/pixel UAV write touching a registered
//!   surface (or any conservative unknown UAV write when `has_uav_write` is set
//!   without complete UAV enumeration), and any out-of-order multi-threaded
//!   command list arriving for an older frame (`frame < last_frame`) immediately
//!   marks the target dirty so clears and downstream passes run unconditionally.
//! - **Diagnostic Opt-Out:** `PEGASUS_WIDE_CLEAR=0` (or `off`/`false`) restores
//!   unconditional clears and dispatches.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

/// Diagnostic opt-out parser for `PEGASUS_WIDE_CLEAR` (default ON).
pub(crate) fn parse_enabled_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// Returns whether `wide-clear` skip tracking is active (`PEGASUS_WIDE_CLEAR=0` disables).
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_WIDE_CLEAR").ok();
        let on = parse_enabled_env(raw.as_deref());
        tracing::info!(
            enabled = on,
            "list/wide_clear: effects visibility zero-draw skip policy"
        );
        on
    })
}

/// Role of a shader in the effects visibility pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EffectsShaderRole {
    /// Draws that populate the effects visibility target.
    VisibilityDraw,
    /// Compute tile-sort pass consuming the effects visibility target.
    TileSort,
    /// Compute tile-shading pass consuming tile-sort output.
    TileShading,
    /// Unrelated shader.
    None,
}

/// Outcome of a `wide-clear` decision on an RTV/UAV clear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClearDecision {
    /// Execute the clear normally.
    Run,
    /// Skip the redundant clear (target is proven all-zero from prior empty frame).
    Skip,
}

/// Outcome of a `wide-clear` decision on a compute dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DispatchDecision {
    /// Execute the dispatch normally.
    Run,
    /// Skip the redundant effects tile-sort or tile-shading dispatch.
    Skip,
}

/// Cumulative telemetry counters for `wide-clear`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WideClearStats {
    pub(crate) clears_skipped: u64,
    pub(crate) dispatches_skipped: u64,
    pub(crate) frames_non_empty: u64,
    pub(crate) uav_invalidations: u64,
}

/// Independent tracking state for one registered effects visibility target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TargetClearState {
    known_zero: bool,
    last_frame: Option<u64>,
    prior_frame_draws: u32,
    current_frame_draws: u32,
}

impl TargetClearState {
    /// Advances frame counters monotonically. Returns `false` if an out-of-order
    /// multi-threaded worker command list arrived for a past frame (`frame < last_frame`),
    /// in which case the target is conservatively marked dirty.
    fn advance_frame(&mut self, frame: u64) -> bool {
        match self.last_frame {
            None => {
                self.last_frame = Some(frame);
                true
            }
            Some(prev) if frame == prev => true,
            Some(prev) if frame > prev => {
                if self.current_frame_draws > 0 {
                    self.prior_frame_draws = self.current_frame_draws;
                    self.known_zero = false;
                } else if frame == prev + 1 {
                    self.prior_frame_draws = 0;
                } else {
                    // Frame gap: conservative unknown state until re-cleared.
                    self.prior_frame_draws = 1;
                    self.known_zero = false;
                }
                self.current_frame_draws = 0;
                self.last_frame = Some(frame);
                true
            }
            Some(_) => {
                // Out-of-order multi-list recording from an older frame: never skip!
                self.known_zero = false;
                self.prior_frame_draws = self.prior_frame_draws.saturating_add(1);
                false
            }
        }
    }

    #[inline]
    fn mark_dirty(&mut self) {
        self.known_zero = false;
        self.current_frame_draws = self.current_frame_draws.saturating_add(1);
    }
}

/// Pure, GPU-independent state machine for `wide-clear`.
#[derive(Default)]
pub(crate) struct WideClearState {
    /// Registered effects visibility target resource handles -> independent per-target state.
    targets: HashMap<usize, TargetClearState>,
    /// Shader hashes known to write the effects visibility target.
    writer_hashes: HashSet<String>,
    /// Shader hashes for downstream tile-sort passes.
    tile_sort_hashes: HashSet<String>,
    /// Shader hashes for downstream tile-shading passes.
    tile_shading_hashes: HashSet<String>,
    /// Global frame tracking for shader-only dispatch skips when all targets are clean.
    last_frame: Option<u64>,
    prior_global_draws: u32,
    current_global_draws: u32,
    stats: WideClearStats,
}

impl WideClearState {
    /// Registers an effects visibility target resource handle with cold-start state.
    pub(crate) fn register_target(&mut self, resource: usize) {
        if resource != 0 {
            self.targets.entry(resource).or_default();
        }
    }

    /// Removes a destroyed target handle from tracking.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn unregister_target(&mut self, resource: usize) {
        self.targets.remove(&resource);
    }

    /// Registers a shader hash into its role in the effects visibility pipeline.
    pub(crate) fn register_shader(&mut self, hash: &str, role: EffectsShaderRole) {
        let key = hash.trim().to_ascii_lowercase();
        if key.is_empty() {
            return;
        }
        match role {
            EffectsShaderRole::VisibilityDraw => {
                self.writer_hashes.insert(key);
            }
            EffectsShaderRole::TileSort => {
                self.tile_sort_hashes.insert(key);
            }
            EffectsShaderRole::TileShading => {
                self.tile_shading_hashes.insert(key);
            }
            EffectsShaderRole::None => {}
        }
    }

    /// Classifies a shader hash or pipeline label into its effects role.
    #[inline]
    pub(crate) fn classify_shader(
        &self,
        hash: Option<&str>,
        label: Option<&str>,
    ) -> EffectsShaderRole {
        if let Some(h) = hash {
            if self.tile_sort_hashes.contains(h) {
                return EffectsShaderRole::TileSort;
            }
            if self.tile_shading_hashes.contains(h) {
                return EffectsShaderRole::TileShading;
            }
            if self.writer_hashes.contains(h) {
                return EffectsShaderRole::VisibilityDraw;
            }
        }
        if let Some(name) = label {
            if name.contains("EffectsTileSort") || name.contains("VfxTileSort") {
                return EffectsShaderRole::TileSort;
            }
            if name.contains("EffectsTileShading") || name.contains("VfxTileShading") {
                return EffectsShaderRole::TileShading;
            }
            if name.contains("EffectsVis") || name.contains("VfxVis") {
                return EffectsShaderRole::VisibilityDraw;
            }
        }
        EffectsShaderRole::None
    }

    fn advance_global_frame(&mut self, frame: u64) -> bool {
        match self.last_frame {
            None => {
                self.last_frame = Some(frame);
                true
            }
            Some(prev) if frame == prev => true,
            Some(prev) if frame > prev => {
                if self.current_global_draws > 0 {
                    self.stats.frames_non_empty += 1;
                }
                self.prior_global_draws = if frame == prev + 1 {
                    self.current_global_draws
                } else {
                    1
                };
                self.current_global_draws = 0;
                self.last_frame = Some(frame);
                true
            }
            Some(_) => {
                // Out-of-order worker list from a past frame: conservative non-zero!
                self.prior_global_draws = self.prior_global_draws.saturating_add(1);
                false
            }
        }
    }

    /// Evaluates whether a clear on `resource` can be safely skipped.
    /// Per-target isolated: clearing target A never marks target B known-zero.
    pub(crate) fn on_clear(
        &mut self,
        enabled: bool,
        frame: u64,
        resource: usize,
        is_zero_clear: bool,
        has_partial_rects: bool,
    ) -> ClearDecision {
        if !self.targets.contains_key(&resource) {
            return ClearDecision::Run;
        }
        let _ = self.advance_global_frame(frame);
        let Some(tstate) = self.targets.get_mut(&resource) else {
            return ClearDecision::Run;
        };
        let in_order = tstate.advance_frame(frame);

        // Non-zero or partial-rect clears always run and invalidate all-zero proof.
        if !is_zero_clear || has_partial_rects {
            tstate.known_zero = false;
            return ClearDecision::Run;
        }
        if !in_order {
            return ClearDecision::Run;
        }

        if enabled
            && tstate.known_zero
            && tstate.prior_frame_draws == 0
            && tstate.current_frame_draws == 0
        {
            self.stats.clears_skipped += 1;
            return ClearDecision::Skip;
        }

        // Running a full-surface zero clear establishes that THIS target is all-zero.
        tstate.known_zero = true;
        ClearDecision::Run
    }

    /// Records a graphics or mesh draw call against bound RTVs and optional shader/label.
    pub(crate) fn on_draw(
        &mut self,
        frame: u64,
        bound_targets: &[usize],
        shader_hash: Option<&str>,
        pipeline_label: Option<&str>,
    ) {
        let _ = self.advance_global_frame(frame);
        let mut hit_target = false;
        for &rt in bound_targets {
            if let Some(tstate) = self.targets.get_mut(&rt) {
                let _ = tstate.advance_frame(frame);
                tstate.mark_dirty();
                hit_target = true;
            }
        }
        let writer =
            self.classify_shader(shader_hash, pipeline_label) == EffectsShaderRole::VisibilityDraw;
        if writer && !hit_target {
            // Known visibility writer ran without matching an explicitly bound RTV
            // (e.g. UAV-only or indirect target): conservatively mark all targets dirty.
            for tstate in self.targets.values_mut() {
                let _ = tstate.advance_frame(frame);
                tstate.mark_dirty();
            }
        }
        if hit_target || writer {
            self.current_global_draws = self.current_global_draws.saturating_add(1);
        }
    }

    /// Invalidates registered effects targets written via compute or pixel UAVs.
    ///
    /// When `unknown_uav_writes` is true (a UAV-writing pipeline ran whose full
    /// UAV write set could not be enumerated), every registered target is
    /// conservatively marked dirty so we NEVER skip a clear after a UAV write.
    pub(crate) fn on_uav_write(
        &mut self,
        frame: u64,
        bound_uavs: &[usize],
        unknown_uav_writes: bool,
    ) {
        let _ = self.advance_global_frame(frame);
        let mut invalidated = false;
        if unknown_uav_writes {
            for tstate in self.targets.values_mut() {
                let _ = tstate.advance_frame(frame);
                tstate.mark_dirty();
                invalidated = true;
            }
        } else {
            for &uav in bound_uavs {
                if let Some(tstate) = self.targets.get_mut(&uav) {
                    let _ = tstate.advance_frame(frame);
                    tstate.mark_dirty();
                    invalidated = true;
                }
            }
        }
        if invalidated {
            self.current_global_draws = self.current_global_draws.saturating_add(1);
            self.stats.uav_invalidations += 1;
        }
    }

    /// Evaluates whether a compute dispatch (`TileSort` or `TileShading`) can
    /// be skipped because zero effects were drawn into every registered effects
    /// visibility target on the current frame.
    pub(crate) fn on_compute_dispatch(
        &mut self,
        enabled: bool,
        frame: u64,
        shader_hash: Option<&str>,
        pipeline_label: Option<&str>,
    ) -> DispatchDecision {
        let role = self.classify_shader(shader_hash, pipeline_label);
        if !matches!(
            role,
            EffectsShaderRole::TileSort | EffectsShaderRole::TileShading
        ) {
            return DispatchDecision::Run;
        }
        let in_order = self.advance_global_frame(frame);
        if !in_order || !enabled || self.targets.is_empty() {
            return DispatchDecision::Run;
        }
        let mut all_clean_zero = true;
        for tstate in self.targets.values_mut() {
            if !tstate.advance_frame(frame)
                || !tstate.known_zero
                || tstate.current_frame_draws != 0
                || tstate.prior_frame_draws != 0
            {
                all_clean_zero = false;
            }
        }
        if all_clean_zero && self.current_global_draws == 0 && self.prior_global_draws == 0 {
            self.stats.dispatches_skipped += 1;
            return DispatchDecision::Skip;
        }
        DispatchDecision::Run
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> WideClearStats {
        self.stats
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.targets.is_empty()
            && self.tile_sort_hashes.is_empty()
            && self.tile_shading_hashes.is_empty()
            && self.writer_hashes.is_empty()
    }
}

/// Lock-free fast-reject state: `0` = uninitialized, `1` = initialized empty,
/// `2` = active (at least one target or shader registered). Keeps hot
/// draw/clear/dispatch overhead to one acquire byte load when unused.
static STATE_MODE: AtomicU8 = AtomicU8::new(0);

static GLOBAL_STATE: OnceLock<Mutex<WideClearState>> = OnceLock::new();

fn global_state() -> &'static Mutex<WideClearState> {
    GLOBAL_STATE.get_or_init(|| {
        let mut st = WideClearState::default();
        // Optional explicit shader hash registration via env:
        // `PEGASUS_WIDE_CLEAR_SHADERS=draw:<hash>,sort:<hash>,shade:<hash>`
        if let Ok(raw) = pegasus_core::env::var("PEGASUS_WIDE_CLEAR_SHADERS") {
            for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some((kind, hash)) = item.split_once(':') {
                    let role = match kind.trim().to_ascii_lowercase().as_str() {
                        "draw" | "write" | "vis" => EffectsShaderRole::VisibilityDraw,
                        "sort" | "tilesort" => EffectsShaderRole::TileSort,
                        "shade" | "shading" | "tileshade" => EffectsShaderRole::TileShading,
                        _ => EffectsShaderRole::None,
                    };
                    if role != EffectsShaderRole::None {
                        st.register_shader(hash, role);
                    }
                }
            }
        }
        // Optional explicit target resource registration via env:
        // `PEGASUS_WIDE_CLEAR_TARGETS=0x10002000,0x10003000`
        if let Ok(raw) = pegasus_core::env::var("PEGASUS_WIDE_CLEAR_TARGETS") {
            for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let parsed = item
                    .strip_prefix("0x")
                    .or_else(|| item.strip_prefix("0X"))
                    .map_or_else(
                        || item.parse::<usize>(),
                        |hex| usize::from_str_radix(hex, 16),
                    );
                if let Ok(handle) = parsed
                    && handle != 0
                {
                    st.register_target(handle);
                }
            }
        }
        let mode = if st.is_empty() { 1 } else { 2 };
        let _ = STATE_MODE.compare_exchange(0, mode, Ordering::Release, Ordering::Relaxed);
        Mutex::new(st)
    })
}

#[inline]
fn state_active() -> bool {
    match STATE_MODE.load(Ordering::Acquire) {
        2 => true,
        1 => false,
        _ => {
            let _ = global_state();
            STATE_MODE.load(Ordering::Acquire) == 2
        }
    }
}

/// Registers an effects visibility target handle for `wide-clear` tracking.
#[allow(dead_code)]
pub(crate) fn register_effects_target(resource: usize) {
    if resource == 0 {
        return;
    }
    let mut st = global_state().lock().unwrap_or_else(|e| e.into_inner());
    st.register_target(resource);
    STATE_MODE.store(2, Ordering::Release);
}

/// Registers a shader hash into the effects visibility pipeline.
#[allow(dead_code)]
pub(crate) fn register_effects_shader(hash: &str, role: EffectsShaderRole) {
    if role == EffectsShaderRole::None || hash.is_empty() {
        return;
    }
    let mut st = global_state().lock().unwrap_or_else(|e| e.into_inner());
    st.register_shader(hash, role);
    STATE_MODE.store(2, Ordering::Release);
}

/// Checks whether a clear on `resource` should be skipped by `wide-clear`.
#[inline]
pub(crate) fn should_skip_clear(
    resource: usize,
    is_zero_clear: bool,
    has_partial_rects: bool,
) -> bool {
    if !is_enabled() || !state_active() {
        return false;
    }
    let frame = crate::frame::frame_index();
    let mut st = global_state().lock().unwrap_or_else(|e| e.into_inner());
    if st.is_empty() {
        return false;
    }
    st.on_clear(true, frame, resource, is_zero_clear, has_partial_rects) == ClearDecision::Skip
}

/// Notes a graphics/mesh draw against currently bound targets, optional shader
/// hash/label, and whether the pipeline performs UAV writes (`has_uav_write`).
#[inline]
pub(crate) fn note_draw(
    bound_targets: &[usize],
    shader_hash: Option<&str>,
    pipeline_label: Option<&str>,
    has_uav_write: bool,
) {
    if !state_active() {
        return;
    }
    let frame = crate::frame::frame_index();
    let mut st = global_state().lock().unwrap_or_else(|e| e.into_inner());
    if st.is_empty() {
        return;
    }
    st.on_draw(frame, bound_targets, shader_hash, pipeline_label);
    if has_uav_write {
        // Graphics/mesh shader with UAV writes could write an effects visibility target
        // via a descriptor table not covered by RTVs: conservatively invalidate!
        st.on_uav_write(frame, &[], true);
    }
}

/// Notes a non-skipped compute dispatch that may write UAVs bound in `compute_table0`.
#[inline]
pub(crate) fn note_compute_uav_write(compute_table0: u64, has_uav_write: bool) {
    if !state_active() || !has_uav_write {
        return;
    }
    let frame = crate::frame::frame_index();
    if compute_table0 == 0 {
        let mut st = global_state().lock().unwrap_or_else(|e| e.into_inner());
        if !st.is_empty() {
            st.on_uav_write(frame, &[], true);
        }
        return;
    }
    const VIEW_STRIDE: u64 = 32;
    let mut uavs = [0usize; 8];
    let mut n = 0usize;
    let mut saw_placed_uav = false;
    for slot in 0..8u64 {
        let Some(view) = crate::descriptor::view(compute_table0 + slot * VIEW_STRIDE) else {
            continue;
        };
        match view {
            crate::descriptor::View::Unordered(obj, _, _) if obj != 0 => {
                if n < uavs.len() {
                    uavs[n] = obj;
                    n += 1;
                }
            }
            crate::descriptor::View::Placed(true, _, _) => {
                saw_placed_uav = true;
            }
            _ => {}
        }
    }
    let mut st = global_state().lock().unwrap_or_else(|e| e.into_inner());
    if !st.is_empty() {
        // If no object UAVs were decoded from table 0 (e.g. bindless/root UAV or placed UAV),
        // conservatively mark registered targets dirty.
        st.on_uav_write(frame, &uavs[..n], n == 0 || saw_placed_uav);
    }
}

/// Checks whether a compute dispatch for `(shader_hash, pipeline_label)` is an
/// empty effects tile-sort or tile-shading pass that should be skipped.
#[inline]
pub(crate) fn should_skip_compute(shader_hash: Option<&str>, pipeline_label: Option<&str>) -> bool {
    if !is_enabled() || !state_active() {
        return false;
    }
    let frame = crate::frame::frame_index();
    let mut st = global_state().lock().unwrap_or_else(|e| e.into_inner());
    if st.is_empty() {
        return false;
    }
    st.on_compute_dispatch(true, frame, shader_hash, pipeline_label) == DispatchDecision::Skip
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_clear_cold_start_establishes_zero_then_skips_empty_frames_and_wakes_on_draw() {
        let mut st = WideClearState::default();
        let target = 0x1000_2000usize;
        st.register_target(target);
        st.register_shader("aaaa1111bbbb2222", EffectsShaderRole::VisibilityDraw);
        st.register_shader("cccc3333dddd4444", EffectsShaderRole::TileSort);
        st.register_shader("eeee5555ffff6666", EffectsShaderRole::TileShading);

        // Frame 0 (cold start): MUST run clear and downstream passes to establish zero state.
        assert_eq!(
            st.on_clear(true, 0, target, true, false),
            ClearDecision::Run
        );
        // Frame 0 had 0 draws, so downstream tile-sort/shading skip once zero-cleared.
        assert_eq!(
            st.on_compute_dispatch(true, 0, Some("cccc3333dddd4444"), None),
            DispatchDecision::Skip
        );
        assert_eq!(
            st.on_compute_dispatch(true, 0, Some("eeee5555ffff6666"), None),
            DispatchDecision::Skip
        );

        // Frame 1: prior frame had 0 draws and target is known zero -> skip clear & both dispatches!
        assert_eq!(
            st.on_clear(true, 1, target, true, false),
            ClearDecision::Skip
        );
        assert_eq!(
            st.on_compute_dispatch(true, 1, Some("cccc3333dddd4444"), None),
            DispatchDecision::Skip
        );
        assert_eq!(
            st.on_compute_dispatch(true, 1, Some("eeee5555ffff6666"), None),
            DispatchDecision::Skip
        );

        // Frame 2: skip clear (prior frame empty), then an effect draws onto `target`!
        assert_eq!(
            st.on_clear(true, 2, target, true, false),
            ClearDecision::Skip
        );
        st.on_draw(2, &[target], Some("aaaa1111bbbb2222"), None);
        // Downstream passes MUST run on frame 2!
        assert_eq!(
            st.on_compute_dispatch(true, 2, Some("cccc3333dddd4444"), None),
            DispatchDecision::Run
        );
        assert_eq!(
            st.on_compute_dispatch(true, 2, Some("eeee5555ffff6666"), None),
            DispatchDecision::Run
        );

        // Frame 3: prior frame drew effects -> clear MUST run to re-zero the surface!
        assert_eq!(
            st.on_clear(true, 3, target, true, false),
            ClearDecision::Run
        );
        assert_eq!(st.stats().clears_skipped, 2);
        assert_eq!(st.stats().dispatches_skipped, 4);
        assert_eq!(st.stats().frames_non_empty, 1);
    }

    #[test]
    fn wide_clear_isolates_known_zero_per_target_and_invalidates_on_uav_and_out_of_order_lists() {
        let mut st = WideClearState::default();
        let target_a = 0x2000_0000usize;
        let target_b = 0x3000_0000usize;
        st.register_target(target_a);
        st.register_target(target_b);
        st.register_shader("1111222233334444", EffectsShaderRole::TileSort);

        // Zero-clearing A MUST NOT mark B as known-zero!
        assert_eq!(
            st.on_clear(true, 0, target_a, true, false),
            ClearDecision::Run
        );
        assert_eq!(
            st.on_clear(true, 1, target_a, true, false),
            ClearDecision::Skip
        );
        assert_eq!(
            st.on_clear(true, 1, target_b, true, false),
            ClearDecision::Run,
            "target B was never zero-cleared so it MUST run its clear"
        );
        // Now BOTH A and B are known zero on frame 2 -> both skip!
        assert_eq!(
            st.on_clear(true, 2, target_a, true, false),
            ClearDecision::Skip
        );
        assert_eq!(
            st.on_clear(true, 2, target_b, true, false),
            ClearDecision::Skip
        );
        assert_eq!(
            st.on_compute_dispatch(true, 2, Some("1111222233334444"), None),
            DispatchDecision::Skip
        );

        // Compute UAV write targeting B invalidates ONLY B (and wakes downstream dispatch)!
        st.on_uav_write(2, &[target_b], false);
        assert_eq!(
            st.on_compute_dispatch(true, 2, Some("1111222233334444"), None),
            DispatchDecision::Run
        );
        assert_eq!(
            st.on_clear(true, 3, target_a, true, false),
            ClearDecision::Skip
        );
        assert_eq!(
            st.on_clear(true, 3, target_b, true, false),
            ClearDecision::Run
        );

        // Conservative unknown UAV write invalidates ALL registered targets!
        st.on_uav_write(3, &[], true);
        assert_eq!(
            st.on_clear(true, 4, target_a, true, false),
            ClearDecision::Run
        );
        assert_eq!(
            st.on_clear(true, 4, target_b, true, false),
            ClearDecision::Run
        );

        // Out-of-order worker list arriving for past frame 3 MUST NOT skip!
        assert_eq!(
            st.on_clear(true, 3, target_a, true, false),
            ClearDecision::Run
        );
        assert_eq!(
            st.on_compute_dispatch(true, 3, Some("1111222233334444"), None),
            DispatchDecision::Run
        );
        assert!(st.stats().uav_invalidations >= 2);
    }

    #[test]
    fn wide_clear_respects_opt_out_non_zero_clears_and_partial_rects() {
        let mut st = WideClearState::default();
        let target = 0x5000_0000usize;
        st.register_target(target);
        st.register_shader("1111222233334444", EffectsShaderRole::TileSort);

        // Establish zero state on frame 0.
        assert_eq!(
            st.on_clear(true, 0, target, true, false),
            ClearDecision::Run
        );
        // Opt-out (`PEGASUS_WIDE_CLEAR=0`): never skips.
        assert_eq!(
            st.on_clear(false, 1, target, true, false),
            ClearDecision::Run
        );
        assert_eq!(
            st.on_compute_dispatch(false, 1, Some("1111222233334444"), None),
            DispatchDecision::Run
        );

        // Non-zero clear invalidates known-zero state.
        assert_eq!(
            st.on_clear(true, 2, target, false, false),
            ClearDecision::Run
        );
        assert_eq!(
            st.on_clear(true, 3, target, true, false),
            ClearDecision::Run
        );

        // Partial rect clear invalidates known-zero state.
        assert_eq!(st.on_clear(true, 4, target, true, true), ClearDecision::Run);
        assert_eq!(
            st.on_clear(true, 5, target, true, false),
            ClearDecision::Run
        );
        st.unregister_target(target);
    }

    #[test]
    fn wide_clear_env_parser_defaults_on_and_honors_opt_out() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("")));
        assert!(parse_enabled_env(Some("1")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("FALSE")));
    }
}
