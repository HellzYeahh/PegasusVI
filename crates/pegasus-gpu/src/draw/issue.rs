//! The title's draws and direct dispatches, recorded on the host list.
//!
//! Each command first brings the host list up to date (`State::prepare` for
//! draws, `State::bind` for dispatches), then goes out as one D3D12 call,
//! or as several when the host cannot take it in one: rectangles the bound
//! pipeline cannot complete are expanded into triangles of their own, and a
//! dispatch wider than the host's limit in x is cut into slices. Release
//! builds note only the program for the frame listing; diagnostics builds
//! also watch what the command reads and writes ([`Watched`]).

use windows::Win32::Graphics::Direct3D12::*;

use super::fixed::TOPOLOGY_RECTS;
use super::indirect_exec::group_base;
use super::{Feed, State, counts};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// What a command does with the target's pixels in the diagnostics
/// (`State::cells_before`, `State::cells_after`).
#[cfg(feature = "diagnostics")]
pub(super) enum Pixels {
    /// Neither read nor forgotten (direct dispatches).
    Untouched,
    /// Not read, but the last read is forgotten (indirect dispatches).
    Forget,
    /// Probed before and after (draws).
    Probed,
}

/// What the diagnostics hold between the moment a command is noted and the
/// moment it has been recorded (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(super) struct Watched {
    compute: bool,
    /// The target's pixels before the command, if read; the outer None for
    /// [`Pixels::Untouched`].
    cells: Option<Option<(u64, usize, u64)>>,
    /// The pass recorder's hold on the command.
    token: Option<crate::passrec::Ticket>,
}

#[cfg(feature = "diagnostics")]
impl State {
    /// Before a command: its words for the frame listing (`op`), the bytes
    /// it reads (`bytes`: None for none taken, else made right after the op
    /// is noted, with the indirect arguments if any), the target's pixels
    /// (`pixels`) and what the pass recorder keeps (`pass`), in that order.
    pub(super) fn watch(
        &self,
        list: &HostList,
        compute: bool,
        bytes: Option<impl FnOnce() -> Option<crate::capture::ByteView>>,
        pixels: Pixels,
        op: impl FnOnce() -> String,
        pass: impl FnOnce() -> String,
    ) -> Watched {
        list.note_op(|| self.op_text(op(), compute));
        if let Some(arguments) = bytes {
            self.draw_bytes(list, arguments());
        }
        let cells = match pixels {
            Pixels::Untouched => None,
            Pixels::Forget => Some(None),
            Pixels::Probed => Some(self.cells_before(list)),
        };
        let token = self.record_before(list, compute, pass);
        Watched {
            compute,
            cells,
            token,
        }
    }

    /// Right after the command: the pass recorder copies what it wrote.
    pub(super) fn recorded(list: &HostList, watched: &mut Watched) {
        crate::passrec::after(list, watched.token.take());
    }

    /// Last: the target's pixels after it and the views it used
    /// (`indirect`: the arguments it read, if it was an indirect one).
    pub(super) fn settle(
        &mut self,
        list: &HostList,
        watched: Watched,
        indirect: Option<Option<(u64, u64)>>,
    ) {
        if let Some(before) = watched.cells {
            self.cells_after(list, before);
        }
        self.track_uavs(list, watched.compute, indirect);
    }
}

impl State {
    /// Records one draw call (`command`) with what is noted around it:
    /// the program under `word` (release), or `op` and `pass` with the bytes
    /// and pixels the draw touches (diagnostics). Counts it as drawn.
    #[inline]
    fn issue_draw(
        &mut self,
        list: &HostList,
        word: &'static str,
        op: impl FnOnce() -> String,
        pass: impl FnOnce() -> String,
        command: impl FnOnce(),
    ) {
        #[cfg(feature = "diagnostics")]
        let mut watched = {
            let _ = word;
            self.watch(list, false, Some(|| None), Pixels::Probed, op, pass)
        };
        #[cfg(not(feature = "diagnostics"))]
        {
            let _ = (op, pass);
            list.note_program(|| self.program_text(word));
        }
        command();
        #[cfg(feature = "diagnostics")]
        {
            Self::recorded(list, &mut watched);
            self.settle(list, watched, None);
        }
        self.counts.draws += 1;
        if crate::diag_snapshot::is_recording() {
            let kind = if word == "mesh" {
                crate::diag_snapshot::passes::PassKind::Mesh
            } else {
                crate::diag_snapshot::passes::PassKind::Draw
            };
            crate::cardzones::set_current_forensic_meta(list, |m| {
                m.kind = kind;
                m.draw_count = m.draw_count.saturating_add(1);
            });
        }
    }

    /// After a draw of any kind: the title's open occlusion queries hear of
    /// it, and one that did not go out is counted.
    fn tally(&self, list: &HostList, went_out: bool) {
        self.queried(list, went_out);
        if went_out {
            return;
        }
        counts::not_run();
        #[cfg(feature = "diagnostics")]
        counts::traced_not_run(self.pipeline);
    }

    /// With frame generation wanted, gives `crate::hudless` its chance at
    /// the coming draw before anything is prepared for it.
    fn hudless_first(&self, list: &HostList, triangle: bool) {
        if !crate::hudless::hudless_wanted() {
            return;
        }
        self.ahead_of_composite(list, triangle);
    }

    /// The coming draw writes one colour target and no depth: when that
    /// target is one the title presents, `crate::hudless` copies the colour
    /// without the interface there, ahead of the title's interface
    /// composite. `triangle`: one triangle of one instance, the composite's
    /// shape. Only copies and barriers are recorded here; the draw's own
    /// preparation turns the target back into a render target.
    fn ahead_of_composite(&self, list: &HostList, triangle: bool) {
        let one_colour = match self.targets.colour.as_slice() {
            [only] if self.targets.depth == 0 => *only,
            _ => return,
        };
        let Some(pipeline) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        if !(pipeline.compute || pipeline.mesh) {
            crate::hudless::before_target_draw(list, one_colour as This, pipeline, triangle);
        }
    }

    /// Whether this depth-only draw targets a staggered far CSM cascade that is
    /// skipped this frame (`crate::csm_stagger`). Never skips while an occlusion
    /// query is open on `list`.
    #[inline]
    pub(super) fn csm_cascade_skipped(&self, list: &HostList) -> bool {
        if !crate::csm_stagger::may_skip_draws() {
            return false;
        }
        if !self.targets.colour.is_empty() || self.targets.depth == 0 || list.queries().any_open() {
            return false;
        }
        let Some(vp) = self.fixed.first_viewport() else {
            return false;
        };
        let skipped = crate::csm_stagger::should_skip_draw(
            self.targets.depth,
            vp,
            self.fixed.first_scissor(),
            self.graphics_table(1),
        );
        if skipped && crate::diag_snapshot::is_recording() {
            crate::cardzones::set_current_forensic_meta(list, |m| {
                m.csm_skipped_draws = m.csm_skipped_draws.saturating_add(1);
            });
        }
        skipped
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if self.quad_masked_out() || self.csm_cascade_skipped(list) {
            return;
        }
        let hudless_composite = crate::hudless::hudless_wanted()
            && self.targets.colour.len() == 1
            && self.targets.depth == 0;
        let expand = self.fixed.topology() == TOPOLOGY_RECTS && !self.completes_rects();
        let host_opt = (!crate::pipeline::is_skipped(self.pipeline as This))
            .then(|| crate::pipeline::host_pipeline(self.pipeline as This))
            .flatten();
        if !hudless_composite
            && !expand
            && crate::omnissiah_mega_indirect::opt_fg_mega_indirect()
            && let Some(host) = host_opt
            && !(host.rects && self.fixed.topology() != TOPOLOGY_RECTS)
        {
            let tail = crate::omnissiah_mega_indirect::MegaDrawTail::DirectDraw {
                vtx: vertices,
                inst: instances,
                start_vtx: first,
                start_inst: first_instance,
            };
            if self
                .capture_mega_draw(
                    list,
                    host,
                    crate::omnissiah_mega_indirect::MegaDrawKind::Draw,
                    crate::omnissiah_mega_indirect::MegaSourceMode::DirectCpu,
                    tail,
                )
                .is_some()
            {
                self.counts.draws += 1;
                if crate::sentinel::is_enabled() {
                    crate::sentinel::note_graphics_draw(
                        host.stages.last().map(|s| s.shader.hash.as_str()),
                    );
                }
                self.tally(list, true);
                return;
            }
        }
        let incoming_opaque = !hudless_composite
            && !expand
            && host_opt.is_some_and(|h| !h.compute && h.is_strictly_opaque_reorderable());
        self.flush_before_ineligible_draw(list, incoming_opaque);
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        self.hudless_first(list, vertices == 3 && instances == 1);
        let ready = self.prepare(list, Feed::Vertices);
        // Rectangles are drawn as given by a pipeline whose geometry stage
        // completes them; for any other they are expanded here first.
        let ran = ready && (!expand || self.rectangles(list, vertices, first));
        if expand {
            // The expansion bound vertex buffers of its own: the next draw
            // must bind the title's again.
            self.vertex_key = None;
        }
        if ran {
            let (count, start) = drawn_span(vertices, first, expand);
            self.issue_draw(
                list,
                "draw",
                || format!("draw {count}x{instances}"),
                || format!("draw {count}x{instances} from {start} instance {first_instance}"),
                || {
                    if !list.coalesce.push_draw_instanced(
                        list,
                        count,
                        instances,
                        start,
                        first_instance,
                    ) {
                        // SAFETY: the list is open and the draw's state is set.
                        unsafe {
                            list.d3d_list_direct().DrawInstanced(
                                count,
                                instances,
                                start,
                                first_instance,
                            )
                        };
                    }
                },
            );
        }
        if ran && crate::sentinel::is_enabled() {
            let hash = host_opt.and_then(|h| h.stages.last().map(|s| s.shader.hash.as_str()));
            crate::sentinel::note_graphics_draw(hash);
        }
        self.tally(list, ran);
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        if self.quad_masked_out() || self.csm_cascade_skipped(list) {
            return;
        }
        let hudless_composite = crate::hudless::hudless_wanted()
            && self.targets.colour.len() == 1
            && self.targets.depth == 0;
        // Nothing expands indexed rectangles on the CPU: only a pipeline
        // whose geometry stage completes them can draw them.
        let refused = self.fixed.topology() == TOPOLOGY_RECTS && !self.completes_rects();
        let host_opt = (!crate::pipeline::is_skipped(self.pipeline as This))
            .then(|| crate::pipeline::host_pipeline(self.pipeline as This))
            .flatten();
        if !hudless_composite
            && !refused
            && crate::omnissiah_mega_indirect::opt_fg_mega_indirect()
            && let Some(host) = host_opt
            && !(host.rects && self.fixed.topology() != TOPOLOGY_RECTS)
        {
            let tail = crate::omnissiah_mega_indirect::MegaDrawTail::DirectIndexed {
                idx: indices,
                inst: instances,
                start_idx: first,
                base_vtx: base,
                start_inst: first_instance,
            };
            if self
                .capture_mega_draw(
                    list,
                    host,
                    crate::omnissiah_mega_indirect::MegaDrawKind::DrawIndexed,
                    crate::omnissiah_mega_indirect::MegaSourceMode::DirectCpu,
                    tail,
                )
                .is_some()
            {
                self.counts.draws += 1;
                if crate::sentinel::is_enabled() {
                    crate::sentinel::note_graphics_draw(
                        host.stages.last().map(|s| s.shader.hash.as_str()),
                    );
                }
                self.tally(list, true);
                return;
            }
        }
        let incoming_opaque = !hudless_composite
            && !refused
            && host_opt.is_some_and(|h| !h.compute && h.is_strictly_opaque_reorderable());
        self.flush_before_ineligible_draw(list, incoming_opaque);
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        if refused {
            once!("rectangles: an indexed draw of them is left out");
        }
        self.hudless_first(list, false);
        let ran = !refused && self.prepare(list, Feed::Indexed);
        if ran {
            self.issue_draw(
                list,
                "indexed",
                || format!("indexed {indices}x{instances}"),
                || format!("indexed {indices}x{instances} from {first} base {base} instance {first_instance}"),
                || {
                    if !list.coalesce.push_draw_indexed_instanced(
                        list,
                        indices,
                        instances,
                        first,
                        base,
                        first_instance,
                    ) {
                        // SAFETY: the list is open and the draw's state is set.
                        unsafe {
                            list.d3d_list_direct().DrawIndexedInstanced(
                                indices,
                                instances,
                                first,
                                base,
                                first_instance,
                            )
                        };
                    }
                },
            );
        }
        if ran && crate::sentinel::is_enabled() {
            let hash = host_opt.and_then(|h| h.stages.last().map(|s| s.shader.hash.as_str()));
            crate::sentinel::note_graphics_draw(hash);
        }
        self.tally(list, ran);
    }

    /// A mesh dispatch of `(x, y, z)` thread groups.
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        if list.is_compute_type() || self.quad_masked_out() || self.csm_cascade_skipped(list) {
            return;
        }
        // D3D12 leaves more than 65,535 groups in any dimension undefined:
        // clamp each dimension to 65,535, warning once if exceeded.
        let [gx, gy, gz] = clamp_mesh_groups([x, y, z]);
        if gx < x || gy < y || gz < z {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    x,
                    y,
                    z,
                    "a mesh dispatch over 65,535 groups in a dimension is cut to 65,535"
                )
            });
        }
        let host_opt = (!crate::pipeline::is_skipped(self.pipeline as This))
            .then(|| crate::pipeline::host_pipeline(self.pipeline as This))
            .flatten();
        if crate::omnissiah_mega_indirect::opt_fg_mega_indirect()
            && let Some(host) = host_opt
        {
            let tail = crate::omnissiah_mega_indirect::MegaDrawTail::DirectMesh {
                x: gx,
                y: gy,
                z: gz,
            };
            if self
                .capture_mega_draw(
                    list,
                    host,
                    crate::omnissiah_mega_indirect::MegaDrawKind::DispatchMesh,
                    crate::omnissiah_mega_indirect::MegaSourceMode::DirectCpu,
                    tail,
                )
                .is_some()
            {
                self.counts.draws += 1;
                if crate::sentinel::is_enabled() {
                    crate::sentinel::note_graphics_draw(
                        host.stages.last().map(|s| s.shader.hash.as_str()),
                    );
                }
                self.tally(list, true);
                return;
            }
        }
        let incoming_opaque =
            host_opt.is_some_and(|h| !h.compute && h.is_strictly_opaque_reorderable());
        self.flush_before_ineligible_draw(list, incoming_opaque);
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", gx, 0);
        let ran = self.prepare(list, Feed::Mesh);
        if ran {
            if crate::diag_snapshot::is_recording() {
                crate::cardzones::set_current_forensic_meta(list, |m| {
                    m.kind = crate::diag_snapshot::passes::PassKind::Mesh;
                    m.grid_dims = Some([gx, gy, gz]);
                });
            }
            self.issue_draw(
                list,
                "mesh",
                || format!("mesh {gx}x{gy}x{gz}"),
                || format!("mesh {gx}x{gy}x{gz}"),
                || {
                    if !list.coalesce.push_dispatch_mesh(list, gx, gy, gz) {
                        // SAFETY: the list is open, `d3d_list_v7_direct()` materializes any
                        // captured stream and inherits `List6::DispatchMesh`, and the
                        // draw's state is set.
                        unsafe { list.d3d_list_v7_direct().DispatchMesh(gx, gy, gz) };
                    }
                },
            );
        }
        if ran && crate::sentinel::is_enabled() {
            let hash = host_opt.and_then(|h| h.stages.last().map(|s| s.shader.hash.as_str()));
            crate::sentinel::note_graphics_draw(hash);
        }
        self.tally(list, ran);
    }

    /// A title draw on `list`, recorded on the host if `ran`, for the
    /// title's occlusion queries open there (`crate::query::drawn`); the
    /// diagnostics also get the host pipeline's depth, stencil and blend
    /// state and the targets it drew into.
    pub(crate) fn queried(&self, list: &HostList, recorded: bool) {
        if list.queries().any_open() {
            crate::query::drawn(list, recorded, || self.query_words(recorded));
        }
    }

    /// What [`State::queried`] tells the queries of the draw.
    fn query_words(&self, recorded: bool) -> String {
        let bound = crate::pipeline::host_pipeline(self.pipeline as This).filter(|_| recorded);
        let Some(bound) = bound else {
            return String::from("not drawn");
        };
        let state = match bound.state.is_empty() {
            true => "no state",
            false => bound.state.as_str(),
        };
        let colours = self.targets.colour.len();
        let depth = self.targets.depth != 0;
        format!("{state}; {colours} colour targets, depth target {depth}")
    }

    /// The bound pipeline has the geometry stage that completes rectangles
    /// (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|pipeline| pipeline.rects)
    }

    /// Expands the rectangles among vertices `first..first + count` into
    /// triangles, in a scratch buffer per vertex slot filled when the list
    /// is submitted, and binds those buffers. False, with nothing drawn,
    /// when any slot's vertices cannot be read.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(host) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        (0..32).all(|slot| self.expand_slot(list, host, slot, rects, count, first))
    }

    /// [`State::rectangles`] for one vertex slot: true when the slot is not
    /// read per vertex, or when its triangles are bound.
    fn expand_slot(
        &self,
        list: &HostList,
        host: &HostPipeline,
        slot: u32,
        rects: u64,
        count: u32,
        first: u32,
    ) -> bool {
        // The elements the expansion moves, as (offset, format).
        let elements: Vec<(u32, u32)> = host
            .inputs
            .iter()
            .filter(|input| input.slot == slot && !input.per_instance)
            .map(|input| (input.offset, input.format))
            .collect();
        if elements.is_empty() {
            return true;
        }
        let buffer = self.vertex[slot as usize];
        let stride = u64::from(buffer.stride);
        let start = buffer.address + u64::from(first) * stride;
        let sizes = (rect_bytes(rects, 3, stride), rect_bytes(rects, 6, stride));
        let (Some(read_len), Some(out_len)) = sizes else {
            // A size that wrapped around would hand the GPU a tiny buffer
            // for a huge draw.
            once!(
                slot,
                "rectangles: left out, their scratch size wraps around"
            );
            return false;
        };
        if out_len > u64::from(u32::MAX) {
            // The vertex buffer view's size is 32 bits: cut down, it would
            // not cover what the CPU writes. Refused before any scratch is
            // taken.
            once!(
                slot,
                "rectangles: left out, their scratch is past what 32 bits can size"
            );
            return false;
        }
        let inside = buffer.address != 0
            && stride != 0
            && u64::from(first + count) * stride <= u64::from(buffer.size)
            && crate::shadow::find(start, read_len).is_some();
        if !inside {
            once!(
                slot,
                "rectangles: left out, their vertices run past the buffer"
            );
            return false;
        }
        // Title memory the GPU owns holds no vertices (counted and said once
        // by `crate::regions`).
        let (span_at, span_len) = (start as usize, read_len as usize);
        if crate::regions::touches_owned(span_at, span_len) {
            crate::regions::refused(crate::regions::FellBack::RectLists, span_at, span_len);
            return false;
        }
        let Some((gpu, scratch)) = list.scratch(out_len) else {
            return false;
        };
        // Vertices at a piece's address are read from its system copy
        // (`crate::pieces`); an address with no live piece has nothing.
        let source =
            crate::pieces::readable(start, read_len, crate::pieces::PieceReader::RectExpand);
        if crate::pieces::holds(source, 1) {
            once!(
                slot,
                "rectangles: vertices at a piece's address with no piece, not drawn"
            );
            return false;
        }
        let fill = RectFill {
            source: source as usize,
            scratch: scratch as usize,
            rects: rects as usize,
            stride: stride as usize,
            // A system copy lives in the streaming allocator's arena, whose
            // pages may be decommitted before the submission reads them
            // (`crate::pager`).
            fallible: source != start,
            elements,
        };
        list.defer_host_read(source as *const u8, fill.read_len(), move || fill.run());
        let view = D3D12_VERTEX_BUFFER_VIEW {
            StrideInBytes: buffer.stride,
            SizeInBytes: out_len as u32,
            BufferLocation: gpu,
        };
        if !list.coalesce.push_vertex_buffers(list, slot, &[view]) {
            // SAFETY: the list is open and the view covers live scratch memory.
            unsafe {
                list.d3d_list_direct()
                    .IASetVertexBuffers(slot, Some(&[view]))
            };
        }
        true
    }

    /// A direct dispatch. `threads`: the counts are threads
    /// (`DispatchX` with the hardware's `USE_THREAD_DIMENSIONS`), not thread
    /// groups.
    pub(crate) fn dispatch(
        &mut self,
        list: &HostList,
        wide: u32,
        high: u32,
        deep: u32,
        in_threads: bool,
    ) {
        let this = self.pipeline as This;
        if crate::pipeline::is_skipped(this) {
            counts::not_run();
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(this);
            return;
        }
        if crate::pipeline::is_builder(this) {
            // The console's acceleration structure builder is replaced
            // (`crate::bvh`); its stages arrive here only when its calls
            // were not hooked.
            counts::not_run();
            once!(
                "ray-tracing structure builder: a stage of the console's is dispatched (its calls are not hooked), not run"
            );
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why_of(
                this,
                String::from(
                    "a stage of the console's ray-tracing structure builder, which never runs",
                ),
            );
            return;
        }
        let Some(mut host) = crate::pipeline::host_pipeline(this) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "dispatch: dropped, its pipeline has no host version"
            );
            counts::not_run();
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(this);
                self.list_dropped_roots([wide, high, deep]);
            }
            return;
        };
        if !host.compute {
            once!("dispatch: dropped, the bound pipeline is a graphics one");
            return;
        }
        self.flush_pending_with(
            list,
            crate::omnissiah_mega_indirect::FlushReason::ComputeDispatch,
        );
        let fast_indirect = crate::perf_flags::opt_fast_indirect();
        let program = host.stages.first().map(|stage| stage.shader.hash.as_str());
        if pegasus_framegraph::has_hooks()
            && (!fast_indirect || host.has_rt_plugin_hook)
            && let Some(hash) = program
        {
            match crate::omnissiah_rt_plugins::before_compute_dispatch(self, host, hash) {
                crate::omnissiah_rt_plugins::DispatchHookOutcome::Keep => {}
                crate::omnissiah_rt_plugins::DispatchHookOutcome::Suppress => return,
                crate::omnissiah_rt_plugins::DispatchHookOutcome::SwapPipeline(alt) => {
                    host = alt;
                }
            }
        }
        if let Some(hash) = program
            && (!fast_indirect || host.has_rr_hook)
        {
            crate::rr::before_compute(list, self, hash);
        }
        if !self.bind(list, host, true) {
            counts::not_run();
            return;
        }
        if let Some(hash) = program {
            if !fast_indirect || host.has_rr_hook {
                crate::rr::note_raytrace_vbuffer(self, host, hash);
            }
            if (!fast_indirect || host.has_shadow_atlas_hook)
                && crate::shadow_atlas::bypass_denoise_for_rr(list, self, hash)
            {
                return;
            }
            if (!fast_indirect || host.has_solarius_hook) && crate::rt::solarius::is_active() {
                match crate::rt::solarius_abi::classify_hook_hash(hash) {
                    crate::rt::solarius_abi::SolariusHookKind::CaptureLightsAndSky
                    | crate::rt::solarius_abi::SolariusHookKind::CaptureHitRecords => {
                        crate::rt::solarius::on_capture_compute(list, self, host, hash);
                    }
                    crate::rt::solarius_abi::SolariusHookKind::TemporalResolve => {
                        crate::rt::solarius::on_pre_dispatch_temporal_resolve(
                            list, self, host, hash,
                        );
                    }
                    crate::rt::solarius_abi::SolariusHookKind::None => {}
                }
            }
        }
        let asked = [wide, high, deep];
        let groups = match in_threads {
            true => groups_of(host, asked),
            false => asked,
        };
        let [width, rows, layers] = groups;
        #[cfg(feature = "diagnostics")]
        if in_threads {
            let total = |n: [u32; 3]| n.into_iter().map(u64::from).product();
            crate::list::note_dispatch_x(total(asked), total(groups));
        }
        #[cfg(feature = "diagnostics")]
        let mut watched = {
            let words = || format!("dispatch {width}x{rows}x{layers}");
            let no_bytes = None::<fn() -> Option<crate::capture::ByteView>>;
            self.watch(list, true, no_bytes, Pixels::Untouched, words, words)
        };
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("dispatch"));
        let base_word = if fast_indirect {
            host.compute_group_base
        } else {
            group_base(host)
        };
        match base_word {
            Some((root, word)) if sliced(groups, crate::agility12::max_1d_dispatch_size) => {
                // SAFETY: the list is open with the dispatch's state set; the
                // parameter and dword are where the bound program reads its
                // first group's number.
                for (first_group, slice) in slices(width) {
                    if !list
                        .coalesce
                        .push_root_constant(list, true, root, first_group, word)
                    {
                        unsafe {
                            list.d3d_list_direct().SetComputeRoot32BitConstant(
                                root,
                                first_group,
                                word,
                            );
                        }
                    }
                    if !list.coalesce.push_dispatch(list, slice, rows, layers) {
                        unsafe { list.d3d_list_direct().Dispatch(slice, rows, layers) };
                    }
                }
                if !list.coalesce.push_root_constant(list, true, root, 0, word) {
                    unsafe {
                        list.d3d_list_direct()
                            .SetComputeRoot32BitConstant(root, 0, word)
                    };
                }
                // The word was changed behind the sent-argument cache.
                self.on_list.forget(true, root);
            }
            _ => {
                if width > crate::indirect::PART && rows == 1 && layers == 1 {
                    crate::agility12::record_wide_1d_dispatch();
                }
                if !list.coalesce.push_dispatch(list, width, rows, layers) {
                    // SAFETY: the list is open with the dispatch's state set.
                    unsafe { list.d3d_list_direct().Dispatch(width, rows, layers) };
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            Self::recorded(list, &mut watched);
            self.settle(list, watched, None);
        }
        if let Some(hash) = program
            && (!fast_indirect || host.has_rr_hook)
        {
            crate::rr::after_compute(list, self, hash);
        }
        self.counts.dispatches += 1;
        host.note_cost_dispatch(false);
        if let Some(hash) = program {
            crate::sentinel::note_compute_shader(hash);
        }
        if crate::diag_snapshot::is_recording() {
            crate::cardzones::set_current_forensic_meta(list, |m| {
                m.kind = crate::diag_snapshot::passes::PassKind::Dispatch;
                m.dispatch_count = m.dispatch_count.saturating_add(1);
                m.grid_dims = Some([width, rows, layers]);
            });
        }
        if list.is_compute() {
            crate::queues::record_hw_dispatch();
        }
    }
}

/// The CPU half of one slot's rectangle expansion, run when the list is
/// submitted: reads `rects` rectangles of three vertices at `source` and
/// writes their six-vertex triangles to `scratch`.
struct RectFill {
    source: usize,
    scratch: usize,
    rects: usize,
    stride: usize,
    /// The source is a piece's system copy, which may be gone by the time
    /// it is read.
    fallible: bool,
    elements: Vec<(u32, u32)>,
}

impl RectFill {
    fn read_len(&self) -> usize {
        self.rects * 3 * self.stride
    }

    fn run(&self) {
        let read_len = self.read_len();
        // No mapping change under the read (`crate::watch::title_memory_reading`).
        let _mapping = crate::watch::title_memory_reading(self.source, read_len);
        // SAFETY: the scratch memory belongs to the list being submitted.
        let out = unsafe {
            std::slice::from_raw_parts_mut(self.scratch as *mut u8, self.rects * 6 * self.stride)
        };
        if !self.fallible {
            // SAFETY: the vertices lie in a title buffer, checked when the
            // draw was recorded.
            let vertices =
                unsafe { std::slice::from_raw_parts(self.source as *const u8, read_len) };
            crate::primitive::expand_rects(vertices, out, self.stride, &self.elements);
            return;
        }
        // Copied with a read that fails instead of faulting. When the copy
        // is gone every vertex is zero: triangles of no area, so nothing is
        // drawn (unless the vertex shader places vertices by `SV_VertexID`).
        let mut copy = vec![0u8; read_len];
        if crate::safecopy::copy_known(self.source as *const u8, copy.as_mut_ptr(), copy.len()) {
            crate::primitive::expand_rects(&copy, out, self.stride, &self.elements);
        } else {
            out.fill(0);
            crate::pieces::rect_copy_gone();
        }
    }
}

/// `rects` rectangles of `per_rect` vertices `stride` bytes apart, in bytes;
/// None when that does not fit in 64 bits.
pub(super) fn rect_bytes(rects: u64, per_rect: u64, stride: u64) -> Option<u64> {
    rects
        .checked_mul(per_rect)
        .and_then(|vertices| vertices.checked_mul(stride))
}

/// A dispatch counted in threads, as thread groups of the bound program:
/// see [`groups_for`]. A program that states no usable group size gets the
/// counts as groups, with one warning.
fn groups_of(host: &HostPipeline, threads: [u32; 3]) -> [u32; 3] {
    let size = match host.stages.first() {
        Some(stage) => stage.translated().group_size,
        None => return threads,
    };
    if let Some(groups) = groups_for(threads, size) {
        return groups;
    }
    once!(
        pipeline = %host.name,
        "dispatch: given in threads for a program with no thread-group size, so the counts go out as \
         group counts"
    );
    threads
}

/// How many groups of `size` threads cover `threads` in each dimension, the
/// last group of a row partly filled. None when the program states no size
/// or a zero in one.
pub(super) fn groups_for(threads: [u32; 3], size: Option<[u32; 3]>) -> Option<[u32; 3]> {
    let size = size.filter(|edge| edge.iter().all(|&n| n != 0))?;
    Some([0, 1, 2].map(|axis| threads[axis].div_ceil(size[axis])))
}

/// Whether a direct dispatch of `groups` by a program that takes its first
/// group's number must go out in slices of [`crate::indirect::PART`] in x.
/// `widest_1d` (the widest one-row dispatch the host takes in one go) is
/// asked only for a row wider than a slice.
pub(super) fn sliced(groups: [u32; 3], widest_1d: impl FnOnce() -> u32) -> bool {
    let [width, rows, layers] = groups;
    if width <= crate::indirect::PART {
        return false;
    }
    let one_row = rows == 1 && layers == 1;
    !(one_row && width <= widest_1d())
}

/// The slices of a row `width` groups wide: each one's first group and its
/// width.
pub(super) fn slices(width: u32) -> impl Iterator<Item = (u32, u32)> {
    std::iter::successors(Some(0u32), |start| Some(start + crate::indirect::PART))
        .take_while(move |&start| start < width)
        .map(move |start| (start, (width - start).min(crate::indirect::PART)))
}

/// The vertex count and first vertex a draw goes out with: rectangles
/// expanded on the CPU become six vertices each in buffers of their own,
/// read from their start.
pub(super) fn drawn_span(vertices: u32, first: u32, expanded: bool) -> (u32, u32) {
    match expanded {
        true => (vertices / 3 * 6, 0),
        false => (vertices, first),
    }
}

/// Clamps each dimension of a 3D mesh dispatch to D3D12's `65,535` per-axis limit
/// while preserving all three dimensions `(x, y, z)`.
#[inline]
pub(crate) const fn clamp_mesh_groups(dims: [u32; 3]) -> [u32; 3] {
    const MOST: u32 = 65_535;
    const fn clamp(n: u32) -> u32 {
        if n > MOST { MOST } else { n }
    }
    [clamp(dims[0]), clamp(dims[1]), clamp(dims[2])]
}

#[cfg(test)]
mod tests {
    use super::{clamp_mesh_groups, rect_bytes};

    #[test]
    fn dispatch_mesh_preserves_and_clamps_all_three_dimensions() {
        assert_eq!(clamp_mesh_groups([16, 8, 4]), [16, 8, 4]);
        assert_eq!(clamp_mesh_groups([70_000, 3, 99_999]), [65_535, 3, 65_535]);
        assert_eq!(clamp_mesh_groups([0, 0, 0]), [0, 0, 0]);

        // Verify MegaIndirect DirectMesh record packing carries full 3D (x, y, z)
        // into the 12-byte D3D12_DISPATCH_MESH_ARGUMENTS tail without squashing y/z to 1.
        let plan = crate::omnissiah_mega_indirect::MegaLayoutPlan::from_parts(
            crate::omnissiah_mega_indirect::MegaDrawKind::DispatchMesh,
            &[],
            &[],
            &[(0, 2)],
        )
        .expect("mesh layout plan");
        let [gx, gy, gz] = clamp_mesh_groups([32, 12, 5]);
        let mut packed = vec![0u32; plan.stride_dwords as usize];
        plan.pack_direct_record_into(&[0xAA, 0xBB], &[gx, gy, gz], &mut packed);
        assert_eq!(packed, vec![0xAA, 0xBB, 32, 12, 5]);
    }

    /// Sizes that fit are the plain products `rects * 3 * stride` (what is
    /// read) and `rects * 6 * stride` (what is written).
    #[test]
    fn rect_bytes_are_the_plain_products_when_they_fit() {
        let counts: [u64; 6] = [0, 1, 1, 1_431_655_765, (u32::MAX / 3) as u64, 1_000_000];
        let strides: [u64; 6] = [16, 16, u64::MAX / 6, 16, 2, 1024];
        for (rects, stride) in counts.into_iter().zip(strides) {
            let read = rects.checked_mul(3).unwrap().checked_mul(stride).unwrap();
            let written = rects.checked_mul(6).unwrap().checked_mul(stride).unwrap();
            assert_eq!(rect_bytes(rects, 3, stride), Some(read));
            assert_eq!(rect_bytes(rects, 6, stride), Some(written));
        }
    }

    /// `u32::MAX / 3` rectangles of `u32::MAX` bytes: the written size
    /// passes 64 bits and would wrap to a small number, so it is refused;
    /// the read size still fits and is exact.
    #[test]
    fn rect_bytes_refuse_a_size_past_64_bits() {
        let many = (u32::MAX / 3) as u64;
        let apart = u32::MAX as u64;
        assert_eq!(
            many.checked_mul(6).and_then(|n| n.checked_mul(apart)),
            None,
            "the product passes 64 bits"
        );
        // What an unchecked product would have handed the GPU.
        assert_eq!(
            many.wrapping_mul(6).wrapping_mul(apart),
            18446744056529682434
        );
        assert_eq!(rect_bytes(many, 6, apart), None);
        assert_eq!(
            rect_bytes(many, 3, apart),
            Some(many.wrapping_mul(3).wrapping_mul(apart))
        );
    }

    /// 699,050 rectangles of 2,048 bytes: the read size fits 32 bits, the
    /// written one only 64, so only the 32-bit cap on the view's size stops
    /// this draw.
    #[test]
    fn rect_bytes_past_32_bits_are_left_to_the_view_size_cap() {
        let many: u64 = 699_050;
        let apart: u64 = 2_048;
        let read = rect_bytes(many, 3, apart).unwrap();
        let written = rect_bytes(many, 6, apart).unwrap();
        assert!(read <= u64::from(u32::MAX));
        assert_eq!(read, 4_294_963_200);
        assert!(written > u64::from(u32::MAX));
        assert_eq!(written, 8_589_926_400);
        assert_ne!(
            u64::from(written as u32),
            written,
            "cut to 32 bits it loses bytes"
        );
        assert!(written > u64::from(u32::MAX));
    }
}
