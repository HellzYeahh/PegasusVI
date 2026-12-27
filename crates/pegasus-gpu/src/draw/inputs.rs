//! What a draw needs on the host list besides its pipeline's bindings: the
//! vertex and index buffers, the render targets, and for programs that read
//! title memory by address, the pages of the list's root views.

use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::copies::Seeker;
use super::fixed::TOPOLOGY_RECTS;
use super::{Root, State};
use crate::askwhy;
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::shadow::Shadow;

/// What a draw feeds its pipeline from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Feed {
    /// Vertex buffers only.
    Vertices,
    /// Vertex buffers and the index buffer.
    Indexed,
    /// A mesh dispatch: no index buffer, and a mesh pipeline.
    Mesh,
}

/// A host copy the recorded vertex or index buffer views read, noted again
/// by every draw that leaves the recording standing.
pub(super) struct HeldInput {
    /// Read through the index buffer view (else a vertex buffer view).
    index: bool,
    copy: Arc<Shadow>,
    address: u64,
    len: u64,
}

impl State {
    /// Brings the host list up to date for a draw of `feed`; false when the
    /// draw cannot run on the host.
    pub(super) fn prepare(&mut self, list: &HostList, feed: Feed) -> bool {
        let bound = self.pipeline as This;
        if list.is_compute_type() || crate::pipeline::is_skipped(bound) {
            return false;
        }
        match crate::pipeline::host_pipeline(bound) {
            Some(host) => self.prepare_with(list, host, feed),
            None => false,
        }
    }

    /// [`State::prepare`] once the caller has checked the list's type and
    /// the skip, and found the host pipeline.
    #[inline]
    pub(super) fn prepare_with(
        &mut self,
        list: &HostList,
        host: &'static HostPipeline,
        feed: Feed,
    ) -> bool {
        let wants_mesh = feed == Feed::Mesh;
        if host.compute || host.mesh != wants_mesh {
            once!(
                mesh = wants_mesh,
                "draw: a draw or mesh dispatch with another kind of pipeline is dropped"
            );
            return false;
        }
        if host.rects && self.fixed.topology() != TOPOLOGY_RECTS {
            // Its geometry stage makes a rectangle of every triangle.
            once!("rectangle pipeline: used for a draw whose topology is not rectangles");
        }
        let host = self.quad_pipeline(host);
        let bound_and_fed = self.bind(list, host, false)
            && self.feed_inputs(list, host.slots, feed == Feed::Indexed);
        if !bound_and_fed {
            return false;
        }
        self.note_targets_used(list);
        #[cfg(feature = "diagnostics")]
        crate::barriers::drawn(list, self.targets.chosen_hash());
        true
    }

    /// Records the vertex buffers of the slots in `layout` and, when
    /// `indexed`, the index buffer, each filled from its host copy at
    /// submission. A recording stands while neither the title's set calls
    /// nor anything it rests on ([`super::InputStand`]) moved; a draw that
    /// finds it standing only notes its use of the copies. False when the
    /// index buffer has no host copy, which drops the draw.
    fn feed_inputs(&mut self, list: &HostList, layout: u32, indexed: bool) -> bool {
        // Taken before any find: a change the finds miss moves the count
        // after this.
        let (refreshes, told, frame) = (
            list.refresh_epoch_key(),
            crate::descriptor::stage::changes_told(),
            crate::frame::frame_index(),
        );
        let vertex_key = (refreshes, told, frame, layout);
        let index_key = (refreshes, told, frame, 0);
        let vertices_hold = self.vertex_key == Some(vertex_key);
        let index_holds = !indexed || self.index_key == Some(index_key);
        for held in &self.inputs_held {
            let (holds, who) = match held.index {
                true => (indexed && index_holds, askwhy::Who::Index),
                false => (vertices_hold, askwhy::Who::Vertex),
            };
            if holds {
                held.copy.used_by(
                    list,
                    held.address,
                    held.len,
                    askwhy::Ask::sized(who, held.len),
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        super::counts::input_buffers_seen(vertices_hold && index_holds);
        if !vertices_hold {
            self.record_vertices(list, layout, vertex_key);
        }
        index_holds || self.record_index(list, index_key)
    }

    /// The vertex buffer views of the layout's `slots`, recorded anew. The
    /// recording stands (`key`) only if every slot found its host copy; a
    /// slot without one is asked again at the next draw.
    fn record_vertices(&mut self, list: &HostList, slots: u32, key: super::InputStand) {
        self.vertex_key = None;
        self.inputs_held.retain(|held| held.index);
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut used = 0;
        let mut all_found = true;
        for slot in 0..32 {
            if slots & (1 << slot) == 0 {
                continue;
            }
            used = slot + 1;
            let buffer = self.vertex[slot];
            if buffer.address == 0 || buffer.size == 0 {
                continue;
            }
            let len = u64::from(buffer.size);
            let Some(copy) = self.finds.find(buffer.address, len, Seeker::Vertex) else {
                all_found = false;
                continue;
            };
            copy.refresh(
                list,
                buffer.address,
                len,
                askwhy::Ask::sized(askwhy::Who::Vertex, len),
            );
            views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                StrideInBytes: buffer.stride,
                SizeInBytes: buffer.size,
                BufferLocation: copy.gpu(buffer.address),
            };
            self.inputs_held.push(HeldInput {
                index: false,
                copy,
                address: buffer.address,
                len,
            });
        }
        if used > 0 && !list.coalesce.push_vertex_buffers(list, 0, &views[..used]) {
            // SAFETY: the list is open and the views cover live host buffers.
            unsafe { list.d3d_list().IASetVertexBuffers(0, Some(&views[..used])) };
        }
        if all_found {
            self.vertex_key = Some(key);
        }
    }

    /// The index buffer view, recorded anew; false when it has no host copy.
    fn record_index(&mut self, list: &HostList, key: super::InputStand) -> bool {
        self.index_key = None;
        self.inputs_held.retain(|held| !held.index);
        let buffer = self.index;
        let len = u64::from(buffer.size);
        let Some(copy) = self.finds.find(buffer.address, len, Seeker::IndexBuffer) else {
            return false;
        };
        copy.refresh(
            list,
            buffer.address,
            len,
            askwhy::Ask::sized(askwhy::Who::Index, len),
        );
        let view = D3D12_INDEX_BUFFER_VIEW {
            Format: DXGI_FORMAT(buffer.format as i32),
            SizeInBytes: buffer.size,
            BufferLocation: copy.gpu(buffer.address),
        };
        if !list.coalesce.push_index_buffer(list, Some(view)) {
            // SAFETY: the list is open and the view covers a live host buffer.
            unsafe { list.d3d_list().IASetIndexBuffer(Some(&view)) };
        }
        self.inputs_held.push(HeldInput {
            index: true,
            copy,
            address: buffer.address,
            len,
        });
        self.index_key = Some(key);
        true
    }

    /// Resolves host vertex and index buffer views for a Phase 4 `MegaIndirect`
    /// draw without emitting `IASetVertexBuffers` / `IASetIndexBuffer` onto
    /// `list` yet (deferred per bucket at flush time so cross-PSO opaque buckets
    /// with distinct `host.slots` masks never clobber one another's VB slots).
    ///
    /// Returns `(vb_views, ib_view, vb_ib_hash)` on success, or `None` if any
    /// required buffer lacks a host copy (caller falls back to normal draw path).
    pub(super) fn capture_mega_inputs(
        &mut self,
        list: &HostList,
        layout: u32,
        indexed: bool,
    ) -> Option<(
        crate::omnissiah_mega_indirect::SmallVbViews,
        Option<D3D12_INDEX_BUFFER_VIEW>,
        u64,
    )> {
        let mut used = 0usize;
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        for slot in 0..32 {
            if layout & (1 << slot) == 0 {
                continue;
            }
            used = slot + 1;
            let buffer = self.vertex[slot];
            if buffer.address == 0 || buffer.size == 0 {
                continue;
            }
            let len = u64::from(buffer.size);
            let copy = self.finds.find(buffer.address, len, Seeker::Vertex)?;
            copy.refresh(
                list,
                buffer.address,
                len,
                askwhy::Ask::sized(askwhy::Who::Vertex, len),
            );
            views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                StrideInBytes: buffer.stride,
                SizeInBytes: buffer.size,
                BufferLocation: copy.gpu(buffer.address),
            };
        }
        let ib_view = if indexed {
            let buffer = self.index;
            let len = u64::from(buffer.size);
            let copy = self.finds.find(buffer.address, len, Seeker::IndexBuffer)?;
            copy.refresh(
                list,
                buffer.address,
                len,
                askwhy::Ask::sized(askwhy::Who::Index, len),
            );
            Some(D3D12_INDEX_BUFFER_VIEW {
                Format: DXGI_FORMAT(buffer.format as i32),
                SizeInBytes: buffer.size,
                BufferLocation: copy.gpu(buffer.address),
            })
        } else {
            None
        };

        // Deterministic FNV-1a fingerprint over exact resolved host IA views.
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            hash ^= v;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        };
        mix(u64::from(layout));
        mix(used as u64);
        for v in &views[..used] {
            mix(v.BufferLocation);
            mix((u64::from(v.SizeInBytes) << 32) | u64::from(v.StrideInBytes));
        }
        if let Some(ib) = ib_view {
            mix(1);
            mix(ib.BufferLocation);
            mix((u64::from(ib.SizeInBytes) << 32) | u64::from(ib.Format.0 as u32));
        } else {
            mix(0);
        }
        Some((
            crate::omnissiah_mega_indirect::SmallVbViews::from_array(views, used),
            ib_view,
            hash,
        ))
    }

    /// For a program that reads title memory by address ([`crate::memory`]):
    /// its directory, fault notes and view slots, with the pages behind
    /// the list's root views made ready. None without a bound view heap the
    /// host made.
    pub(super) fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => return None,
            bound => crate::descriptor::heap(bound as This).host()?,
        };
        // The scratch vectors are lent out for the call, so nothing is
        // allocated once they have grown.
        let mut view_addresses = std::mem::take(&mut self.scratch.root_addresses);
        let mut root_words = std::mem::take(&mut self.scratch.root_constants);
        view_addresses.clear();
        root_words.clear();
        for root in self.roots_ref(compute) {
            if let Root::Address(address, _) = root {
                view_addresses.push(*address);
            } else if let Root::Constants(values) = root {
                root_words.extend_from_slice(values);
            }
        }
        let prepared = crate::memory::ready(list, heap, &view_addresses, &root_words, writes);
        (self.scratch.root_addresses, self.scratch.root_constants) = (view_addresses, root_words);
        prepared
    }
}
