//! Resource states as the host takes them, and the render target and depth
//! views a thread makes for its own recording.

use std::cell::OnceCell;

use windows::Win32::Graphics::Direct3D12::*;

use super::{Host, end_on_gpu_failure};

/// The PC's resource state bits; the console's own start at bit 25
/// (compression hints) and the host refuses them.
const PC_STATES: u32 = (1 << 25) - 1;

/// States only a buffer may be in on the host: vertex and constant buffer,
/// index buffer, stream out, indirect arguments (all parts of "generic
/// read"). The console lets a texture name them.
const BUFFER_ONLY: u32 = (D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
    | D3D12_RESOURCE_STATE_INDEX_BUFFER.0
    | D3D12_RESOURCE_STATE_STREAM_OUT.0
    | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0) as u32;

/// A console resource state with its console bits cleared.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & PC_STATES
}

/// A console state as a host texture's: [`pc_state`] without the
/// [`BUFFER_ONLY`] bits.
pub(crate) fn texture_state(state: u32) -> u32 {
    pc_state(state) & !BUFFER_ONLY
}

/// Render target slots in a thread's own view heap: as many targets as a
/// list binds at once.
pub(super) const TARGET_SLOTS: u32 = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT;

/// A thread's own view heaps for [`Host::rtv`] and [`Host::dsv`]:
/// [`TARGET_SLOTS`] render target slots and one depth slot, made at the
/// thread's first view and released when the thread ends (the device, a
/// static, outlives them).
///
/// A view is needed only until the command naming it is recorded:
/// `OMSetRenderTargets` and the `Clear*View` calls copy the descriptors
/// then. Only the owning thread writes its slots, so no other thread can
/// overwrite a view between its making and its recording; and each caller
/// records before it makes another view at the same slot (a draw's targets
/// each take the slot of their place; a clear or a layer pass makes one view
/// and records it at once).
struct ThreadTargetHeaps {
    rtvs: ID3D12DescriptorHeap,
    dsvs: ID3D12DescriptorHeap,
}

/// Where a thread's render target heap and its depth heap begin.
type ViewStarts = (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE);

thread_local! {
    static TARGET_VIEWS: OnceCell<ThreadTargetHeaps> = const { OnceCell::new() };
}

impl Host {
    /// A view heap of `kind` with `slots` slots on the host device; a
    /// thread without one cannot record, so failing to make it is fatal.
    fn thread_heap(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, slots: u32) -> ID3D12DescriptorHeap {
        let wanted = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: slots,
            ..Default::default()
        };
        // SAFETY: makes a heap from a filled description on the live device.
        let made = unsafe {
            self.device
                .CreateDescriptorHeap::<ID3D12DescriptorHeap>(&wanted)
        };
        made.unwrap_or_else(|error| {
            end_on_gpu_failure(format_args!(
                "no view heap for a thread's targets ({error})"
            ))
        })
    }

    /// The first slot of this thread's render target heap, then of its depth
    /// heap ([`ThreadTargetHeaps`]), making both on the thread's first call.
    fn target_views(&self) -> ViewStarts {
        TARGET_VIEWS.with(|cell| {
            let own = cell.get_or_init(|| ThreadTargetHeaps {
                rtvs: self.thread_heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGET_SLOTS),
                dsvs: self.thread_heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
            });
            // SAFETY: reads where a live heap begins.
            let targets = unsafe { own.rtvs.GetCPUDescriptorHandleForHeapStart() };
            // SAFETY: as above.
            let depth = unsafe { own.dsvs.GetCPUDescriptorHandleForHeapStart() };
            (targets, depth)
        })
    }

    /// A render target view of `target` with `desc` in this thread's slot
    /// `slot` (below [`TARGET_SLOTS`]). It holds until it is recorded or
    /// this thread makes another view in that slot ([`ThreadTargetHeaps`]).
    ///
    /// A view of a mip or slice the host texture lacks becomes a typed null
    /// view (`descriptor::host::in_texture` reads a render target view's
    /// description laid out as an unordered access view's): the host would
    /// draw into memory outside the texture.
    pub(crate) fn rtv(
        &self,
        slot: u32,
        target: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(
            slot < TARGET_SLOTS,
            "render target slot {slot} is past the thread's slots"
        );
        // A list never binds more targets than there are slots.
        let place = slot % TARGET_SLOTS;
        let outside = |texture, view: &D3D12_RENDER_TARGET_VIEW_DESC| {
            let words = crate::descriptor::host::view_words(view);
            !crate::descriptor::host::in_texture(texture, &words, 2, true)
        };
        let target = match (target, desc) {
            (Some(texture), Some(view)) if outside(texture, view) => None,
            _ => target,
        };
        let mut at = self.target_views().0;
        at.ptr += (place * self.rtv_size) as usize;
        // SAFETY: a slot of this thread's heap, and a live resource or a
        // description for a typed null view.
        unsafe {
            self.device
                .CreateRenderTargetView(target, desc.map(std::ptr::from_ref), at)
        };
        at
    }

    /// A depth view of `depth` with `desc` in this thread's only depth
    /// slot, good until it is recorded or the thread makes its next depth
    /// view (see [`ThreadTargetHeaps`]).
    pub(crate) fn dsv(
        &self,
        depth: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let at = self.target_views().1;
        // SAFETY: this thread's depth slot, and a live resource.
        unsafe {
            self.device
                .CreateDepthStencilView(depth, desc.map(std::ptr::from_ref), at)
        };
        at
    }
}
