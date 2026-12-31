//! The heap objects the title makes, and the list of shader-visible ones
//! that descriptor writes are looked up in.

use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

use super::{host, increment};
use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

/// Heap types and the flag the title's description gives them.
pub(super) const VIEWS_KIND: u32 = 0;
pub(super) const SAMPLERS: u32 = 1;
pub(super) const SHADER_VISIBLE: u32 = 1;

/// ID3D12DescriptorHeap, then what a pageable answers to.
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb_471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The title's heap description: type, descriptors, flags, node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// What newer titles (this one) pass after the description: memory of
/// their own for the descriptors, an address and its size in bytes, or a
/// null address to have the heap allocate (read from the title's call
/// sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// Where the first descriptor lies: in `memory`, or in the title's own
    /// memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// A shader-visible view or sampler heap gets a host heap with the same
    /// descriptor order when a draw first uses it (decision 0007, step 3);
    /// the slots written before wait in `pending`.
    pub(super) host: OnceLock<Option<host::HostHeap>>,
    pub(super) pending: Mutex<Vec<u32>>,
}

/// The heap object at `this`.
pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: only descriptor heap methods pass their object here.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// Whether the host mirrors this heap: shader-visible views or samplers.
    fn mirrored(desc: &HeapDesc) -> bool {
        desc.flags & SHADER_VISIBLE != 0 && (desc.kind == VIEWS_KIND || desc.kind == SAMPLERS)
    }

    /// The host heap, made at its first use from what the title has written
    /// so far. Made late: a host view heap the size of the title's commits
    /// over 100 MB, which the title's boot needs for its page pool.
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(made) = self.host.get() {
            return made.as_ref();
        }
        if !Self::mirrored(&self.desc) {
            return None;
        }
        let mut waiting = self
            .pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // A recording thread takes the path without the lock as soon as the
        // cell is set: it is set only after the waiting writes are made.
        let made = self.host.get_or_init(|| {
            let step_u32 = increment(self.desc.kind)?;
            let step = u64::from(step_u32);
            let heap_id = self as *const Heap as usize;
            let mirror_heap = host::HostHeap::new(
                self.samplers(),
                self.desc.count,
                heap_id,
                self.start,
                step_u32,
            )?;
            for index in waiting.drain(..) {
                mirror_heap.mirror(index, self.start + step * u64::from(index), false);
            }
            Some(mirror_heap)
        });
        made.as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = increment(self.desc.kind)?;
        (index < self.desc.count).then(|| self.start + u64::from(step) * u64::from(index))
    }

    /// The index of the descriptor at `handle`, if it lies in this heap.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let slot = handle.checked_sub(self.start)? / step;
        u32::try_from(slot)
            .ok()
            .filter(|&slot| slot < self.desc.count)
    }

    /// The handle just past the last descriptor (the start, for a type with
    /// no step, where [`Heap::index`] finds nothing). A handle at or past the
    /// start lies in the heap exactly when it is below this, since for
    /// integers floor((handle - start) / step) < count is the same as
    /// handle - start < step * count: a run of handles from one inside the
    /// heap is tested so with no division.
    pub(crate) fn past_end(&self) -> u64 {
        match increment(self.desc.kind) {
            Some(step) => self.start + u64::from(self.desc.count) * u64::from(step),
            None => self.start,
        }
    }
}

/// A shader-visible view heap of 32 slots at address 0, for tests.
#[cfg(test)]
pub(crate) fn small_view_heap_for_tests() -> Box<Heap> {
    let desc = HeapDesc {
        kind: VIEWS_KIND,
        count: 32,
        flags: SHADER_VISIBLE,
        nodes: 0,
    };
    let heap = Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start: 0,
        memory: Option::default(),
        host: OnceLock::new(),
        pending: Mutex::default(),
    };
    Box::new(heap)
}

/// A shader-visible heap's handles, `[start, end)`, and the heap object.
#[derive(Clone, Copy)]
pub(super) struct HeapSpan {
    start: u64,
    end: u64,
    pub(super) heap: usize,
}

/// The shader-visible heaps, for mirroring the descriptors written into
/// them. Changed when a heap is made or dropped, and read under its lock by
/// [`super::release_dynamic`] over its use of one.
pub(super) static VISIBLE: RwLock<Vec<HeapSpan>> = RwLock::new(Vec::new());

/// [`VISIBLE`] as of its last change, for [`shader_slot`]. Every recording
/// thread asks at every descriptor the title writes, and the count of a
/// lock, even one only read, is a line of memory they would pass between
/// them. Each change publishes a whole new list that is never freed (a
/// reader may still be in an older one): one per heap made or dropped, a
/// few a run. A reader in an older list may find a heap dropped since,
/// where the lock would have made the drop wait for it; only for a
/// descriptor written into a heap the title is releasing, whose callers
/// used the heap past the lock as well.
static PUBLISHED: AtomicPtr<Vec<HeapSpan>> = AtomicPtr::new(std::ptr::null_mut());

/// Changes [`VISIBLE`] by `change` and publishes the result.
fn change_visible(change: impl FnOnce(&mut Vec<HeapSpan>)) {
    let mut spans = VISIBLE
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    change(&mut spans);
    let snapshot: &'static mut Vec<HeapSpan> = Box::leak(Box::new(spans.clone()));
    PUBLISHED.store(snapshot, Ordering::Release);
}

/// Verified host view-heap access for GPU OMM baking (`crate::rt::omm`).
pub(crate) struct OmmViewAccess {
    pub(crate) view_heap: windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap,
    pub(crate) heap_size: u32,
    pub(crate) shift_buf: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) shift_gpu: u64,
    pub(crate) uv_res: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) alpha_res: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) alpha_mips: u32,
}

/// Result of probing `uv_slot` and `alpha_slot` in the active shader-visible view heap.
pub(crate) enum OmmViewProbe {
    Ready(OmmViewAccess),
    LowMip,
    Unavailable,
}

/// Inspects `uv_slot` (self-describing UV VB raw SRV) and `alpha_slot` (Texture2D alpha SRV)
/// inside the title's active shader-visible view heap, mirroring both slots if needed and
/// enforcing `min(width, height) >= 64` + immutable Texture2D SRV invariants.
pub(crate) fn inspect_omm_views(uv_slot: u32, alpha_slot: u32) -> OmmViewProbe {
    use windows::Win32::Graphics::Direct3D12::*;

    let spans = VISIBLE.read().unwrap_or_else(|p| p.into_inner());
    for span in spans.iter() {
        // SAFETY: `VISIBLE` holds only live shader-visible heaps until their Drop removes them.
        let heap = unsafe { &*(span.heap as *const Heap) };
        if heap.desc.kind != VIEWS_KIND || (heap.desc.flags & SHADER_VISIBLE) == 0 {
            continue;
        }
        let Some(Some(host_heap)) = heap.host.get() else {
            continue;
        };
        if uv_slot >= host_heap.count() || alpha_slot >= host_heap.count() {
            continue;
        }
        let (Some(uv_handle), Some(alpha_handle)) = (heap.handle(uv_slot), heap.handle(alpha_slot))
        else {
            continue;
        };
        let Some(alpha_view) = super::view(alpha_handle) else {
            continue;
        };
        // Only immutable 2D Texture SRVs (never UAVs, buffers, arrays, or cubes).
        let alpha_is_tex2d_srv = match &alpha_view {
            super::View::Placed(false, res_desc, view_words) => {
                res_desc[0] == D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32
                    && (view_words[1] == 0
                        || view_words[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32)
            }
            super::View::Shader(_, opt_words) => {
                !alpha_view.views_buffer()
                    && opt_words
                        .is_none_or(|w| w[1] == 0 || w[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32)
            }
            _ => false,
        };
        if !alpha_is_tex2d_srv {
            return OmmViewProbe::Unavailable;
        }
        if !host_heap.keeps(alpha_slot) {
            host_heap.mirror_by(alpha_slot, alpha_handle, host::MirrorCause::Draw);
        }
        let Some(alpha_res) = host_heap.kept_clone(alpha_slot) else {
            return OmmViewProbe::Unavailable;
        };
        // SAFETY: `alpha_res` is a live COM resource.
        let alpha_desc = unsafe { alpha_res.GetDesc() };
        const MUTABLE_OR_DENY: i32 = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0
            | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
            | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0
            | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0;
        if alpha_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || alpha_desc.DepthOrArraySize != 1
            || alpha_desc.SampleDesc.Count != 1
            || (alpha_desc.Flags.0 & MUTABLE_OR_DENY) != 0
        {
            return OmmViewProbe::Unavailable;
        }
        let width = alpha_desc.Width as u32;
        let height = alpha_desc.Height;
        if width < 64 || height < 64 {
            return OmmViewProbe::LowMip;
        }

        let Some(uv_view) = super::view(uv_handle) else {
            return OmmViewProbe::Unavailable;
        };
        let uv_is_buf_srv = match &uv_view {
            super::View::Placed(false, res_desc, _) => {
                res_desc[0] == D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32
            }
            super::View::Shader(..) => uv_view.views_buffer(),
            _ => false,
        };
        if !uv_is_buf_srv {
            return OmmViewProbe::Unavailable;
        }
        host_heap.mirror_by(uv_slot, uv_handle, host::MirrorCause::Draw);
        let Some(uv_res) = host_heap.kept_clone(uv_slot) else {
            return OmmViewProbe::Unavailable;
        };
        let (Some(shift_buf), Some(shift_gpu)) = (
            host_heap.shift_table_buffer().cloned(),
            host_heap.shift_table_address(),
        ) else {
            return OmmViewProbe::Unavailable;
        };

        return OmmViewProbe::Ready(OmmViewAccess {
            view_heap: host_heap.heap.clone(),
            heap_size: host_heap.heap_capacity(),
            shift_buf,
            shift_gpu,
            uv_res,
            alpha_res,
            alpha_mips: u32::from(alpha_desc.MipLevels).max(1),
        });
    }
    OmmViewProbe::Unavailable
}

/// Finds the shader-visible heap containing `handle` and the descriptor's
/// index within it.
pub(super) fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    // SAFETY: the pointer is null or a list that was published and is
    // never freed.
    let spans = unsafe { PUBLISHED.load(Ordering::Acquire).as_ref() }?;
    let hit = spans
        .iter()
        .find(|span| span.start <= handle && handle < span.end)?;
    // SAFETY: a heap stays listed until it is dropped, and the title writes
    // no descriptor into a heap it is releasing ([`PUBLISHED`]).
    let heap = unsafe { &*(hit.heap as *const Heap) };
    let index = heap.index(handle)?;
    Some((heap, index))
}

impl Drop for Heap {
    fn drop(&mut self) {
        let this = self as *const Heap as usize;
        change_visible(|spans| spans.retain(|span| span.heap != this));
        // The draw's and the memory's caches are keyed by the host heap's
        // address, which a later heap may get: they let go of it before
        // this heap's fields go.
        if let Some(Some(mirror_heap)) = self.host.get() {
            crate::native_desc::unregister_heap(this);
            crate::draw::forget_heap(mirror_heap);
            crate::memory::forget_heap(mirror_heap);
        }
    }
}

/// Device method: a descriptor heap.
pub(crate) extern "system" fn create_heap(
    _device: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description; null is turned away.
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(step) = increment(desc.kind) else {
        return E_INVALIDARG;
    };
    let size = u64::from(step) * u64::from(desc.count.max(1));
    // SAFETY: read as a hint only: a title that passes the plain
    // description has its own stack or data there.
    let after = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: memory of the title's is told by a size that matches the
    // count, since the plain and the extended description share the method
    // and the interface version; find the flag that tells them apart if a
    // title trips over this.
    let own_memory = after.address != 0 && after.size == size;
    tracing::debug!(?desc, placed = own_memory, "descriptor heap: created");
    let (start, memory) = if own_memory {
        (after.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(zeroed) => (zeroed.address(), Some(zeroed)),
            Err(hr) => return hr,
        }
    };
    let made = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        host: OnceLock::new(),
        pending: Mutex::default(),
    });
    if Heap::mirrored(&desc) {
        let heap = &*made as *const Heap as usize;
        change_visible(|spans| {
            spans.push(HeapSpan {
                start,
                end: start + size,
                heap,
            })
        });
    }
    object::hand_out(DESCRIPTOR_HEAP, made, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}

extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if out.is_null() {
        return;
    }
    // SAFETY: not null; the title passes room for a description.
    unsafe { out.write(heap(this).desc) };
}

/// The heap's first handle, for the CPU and the GPU alike.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut methods = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    methods[0] = query as *const ();
    methods[2] = release as *const ();
    methods[7] = object::parent_device as *const ();
    methods[8] = desc as *const ();
    // CPU start, then GPU start.
    methods[9] = start as *const ();
    methods[10] = start as *const ();
    Table(methods)
};
