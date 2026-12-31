//! Console D3D12.X heaps, committed/placed resources, layout decoding, and
//! host GPU backing coordination.
//!
//! Title resource GPU addresses coincide with host CPU virtual addresses as on
//! unified console memory; texture objects also maintain a host D3D12 image
//! (and optional UAV twin for unordered-access depth textures), while buffer
//! objects mirror into VRAM lazily via `shadow` and `cardmem`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK,
    Table, This,
};

mod by_address;
#[cfg(feature = "diagnostics")]
mod census;
mod depth;
mod entry;
mod host_copy;
mod hosted;
mod layout;
mod memory;
mod placed;

pub use by_address::{
    DirectTextureInfo, HostTextureHandle, direct_handle_stats, lookup_direct_texture_by_owner,
    register_direct_placed_resource, register_direct_texture_owner, resolve_direct_texture,
};
pub use memory::{AllocRoutine, FreeRoutine, use_allocator};

pub(crate) use by_address::*;
#[cfg(feature = "diagnostics")]
pub(crate) use census::*;
pub(crate) use depth::*;
pub(crate) use entry::*;
pub(crate) use host_copy::*;
pub(crate) use hosted::*;
pub(crate) use layout::*;
pub(crate) use memory::{Memory, create_heap};
pub(crate) use placed::*;

#[cfg(test)]
use memory::resource_attributes;
use memory::{Backing, Heap, heap_desc, heap_query, heap_release};

#[cfg(test)]
mod entry_tests;
#[cfg(test)]
mod layout_pins;
#[cfg(test)]
mod pins;

/// Title-visible `ID3D12Resource` COM object.
///
/// The `#[repr(C)]` layout guarantees `object` sits at byte offset `0` so COM
/// slot invocations resolve the vtable directly; all subsequent fields hold
/// internal emulation metadata, console backing storage, and host GPU handles.
#[repr(C)]
struct Resource {
    object: Object,
    backing: Backing,
    host: HostSide,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    /// True when this committed GPU-only `DEFAULT` UAV buffer was registered with
    /// `crate::regions::take` so host shadow copies stay strictly in VRAM with zero
    /// per-frame GPU->CPU readback mirrors (e.g. native FidelityFX scratch buffers).
    gpu_only_taken: bool,
    /// One claim per emulated texture, even when both creation seams observe it.
    /// Only the generation tag is stored here, never a COM reference.
    native_texture: std::sync::Mutex<crate::native_book::NativeHandle>,
}

impl Resource {
    /// Returns the CPU/GPU base address of this resource's console bytes.
    #[inline]
    fn data(&self) -> *mut u8 {
        self.backing.bytes()
    }

    /// Returns `true` for 1D/2D/3D textures and `false` for linear buffers.
    #[inline]
    fn is_texture(&self) -> bool {
        self.desc.dimension != BUFFER
    }

    /// Stable object address key used by lookup registries.
    #[inline]
    fn key(&self) -> usize {
        std::ptr::from_ref(self) as usize
    }
}

/// Casts an emulated resource COM pointer back to its owning [`Resource`].
#[inline]
fn resource<'a>(ptr: This) -> &'a Resource {
    // SAFETY: Internal callers pass only pointers validated as emulated `Resource` objects.
    unsafe { &*ptr.cast::<Resource>() }
}

/// Checks whether a COM pointer supplied by the title is one of our emulated
/// `ID3D12Resource` instances by comparing its vtable address.
pub(crate) fn is_resource(candidate: This) -> bool {
    if candidate.is_null() {
        return false;
    }
    // SAFETY: Non-null COM pointers handed back by title code expose an `Object` header.
    let vtbl = unsafe { (*candidate).table() };
    std::ptr::eq(vtbl, RESOURCE_FUNCTIONS.0.as_ptr())
}

/// Returns a texture's console-memory byte pointer and description.
/// Yields `None` for null pointers, linear buffers, or handle-backed mip arenas.
pub(crate) fn texture_memory(ptr: This) -> Option<(*const u8, ResourceDesc)> {
    if ptr.is_null() {
        return None;
    }
    let res = resource(ptr);
    if !res.is_texture() || matches!(res.backing, Backing::Handle(_)) {
        return None;
    }
    Some((res.data().cast_const(), res.desc))
}

/// Look up the key before reading even the object header. Keep the live read
/// guard through claim publication. Final Release removes the key and drains
/// this guard before it can take exclusive ownership of the resource.
pub(crate) fn with_title_texture<R>(
    ptr: This,
    visit: impl FnOnce((u64, u64, u32), &mut crate::native_book::NativeHandle) -> R,
) -> Option<R> {
    with_live_texture(ptr as usize, || {
        let res = resource(ptr);
        if matches!(res.backing, Backing::Handle(_)) {
            return None;
        }
        let bytes = footprint(&res.desc)?.size;
        if bytes == 0 {
            return None;
        }
        // Same lock order as first use: the side, then the generation tag.
        // A copy made before the title seam is linked here without remaking it.
        let mut side = res.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let mut handle = res.native_texture.lock().unwrap_or_else(|e| e.into_inner());
        let result = visit((res.data() as u64, bytes, res.desc.flags), &mut handle);
        if let Some(binding) = side.as_mut() {
            binding.link(*handle);
        }
        Some(result)
    })?
}

/// Returns a linear buffer's mutable console-memory slice base and byte length.
/// Yields `None` for null pointers or textures.
pub(crate) fn buffer_bytes(ptr: This) -> Option<(*mut u8, u64)> {
    if ptr.is_null() {
        return None;
    }
    let res = resource(ptr);
    if res.is_texture() {
        return None;
    }
    Some((res.data(), res.desc.width))
}

const fn build_heap_vtable() -> Table<24> {
    let mut entries = object::d3d12_object(object::missing_table::<HEAP, 24>());
    entries[0] = heap_query as *const ();
    entries[2] = heap_release as *const ();
    entries[7] = object::parent_device as *const (); // ID3D12DeviceChild::GetDevice (0x38)
    entries[8] = heap_desc as *const (); // ID3D12Heap::GetDesc (0x40)
    Table(entries)
}

const fn build_resource_vtable() -> Table<32> {
    let mut entries = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    entries[0] = resource_query as *const ();
    entries[2] = resource_release as *const ();
    entries[7] = object::parent_device as *const (); // ID3D12DeviceChild::GetDevice (0x38)
    entries[8] = map as *const (); // ID3D12Resource::Map (0x40)
    entries[9] = unmap as *const (); // ID3D12Resource::Unmap (0x48)
    entries[10] = resource_desc as *const (); // ID3D12Resource::GetDesc (0x50)
    entries[11] = gpu_address as *const (); // ID3D12Resource::GetGPUVirtualAddress (0x58)
    entries[14] = heap_properties as *const (); // ID3D12Resource::GetHeapProperties (0x70)
    Table(entries)
}

/// `ID3D12Heap` COM vtable (IUnknown 3, Object 4, DeviceChild 1, Heap 1).
static HEAP_FUNCTIONS: Table<24> = build_heap_vtable();

/// `ID3D12Resource` COM vtable (IUnknown 3, Object 4, DeviceChild 1, Resource PC+console slots).
static RESOURCE_FUNCTIONS: Table<32> = build_resource_vtable();
