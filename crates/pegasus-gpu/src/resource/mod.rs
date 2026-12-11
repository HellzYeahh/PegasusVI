//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
//!
//! The pieces: what a description means (`layout`), the textures the title
//! places without an object (`placed`), memory and heaps (`memory`), the
//! title's resource objects and their entry points (`entry`), a texture's
//! host side (`hosted`), host copies (`host_copy`), depth textures shaders
//! also write (`depth`), the tables that find textures by address
//! (`by_address`), and the memory line's count (`census`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::object::{self, HEAP, Iid, Object, RESOURCE, Table, This};
use crate::object::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, HRESULT, S_OK};

mod layout;
pub(crate) use layout::*;
mod placed;
pub(crate) use placed::*;
mod memory;
pub use memory::{AllocRoutine, FreeRoutine, use_allocator};
use memory::{Backing, Heap, heap_desc, heap_query, heap_release};
pub(crate) use memory::{Memory, create_heap};
mod by_address;
pub(crate) use by_address::*;
#[cfg(feature = "diagnostics")]
mod census;
#[cfg(feature = "diagnostics")]
pub(crate) use census::*;
mod depth;
pub(crate) use depth::*;
mod entry;
pub(crate) use entry::*;
mod host_copy;
pub(crate) use host_copy::*;
mod hosted;
pub(crate) use hosted::*;

#[cfg(test)]
use memory::resource_attributes;
#[cfg(test)]
mod entry_tests;
#[cfg(test)]
mod layout_pins;
#[cfg(test)]
mod pins;

/// A title resource object: the COM header the title calls through, what
/// it was created with, where its bytes are, and for a texture its host
/// side.
#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    host: HostSide,
}

impl Resource {
    /// Where its bytes are (its GPU address).
    fn data(&self) -> *mut u8 {
        self.backing.bytes()
    }

    /// Whether it is a texture (anything but a buffer).
    fn is_texture(&self) -> bool {
        self.desc.dimension != BUFFER
    }

    /// Its own address, the key the tables know it by.
    fn key(&self) -> usize {
        std::ptr::from_ref(self) as usize
    }
}

/// The resource behind a pointer the title hands back.
fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: only called with resources of ours.
    unsafe { &*this.cast::<Resource>() }
}

/// Whether a pointer the title hands back is one of our resource objects:
/// its method table is the resources' own.
pub(crate) fn is_resource(handed_back: This) -> bool {
    if handed_back.is_null() {
        return false;
    }
    // SAFETY: what the title hands back is null or an object of ours.
    let table = unsafe { (*handed_back).table() };
    std::ptr::eq(table, RESOURCE_FUNCTIONS.0.as_ptr())
}

/// A texture's memory on the console side and its description. `None` for
/// a buffer, and for an object at a loaded handle, which has no memory.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    let r = (!this.is_null()).then(|| resource(this))?;
    let has_memory = r.is_texture() && !matches!(r.backing, Backing::Handle(_));
    has_memory.then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    let r = (!this.is_null()).then(|| resource(this))?;
    (!r.is_texture()).then(|| (r.data(), r.desc.width))
}

/// The heap's methods: IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut slots = object::d3d12_object(object::missing_table::<HEAP, 24>());
    slots[0] = heap_query as *const ();
    slots[2] = heap_release as *const ();
    // Device child at 0x38, the heap's description at 0x40.
    slots[7] = object::parent_device as *const ();
    slots[8] = heap_desc as *const ();
    Table(slots)
};

/// The resource's methods: IUnknown 3, object 4, device child 1, resource
/// 10 (7 as on PC, then 3 console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut slots = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    slots[0] = resource_query as *const ();
    slots[2] = resource_release as *const ();
    // Device child at 0x38; Map, Unmap, GetDesc and the GPU address at 0x40
    // to 0x58; the heap properties at 0x70.
    slots[7] = object::parent_device as *const ();
    slots[8] = map as *const ();
    slots[9] = unmap as *const ();
    slots[10] = resource_desc as *const ();
    slots[11] = gpu_address as *const ();
    slots[14] = heap_properties as *const ();
    Table(slots)
};
