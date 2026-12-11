//! The memory behind resources: zeroed host memory standing in for GPU
//! memory (from the title's allocator when the runtime names one), the
//! heaps the title makes through the device, and what backs each resource.

use std::alloc::Layout;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::OnceLock;

use super::{AllocationInfo, HEAP_IIDS, HeapDesc, KIB_64};
use crate::object::{self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, This};

/// The title's allocator: bytes and allocation attributes in, memory out.
pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
/// Its matching free: the memory and the attributes it was asked with.
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The title's general allocator and its free, once the runtime names them
/// (before the device exists).
static TITLE_ALLOCATOR: OnceLock<(AllocRoutine, FreeRoutine)> = OnceLock::new();

/// Committed resources take their memory from the title's general allocator,
/// as on the console, where titles hook it to place graphics memory
/// themselves (the title places its back buffers in a block of its own and
/// checks that they fill it).
pub fn use_allocator(give: AllocRoutine, take_back: FreeRoutine) {
    // Named once; a second naming is the same pair.
    let _ = TITLE_ALLOCATOR.set((give, take_back));
}

/// The allocation attributes asked of the title's allocator for a
/// resource's memory: the graphics allocator's id (128 in bits 16 up), the
/// page size in bits 14-15 (2 MiB pages from 2 MiB up, else 64 KiB), the
/// alignment's log2 in bits 24-28 and the memory type in bits 29-32
/// (write-combined for GPU-only heaps, cacheable for CPU-visible ones). The
/// console runtime's own choice of page size and memory type is not known;
/// this is the plausible one.
pub(super) fn resource_attributes(info: AllocationInfo, heap_type: u32) -> u64 {
    let page_size: u64 = 1 + u64::from(info.size >= 0x20_0000);
    let memory_type: u64 = if heap_type == 1 { 1 } else { 3 };
    let align_log2 = u64::from(info.alignment.max(1).trailing_zeros());
    (128 << 16) | (page_size << 14) | (align_log2 << 24) | (memory_type << 29)
}

/// Where a block came from, which is where it goes back.
enum Origin {
    /// Our own allocator, with this layout.
    Ours(Layout),
    /// The title's allocator, asked with these attributes.
    Title(u64),
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    start: NonNull<u8>,
    origin: Origin,
}

impl Memory {
    /// The memory of a committed resource: from the title's allocator if the
    /// runtime named one, else ours; zeroed either way.
    pub(super) fn for_resource(info: AllocationInfo, heap_type: u32) -> Result<Memory, HRESULT> {
        let Some(&(give, _)) = TITLE_ALLOCATOR.get() else {
            return Memory::ours(info);
        };
        let shape = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_type);
        let start =
            NonNull::new(give(shape.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator gave `shape.size()` bytes at `start`.
        unsafe { std::ptr::write_bytes(start.as_ptr(), 0, shape.size()) };
        Ok(Memory {
            start,
            origin: Origin::Title(attributes),
        })
    }

    /// `size` zeroed bytes at a multiple of `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::ours(AllocationInfo { size, alignment })
    }

    /// Where the bytes start, as a number.
    pub(crate) fn address(&self) -> u64 {
        self.start.as_ptr() as u64
    }

    /// Where the bytes start.
    pub(super) fn start(&self) -> *mut u8 {
        self.start.as_ptr()
    }

    /// Diagnostics: the attributes the title's allocator was asked with,
    /// for memory from there.
    #[cfg(feature = "diagnostics")]
    pub(super) fn attributes(&self) -> Option<u64> {
        match self.origin {
            Origin::Title(attributes) => Some(attributes),
            Origin::Ours(_) => None,
        }
    }

    /// Zeroed memory from our own allocator; none for a size of 0 or an
    /// alignment that is not a power of two.
    fn ours(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let (Ok(bytes), Ok(align)) = (usize::try_from(info.size), usize::try_from(info.alignment))
        else {
            return Err(E_INVALIDARG);
        };
        let shape = match Layout::from_size_align(bytes, align) {
            Ok(shape) if bytes > 0 => shape,
            _ => return Err(E_INVALIDARG),
        };
        // SAFETY: a layout of more than 0 bytes.
        let start =
            NonNull::new(unsafe { std::alloc::alloc_zeroed(shape) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are said: the memory line counts our own allocations
        // by size, and these are the title's memory given out of ours (a heap
        // it made through the device, or a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::debug!(mb = info.size >> 20, at = ?start, "memory for the title out of our own allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            start,
            origin: Origin::Ours(shape),
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (&self.origin, TITLE_ALLOCATOR.get()) {
            (Origin::Title(attributes), Some(&(_, take_back))) => {
                take_back(self.start.as_ptr().cast(), *attributes)
            }
            (Origin::Ours(shape), _) => {
                // SAFETY: allocated by `ours` with this layout.
                unsafe { std::alloc::dealloc(self.start.as_ptr(), *shape) };
            }
            // The title's memory with no allocator to give it back to cannot
            // happen: the allocator is named once and stays.
            (Origin::Title(_), None) => {}
        }
    }
}

/// A heap the title made through the device: the COM object, then what it
/// asked for and the memory that holds it.
#[repr(C)]
pub(super) struct Heap {
    object: Object,
    pub(super) desc: HeapDesc,
    pub(super) memory: Memory,
}

/// Device method `CreateHeap`.
pub(crate) extern "system" fn create_heap(
    _device: This,
    asked: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description or null.
    let Some(&wanted) = (unsafe { asked.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = wanted.size,
        kind = wanted.properties.kind,
        flags = format_args!("{:#x}", wanted.flags),
        "heaps: the title makes a heap"
    );
    if wanted.alignment != 0 && !wanted.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let held = Memory::ours(AllocationInfo {
        size: wanted.size,
        alignment: wanted.alignment.max(KIB_64),
    });
    let Ok(held) = held else {
        return held.err().unwrap_or(E_INVALIDARG);
    };
    let made = Box::new(Heap {
        object: Object::new(&super::HEAP_FUNCTIONS),
        desc: wanted,
        memory: held,
    });
    object::hand_out(HEAP, made, iid, &HEAP_IIDS, out)
}

pub(super) extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(HEAP, iid, found, out)
}

pub(super) extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}

pub(super) extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    // SAFETY: null, or room for a description; `this` is one of our heaps.
    if let Some(slot) = unsafe { out.as_mut() } {
        *slot = unsafe { &*this.cast::<Heap>() }.desc;
    }
}

/// The memory a resource lives in.
pub(super) enum Backing {
    /// Memory of its own.
    Committed(Memory),
    /// A range of a heap it holds a reference to.
    Placed { heap: This, offset: u64 },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
    /// None: an object at a loaded handle (`crate::mips`), whose texture is
    /// the handle's (`create_at_address`); the handle stands where an
    /// address would.
    Handle(LoadedHandle),
}

/// The value of a loaded texture's handle.
pub(super) type LoadedHandle = u64;

impl Backing {
    /// Where the resource's bytes are; for an object at a loaded handle, the
    /// handle (what its GPU address answers).
    pub(super) fn bytes(&self) -> *mut u8 {
        match *self {
            Backing::Committed(ref own) => own.start(),
            // SAFETY: placing checked the range lies inside the heap, and the
            // reference held keeps the heap alive.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>()).memory.start().add(offset as usize)
            },
            Backing::Address(at) => at,
            Backing::Handle(loaded) => loaded as *mut u8,
        }
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        // A placed resource gives back its reference to the heap.
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}
