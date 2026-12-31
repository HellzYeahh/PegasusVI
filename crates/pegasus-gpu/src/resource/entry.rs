//! The title's resource objects: the device methods that create them
//! (committed, at an address, placed in a heap), what is done when one is
//! freed, and the methods the title calls on one.

use std::sync::Arc;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::Ordering::Relaxed;

use crate::formatviews::{self, Metric};
use crate::mips::{self, HandleObject};
use crate::poolheap;

use super::*;

/// The heap properties of a default heap on one node: what an object at
/// an address, which names no heap, answers.
const DEFAULT_HEAP: HeapProperties = HeapProperties {
    kind: 1,
    cpu_pages: 0,
    pool: 0,
    creation_nodes: 1,
    visible_nodes: 1,
};

/// What the title asked a resource object to be, from a creation method's
/// arguments.
struct Asked<'a> {
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// The layout it starts in (a `D3D12_BARRIER_LAYOUT`).
    layout: u32,
    /// The clear value (5 words) or null.
    clear: *const c_void,
    /// The title's castable formats.
    casts: &'a [u32],
}

impl Asked<'_> {
    /// The object, in no table yet and not handed out.
    fn object(self) -> Box<Resource> {
        let host = HostSide::waiting(self.layout, self.clear, self.casts);
        let fresh = Resource {
            object: Object::new(&RESOURCE_FUNCTIONS),
            desc: self.desc,
            heap: self.heap,
            heap_flags: self.heap_flags,
            backing: self.backing,
            host,
            gpu_only_taken: false,
            native_texture: std::sync::Mutex::new(crate::native_book::NativeHandle::INVALID),
        };
        Box::new(fresh)
    }

    /// The object, entered in the tables that find it and handed to the
    /// title through `out` as interface `iid`. A texture's host copy waits
    /// for its first use ([`HostSide`]).
    fn hand_out(self, iid: *const Iid, out: *mut This) -> HRESULT {
        let mut made = self.object();
        if made.is_texture() {
            // Only publish a successfully transferred object. A probe or failed
            // IID must never replace a live target, even momentarily.
            if out.is_null() {
                return object::hand_out(RESOURCE, made, iid, &RESOURCE_IIDS, out);
            }
            let mut this = std::ptr::null();
            let hr = object::hand_out(RESOURCE, made, iid, &RESOURCE_IIDS, &mut this);
            if hr == S_OK {
                enter_texture(resource(this));
            }
            // SAFETY: Non-null caller-provided output. Failure clears it too.
            unsafe { out.write(this) };
            hr
        } else {
            enter_buffer(&made);
            // A buffer at a piece's address (`crate::pieces`) is no title
            // buffer: binds there are the piece's buffer's.
            let start = made.data() as u64;
            if !crate::pieces::holds(start, made.desc.width) {
                // Standard D3D12 committed `DEFAULT`-heap UAV scratch buffers (>= 1 MiB,
                // e.g. native Xbox FidelityFX upscaler scratch) are strictly GPU-private
                // and never CPU-mapped; mark them GPU-owned so `shadow` keeps them in VRAM
                // without 20 MiB/frame synchronous readback mirrors.
                const D3D12_HEAP_TYPE_DEFAULT_VAL: u32 = 1;
                const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS_VAL: u32 = 0x4;
                const GPU_ONLY_COMMITTED_UAV_MIN: u64 = 1024 * 1024;
                if matches!(made.backing, Backing::Committed(_))
                    && made.heap.kind == D3D12_HEAP_TYPE_DEFAULT_VAL
                    && (made.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS_VAL) != 0
                    && made.desc.width >= GPU_ONLY_COMMITTED_UAV_MIN
                    && crate::regions::take(start as usize, made.desc.width as usize)
                {
                    made.gpu_only_taken = true;
                }
                crate::shadow::register(made.key(), start, made.desc.width);
            }
            object::hand_out(RESOURCE, made, iid, &RESOURCE_IIDS, out)
        }
    }
}

impl Drop for Resource {
    fn drop(&mut self) {
        let key = self.key();
        if self.is_texture() {
            // The live table must already be drained before exclusive Drop.
            debug_assert!(with_live_texture(key, || ()).is_none());
            let handle = *self
                .native_texture
                .get_mut()
                .unwrap_or_else(|e| e.into_inner());
            crate::native_book::release_title_texture(handle);
        }
        let side = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if side
            .as_ref()
            .is_some_and(|binding| Arc::strong_count(&binding.get(false).0) > 1)
        {
            // Freeing such a copy while lists that had not run yet used it
            // was a GPU page fault before lists held their textures. A staged
            // view not released yet holds it as well (`Kept::texture` in
            // `crate::descriptor::stage`).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let times = OUTLIVED.fetch_add(1, Relaxed) + 1;
            if times.is_power_of_two() {
                tracing::debug!(
                    n = times,
                    desc = ?self.desc,
                    "the title released a texture whose host copy a list not reset yet, or a staged view not \
                     released yet, still holds"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some(mut binding) = side {
            // Detach a partial alias after its ticket has been merged. The
            // original host submit guard still protects work in recording.
            binding.link(crate::native_book::NativeHandle::INVALID);
            crate::host::retire(binding);
        }
        if let Backing::Address(start) = self.backing {
            poolheap::gone(key, start as usize);
        }
        crate::texture::forget(key);
        crate::descriptor::forget(key);
        crate::copyback::buffers::forget(key);
        if !self.is_texture() {
            leave_buffer(key);
            crate::shadow::unregister(key, self.data() as u64);
            if self.gpu_only_taken {
                crate::regions::untake(self.data() as usize);
            }
        }
        // The title let go of an object at a loaded handle for the last
        // time, so the object no longer stands for the handle. (The copy,
        // which is the handle's texture, went into retirement above along
        // with the lists holding it.)
        if let Backing::Handle(loaded) = self.backing {
            mips::object_gone(loaded);
        }
    }
}

/// Device method `CreateCommittedResource`.
pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description or null.
    let asked = unsafe { desc.as_ref() }.copied();
    let layout = crate::barriers::state_layout(state);
    commit(heap, heap_flags, asked, layout, clear, &[], iid, out)
}

/// A committed resource of description `desc` in a heap of properties
/// `heap`, starting in `layout` (a `D3D12_BARRIER_LAYOUT`), castable to
/// the title's `title_casts`: memory of its own.
#[allow(clippy::too_many_arguments)] // the creation methods' own arguments
fn commit(
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: Option<ResourceDesc>,
    layout: u32,
    clear: *const c_void,
    title_casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes heap properties or null.
    let (Some(&heap), Some(desc)) = (unsafe { heap.as_ref() }, desc) else {
        return E_INVALIDARG;
    };
    let Some(sized) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::trace!(
        dimension = desc.dimension,
        size = sized.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(sized, heap.kind) {
        Ok(memory) => memory,
        Err(refusal) => return refusal,
    };
    let backing = Backing::Committed(memory);
    let asked = Asked {
        desc,
        heap,
        heap_flags,
        backing,
        layout,
        clear,
        casts: title_casts,
    };
    match asked.hand_out(iid, out) {
        S_OK => {
            // SAFETY: when the hand-out succeeds, `out` holds the new object.
            let object = unsafe { out.read() };
            evented_from_creation(object, MadeBy::Committed);
            S_OK
        }
        refusal => refusal,
    }
}

/// A `D3D12_RESOURCE_DESC1` the title passes (null: `None`), read where it
/// lies. One of a sampler feedback map, which the layer does not make, is
/// turned away: `out` (if any) is cleared and the answer is `E_NOTIMPL`.
fn desc1_from(
    described: *const ResourceDescV1,
    out: *mut This,
) -> Result<Option<ResourceDescV1>, HRESULT> {
    if described.is_null() {
        return Ok(None);
    }
    // SAFETY: when non-null, the title passes a readable 64-byte
    // `D3D12_RESOURCE_DESC1`, not always 8-byte aligned.
    let read = unsafe { described.read_unaligned() };
    if !read.is_sampler_feedback() {
        return Ok(Some(read));
    }
    tracing::warn!(desc1 = ?read, "sampler feedback resources are not supported");
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    Err(E_NOTIMPL)
}

/// Device method 0x3f8, worked out from the title's calls (its back
/// buffers, title+0x193e1b4, with the heap flag "allow display"): the
/// committed creation of the enhanced-barrier interfaces, taking `(heap,
/// heap flags, desc1, initial layout, clear value, protected session,
/// castable format count, castable formats, iid, out)`. Layouts are not
/// tracked, so the copy starts in the common state. The castable formats
/// are kept for the copy (`crate::formatviews`); the calls seen so far pass
/// none, and any that do are counted, the first logged.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    described: *const ResourceDescV1,
    layout: u32,
    clear: *const c_void,
    _protected: This,
    cast_count: u32,
    cast_formats: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let desc = match desc1_from(described, out) {
        Ok(read) => read.map(ResourceDescV1::as_desc),
        Err(refusal) => return refusal,
    };
    let title_casts: &[u32] = match cast_count {
        0 => &[],
        _ if cast_formats.is_null() => &[],
        // SAFETY: `cast_formats` holds `cast_count` formats.
        count => unsafe { std::slice::from_raw_parts(cast_formats, count as usize) },
    };
    if !title_casts.is_empty() {
        formatviews::add(Metric::TitleLists, 1);
        static NOTED: std::sync::Once = std::sync::Once::new();
        NOTED.call_once(|| {
            tracing::debug!(
                ?desc,
                casts = ?title_casts,
                "format views: a committed resource of the title's came with a castable list (logged the first \
                 time; all counted)"
            );
        });
    }
    commit(heap, heap_flags, desc, layout, clear, title_casts, iid, out)
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual address the
/// title mapped itself, `(address, desc1, initial barrier layout, clear
/// value, iid, out)`, as `CreatePlacedResourceX` with enhanced barriers.
/// GPU addresses are CPU addresses, so the resource is a view of that
/// memory. `D3D12_RESOURCE_DESC1` starts like the plain description;
/// `DXGI_FORMAT_SAMPLER_FEEDBACK_*` descriptions are turned away at every
/// [`ResourceDescV1`] entry point (`E_NOTIMPL` / `u64::MAX`), so
/// `SamplerFeedbackMipRegion` is never dropped from a sampler feedback
/// resource. `device` is null when the layer makes one itself
/// (`texture_at`): such an object is no title object at its address.
pub(crate) extern "system" fn create_at_address(
    device: This,
    address: u64,
    described: *const ResourceDescV1,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let read = match desc1_from(described, out) {
        Ok(Some(read)) => read,
        Ok(None) => return E_INVALIDARG,
        Err(refusal) => return refusal,
    };
    // The words straight from the title's description (its padding read as
    // zeros), before `as_desc` builds one of ours.
    // SAFETY: `described` is non-null; the title passes a readable 64-byte
    // `D3D12_RESOURCE_DESC1`.
    let raw_words = unsafe { desc1_words(described) };
    let desc = read.as_desc();
    if address == 0 {
        return E_INVALIDARG;
    }
    if mips::is_handle(address) {
        return object_at_handle(address, desc, &raw_words, layout, clear, iid, out);
    }
    let by_title = !device.is_null();
    let texture = desc.dimension != BUFFER;
    // The title's texture objects inside the streaming arena are counted
    // (`crate::mips::arena_texture`): there, in a resource's chunk, is where
    // a loaded texture's object would sit at its handle.
    if by_title && texture && crate::pager::in_arena(address as usize, 1) {
        mips::arena_texture(address, false, &raw_words);
    }
    tracing::trace!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    let backing = Backing::Address(address as *mut u8);
    let asked = Asked {
        desc,
        heap: DEFAULT_HEAP,
        heap_flags: 0,
        backing,
        layout,
        clear,
        casts: &[],
    };
    let handed = asked.hand_out(iid, out);
    if handed != S_OK || !by_title {
        return handed;
    }
    if !out.is_null() {
        // SAFETY: when the hand-out succeeds, `out` holds the new object.
        join_alias_pool(unsafe { out.read() } as usize, address, &desc);
    }
    // The title's own texture objects at addresses: placed views of their
    // memory are theirs ([`object_at`]).
    if texture {
        // SAFETY: as above.
        let object = unsafe { out.read() };
        enter_addressed(address, object as usize);
        evented_from_creation(object, MadeBy::Address);
    }
    S_OK
}

/// The title's object `object` at `address`, described by `desc`, is a
/// member of the alias pool if it lies there (`crate::poolheap`): with its
/// host copy's description, a buffer's as `crate::shadow` makes the copy of
/// memory the GPU owns.
fn join_alias_pool(member_object: usize, address: u64, desc: &ResourceDesc) {
    let start = address as usize;
    if desc.dimension == BUFFER {
        let rounded = desc.width.next_multiple_of(KIB_64);
        let end = (address + desc.width) as usize;
        let host_buffer = poolheap::buffer_desc(rounded);
        poolheap::member(member_object, start, end, host_buffer, Box::new([]));
        return;
    }
    let Some(title) = footprint(desc) else {
        return;
    };
    // Format casting is asked first, so the host device and its Agility
    // capabilities (native unordered access to depth) are known before the
    // host description is worked out.
    let casting = formatviews::casting().is_some();
    let host = host_desc(desc);
    // Objects at an address never come with a castable list of the title's.
    let viewable_as = match casting {
        true => formatviews::casts_for(host.format, host.flags, host.sample_count, &[]),
        false => Vec::new(),
    };
    let end = (address + title.size) as usize;
    poolheap::member(
        member_object,
        start,
        end,
        as_host(&host),
        viewable_as.into_boxed_slice(),
    );
}

/// What [`create_at_address`] does when the address is a mip or loaded
/// handle of `crate::mips` rather than memory.
///
/// At a mip handle: the title's `tex_create_d3d_resource` wants an object
/// for a texture whose class always stays in place. No mip texture has a
/// resource object, and the title's code checks for that, so the answer is
/// success without one.
///
/// At a loaded handle: an object whose copy is the handle's own texture, so
/// the title's lists treat it like any object (copies, barriers, the states
/// its uses need). It has no memory, so nothing reads or uploads it
/// ([`texture_memory`] gives none; it counts as written by the host, so no
/// sweep picks it up), and its GPU address is the handle. The handle's
/// texture is the layer's own ([`HostTexture::resting_state`]): the title's
/// barriers on the object never reach it, and it is in its resting state
/// whenever a list that uses it runs (its upload's drain goes before every
/// list of the first submission that could use it; `crate::mips` counts a
/// layout that writes).
fn object_at_handle(
    handle: u64,
    desc: ResourceDesc,
    raw_words: &[u32; 14],
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let (loaded_texture, resting) = match mips::object_asked(handle, raw_words, layout) {
        HandleObject::Object(t, r) => (t, r),
        HandleObject::Declined => return E_OUTOFMEMORY,
        HandleObject::NoObject => {
            if !out.is_null() {
                // SAFETY: the title's out pointer, checked non-null.
                unsafe { out.write(std::ptr::null()) };
            }
            return S_OK;
        }
    };
    // The object starts in the common layout; its host copy is there now.
    let backing = Backing::Handle(handle);
    let asked = Asked {
        desc,
        heap: DEFAULT_HEAP,
        heap_flags: 0,
        backing,
        layout: 0,
        clear,
        casts: &[],
    };
    let mut object = asked.object();
    let copy = Arc::new(HostTexture::at_handle(loaded_texture, resting));
    *object
        .host
        .made
        .get_mut()
        .unwrap_or_else(|e| e.into_inner()) = Some(crate::native_book::book::Binding::new(
        crate::native_book::book::Kind::Texture,
        0,
        (copy, None),
        crate::native_book::NativeHandle::INVALID,
    ));
    object.host.mark_host_written();
    // If the hand-out fails, dropping the object here makes it let go of the
    // handle again.
    object::hand_out(RESOURCE, object, iid, &RESOURCE_IIDS, out)
}

/// Device method `CreatePlacedResource`: a resource at `offset` in one of
/// our heaps, which it holds a reference to.
pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description or null.
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let held = unsafe { &*heap.cast::<Heap>() };
    let room = held.desc.size;
    let fits = footprint(&desc).is_some_and(|need| {
        offset.is_multiple_of(need.alignment)
            && offset.checked_add(need.size).is_some_and(|end| end <= room)
    });
    if !fits {
        tracing::warn!(?desc, offset, heap = room, "placed resource does not fit");
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let asked = Asked {
        desc,
        heap: held.desc.properties,
        heap_flags: held.desc.flags,
        backing: Backing::Placed { heap, offset },
        layout: crate::barriers::state_layout(state),
        clear,
        casts: &[],
    };
    match asked.hand_out(iid, out) {
        S_OK => {
            // SAFETY: when the hand-out succeeds, `out` holds the new object.
            let object = unsafe { out.read() };
            evented_from_creation(object, MadeBy::Heap);
            S_OK
        }
        refusal => refusal,
    }
}

/// `QueryInterface`.
pub(super) extern "system" fn resource_query(
    this: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let known = object::is(iid, &RESOURCE_IIDS);
    object::answer(RESOURCE, iid, known.then_some(this), out)
}

/// `Release`.
pub(super) extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed_held::<Resource, _>(this, || {
        // Called only after the final decrement, while the allocation is
        // still raw. Unpublish under shared access and drain existing readers
        // before release_boxed_held reconstructs the exclusive Box<Resource>.
        let r = resource(this);
        if r.is_texture() {
            leave(r);
        }
    })
}

/// `Map`. Memory is always mapped (subresources are not told apart yet); a
/// null `mapped` only asks for residency.
pub(super) extern "system" fn map(
    object: This,
    _sub: u32,
    read: *const c_void,
    mapped: *mut *mut u8,
) -> HRESULT {
    let r = resource(object);
    // An object at a loaded handle has no memory. The handle is handed back
    // anyway, so the title's use of it faults at the instruction that reads
    // it; the map is logged here the first time, and counted.
    if let Backing::Handle(loaded) = r.backing {
        mips::object_mapped(loaded);
        if !mapped.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { mapped.write(loaded as *mut u8) };
        }
        return S_OK;
    }
    if mapped.is_null() {
        return S_OK;
    }
    let start = r.data();
    // For a buffer at a piece's address (`crate::pieces`), the system-memory
    // copy of the piece is what the title gets.
    let given = if !r.is_texture() && crate::pieces::holds(start as u64, 1) {
        crate::pieces::readable(
            start as u64,
            r.desc.width,
            crate::pieces::PieceReader::ObjectMap,
        ) as *mut u8
    } else {
        start
    };
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { mapped.write(given) };
    if r.is_texture() {
        // Mapping a texture opens a lock; its Unmap is the event
        // (`crate::texevents`).
        crate::texevents::object_mapped(object);
        // A texture the GPU writes, locked to read, gets its readback buffer
        // instead (`crate::copyback::map_target`).
        if let Some(readback) = crate::copyback::map_target(object, read, mapped) {
            // SAFETY: as above.
            unsafe { mapped.write(readback) };
        }
    }
    S_OK
}

/// `Unmap`. A texture's Unmap after a lock that may have written it is the
/// title's statement that its memory holds new contents
/// (`crate::texevents`); the written range is not used (the title passes
/// none for textures).
pub(super) extern "system" fn unmap(object: This, _sub: u32, _written: *const c_void) {
    let r = resource(object);
    if r.is_texture() && !matches!(r.backing, Backing::Handle(_)) {
        crate::texevents::object_unmapped(object);
    }
}

/// `GetDesc`.
pub(super) extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    // SAFETY: the title passes room for a description, or null.
    if let Some(room) = unsafe { out.as_mut() } {
        *room = resource(this).desc;
    }
}

/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    const DEFAULT: u32 = 1;
    const UPLOAD: u32 = 2;
    const READBACK: u32 = 3;
    let cpu_pages = match kind {
        DEFAULT => NOT_AVAILABLE,
        UPLOAD | READBACK => WRITE_BACK,
        _ => 0,
    };
    let on = nodes.max(1);
    let answer = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages != 0 { L0 } else { 0 },
        creation_nodes: on,
        visible_nodes: on,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(room) = unsafe { out.as_mut() } {
        *room = answer;
    }
    out
}

/// `GetGPUVirtualAddress`: where its bytes are. (An object at a loaded
/// handle answers with the handle: no title code left standing asks a
/// loaded texture's object for it, and one not found faults on the value.)
pub(super) extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    {
        let past_40_bits = at >> 40 != 0;
        if past_40_bits && !matches!(r.backing, Backing::Handle(_)) {
            static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
            let backing = match r.backing {
                Backing::Committed(ref own) => {
                    format!("committed, attributes {:?}", own.attributes())
                }
                Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
                Backing::Address(_) => String::from("at a title address"),
                Backing::Handle(_) => String::from("at a loaded handle"),
            };
            ONCE[usize::from(!r.is_texture())].call_once(|| {
                tracing::warn!(
                    address = format_args!("{at:#x}"),
                    backing,
                    desc = ?r.desc,
                    "a GPU address above 40 bits"
                )
            });
        }
    }
    at
}

/// `GetHeapProperties`: the heap's properties and flags it was made in.
pub(super) extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    let (properties, flags) = unsafe { (properties.as_mut(), flags.as_mut()) };
    if let Some(room) = properties {
        *room = r.heap;
    }
    if let Some(room) = flags {
        *room = r.heap_flags;
    }
    S_OK
}
