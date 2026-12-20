//! Shared COM object header, vtable construction, atomic reference counting,
//! and auxiliary per-object storage (private data blobs and UTF-16 debug names)
//! for emulated D3D12.X interfaces.
//!
//! Every emulated D3D12.X interface places [`Object`] at byte offset `0` in a
//! `#[repr(C)]` container (`vtable`, `device_flags`, `refs` — 16 bytes total) so
//! title machine code can call COM slots directly. Debug names and `ID3D12Object`
//! private data payloads live in an address-keyed side table ([`AuxRegistry`])
//! fronted by an atomic occupancy counter so objects without metadata incur zero
//! lock traffic on `Release` or `GetPrivateData`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

/// Win32 / COM signed 32-bit status code.
pub type HRESULT = i32;

/// 16-byte COM interface identifier in native little-endian GUID layout.
pub type Iid = [u8; 16];

/// Helper to widen standard hexadecimal HRESULT bit patterns cleanly.
const fn hr(bits: u32) -> HRESULT {
    bits as HRESULT
}

pub const S_OK: HRESULT = hr(0x0000_0000);
pub(crate) const S_FALSE: HRESULT = hr(0x0000_0001);

// Standard Win32 / COM failure codes.
pub(crate) const E_NOTIMPL: HRESULT = hr(0x8000_4001);
pub(crate) const E_NOINTERFACE: HRESULT = hr(0x8000_4002);
pub(crate) const E_POINTER: HRESULT = hr(0x8000_4003);
pub(crate) const E_OUTOFMEMORY: HRESULT = hr(0x8007_000E);
pub(crate) const E_INVALIDARG: HRESULT = hr(0x8007_0057);

// DXGI private-data status codes.
pub(crate) const NOT_FOUND: HRESULT = hr(0x887A_0002);
pub(crate) const MORE_DATA: HRESULT = hr(0x887A_0003);

/// Packs Win32 `(Data1, Data2, Data3, Data4)` fields into a 16-byte [`Iid`].
pub const fn guid(d1: u32, d2: u16, d3: u16, d4: [u8; 8]) -> Iid {
    let [b0, b1, b2, b3] = d1.to_le_bytes();
    let [b4, b5] = d2.to_le_bytes();
    let [b6, b7] = d3.to_le_bytes();
    [
        b0, b1, b2, b3, b4, b5, b6, b7, d4[0], d4[1], d4[2], d4[3], d4[4], d4[5], d4[6], d4[7],
    ]
}

/// Renders an [`Iid`] in lowercase canonical `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` form.
pub fn guid_text(raw: &Iid) -> String {
    let head = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let mid_a = u16::from_le_bytes([raw[4], raw[5]]);
    let mid_b = u16::from_le_bytes([raw[6], raw[7]]);
    let tail_a = u16::from_be_bytes([raw[8], raw[9]]);
    let tail_b = &raw[10..16];
    format!(
        "{head:08x}-{mid_a:04x}-{mid_b:04x}-{tail_a:04x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        tail_b[0], tail_b[1], tail_b[2], tail_b[3], tail_b[4], tail_b[5]
    )
}

/// Canonical 16-byte COM header embedded at offset `0` of every emulated
/// D3D12.X / DXGI object.
#[repr(C)]
pub struct Object {
    vtable: *const *const (),
    /// Console device index / header flags word (zero for single-device titles).
    device_flags: u32,
    refs: AtomicU32,
}

// SAFETY: Vtables point to immutable `'static` function tables and `refs` is atomic.
unsafe impl Sync for Object {}

impl Object {
    /// Initializes a header bound to a `'static` COM vtable with reference count `0`.
    pub(crate) const fn new<const N: usize>(vtable: &'static Table<N>) -> Self {
        Self {
            vtable: vtable.0.as_ptr(),
            device_flags: 0,
            refs: AtomicU32::new(0),
        }
    }

    /// Returns the raw COM vtable pointer for fast interface identity checks.
    #[inline]
    pub(crate) fn table(&self) -> *const *const () {
        self.vtable
    }
}

/// Immutable fixed-length COM vtable storage.
#[repr(transparent)]
pub(crate) struct Table<const N: usize>(pub [*const (); N]);

// SAFETY: Every entry in `Table` is a `'static` function pointer.
unsafe impl<const N: usize> Sync for Table<N> {}

/// Opaque COM `this` pointer referring to an embedded [`Object`] header.
pub(crate) type This = *const Object;

/// Emulated COM object taxonomy used for diagnostics and missing-slot trap tables.
#[repr(usize)]
#[derive(Clone, Copy)]
enum ComKind {
    Device = 0,
    DxgiDevice = 1,
    Adapter = 2,
    Factory = 3,
    Output = 4,
    Heap = 5,
    Resource = 6,
    Fence = 7,
    Queue = 8,
    Allocator = 9,
    List = 10,
    DescriptorHeap = 11,
    RootSignature = 12,
    QueryHeap = 13,
    CommandSignature = 14,
    Pipeline = 15,
}

const COM_KIND_COUNT: usize = 16;

pub(crate) const DEVICE: usize = ComKind::Device as usize;
pub(crate) const DXGI_DEVICE: usize = ComKind::DxgiDevice as usize;
pub(crate) const ADAPTER: usize = ComKind::Adapter as usize;
pub(crate) const FACTORY: usize = ComKind::Factory as usize;
pub(crate) const OUTPUT: usize = ComKind::Output as usize;
pub(crate) const HEAP: usize = ComKind::Heap as usize;
pub(crate) const RESOURCE: usize = ComKind::Resource as usize;
pub(crate) const FENCE: usize = ComKind::Fence as usize;
pub(crate) const QUEUE: usize = ComKind::Queue as usize;
pub(crate) const ALLOCATOR: usize = ComKind::Allocator as usize;
pub(crate) const LIST: usize = ComKind::List as usize;
pub(crate) const DESCRIPTOR_HEAP: usize = ComKind::DescriptorHeap as usize;
pub(crate) const ROOT_SIGNATURE: usize = ComKind::RootSignature as usize;
pub(crate) const QUERY_HEAP: usize = ComKind::QueryHeap as usize;
pub(crate) const COMMAND_SIGNATURE: usize = ComKind::CommandSignature as usize;
pub(crate) const PIPELINE: usize = ComKind::Pipeline as usize;

fn kind_name(kind: usize) -> &'static str {
    match kind {
        DEVICE => "device",
        DXGI_DEVICE => "DXGI device",
        ADAPTER => "adapter",
        FACTORY => "factory",
        OUTPUT => "output",
        HEAP => "heap",
        RESOURCE => "resource",
        FENCE => "fence",
        QUEUE => "command queue",
        ALLOCATOR => "command allocator",
        LIST => "command list",
        DESCRIPTOR_HEAP => "descriptor heap",
        ROOT_SIGNATURE => "root signature",
        QUERY_HEAP => "query heap",
        COMMAND_SIGNATURE => "command signature",
        PIPELINE => "pipeline state",
        _ => "unknown object",
    }
}

/// COM `IUnknown::AddRef`.
pub(crate) extern "system" fn add_ref(this: This) -> u32 {
    // SAFETY: Caller passes a valid COM header pointer.
    let header = unsafe { &*this };
    header.refs.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
}

#[cold]
fn restore_zero_underflow(counter: &AtomicU32) {
    counter.fetch_add(1, Ordering::Relaxed);
}

/// Decrements a reference count via single `fetch_sub` (saturating defensively at `0` on
/// underflow) and emits an `Acquire` fence only when the count hits zero and `acquire_on_zero`
/// is requested.
#[inline]
fn decrement_refcount(
    counter: &AtomicU32,
    sub_ord: Ordering,
    acquire_on_zero: bool,
) -> Option<u32> {
    let prev = counter.fetch_sub(1, sub_ord);
    if prev == 0 || prev >= 0x8000_0000 {
        restore_zero_underflow(counter);
        return None;
    }
    let remaining = prev - 1;
    if remaining == 0 && acquire_on_zero {
        std::sync::atomic::fence(Ordering::Acquire);
    }
    Some(remaining)
}

/// COM `IUnknown::Release` for static / singleton interfaces that are never freed.
pub(crate) extern "system" fn release(this: This) -> u32 {
    // SAFETY: Caller passes a valid COM header pointer.
    let header = unsafe { &*this };
    if header.refs.load(Ordering::Relaxed) == 0 {
        return 0;
    }
    decrement_refcount(&header.refs, Ordering::Relaxed, false).unwrap_or(0)
}

/// COM `IUnknown::Release` for heap-allocated [`Box<T>`] objects.
#[inline]
pub(crate) fn release_boxed<T>(this: This) -> u32 {
    release_boxed_held::<T, ()>(this, || ())
}

/// COM `IUnknown::Release` for heap-allocated [`Box<T>`] objects registered in
/// external tables. When the count hits zero, invokes `lock_before_free` before
/// freeing `T` and holds its returned guard across destruction.
#[inline]
pub(crate) fn release_boxed_held<T, G>(this: This, lock_before_free: impl FnOnce() -> G) -> u32 {
    // SAFETY: `this` points to the embedded header of a live `Box<T>`.
    let header = unsafe { &*this };
    let Some(remaining) = decrement_refcount(&header.refs, Ordering::Release, true) else {
        return 0;
    };
    if remaining != 0 {
        return remaining;
    }
    let guard = lock_before_free();
    AUX_REGISTRY.evict(this as usize);
    // SAFETY: Final strong reference dropped to zero; exclusive ownership transferred here.
    let owned: Box<T> = unsafe { Box::from_raw(this.cast_mut().cast::<T>()) };
    drop(owned);
    drop(guard);
    0
}

/// Tests whether `iid` is non-null and matches any entry in `supported`.
#[inline]
pub(crate) fn is(iid: *const Iid, supported: &[Iid]) -> bool {
    // SAFETY: Null pointer returns `None` without dereference.
    match unsafe { iid.as_ref() } {
        Some(target) => supported.iter().any(|entry| entry == target),
        None => false,
    }
}

/// Completes a COM `QueryInterface` or factory output slot write.
pub(crate) fn answer(
    kind: usize,
    iid: *const Iid,
    matched: Option<This>,
    out: *mut This,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    match matched {
        Some(iface) => {
            add_ref(iface);
            // SAFETY: `out` checked non-null; points to caller interface pointer slot.
            unsafe { std::ptr::write(out, iface) };
            S_OK
        }
        None => {
            // SAFETY: `out` checked non-null.
            unsafe { std::ptr::write(out, std::ptr::null()) };
            // SAFETY: Null `iid` yields empty diagnostic text safely.
            let text = unsafe { iid.as_ref() }.map(guid_text).unwrap_or_default();
            tracing::warn!(
                object_kind = kind_name(kind),
                requested_iid = %text,
                "object: unsupported COM interface query"
            );
            E_NOINTERFACE
        }
    }
}

/// Transfers ownership of a newly boxed COM object when `iid` is recognized.
/// When `out` is null, validates interface support and returns `S_FALSE` (probe mode).
pub(crate) fn hand_out<T>(
    kind: usize,
    instance: Box<T>,
    iid: *const Iid,
    supported: &[Iid],
    out: *mut This,
) -> HRESULT {
    if !is(iid, supported) {
        return answer(kind, iid, None, out);
    }
    if out.is_null() {
        return S_FALSE;
    }
    let iface_ptr = Box::into_raw(instance) as This;
    answer(kind, iid, Some(iface_ptr), out)
}

/// COM `ID3D12DeviceChild::GetDevice` shared across child objects.
pub(crate) extern "system" fn parent_device(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let matched = if crate::device::is_device(iid) {
        Some(crate::device::device())
    } else {
        None
    };
    answer(DEVICE, iid, matched, out)
}

/// Benign no-op COM method returning `S_OK`.
pub(crate) extern "system" fn ignore() -> HRESULT {
    S_OK
}

/// Per-object auxiliary metadata (debug name + private data payloads).
#[derive(Default)]
struct AuxEntry {
    label: Option<String>,
    blobs: Vec<(Iid, Vec<u8>)>,
}

impl AuxEntry {
    #[inline]
    fn is_vacant(&self) -> bool {
        self.label.is_none() && self.blobs.is_empty()
    }
}

/// Address-keyed auxiliary metadata table with a lock-free empty fast path.
struct AuxRegistry {
    map: Mutex<Option<HashMap<usize, AuxEntry>>>,
    live_entries: AtomicUsize,
}

impl AuxRegistry {
    const fn new() -> Self {
        Self {
            map: Mutex::new(None),
            live_entries: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn non_empty(&self) -> bool {
        self.live_entries.load(Ordering::Acquire) != 0
    }

    fn lock_map(&self) -> std::sync::MutexGuard<'_, Option<HashMap<usize, AuxEntry>>> {
        self.map.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn evict(&self, addr: usize) {
        if !self.non_empty() {
            return;
        }
        let mut guard = self.lock_map();
        if let Some(table) = guard.as_mut()
            && table.remove(&addr).is_some()
        {
            self.live_entries.store(table.len(), Ordering::Release);
        }
    }

    fn write_blob(&self, addr: usize, guid_key: Iid, data: Option<&[u8]>) {
        let mut guard = self.lock_map();
        let table = guard.get_or_insert_with(HashMap::new);
        if let Some(bytes) = data {
            let entry = table.entry(addr).or_default();
            match entry.blobs.iter_mut().find(|(k, _)| *k == guid_key) {
                Some((_, slot)) => {
                    slot.clear();
                    slot.extend_from_slice(bytes);
                }
                None => entry.blobs.push((guid_key, bytes.to_vec())),
            }
        } else if let Some(entry) = table.get_mut(&addr) {
            entry.blobs.retain(|(k, _)| *k != guid_key);
            if entry.is_vacant() {
                table.remove(&addr);
            }
        }
        self.live_entries.store(table.len(), Ordering::Release);
    }

    fn read_blob(
        &self,
        addr: usize,
        guid_key: &Iid,
        size_inout: &mut u32,
        dst: *mut u8,
    ) -> HRESULT {
        if !self.non_empty() {
            *size_inout = 0;
            return NOT_FOUND;
        }
        let guard = self.lock_map();
        let found = guard
            .as_ref()
            .and_then(|table| table.get(&addr))
            .and_then(|entry| entry.blobs.iter().find(|(k, _)| k == guid_key))
            .map(|(_, bytes)| bytes);
        let Some(bytes) = found else {
            *size_inout = 0;
            return NOT_FOUND;
        };

        let needed = bytes.len() as u32;
        let supplied = std::mem::replace(size_inout, needed);
        if dst.is_null() {
            return S_OK;
        }
        if supplied < needed {
            return MORE_DATA;
        }
        // SAFETY: Caller verified non-null `dst` with capacity `supplied >= needed`.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
        S_OK
    }

    fn store_label(&self, addr: usize, text: String) {
        let mut guard = self.lock_map();
        let table = guard.get_or_insert_with(HashMap::new);
        table.entry(addr).or_default().label = Some(text);
        self.live_entries.store(table.len(), Ordering::Release);
    }

    fn take_label(&self, addr: usize) -> Option<String> {
        if !self.non_empty() {
            return None;
        }
        let mut guard = self.lock_map();
        let table = guard.as_mut()?;
        let entry = table.get_mut(&addr)?;
        let label = entry.label.take();
        if label.is_some() && entry.is_vacant() {
            table.remove(&addr);
            self.live_entries.store(table.len(), Ordering::Release);
        }
        label
    }
}

static AUX_REGISTRY: AuxRegistry = AuxRegistry::new();

extern "system" fn com_get_private_data(
    obj: This,
    guid_ptr: *const Iid,
    size_ptr: *mut u32,
    buf_ptr: *mut u8,
) -> HRESULT {
    // SAFETY: Null pointers are rejected before reading/writing.
    let Some(key) = (unsafe { guid_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Null pointer rejected above.
    let Some(size_slot) = (unsafe { size_ptr.as_mut() }) else {
        return E_INVALIDARG;
    };
    AUX_REGISTRY.read_blob(obj as usize, key, size_slot, buf_ptr)
}

extern "system" fn com_set_private_data(
    obj: This,
    guid_ptr: *const Iid,
    byte_len: u32,
    src_ptr: *const u8,
) -> HRESULT {
    // SAFETY: Null GUID pointer rejected cleanly.
    let Some(&key) = (unsafe { guid_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let slice = if src_ptr.is_null() {
        None
    } else {
        // SAFETY: Caller supplies `byte_len` readable bytes when `src_ptr` is non-null.
        Some(unsafe { std::slice::from_raw_parts(src_ptr, byte_len as usize) })
    };
    AUX_REGISTRY.write_blob(obj as usize, key, slice);
    S_OK
}

/// Wires `ID3D12Object` common vtable slots (`GetPrivateData`=3,
/// `SetPrivateData`=4, `SetName`=6) into `slots`.
pub(crate) const fn d3d12_object<const N: usize>(mut slots: [*const (); N]) -> [*const (); N] {
    slots[3] = com_get_private_data as *const ();
    slots[4] = com_set_private_data as *const ();
    slots[6] = set_name as *const ();
    slots
}

/// Pops any UTF-16 debug name stored for `obj` via `ID3D12Object::SetName`.
pub(crate) fn title_name(obj: This) -> Option<String> {
    AUX_REGISTRY.take_label(obj as usize)
}

/// COM `ID3D12Object::SetName`. Short-circuits completely when neither host
/// debug naming nor TRACE logging is active.
pub(crate) extern "system" fn set_name(this: This, wide_name: *const u16) -> HRESULT {
    let want_host = crate::host::naming_on();
    let want_trace = tracing::enabled!(tracing::Level::TRACE);
    if !want_host && !want_trace {
        return S_OK;
    }

    let text = decode_wide_cstr(wide_name);
    tracing::trace!(object = ?this, label = %text, "object: SetName");

    if want_host && !text.is_empty() {
        static NAME_LOG_EMITTED: AtomicBool = AtomicBool::new(false);
        if !NAME_LOG_EMITTED.swap(true, Ordering::Relaxed) {
            tracing::debug!(first_label = %text, "object: title assigns D3D12 debug names");
        }
        AUX_REGISTRY.store_label(this as usize, text);
    }
    S_OK
}

fn decode_wide_cstr(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    // SAFETY: Caller passes a NUL-terminated UTF-16 COM string.
    while unsafe { *ptr.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` code units were verified readable up to the terminator.
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(ptr, len) })
}

const MAX_TRAP_SLOTS: usize = 160;

static TRAP_REPORTED: [[AtomicBool; MAX_TRAP_SLOTS]; COM_KIND_COUNT] =
    [const { [const { AtomicBool::new(false) }; MAX_TRAP_SLOTS] }; COM_KIND_COUNT];

extern "system" fn missing_vtable_slot<const KIND: usize, const SLOT: usize>() -> HRESULT {
    if !TRAP_REPORTED[KIND][SLOT].swap(true, Ordering::Relaxed) {
        tracing::warn!(
            object_kind = kind_name(KIND),
            vtable_offset = format_args!("{:#x}", SLOT * 8),
            caller_rva = resolve_caller_rva(),
            "object: unimplemented COM vtable slot invoked"
        );
    }
    E_NOTIMPL
}

#[inline(never)]
fn resolve_caller_rva() -> String {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleHandleExW,
    };

    let mut frame_ip = std::ptr::null_mut();
    // SAFETY: Captures 1 caller return address skipping 2 internal frames.
    if unsafe { RtlCaptureStackBackTrace(2, 1, &mut frame_ip, std::ptr::null_mut()) } != 1 {
        return String::new();
    }
    let mut base_handle = std::ptr::null_mut();
    let flags =
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    // SAFETY: Queries module base containing `frame_ip` without altering loader refcounts.
    let found = unsafe { GetModuleHandleExW(flags, frame_ip as *const u16, &mut base_handle) };
    if found != 0 {
        format!(
            "+{:#x}",
            (frame_ip as usize).wrapping_sub(base_handle as usize)
        )
    } else {
        format!("{frame_ip:?}")
    }
}

macro_rules! trap_row {
    ($kind:ident; $($slot:expr),+ $(,)?) => {
        [$(missing_vtable_slot::<$kind, $slot> as *const ()),+]
    };
}

const fn copy_bank<const N: usize>(table: &mut [*const (); N], base: usize, bank: [*const (); 16]) {
    let mut lane = 0;
    while lane < 16 && base + lane < N {
        table[base + lane] = bank[lane];
        lane += 1;
    }
}

/// Builds a COM vtable of length `N` (up to `160`) filled with one-shot warning
/// traps (`E_NOTIMPL`), with `IUnknown::AddRef` (slot 1) and `IUnknown::Release`
/// (slot 2) pre-installed.
pub(crate) const fn missing_table<const KIND: usize, const N: usize>() -> [*const (); N] {
    assert!(N <= MAX_TRAP_SLOTS);
    let mut vtbl = [std::ptr::null(); N];
    copy_bank(
        &mut vtbl,
        0x00,
        trap_row!(KIND; 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f),
    );
    copy_bank(
        &mut vtbl,
        0x10,
        trap_row!(KIND; 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f),
    );
    copy_bank(
        &mut vtbl,
        0x20,
        trap_row!(KIND; 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e, 0x2f),
    );
    copy_bank(
        &mut vtbl,
        0x30,
        trap_row!(KIND; 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f),
    );
    copy_bank(
        &mut vtbl,
        0x40,
        trap_row!(KIND; 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e, 0x4f),
    );
    copy_bank(
        &mut vtbl,
        0x50,
        trap_row!(KIND; 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x5b, 0x5c, 0x5d, 0x5e, 0x5f),
    );
    copy_bank(
        &mut vtbl,
        0x60,
        trap_row!(KIND; 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x6b, 0x6c, 0x6d, 0x6e, 0x6f),
    );
    copy_bank(
        &mut vtbl,
        0x70,
        trap_row!(KIND; 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x7b, 0x7c, 0x7d, 0x7e, 0x7f),
    );
    copy_bank(
        &mut vtbl,
        0x80,
        trap_row!(KIND; 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d, 0x8e, 0x8f),
    );
    copy_bank(
        &mut vtbl,
        0x90,
        trap_row!(KIND; 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b, 0x9c, 0x9d, 0x9e, 0x9f),
    );
    if N > 1 {
        vtbl[1] = add_ref as *const ();
    }
    if N > 2 {
        vtbl[2] = release as *const ();
    }
    vtbl
}

#[cfg(test)]
mod unit_tests {
    use super::{
        AUX_REGISTRY, AuxRegistry, MORE_DATA, NOT_FOUND, Object, S_OK, Table, This, add_ref,
        com_get_private_data, com_set_private_data, guid, guid_text, missing_table, release,
        release_boxed, title_name,
    };

    #[repr(C)]
    struct DummyCom {
        header: Object,
        marker: u64,
    }

    static DUMMY_VTABLE: Table<8> = Table([std::ptr::null(); 8]);

    #[test]
    fn object_header_abi_and_missing_table_slots() {
        assert_eq!(std::mem::size_of::<Object>(), 16);
        assert_eq!(std::mem::align_of::<Object>(), 8);
        let tbl = missing_table::<0, 24>();
        assert_eq!(tbl[1], add_ref as *const ());
        assert_eq!(tbl[2], release as *const ());
        assert!(!tbl[0].is_null());
        assert!(!tbl[23].is_null());
    }

    #[test]
    fn aux_registry_private_data_protocol_and_isolation() {
        let reg = AuxRegistry::new();
        let k1 = guid(1, 2, 3, [4; 8]);
        let k2 = guid(9, 8, 7, [6; 8]);

        assert!(!reg.non_empty());
        reg.write_blob(0x1000, k1, Some(&[10, 20, 30]));
        reg.write_blob(0x1000, k2, Some(&[40, 50]));
        reg.write_blob(0x2000, k1, Some(&[99]));
        reg.store_label(0x1000, String::from("buf_alpha"));
        assert!(reg.non_empty());

        let mut sz = 0u32;
        assert_eq!(
            reg.read_blob(0x1000, &k1, &mut sz, std::ptr::null_mut()),
            S_OK
        );
        assert_eq!(sz, 3);

        let mut tiny = [0u8; 2];
        sz = 2;
        assert_eq!(
            reg.read_blob(0x1000, &k1, &mut sz, tiny.as_mut_ptr()),
            MORE_DATA
        );
        assert_eq!(sz, 3);

        let mut dst = [0u8; 4];
        sz = 4;
        assert_eq!(reg.read_blob(0x1000, &k1, &mut sz, dst.as_mut_ptr()), S_OK);
        assert_eq!(sz, 3);
        assert_eq!(&dst[..3], &[10, 20, 30]);

        reg.write_blob(0x1000, k1, None);
        assert_eq!(
            reg.read_blob(0x1000, &k1, &mut sz, dst.as_mut_ptr()),
            NOT_FOUND
        );
        assert_eq!(reg.take_label(0x1000).as_deref(), Some("buf_alpha"));
        reg.evict(0x1000);

        sz = 4;
        assert_eq!(reg.read_blob(0x2000, &k1, &mut sz, dst.as_mut_ptr()), S_OK);
        assert_eq!(dst[0], 99);
        reg.evict(0x2000);
        assert!(!reg.non_empty());
    }

    #[test]
    fn boxed_release_evicts_auxiliary_metadata() {
        let raw = Box::into_raw(Box::new(DummyCom {
            header: Object::new(&DUMMY_VTABLE),
            marker: 0xCAFE_BABE,
        }));
        let obj: This = raw.cast();
        assert_eq!(add_ref(obj), 1);
        assert_eq!(add_ref(obj), 2);

        let key = guid(0xAA, 0xBB, 0xCC, [0xDD; 8]);
        let payload = [7u8, 8, 9, 10];
        assert_eq!(
            com_set_private_data(obj, &key, payload.len() as u32, payload.as_ptr()),
            S_OK
        );
        AUX_REGISTRY.store_label(obj as usize, String::from("ephemeral"));

        assert_eq!(release_boxed::<DummyCom>(obj), 1);
        let mut sz = 4u32;
        let mut out = [0u8; 4];
        assert_eq!(
            com_get_private_data(obj, &key, &mut sz, out.as_mut_ptr()),
            S_OK
        );
        assert_eq!(out, payload);

        assert_eq!(release_boxed::<DummyCom>(obj), 0);
        assert!(title_name(obj).is_none());
        assert_eq!(
            com_get_private_data(obj, &key, &mut sz, out.as_mut_ptr()),
            NOT_FOUND
        );
        assert_eq!(sz, 0);
    }

    #[test]
    fn guid_formats_to_canonical_lowercase_hex() {
        let g = guid(
            0x76cff76f,
            0x1e9b,
            0x4450,
            [0x8c, 0xdc, 0x34, 0xf1, 0xaf, 0x78, 0x8e, 0x5b],
        );
        assert_eq!(guid_text(&g), "76cff76f-1e9b-4450-8cdc-34f1af788e5b");
    }

    #[test]
    fn decrement_refcount_saturates_at_zero_without_underflow() {
        use std::sync::atomic::{AtomicU32, Ordering};
        let counter = AtomicU32::new(2);
        assert_eq!(
            super::decrement_refcount(&counter, Ordering::Release, true),
            Some(1)
        );
        assert_eq!(
            super::decrement_refcount(&counter, Ordering::Release, true),
            Some(0)
        );
        assert_eq!(
            super::decrement_refcount(&counter, Ordering::Release, true),
            None
        );
        assert_eq!(counter.load(Ordering::Relaxed), 0);
        assert_eq!(
            super::decrement_refcount(&counter, Ordering::Relaxed, false),
            None
        );
        assert_eq!(counter.load(Ordering::Relaxed), 0);
    }
}
