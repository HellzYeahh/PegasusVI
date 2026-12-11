//! Common COM header, vtable construction, reference counting, and auxiliary
//! per-object metadata (private data blobs + UTF-16 debug names) shared by all
//! emulated D3D12.X objects.
//!
//! All D3D12.X objects expose the console's 16-byte `#[repr(C)]` header layout
//! (`vtable_ptr`, `flags_word`, `ref_count`) so title code can invoke COM slots
//! directly. Per-object debug names and `ID3D12Object` private data blobs are
//! unified into a single `O(1)` address-keyed registry (`ObjectAuxTable`) gated
//! by an atomic live count so objects with neither pay zero lock overhead on
//! `Release` and `GetPrivateData`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering as MemOrder};

pub type HRESULT = i32;
pub const S_OK: HRESULT = 0;
pub(crate) const S_FALSE: HRESULT = 1;
pub(crate) const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub(crate) const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub(crate) const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub(crate) const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub(crate) const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// DXGI/D3D12 status returned when an item or private-data key is absent.
pub(crate) const NOT_FOUND: HRESULT = 0x887A_0002_u32 as i32;
/// DXGI/D3D12 status returned when a caller's output buffer is too small.
pub(crate) const MORE_DATA: HRESULT = 0x887A_0003_u32 as i32;

pub type Iid = [u8; 16];

/// Encodes a standard Win32 GUID `(Data1, Data2, Data3, Data4)` into little-endian bytes.
pub const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> Iid {
    let a = a.to_le_bytes();
    let b = b.to_le_bytes();
    let c = c.to_le_bytes();
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

/// Formats an [`Iid`] in canonical lowercase hyphenated GUID form.
pub fn guid_text(g: &Iid) -> String {
    let d1 = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let d2 = u16::from_le_bytes([g[4], g[5]]);
    let d3 = u16::from_le_bytes([g[6], g[7]]);
    format!(
        "{d1:08x}-{d2:04x}-{d3:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        g[8], g[9], g[10], g[11], g[12], g[13], g[14], g[15]
    )
}

/// Standard 16-byte D3D12.X COM object header embedded at offset 0 of every
/// emulated graphics object.
#[repr(C)]
pub struct Object {
    vtable: *const *const (),
    /// Console device index (bits 0..3) and internal flags; zero for single-device titles.
    flags: u32,
    ref_count: AtomicU32,
}

// SAFETY: Vtables are immutable static tables and `ref_count` is atomic.
unsafe impl Sync for Object {}

impl Object {
    pub(crate) const fn new<const N: usize>(table: &'static Table<N>) -> Self {
        Self {
            vtable: table.0.as_ptr(),
            flags: 0,
            ref_count: AtomicU32::new(0),
        }
    }

    /// Returns this object's COM vtable pointer for runtime type discrimination.
    #[inline]
    pub(crate) fn table(&self) -> *const *const () {
        self.vtable
    }
}

pub(crate) type This = *const Object;

/// Fixed-size COM function pointer table.
#[repr(transparent)]
pub(crate) struct Table<const N: usize>(pub [*const (); N]);

// SAFETY: Contains only immutable static function pointers.
unsafe impl<const N: usize> Sync for Table<N> {}

/// COM `IUnknown::AddRef`.
pub(crate) extern "system" fn add_ref(this: This) -> u32 {
    // SAFETY: `this` points to a valid `Object` header.
    unsafe { &*this }.ref_count.fetch_add(1, MemOrder::Relaxed) + 1
}

/// COM `IUnknown::Release` for singleton/static objects that are never freed.
pub(crate) extern "system" fn release(this: This) -> u32 {
    // SAFETY: `this` points to a valid `Object` header.
    let counter = &unsafe { &*this }.ref_count;
    let mut cur = counter.load(MemOrder::Relaxed);
    loop {
        let Some(next) = cur.checked_sub(1) else {
            return 0;
        };
        match counter.compare_exchange_weak(cur, next, MemOrder::Relaxed, MemOrder::Relaxed) {
            Ok(_) => return next,
            Err(observed) => cur = observed,
        }
    }
}

/// Resolves a COM interface query or object-output method call.
pub(crate) fn answer(kind: usize, iid: *const Iid, found: Option<This>, out: *mut This) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if let Some(obj) = found {
        add_ref(obj);
        // SAFETY: `out` checked non-null and points to caller-supplied interface slot.
        unsafe { out.write(obj) };
        return S_OK;
    }
    // SAFETY: Null `iid` is tolerated safely via `as_ref()`.
    let iid_str = unsafe { iid.as_ref() }.map(guid_text).unwrap_or_default();
    tracing::warn!(kind = OBJECT_KIND_LABELS[kind], iid = %iid_str, "object: unsupported COM interface query");
    // SAFETY: `out` checked non-null.
    unsafe { out.write(std::ptr::null()) };
    E_NOINTERFACE
}

/// Returns `true` when `iid` is non-null and appears in `known`.
pub(crate) fn is(iid: *const Iid, known: &[Iid]) -> bool {
    // SAFETY: `as_ref` guards against null pointers.
    unsafe { iid.as_ref() }.is_some_and(|wanted| known.contains(wanted))
}

/// Transfers a freshly boxed D3D12.X object to the title if `iid` is supported.
/// Passing `out == null` probes creation eligibility and returns `S_FALSE`.
pub(crate) fn hand_out<T>(
    kind: usize,
    object: Box<T>,
    iid: *const Iid,
    known: &[Iid],
    out: *mut This,
) -> HRESULT {
    if !is(iid, known) {
        return answer(kind, iid, None, out);
    }
    if out.is_null() {
        return S_FALSE;
    }
    let raw_obj: This = Box::into_raw(object).cast();
    answer(kind, iid, Some(raw_obj), out)
}

/// COM `Release` implementation for heap-boxed objects handed out via [`hand_out`].
pub(crate) fn release_boxed<T>(this: This) -> u32 {
    release_boxed_held::<T, ()>(this, || {})
}

/// COM `Release` for heap-boxed objects registered in external lookup tables.
///
/// When the last reference drops to zero, runs `acquire_guard()` BEFORE freeing
/// `T` and drops the returned guard AFTER freeing `T` so concurrent table
/// readers never observe a dangling object pointer.
pub(crate) fn release_boxed_held<T, G>(this: This, acquire_guard: impl FnOnce() -> G) -> u32 {
    // SAFETY: `this` is the embedded `Object` header of a live `Box<T>`.
    let counter = &unsafe { &*this }.ref_count;
    let mut cur = counter.load(MemOrder::Acquire);
    loop {
        let Some(next) = cur.checked_sub(1) else {
            return 0;
        };
        match counter.compare_exchange_weak(cur, next, MemOrder::AcqRel, MemOrder::Acquire) {
            Ok(_) => {
                if next != 0 {
                    return next;
                }
                let guard = acquire_guard();
                AUX_TABLE.purge_object(this as usize);
                // SAFETY: Final reference reached zero; ownership of `Box<T>` is exclusive.
                drop(unsafe { Box::from_raw(this.cast_mut().cast::<T>()) });
                drop(guard);
                return 0;
            }
            Err(observed) => cur = observed,
        }
    }
}

/// Per-object auxiliary metadata (COM private data entries + debug name) unified
/// under a single O(1) hash table with an atomic empty fast-path.
#[derive(Default)]
struct ObjectAux {
    debug_name: Option<String>,
    private_blobs: Vec<(Iid, Vec<u8>)>,
}

impl ObjectAux {
    #[inline]
    fn is_empty(&self) -> bool {
        self.debug_name.is_none() && self.private_blobs.is_empty()
    }
}

struct ObjectAuxTable {
    entries: Mutex<Option<HashMap<usize, ObjectAux>>>,
    live_objects: AtomicUsize,
}

impl ObjectAuxTable {
    const fn new() -> Self {
        Self {
            entries: Mutex::new(None),
            live_objects: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn has_any(&self) -> bool {
        self.live_objects.load(MemOrder::Acquire) != 0
    }

    fn purge_object(&self, addr: usize) {
        if !self.has_any() {
            return;
        }
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = guard.as_mut()
            && map.remove(&addr).is_some()
        {
            self.live_objects.store(map.len(), MemOrder::Release);
        }
    }

    fn set_private(&self, addr: usize, key: Iid, payload: Option<&[u8]>) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        match payload {
            Some(bytes) => {
                let aux = map.entry(addr).or_default();
                if let Some((_, existing)) = aux.private_blobs.iter_mut().find(|(k, _)| *k == key) {
                    existing.clear();
                    existing.extend_from_slice(bytes);
                } else {
                    aux.private_blobs.push((key, bytes.to_vec()));
                }
            }
            None => {
                if let Some(aux) = map.get_mut(&addr) {
                    aux.private_blobs.retain(|(k, _)| *k != key);
                    if aux.is_empty() {
                        map.remove(&addr);
                    }
                }
            }
        }
        self.live_objects.store(map.len(), MemOrder::Release);
    }

    fn get_private(
        &self,
        addr: usize,
        key: &Iid,
        out_size: &mut u32,
        out_data: *mut u8,
    ) -> HRESULT {
        if !self.has_any() {
            *out_size = 0;
            return NOT_FOUND;
        }
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let Some(blob) = guard
            .as_ref()
            .and_then(|map| map.get(&addr))
            .and_then(|aux| aux.private_blobs.iter().find(|(k, _)| k == key))
            .map(|(_, bytes)| bytes)
        else {
            *out_size = 0;
            return NOT_FOUND;
        };

        let required = blob.len() as u32;
        let capacity = std::mem::replace(out_size, required);
        if out_data.is_null() {
            return S_OK;
        }
        if capacity < required {
            return MORE_DATA;
        }
        // SAFETY: Caller supplied writable buffer of at least `required` bytes.
        unsafe { out_data.copy_from_nonoverlapping(blob.as_ptr(), blob.len()) };
        S_OK
    }

    fn set_debug_name(&self, addr: usize, name: String) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        map.entry(addr).or_default().debug_name = Some(name);
        self.live_objects.store(map.len(), MemOrder::Release);
    }

    fn take_debug_name(&self, addr: usize) -> Option<String> {
        if !self.has_any() {
            return None;
        }
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.as_mut()?;
        let aux = map.get_mut(&addr)?;
        let taken = aux.debug_name.take();
        if taken.is_some() && aux.is_empty() {
            map.remove(&addr);
            self.live_objects.store(map.len(), MemOrder::Release);
        }
        taken
    }
}

static AUX_TABLE: ObjectAuxTable = ObjectAuxTable::new();

extern "system" fn get_private_data(
    this: This,
    id: *const Iid,
    size: *mut u32,
    data: *mut u8,
) -> HRESULT {
    // SAFETY: Null pointers are safely rejected via `as_ref` / `as_mut`.
    let (Some(key), Some(size_ref)) = (unsafe { (id.as_ref(), size.as_mut()) }) else {
        return E_INVALIDARG;
    };
    AUX_TABLE.get_private(this as usize, key, size_ref, data)
}

extern "system" fn set_private_data(
    this: This,
    id: *const Iid,
    size: u32,
    data: *const u8,
) -> HRESULT {
    // SAFETY: Null `id` rejected via `as_ref`.
    let Some(&key) = (unsafe { id.as_ref() }) else {
        return E_INVALIDARG;
    };
    let payload = if data.is_null() {
        None
    } else {
        // SAFETY: Caller supplies `size` readable bytes when `data` is non-null.
        Some(unsafe { std::slice::from_raw_parts(data, size as usize) })
    };
    AUX_TABLE.set_private(this as usize, key, payload);
    S_OK
}

/// Installs the common `ID3D12Object` vtable methods (`GetPrivateData`,
/// `SetPrivateData`, and `SetName`) into slots 3, 4, and 6.
pub(crate) const fn d3d12_object<const N: usize>(mut table: [*const (); N]) -> [*const (); N] {
    table[3] = get_private_data as *const ();
    table[4] = set_private_data as *const ();
    table[6] = set_name as *const ();
    table
}

/// Consumes and returns any UTF-16 debug name previously assigned to `this`
/// via `ID3D12Object::SetName`.
pub(crate) fn title_name(obj_ptr: This) -> Option<String> {
    AUX_TABLE.take_debug_name(obj_ptr as usize)
}

/// COM `ID3D12Object::SetName`. Avoids UTF-16 scanning and heap allocation
/// completely when neither host object naming nor trace logging is enabled.
pub(crate) extern "system" fn set_name(this: This, name: *const u16) -> HRESULT {
    let host_naming = crate::host::naming_on();
    let trace_on = tracing::enabled!(tracing::Level::TRACE);
    if !host_naming && !trace_on {
        return S_OK;
    }

    let decoded = if name.is_null() {
        String::new()
    } else {
        // SAFETY: Non-null COM `LPCWSTR` is NUL-terminated UTF-16.
        let units = (0usize..)
            .take_while(|&idx| unsafe { *name.add(idx) } != 0)
            .count();
        // SAFETY: `units` UTF-16 code units verified readable above.
        String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(name, units) })
    };

    tracing::trace!(object = ?this, label = %decoded, "object: SetName");
    if host_naming && !decoded.is_empty() {
        static FIRST_LOGGED: AtomicBool = AtomicBool::new(false);
        if !FIRST_LOGGED.swap(true, MemOrder::Relaxed) {
            tracing::debug!(first_label = %decoded, "object: title assigns D3D12 debug names");
        }
        AUX_TABLE.set_debug_name(this as usize, decoded);
    }
    S_OK
}

/// COM `ID3D12DeviceChild::GetDevice`.
pub(crate) extern "system" fn parent_device(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let dev = crate::device::device();
    answer(
        DEVICE,
        iid,
        crate::device::is_device(iid).then_some(dev),
        out,
    )
}

pub(crate) const DEVICE: usize = 0;
pub(crate) const DXGI_DEVICE: usize = 1;
pub(crate) const ADAPTER: usize = 2;
pub(crate) const FACTORY: usize = 3;
pub(crate) const OUTPUT: usize = 4;
pub(crate) const HEAP: usize = 5;
pub(crate) const RESOURCE: usize = 6;
pub(crate) const FENCE: usize = 7;
pub(crate) const QUEUE: usize = 8;
pub(crate) const ALLOCATOR: usize = 9;
pub(crate) const LIST: usize = 10;
pub(crate) const DESCRIPTOR_HEAP: usize = 11;
pub(crate) const ROOT_SIGNATURE: usize = 12;
pub(crate) const QUERY_HEAP: usize = 13;
pub(crate) const COMMAND_SIGNATURE: usize = 14;
pub(crate) const PIPELINE: usize = 15;

const OBJECT_KIND_LABELS: [&str; 16] = [
    "device",
    "DXGI device",
    "adapter",
    "factory",
    "output",
    "heap",
    "resource",
    "fence",
    "command queue",
    "command allocator",
    "command list",
    "descriptor heap",
    "root signature",
    "query heap",
    "command signature",
    "pipeline state",
];

const VTABLE_TRAP_SLOTS: usize = 160;

static TRAP_LOGGED: [[AtomicBool; VTABLE_TRAP_SLOTS]; OBJECT_KIND_LABELS.len()] =
    [const { [const { AtomicBool::new(false) }; VTABLE_TRAP_SLOTS] }; OBJECT_KIND_LABELS.len()];

extern "system" fn unimplemented_slot<const KIND: usize, const SLOT: usize>() -> HRESULT {
    if !TRAP_LOGGED[KIND][SLOT].swap(true, MemOrder::Relaxed) {
        tracing::warn!(
            object_kind = OBJECT_KIND_LABELS[KIND],
            vtable_offset = format_args!("{:#x}", SLOT * 8),
            caller_rva = capture_caller_offset(),
            "object: unimplemented COM vtable slot invoked"
        );
    }
    E_NOTIMPL
}

#[inline(never)]
fn capture_caller_offset() -> String {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleHandleExW,
    };
    let mut ret_addr = std::ptr::null_mut();
    // SAFETY: Capturing a single return address skipping 2 stack frames.
    if unsafe { RtlCaptureStackBackTrace(2, 1, &mut ret_addr, std::ptr::null_mut()) } != 1 {
        return String::new();
    }
    let mut module_base = std::ptr::null_mut();
    // SAFETY: Querying containing module without mutating loader refcounts.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            ret_addr as *const u16,
            &mut module_base,
        )
    };
    if ok != 0 {
        format!("+{:#x}", ret_addr as usize - module_base as usize)
    } else {
        format!("{ret_addr:?}")
    }
}

/// No-op COM method returning `S_OK` for benign debug-only APIs.
pub(crate) extern "system" fn ignore() -> HRESULT {
    S_OK
}

macro_rules! build_trap_array {
    ($kind:ident; $($idx:literal)*) => {
        [$(unimplemented_slot::<$kind, $idx> as *const ()),*]
    };
}

/// Creates a length-`N` COM vtable pre-populated with logging traps (`E_NOTIMPL`),
/// with `IUnknown::AddRef` (slot 1) and `IUnknown::Release` (slot 2) wired.
pub(crate) const fn missing_table<const KIND: usize, const N: usize>() -> [*const (); N] {
    let traps = build_trap_array!(KIND;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89
        90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113
        114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135
        136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157
        158 159
    );
    assert!(N <= traps.len());
    let mut out = [std::ptr::null(); N];
    let mut slot = 0;
    while slot < N {
        out[slot] = traps[slot];
        slot += 1;
    }
    out[1] = add_ref as *const ();
    out[2] = release as *const ();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    struct TestComObj {
        com_head: Object,
        tag: u64,
    }

    static TEST_VTBL: Table<8> = Table([std::ptr::null(); 8]);

    #[test]
    fn aux_table_isolates_objects_and_handles_private_data_protocol() {
        let tbl = ObjectAuxTable::new();
        let k1 = guid(1, 2, 3, [4; 8]);
        let k2 = guid(9, 8, 7, [6; 8]);

        assert!(!tbl.has_any());
        tbl.set_private(0x1000, k1, Some(&[10, 20, 30]));
        tbl.set_private(0x1000, k2, Some(&[40, 50]));
        tbl.set_private(0x2000, k1, Some(&[99]));
        tbl.set_debug_name(0x1000, String::from("buf_alpha"));
        assert!(tbl.has_any());

        // Size-only probe with null buffer returns S_OK and required length.
        let mut sz = 0u32;
        assert_eq!(
            tbl.get_private(0x1000, &k1, &mut sz, std::ptr::null_mut()),
            S_OK
        );
        assert_eq!(sz, 3);

        // Undersized buffer returns MORE_DATA and reports required length.
        let mut small = [0u8; 2];
        sz = 2;
        assert_eq!(
            tbl.get_private(0x1000, &k1, &mut sz, small.as_mut_ptr()),
            MORE_DATA
        );
        assert_eq!(sz, 3);

        // Sufficient buffer copies exact bytes.
        let mut full = [0u8; 4];
        sz = 4;
        assert_eq!(
            tbl.get_private(0x1000, &k1, &mut sz, full.as_mut_ptr()),
            S_OK
        );
        assert_eq!(sz, 3);
        assert_eq!(&full[..3], &[10, 20, 30]);

        // Removing key 1 leaves key 2 and debug name intact; purging 0x1000 leaves 0x2000 intact.
        tbl.set_private(0x1000, k1, None);
        assert_eq!(
            tbl.get_private(0x1000, &k1, &mut sz, full.as_mut_ptr()),
            NOT_FOUND
        );
        assert_eq!(tbl.take_debug_name(0x1000).as_deref(), Some("buf_alpha"));
        tbl.purge_object(0x1000);

        sz = 4;
        assert_eq!(
            tbl.get_private(0x2000, &k1, &mut sz, full.as_mut_ptr()),
            S_OK
        );
        assert_eq!(full[0], 99);
        tbl.purge_object(0x2000);
        assert!(!tbl.has_any());
    }

    #[test]
    fn boxed_release_drops_private_data_and_name_atomically() {
        let boxed = Box::into_raw(Box::new(TestComObj {
            com_head: Object::new(&TEST_VTBL),
            tag: 0xCAFE_BABE,
        }));
        let obj: This = boxed.cast();
        assert_eq!(add_ref(obj), 1);
        assert_eq!(add_ref(obj), 2);

        let key = guid(0xAA, 0xBB, 0xCC, [0xDD; 8]);
        let bytes = [7u8, 8, 9, 10];
        assert_eq!(
            set_private_data(obj, &key, bytes.len() as u32, bytes.as_ptr()),
            S_OK
        );
        AUX_TABLE.set_debug_name(obj as usize, String::from("ephemeral"));

        assert_eq!(release_boxed::<TestComObj>(obj), 1);
        // Still alive with 1 ref remaining.
        let mut out_sz = 4u32;
        let mut out_buf = [0u8; 4];
        assert_eq!(
            get_private_data(obj, &key, &mut out_sz, out_buf.as_mut_ptr()),
            S_OK
        );
        assert_eq!(out_buf, bytes);

        // Final release frees object and clears all auxiliary records.
        assert_eq!(release_boxed::<TestComObj>(obj), 0);
        assert!(title_name(obj).is_none());
        assert_eq!(
            get_private_data(obj, &key, &mut out_sz, out_buf.as_mut_ptr()),
            NOT_FOUND
        );
        assert_eq!(out_sz, 0);
    }

    #[test]
    fn guid_encoding_roundtrips_to_canonical_text() {
        let g = guid(
            0x76cff76f,
            0x1e9b,
            0x4450,
            [0x8c, 0xdc, 0x34, 0xf1, 0xaf, 0x78, 0x8e, 0x5b],
        );
        assert_eq!(guid_text(&g), "76cff76f-1e9b-4450-8cdc-34f1af788e5b");
    }
}
