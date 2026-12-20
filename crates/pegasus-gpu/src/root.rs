//! Console root-signature serialization bridges and COM object storage.
//!
//! Root-signature serialization and deserialization delegate to the host Windows
//! `d3d12.dll` after stripping console-only high-byte flags (bits 24..31), because
//! the serialized blob format and deserializer vtable layout match PC D3D12.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

use crate::device::parse_com_iid;
use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, ROOT_SIGNATURE, Table, This,
};
use crate::resource::PAGEABLE_IIDS;

/// `ID3D12RootSignature`, `ID3D12DeviceChild`, and `ID3D12Object`.
const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    parse_com_iid("c54a6b66-72df-4ee8-8be5-a946a1429214"),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// Mask covering Xbox console-specific root-signature flags in bits 24..31.
const CONSOLE_FLAG_MASK: u32 = 0xFF00_0000;

/// Win32 `D3D12_ROOT_SIGNATURE_DESC` binary layout.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Desc {
    num_parameters: u32,
    parameters: *const c_void,
    num_static_samplers: u32,
    static_samplers: *const c_void,
    flags: u32,
}

const _: () = assert!(size_of::<Desc>() == 0x28);

/// Win32 `D3D12_VERSIONED_ROOT_SIGNATURE_DESC` prefix layout.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct VersionedDesc {
    root_version: u32,
    inner_desc: Desc,
}

const _: () = assert!(size_of::<VersionedDesc>() == 0x30);

type RawExportFn = unsafe extern "system" fn() -> isize;
type SerializeFn =
    unsafe extern "system" fn(*const Desc, u32, *mut *mut c_void, *mut *mut c_void) -> HRESULT;
type SerializeVersionedFn =
    unsafe extern "system" fn(*const VersionedDesc, *mut *mut c_void, *mut *mut c_void) -> HRESULT;
type CreateDeserializerFn =
    unsafe extern "system" fn(*const u8, usize, *const Iid, *mut *mut c_void) -> HRESULT;

/// Lazily resolved export inside System32 `d3d12.dll` (caching absent lookups too).
struct SystemD3d12Export<F: Copy> {
    symbol: &'static CStr,
    cached: OnceLock<Option<F>>,
}

impl<F: Copy> SystemD3d12Export<F> {
    const fn new(symbol: &'static CStr) -> Self {
        Self {
            symbol,
            cached: OnceLock::new(),
        }
    }

    /// Resolves and caches the typed function pointer from System32 `d3d12.dll`.
    ///
    /// # Safety
    /// Caller guarantees `F` matches the ABI signature of `self.symbol` in `d3d12.dll`.
    unsafe fn resolve(&self) -> Option<F> {
        *self.cached.get_or_init(|| {
            let raw = lookup_system_d3d12_export(self.symbol)?;
            // SAFETY: Function pointer layout is identical; signature verified by caller.
            Some(unsafe { std::mem::transmute_copy::<RawExportFn, F>(&raw) })
        })
    }
}

fn lookup_system_d3d12_export(symbol: &CStr) -> Option<RawExportFn> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    use windows_sys::core::w;

    // SAFETY: Static UTF-16 module name restricted to System32; module remains loaded.
    let module = unsafe {
        LoadLibraryExW(
            w!("d3d12.dll"),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    if module.is_null() {
        return None;
    }
    // SAFETY: `module` is valid and `symbol` is NUL-terminated.
    unsafe { GetProcAddress(module, symbol.as_ptr().cast()) }
}

fn strip_console_only_flags(flags: u32) -> u32 {
    let cleaned = flags & !CONSOLE_FLAG_MASK;
    if cleaned != flags {
        tracing::debug!(
            original_flags = format_args!("{flags:#x}"),
            sanitized_flags = format_args!("{cleaned:#x}"),
            "cleared console-specific root signature flags before host serialization"
        );
    }
    cleaned
}

static HOST_SERIALIZE: SystemD3d12Export<SerializeFn> =
    SystemD3d12Export::new(c"D3D12SerializeRootSignature");
static HOST_SERIALIZE_VERSIONED: SystemD3d12Export<SerializeVersionedFn> =
    SystemD3d12Export::new(c"D3D12SerializeVersionedRootSignature");
static HOST_DESERIALIZER: SystemD3d12Export<CreateDeserializerFn> =
    SystemD3d12Export::new(c"D3D12CreateRootSignatureDeserializer");

/// `d3d12_xs!D3D12SerializeRootSignature`.
pub extern "system" fn serialize(
    desc: *const Desc,
    version: u32,
    out_blob: *mut *mut c_void,
    out_error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: Caller supplies a readable descriptor or null.
    let Some(mut sanitized) = (unsafe { desc.as_ref() }).copied() else {
        return E_INVALIDARG;
    };
    // SAFETY: `SerializeFn` matches `D3D12SerializeRootSignature`.
    let Some(func) = (unsafe { HOST_SERIALIZE.resolve() }) else {
        tracing::warn!("host System32 d3d12.dll lacks D3D12SerializeRootSignature");
        return E_NOTIMPL;
    };
    sanitized.flags = strip_console_only_flags(sanitized.flags);
    // SAFETY: `sanitized` lives on stack for the call; output pointers are caller-owned.
    unsafe { func(&sanitized, version, out_blob, out_error) }
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`.
pub extern "system" fn serialize_versioned(
    desc: *const VersionedDesc,
    out_blob: *mut *mut c_void,
    out_error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: Caller supplies a readable versioned descriptor or null.
    let Some(mut sanitized) = (unsafe { desc.as_ref() }).copied() else {
        return E_INVALIDARG;
    };
    // SAFETY: `SerializeVersionedFn` matches `D3D12SerializeVersionedRootSignature`.
    let Some(func) = (unsafe { HOST_SERIALIZE_VERSIONED.resolve() }) else {
        tracing::warn!("host System32 d3d12.dll lacks D3D12SerializeVersionedRootSignature");
        return E_NOTIMPL;
    };
    sanitized.inner_desc.flags = strip_console_only_flags(sanitized.inner_desc.flags);
    // SAFETY: `sanitized` lives on stack for the call; output pointers are caller-owned.
    unsafe { func(&sanitized, out_blob, out_error) }
}

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer`.
pub extern "system" fn create_deserializer(
    blob_ptr: *const u8,
    blob_len: usize,
    iid: *const Iid,
    out_deserializer: *mut *mut c_void,
) -> HRESULT {
    if blob_ptr.is_null() || out_deserializer.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `CreateDeserializerFn` matches `D3D12CreateRootSignatureDeserializer`.
    let Some(func) = (unsafe { HOST_DESERIALIZER.resolve() }) else {
        tracing::warn!("host System32 d3d12.dll lacks D3D12CreateRootSignatureDeserializer");
        return E_NOTIMPL;
    };
    // SAFETY: Forwarded caller buffer and output pointer.
    unsafe { func(blob_ptr, blob_len, iid, out_deserializer) }
}

/// Heap-owned COM wrapper retaining the serialized root-signature bytecode.
#[repr(C)]
struct RootSignatureObj {
    header: Object,
    bytecode: Vec<u8>,
}

/// Device vtable slot 16 (`ID3D12Device::CreateRootSignature`).
pub(crate) extern "system" fn create(
    _: This,
    _node_mask: u32,
    blob_ptr: *const u8,
    blob_len: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob_ptr.is_null() || blob_len == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(blob_len, "creating emulated root signature object");
    if out.is_null() {
        return crate::signature::probe(iid, &ROOT_SIGNATURE_IIDS);
    }
    // SAFETY: Caller supplies `blob_len` readable bytes for the duration of creation.
    let bytecode = unsafe { std::slice::from_raw_parts(blob_ptr, blob_len) }.to_vec();
    let instance = Box::new(RootSignatureObj {
        header: Object::new(&ROOT_SIG_VTABLE),
        bytecode,
    });
    object::hand_out(ROOT_SIGNATURE, instance, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "system" fn root_query_interface(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let target = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, target, out)
}

extern "system" fn root_release(this: This) -> u32 {
    object::release_boxed::<RootSignatureObj>(this)
}

const fn build_root_vtable() -> Table<24> {
    let mut vt = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    vt[0] = root_query_interface as *const ();
    vt[2] = root_release as *const ();
    vt[7] = object::parent_device as *const ();
    Table(vt)
}

static ROOT_SIG_VTABLE: Table<24> = build_root_vtable();

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{E_NOINTERFACE, E_POINTER, S_FALSE, S_OK};
    use std::ptr::{null, null_mut};

    #[test]
    fn console_flag_sanitization_leaves_low_24_bits_intact() {
        let raw = 0xFFAB_CDEF;
        assert_eq!(strip_console_only_flags(raw), 0x00AB_CDEF);
        assert_eq!(strip_console_only_flags(0x0012_3456), 0x0012_3456);
    }

    #[test]
    fn null_arguments_fail_before_loading_host_dll() {
        assert_eq!(serialize(null(), 1, null_mut(), null_mut()), E_INVALIDARG);
        assert_eq!(
            serialize_versioned(null(), null_mut(), null_mut()),
            E_INVALIDARG
        );
        assert_eq!(create_deserializer(&0, 1, null(), null_mut()), E_INVALIDARG);
        assert_eq!(
            create_deserializer(null(), 0, null(), &mut null_mut()),
            E_INVALIDARG
        );
    }

    #[test]
    fn root_signature_copies_bytecode_and_respects_com_contracts() {
        assert_eq!(
            object::guid_text(&ROOT_SIGNATURE_IIDS[0]),
            "c54a6b66-72df-4ee8-8be5-a946a1429214"
        );
        let mut src = [10u8, 20, 30, 40];
        let invoke = |len, iid, out| create(null(), 0, src.as_ptr(), len, iid, out);
        let root_iid = &ROOT_SIGNATURE_IIDS[0];
        let mut handle = null();

        assert_eq!(invoke(0, root_iid, null_mut()), E_INVALIDARG);
        assert_eq!(invoke(src.len(), root_iid, null_mut()), S_FALSE);
        assert_eq!(invoke(src.len(), null(), null_mut()), E_POINTER);
        assert_eq!(invoke(src.len(), null(), &mut handle), E_NOINTERFACE);
        assert!(handle.is_null());

        assert_eq!(invoke(src.len(), root_iid, &mut handle), S_OK);
        src.fill(0);
        // SAFETY: `handle` points to a live `RootSignatureObj`.
        let stored = unsafe { &(*handle.cast::<RootSignatureObj>()).bytecode };
        assert_eq!(stored.as_slice(), &[10, 20, 30, 40]);

        let mut child_view = null();
        assert_eq!(
            root_query_interface(handle, &PAGEABLE_IIDS[1], &mut child_view),
            S_OK
        );
        assert_eq!(child_view, handle);
        assert_eq!(root_release(child_view), 1);
        assert_eq!(root_release(handle), 0);
    }
}
