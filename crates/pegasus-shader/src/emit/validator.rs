//! Offline `IDxcValidator` wrapper backed by `dxil.dll` for corpus verification.
//! Runtime translation bypasses `dxil.dll` because [`container::hash`] signs emitted
//! DXBC containers directly.
//!
//! The DLL is found at `PEGASUS_DXIL` if set, else the newest Windows SDK's
//! `bin\<version>\x64\dxil.dll`, else wherever `LoadLibrary` finds it.

use std::ffi::c_void;
use std::path::PathBuf;

use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

type Hresult = i32;

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

const CLSID_DXC_VALIDATOR: Guid = Guid(
    0x8ca3_e215,
    0xf728,
    0x4cf3,
    [0x8c, 0xdd, 0x88, 0xaf, 0x91, 0x75, 0x87, 0xa1],
);
const IID_IDXC_VALIDATOR: Guid = Guid(
    0xa6e8_2bd2,
    0x1fd7,
    0x4826,
    [0x98, 0x11, 0x28, 0x57, 0xe7, 0x97, 0xf4, 0x9a],
);
/// `DxcValidatorFlags_InPlaceEdit`: sign the container we pass.
const IN_PLACE_EDIT: u32 = 1;

type CreateInstance =
    unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> Hresult;

/// COM object: a pointer to a table of method pointers.
type Object = *mut *const usize;

unsafe fn method<F: Copy>(obj: Object, slot: usize) -> F {
    // SAFETY: the caller supplies the exact function pointer type for this
    // interface slot. Read the pointer directly from its vtable entry.
    const { assert!(size_of::<F>() == size_of::<usize>()) };
    unsafe { (*obj).add(slot).cast::<F>().read() }
}

/// One reference returned by a successful DXC call.
struct Owned(Object);

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: slot 2 of every COM interface is Release.
        unsafe { method::<unsafe extern "system" fn(Object) -> u32>(self.0, 2)(self.0) };
    }
}

/// An `IDxcBlob` over our bytes: QueryInterface, AddRef, Release,
/// GetBufferPointer, GetBufferSize. Lives on the caller's stack.
#[repr(C)]
struct Blob {
    vtable: *const BlobVtable,
    data: *mut u8,
    len: usize,
}

/// IUnknown and IDxcBlob, as raw GUID bytes.
const IUNKNOWN: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0xc0, 0, 0, 0, 0, 0, 0, 0x46];
const IDXC_BLOB: [u8; 16] = [
    0x08, 0xfb, 0xa5, 0x8b, 0x95, 0x51, 0xe2, 0x40, 0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02,
];

unsafe extern "system" fn blob_qi(
    this: *mut Blob,
    iid: *const [u8; 16],
    out: *mut *mut c_void,
) -> Hresult {
    const E_POINTER: Hresult = 0x8000_4003u32 as i32;
    // SAFETY: non-null COM arguments designate a writable output slot
    // and a readable IID for the duration of this call.
    let Some(out) = (unsafe { out.as_mut() }) else {
        return E_POINTER;
    };
    *out = std::ptr::null_mut();
    match unsafe { iid.as_ref() } {
        None => E_POINTER,
        Some(&IUNKNOWN | &IDXC_BLOB) => {
            *out = this.cast();
            0
        }
        _ => 0x8000_4002u32 as i32, // E_NOINTERFACE
    }
}

unsafe extern "system" fn blob_ref(_: *mut Blob) -> u32 {
    1
}
unsafe extern "system" fn blob_ptr(this: *mut Blob) -> *mut u8 {
    // SAFETY: `this` is our blob.
    unsafe { (*this).data }
}
unsafe extern "system" fn blob_len(this: *mut Blob) -> usize {
    // SAFETY: `this` is our blob.
    unsafe { (*this).len }
}

#[repr(C)]
struct BlobVtable {
    qi: unsafe extern "system" fn(*mut Blob, *const [u8; 16], *mut *mut c_void) -> Hresult,
    add_ref: unsafe extern "system" fn(*mut Blob) -> u32,
    release: unsafe extern "system" fn(*mut Blob) -> u32,
    ptr: unsafe extern "system" fn(*mut Blob) -> *mut u8,
    len: unsafe extern "system" fn(*mut Blob) -> usize,
}

static BLOB_VTABLE: BlobVtable = BlobVtable {
    qi: blob_qi,
    add_ref: blob_ref,
    release: blob_ref,
    ptr: blob_ptr,
    len: blob_len,
};

pub struct Validator {
    object: Owned,
}

// SAFETY: the validator object is free-threaded (DXC's validator has no
// thread affinity); calls are serialised by `&mut self`.
unsafe impl Send for Validator {}

fn sdk_validator(bin: &std::path::Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(bin).ok()?;
    entries
        .filter_map(Result::ok)
        .map(|entry| entry.path().join(r"x64\dxil.dll"))
        .filter(|dll| dll.exists())
        .max()
}

fn validator_path(
    mut setting: impl FnMut(&str) -> Option<std::ffi::OsString>,
    mut discover: impl FnMut(&std::path::Path) -> Option<PathBuf>,
) -> Option<PathBuf> {
    if let Some(explicit) = setting("PEGASUS_DXIL") {
        return Some(explicit.into());
    }
    if let Some(root) = setting("WindowsSdkDir")
        && let Some(dll) = discover(&PathBuf::from(root).join("bin"))
    {
        return Some(dll);
    }
    let programs = setting("ProgramFiles(x86)").or_else(|| setting("ProgramFiles"))?;
    discover(&PathBuf::from(programs).join(r"Windows Kits\10\bin"))
}

impl Validator {
    /// Where `dxil.dll` is looked for.
    pub fn default_path() -> Option<PathBuf> {
        validator_path(crate::env_var_os, sdk_validator)
    }

    /// Loads `path`'s validator (or `dxil.dll` from the DLL search path).
    pub fn load(path: Option<&std::path::Path>) -> Result<Self, String> {
        let file = path.unwrap_or_else(|| std::path::Path::new("dxil.dll"));
        let mut name: Vec<u16> = file.to_string_lossy().encode_utf16().collect();
        name.push(0);
        // SAFETY: name is terminated. Keep the module loaded for the COM vtable.
        let module = std::ptr::NonNull::new(unsafe { LoadLibraryW(name.as_ptr()) })
            .ok_or_else(|| format!("cannot load {}", String::from_utf16_lossy(&name)))?;
        // SAFETY: the named DXC export has the CreateInstance ABI.
        unsafe {
            let entry = GetProcAddress(module.as_ptr(), c"DxcCreateInstance".as_ptr().cast());
            Self::from_export(entry)
        }
    }

    // A present export must be DxcCreateInstance from a module that stays loaded.
    unsafe fn from_export(entry: windows_sys::Win32::Foundation::FARPROC) -> Result<Self, String> {
        let Some(entry) = entry else {
            return Err("dxil.dll lacks DxcCreateInstance".into());
        };
        let mut object = std::ptr::null_mut();
        // SAFETY: the caller guarantees the ABI. Only success transfers a reference.
        let hr = unsafe {
            let factory: CreateInstance = std::mem::transmute(entry);
            factory(&CLSID_DXC_VALIDATOR, &IID_IDXC_VALIDATOR, &mut object)
        };
        if hr >= 0 && !object.is_null() {
            Ok(Self {
                object: Owned(object.cast()),
            })
        } else {
            Err(format!("DxcCreateInstance(validator) failed: {hr:#x}"))
        }
    }

    /// Validates `container` and signs it in place; the error text if it
    /// is rejected.
    pub fn validate(&mut self, container: &mut [u8]) -> Result<(), String> {
        let mut blob = Blob {
            vtable: &BLOB_VTABLE,
            data: container.as_mut_ptr(),
            len: container.len(),
        };
        // SAFETY: Validate is slot 3. The input blob and its mutable
        // backing slice outlive the operation and the returned interfaces.
        let mut result = std::ptr::null_mut();
        let hr = unsafe {
            let validate: unsafe extern "system" fn(
                Object,
                *mut Blob,
                u32,
                *mut Object,
            ) -> Hresult = method(self.object.0, 3);
            validate(self.object.0, &mut blob, IN_PLACE_EDIT, &mut result)
        };
        if hr < 0 || result.is_null() {
            return Err(format!("Validate failed: {hr:#x}"));
        }
        let operation = Owned(result);
        let mut status = 0;
        // SAFETY: IDxcOperationResult::GetStatus (slot 3).
        let hr = unsafe {
            let get: unsafe extern "system" fn(Object, *mut Hresult) -> Hresult =
                method(operation.0, 3);
            get(operation.0, &mut status)
        };
        if hr < 0 {
            return Err(format!("GetStatus failed: {hr:#x}"));
        }
        if status >= 0 {
            return Ok(());
        }
        // SAFETY: operation is a live IDxcOperationResult.
        Err(unsafe { diagnostic(operation.0) }.unwrap_or_else(|| format!("rejected ({status:#x})")))
    }
}

unsafe fn diagnostic(operation: Object) -> Option<String> {
    let mut errors = std::ptr::null_mut();
    // SAFETY: slot 5 returns an owned error blob on success, if available.
    unsafe {
        let get: unsafe extern "system" fn(Object, *mut Object) -> Hresult = method(operation, 5);
        if get(operation, &mut errors) < 0 || errors.is_null() {
            return None;
        }
        let blob = Owned(errors);
        let ptr: unsafe extern "system" fn(Object) -> *const u8 = method(blob.0, 3);
        let len: unsafe extern "system" fn(Object) -> usize = method(blob.0, 4);
        let data = ptr(blob.0);
        let size = len(blob.0);
        if data.is_null() || size == 0 || size > isize::MAX as usize {
            return None;
        }
        // IDxcBlob keeps the reported buffer readable until Release.
        let bytes = std::slice::from_raw_parts(data, size);
        let message = String::from_utf8_lossy(bytes);
        let text = message.trim_end_matches('\0').trim();
        (!text.is_empty()).then(|| text.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validator_discovery_prefers_override_then_sdk_then_standard_kits() {
        let settings = |key: &str| match key {
            "WindowsSdkDir" => Some("relocated".into()),
            "ProgramFiles(x86)" => Some("programs".into()),
            _ => None,
        };
        let explicit = validator_path(
            |_| Some("override.dll".into()),
            |_| panic!("unexpected scan"),
        );
        assert_eq!(explicit, Some(PathBuf::from("override.dll")));
        let first = validator_path(settings, |bin| Some(bin.join("validator")));
        assert_eq!(first, Some(PathBuf::from(r"relocated\bin\validator")));
        let second = validator_path(settings, |bin| {
            bin.starts_with("programs").then(|| bin.to_owned())
        });
        assert_eq!(second, Some(PathBuf::from(r"programs\Windows Kits\10\bin")));
        assert_eq!(validator_path(settings, |_| None), None);
        assert_eq!(validator_path(|_| None, sdk_validator), None);
    }

    #[repr(C)]
    #[derive(Default)]
    struct Stub {
        table: *const usize,
        output: Object,
        hr: Hresult,
        status: Hresult,
        released: u32,
        data: *const u8,
        len: usize,
    }

    unsafe extern "system" fn release(obj: Object) -> u32 {
        unsafe { (*obj.cast::<Stub>()).released += 1 };
        0
    }

    unsafe extern "system" fn validate(
        obj: Object,
        input: *mut Blob,
        flags: u32,
        out: *mut Object,
    ) -> Hresult {
        unsafe {
            let stub = &*obj.cast::<Stub>();
            if flags == IN_PLACE_EDIT && blob_len(input) == 1 {
                *blob_ptr(input) = 42;
            }
            *out = stub.output;
            stub.hr
        }
    }

    unsafe extern "system" fn status(obj: Object, out: *mut Hresult) -> Hresult {
        unsafe {
            let stub = &*obj.cast::<Stub>();
            *out = stub.status;
            stub.hr
        }
    }

    unsafe extern "system" fn errors(obj: Object, out: *mut Object) -> Hresult {
        unsafe { *out = (*obj.cast::<Stub>()).output };
        0
    }

    unsafe extern "system" fn ptr(obj: Object) -> *const u8 {
        unsafe { (*obj.cast::<Stub>()).data }
    }

    unsafe extern "system" fn len(obj: Object) -> usize {
        unsafe { (*obj.cast::<Stub>()).len }
    }

    #[test]
    fn validation_and_operation_failures() {
        let release = release as *const () as usize;
        let validator = [0, 0, release, validate as *const () as usize];
        let result = [
            0,
            0,
            release,
            status as *const () as usize,
            0,
            errors as *const () as usize,
        ];
        let mut operation = Stub {
            table: result.as_ptr(),
            ..Stub::default()
        };
        let mut api = Stub {
            table: validator.as_ptr(),
            hr: -1,
            ..Stub::default()
        };
        let mut v = Validator {
            object: Owned((&raw mut api).cast()),
        };
        let mut bytes = [0u8];
        assert_eq!(
            v.validate(&mut bytes).unwrap_err(),
            "Validate failed: 0xffffffff"
        );
        api.hr = 0;
        assert_eq!(v.validate(&mut bytes).unwrap_err(), "Validate failed: 0x0");
        api.output = (&raw mut operation).cast();
        bytes[0] = 0;
        v.validate(&mut bytes).unwrap();
        assert_eq!(bytes, [42]);
        operation.hr = -2;
        assert_eq!(
            v.validate(&mut bytes).unwrap_err(),
            "GetStatus failed: 0xfffffffe"
        );
        operation.hr = 0;
        operation.status = -3;
        assert_eq!(v.validate(&mut bytes).unwrap_err(), "rejected (0xfffffffd)");
        let message = b" bad record \0";
        let messages = [
            0,
            0,
            release,
            ptr as *const () as usize,
            len as *const () as usize,
        ];
        let mut blob = Stub {
            table: messages.as_ptr(),
            data: message.as_ptr(),
            len: message.len(),
            ..Stub::default()
        };
        operation.output = (&raw mut blob).cast();
        assert_eq!(v.validate(&mut bytes).unwrap_err(), "bad record");
        blob.data = std::ptr::null();
        operation.output = (&raw mut blob).cast();
        assert_eq!(v.validate(&mut bytes).unwrap_err(), "rejected (0xfffffffd)");
        drop(v);
        assert_eq!((api.released, operation.released, blob.released), (1, 5, 2));
    }
}
