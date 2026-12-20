//! Xbox Game Runtime (`xgameruntime.dll`) COM provider broker and shared ABI helpers.
//!
//! Retail titles link a thin runtime bootstrap stub that dynamically loads
//! `xgameruntime.dll`, resolves the lifecycle exports and `QueryApiImpl`, and
//! requests static COM-style provider tables keyed by `(provider_guid, interface_guid)`.
//! Every provider served here models an offline single-user console with zero
//! outbound network or Xbox Live dependency.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::borrow::Cow;
use std::collections::HashSet;
use std::ffi::{CStr, c_char, c_void};
use std::fmt;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use super::{display, speech, storage, xasync};
use super::{xgame, xgamesave, xgameui, xnetworking};
use super::{xpackage, xstore, xsystem, xuser};
use crate::{HleModule, hle_export};

/// Win32 / COM result status code.
pub type HRESULT = i32;

/// Operation succeeded.
pub const S_OK: HRESULT = 0;

/// `HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)`.
pub const NOT_SUPPORTED: HRESULT = 0x8007_0032_u32 as i32;

/// Trailing 8-byte RFC 4122 clock-sequence + node segment of a [`Guid`].
pub type GuidData4 = [u8; 8];

/// Windows binary-compatible GUID (`16` bytes, mixed-endian layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: GuidData4,
}
const _: () = assert!(size_of::<Guid>() == 16);

impl Guid {
    /// Builds a GUID directly from raw mixed-endian components.
    pub const fn new(data1: u32, data2: u16, data3: u16, data4: GuidData4) -> Guid {
        Self {
            data1,
            data2,
            data3,
            data4,
        }
    }

    /// Builds a GUID using standard five-group RFC 4122 notation (`8-4-4-4-12`).
    pub(super) const fn from_groups(
        time_low: u32,
        time_mid: u16,
        time_hi_ver: u16,
        clock_seq: u16,
        node: [u8; 6],
    ) -> Self {
        let [hi, lo] = clock_seq.to_be_bytes();
        Self {
            data1: time_low,
            data2: time_mid,
            data3: time_hi_ver,
            data4: [hi, lo, node[0], node[1], node[2], node[3], node[4], node[5]],
        }
    }
}

impl fmt::Display for Guid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [b0, b1, b2, b3, b4, b5, b6, b7] = self.data4;
        write!(
            f,
            "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
            self.data1, self.data2, self.data3, b0, b1, b2, b3, b4, b5, b6, b7
        )
    }
}

/// Static COM-like interface instance returned by `QueryApiImpl`.
///
/// The first machine word is the vtable pointer expected by title thunks.
/// Because all provider singletons have `'static` storage duration, `AddRef`
/// and `Release` are constant no-ops.
#[repr(C)]
pub struct Object {
    vtable_ptr: *const *const (),
    domain_name: &'static str,
}

// SAFETY: `vtable_ptr` points strictly to immutable function pointers in static memory.
unsafe impl Sync for Object {}

impl Object {
    pub const fn new<const N: usize>(
        domain_name: &'static str,
        methods: &'static Methods<N>,
    ) -> Object {
        Self {
            vtable_ptr: methods.0.as_ptr(),
            domain_name,
        }
    }
}

/// Fixed-size COM vtable backing a runtime provider object.
pub struct Methods<const N: usize>(pub [*const (); N]);

// SAFETY: Every entry is a static function address.
unsafe impl<const N: usize> Sync for Methods<N> {}

/// `(provider_guid, interface_guid, singleton)` registration tuple.
pub type Interface = (Guid, Guid, &'static Object);

/// Non-owning COM `AddRef` / `Release` implementation for static runtime objects.
pub extern "system" fn add_ref(_: *const Object) -> u32 {
    1
}

/// Fallback COM method slot for unimplemented interface entries.
pub extern "system" fn missing<const SLOT: usize>(this: *const Object) -> HRESULT {
    // SAFETY: Invoked exclusively via vtables owned by `Object` singletons.
    let area = unsafe { (*this).domain_name };
    let byte_offset = SLOT * size_of::<*const ()>();
    tracing::warn!(
        area,
        vtable_offset = format_args!("{byte_offset:#x}"),
        "xgameruntime unimplemented COM slot called"
    );
    xasync::E_NOTIMPL
}

macro_rules! build_missing_stubs {
    ($($slot:literal),+ $(,)?) => {
        const MISSING_SLOT_TABLE: &[*const ()] = &[
            $(missing::<$slot> as *const ()),+
        ];
    };
}

build_missing_stubs!(
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73,
    74, 75, 76, 77, 78, 79,
);

/// Compile-time vtable assembler indexed by x64 byte offset (`0x18`, `0x20`, ...).
///
/// Pre-fills `IUnknown` (`QueryInterface` as `missing::<0>`, `AddRef` and `Release`
/// as `add_ref`) and assigns `missing::<slot>` to every unbound slot.
pub(super) struct VtableBuilder<const N: usize> {
    slots: [*const (); N],
}

impl<const N: usize> VtableBuilder<N> {
    pub(super) const fn with_iunknown() -> Self {
        assert!(N >= 3 && N <= MISSING_SLOT_TABLE.len());
        let mut slots = [ptr::null(); N];
        let mut index = 0;
        while index < N {
            slots[index] = MISSING_SLOT_TABLE[index];
            index += 1;
        }
        slots[1] = add_ref as *const ();
        slots[2] = add_ref as *const ();
        Self { slots }
    }

    /// Binds a function pointer to the vtable entry at `byte_offset`.
    pub(super) const fn bind(mut self, byte_offset: usize, func: *const ()) -> Self {
        assert!(byte_offset % 8 == 0);
        let slot = byte_offset / 8;
        assert!(slot >= 3 && slot < N);
        self.slots[slot] = func;
        self
    }

    pub(super) const fn finish(self) -> Methods<N> {
        Methods(self.slots)
    }
}

/// Writes `value` into an ABI output pointer, returning `E_INVALIDARG` when null.
pub fn put<T>(dest: *mut T, value: T) -> HRESULT {
    match NonNull::new(dest) {
        Some(target) => {
            // SAFETY: Caller supplies writable storage sized for `T`.
            unsafe { target.as_ptr().write(value) };
            S_OK
        }
        None => xasync::E_INVALIDARG,
    }
}

/// Copies a UTF-8 string plus trailing NUL byte into a title-supplied buffer.
///
/// Leaves both `buffer` and `used` untouched when capacity is insufficient.
pub fn put_string(value: &str, capacity: usize, dst: *mut u8, written: *mut usize) -> HRESULT {
    let raw = value.as_bytes();
    let required = raw.len().saturating_add(1);
    if dst.is_null() || capacity < required {
        return xasync::E_NOT_SUFFICIENT_BUFFER;
    }
    // SAFETY: `capacity >= raw.len() + 1` and `dst` is non-null.
    unsafe {
        ptr::copy_nonoverlapping(raw.as_ptr(), dst, raw.len());
        dst.add(raw.len()).write(0);
    }
    if !written.is_null() {
        return put(written, required);
    }
    S_OK
}

/// Borrows a C string from title memory for the duration of a closure.
pub(super) fn with_text<R>(raw: *const c_char, visit: impl FnOnce(Option<Cow<'_, str>>) -> R) -> R {
    if raw.is_null() {
        return visit(None);
    }
    // SAFETY: Title supplies a NUL-terminated byte sequence valid across the call.
    let decoded = unsafe { CStr::from_ptr(raw) }.to_string_lossy();
    visit(Some(decoded))
}

/// Clones a title C string into an owned Rust `String`, returning `None` for null.
pub fn text(raw: *const c_char) -> Option<String> {
    with_text(raw, |borrowed| borrowed.map(Cow::into_owned))
}

/// Allocates a monotonically increasing non-zero callback registration token.
pub fn token() -> u64 {
    static TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);
    TOKEN_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// Shared no-op callback registration thunk for offline events that never fire.
pub(super) extern "system" fn register(
    _: *const Object,
    _: *const c_void,
    _: *mut c_void,
    _: *const c_void,
    out: *mut u64,
) -> HRESULT {
    put(out, token())
}

/// Shared no-op callback unregistration thunk matching [`register`].
pub(super) extern "system" fn unregister(_: *const Object, _: u64, _: bool) -> bool {
    true
}

const PROVIDER_GROUPS: &[&[&[Interface]]] = &[
    &[xasync::INTERFACES, xuser::INTERFACES, xsystem::INTERFACES],
    &[
        xgame::INTERFACES,
        xgameui::INTERFACES,
        display::INTERFACES,
        speech::INTERFACES,
    ],
    &[
        storage::INTERFACES,
        xgamesave::INTERFACES,
        xpackage::INTERFACES,
        xstore::INTERFACES,
        xnetworking::INTERFACES,
    ],
];

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn find_interface(provider: Guid, iid: Guid) -> Option<&'static Object> {
    for group in PROVIDER_GROUPS {
        for table in *group {
            for &(entry_provider, entry_iid, object) in *table {
                if entry_provider == provider && entry_iid == iid {
                    return Some(object);
                }
            }
        }
    }
    None
}

/// Records an unsupported `(provider, iid)` query once while dropping the lock
/// before any tracing subscriber runs.
fn record_unsupported_query(pair: (Guid, Guid)) -> bool {
    static SEEN_UNSUPPORTED: Mutex<Option<HashSet<(Guid, Guid)>>> = Mutex::new(None);
    let mut guard = lock_unpoisoned(&SEEN_UNSUPPORTED);
    guard.get_or_insert_with(HashSet::new).insert(pair)
}

/// Records a diagnostic callsite chain once and releases its lock before returning
/// so reentrant tracing subscribers can safely call back into the runtime.
#[cfg(any(feature = "diagnostics", test))]
fn record_unique_callsite(chain: &str) -> bool {
    static SEEN_CALLSITES: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let mut guard = lock_unpoisoned(&SEEN_CALLSITES);
    let set = guard.get_or_insert_with(HashSet::new);
    if set.contains(chain) {
        return false;
    }
    set.insert(chain.to_owned())
}

pub extern "system" fn XGameRuntimeInitialize() -> HRESULT {
    tracing::debug!("xgameruntime initialize");
    S_OK
}

pub extern "system" fn XGameRuntimeUninitialize() {
    tracing::debug!("xgameruntime uninitialize");
}

pub extern "system" fn InitializeApiImpl(abi_version: u64, abi_build: u64) -> HRESULT {
    tracing::debug!(
        version = abi_version,
        build = abi_build,
        "xgameruntime InitializeApiImpl"
    );
    S_OK
}

pub extern "system" fn InitializeApiImplEx(
    abi_version: u64,
    abi_build: u64,
    init_flags: u64,
) -> HRESULT {
    tracing::debug!(
        version = abi_version,
        build = abi_build,
        flags = init_flags,
        "xgameruntime InitializeApiImplEx"
    );
    S_OK
}

pub extern "system" fn InitializeApiImplEx2(
    abi_version: u64,
    abi_build: u64,
    init_flags: u64,
    init_options: *const c_void,
) -> HRESULT {
    tracing::debug!(
        version = abi_version,
        build = abi_build,
        flags = init_flags,
        options = ?init_options,
        "xgameruntime InitializeApiImplEx2"
    );
    S_OK
}

pub extern "system" fn UninitializeApiImpl() {
    tracing::debug!("xgameruntime UninitializeApiImpl");
}

/// Resolves an implemented `(provider, iid)` runtime interface singleton.
pub extern "system" fn QueryApiImpl(
    provider_guid: *const Guid,
    interface_guid: *const Guid,
    out_interface: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: Caller supplies readable GUID pointers or null.
    let (Some(&provider_id), Some(&interface_id)) = (unsafe { provider_guid.as_ref() }, unsafe {
        interface_guid.as_ref()
    }) else {
        return NOT_SUPPORTED;
    };

    #[cfg(feature = "diagnostics")]
    if tracing::enabled!(tracing::Level::DEBUG) {
        let chain = super::kernel::callers();
        if record_unique_callsite(&chain) {
            tracing::debug!(
                provider = %provider_id,
                iid = %interface_id,
                caller = %chain,
                "xgameruntime QueryApiImpl new callsite"
            );
        }
    }

    if !out_interface.is_null() {
        if let Some(singleton) = find_interface(provider_id, interface_id) {
            return put(out_interface, ptr::from_ref(singleton).cast_mut().cast());
        }
    }

    if record_unsupported_query((provider_id, interface_id)) {
        tracing::warn!(
            provider = %provider_id,
            iid = %interface_id,
            "xgameruntime unsupported API provider/IID"
        );
    }
    NOT_SUPPORTED
}

pub extern "system" fn XErrorReport(hr: HRESULT, message: *const c_char) {
    with_text(message, |decoded| {
        let text_msg = decoded.unwrap_or_default();
        tracing::warn!(
            hresult = format_args!("{:#010x}", hr as u32),
            message = %text_msg,
            "title XErrorReport diagnostic"
        );
    });
}

pub(crate) fn module() -> HleModule {
    let exports = vec![
        hle_export!(QueryApiImpl),
        hle_export!(XErrorReport),
        hle_export!(InitializeApiImpl),
        hle_export!(InitializeApiImplEx),
        hle_export!(InitializeApiImplEx2),
        hle_export!(UninitializeApiImpl),
        hle_export!(XGameRuntimeInitialize),
        hle_export!(XGameRuntimeUninitialize),
    ];
    HleModule {
        name: "xgameruntime",
        dlls: &["xgameruntime.dll"],
        exports,
    }
}

#[cfg(test)]
mod runtime_broker_tests {
    use super::*;
    use std::ptr::{null, null_mut};

    #[test]
    fn guid_formatting_matches_rfc4122_layout() {
        let from_groups = Guid::from_groups(
            0x973a_344e,
            0x24bf,
            0x4d0f,
            0x8457,
            [0x56, 0xc5, 0x34, 0x89, 0x2b, 0x29],
        );
        assert_eq!(from_groups, xgame::TITLE_PROVIDER);
        assert_eq!(
            from_groups.to_string(),
            "973a344e-24bf-4d0f-8457-56c534892b29"
        );
    }

    #[test]
    fn callsite_deduplication_tracks_full_chains() {
        assert!(record_unique_callsite("boot -> init -> alpha"));
        assert!(record_unique_callsite("boot -> init -> beta"));
        assert!(!record_unique_callsite("boot -> init -> alpha"));
    }

    #[test]
    fn query_requires_exact_provider_iid_pair_and_output_slot() {
        let mut resolved = null_mut();
        for table in [
            xsystem::INTERFACES,
            xgame::INTERFACES,
            xnetworking::INTERFACES,
            xgameui::INTERFACES,
        ] {
            for &(provider, iid, expected) in table {
                assert_eq!(QueryApiImpl(&provider, &iid, &mut resolved), S_OK);
                assert_eq!(resolved.cast_const(), ptr::from_ref(expected).cast());
            }
        }
        let saved = resolved;
        let title_provider = &xgame::TITLE_PROVIDER;
        assert_eq!(
            QueryApiImpl(title_provider, title_provider, &mut resolved),
            NOT_SUPPORTED
        );
        assert_eq!(
            QueryApiImpl(null(), title_provider, &mut resolved),
            NOT_SUPPORTED
        );
        assert_eq!(
            QueryApiImpl(title_provider, &xgame::TITLE_IID, null_mut()),
            NOT_SUPPORTED
        );
        assert_eq!(resolved, saved);
    }

    #[test]
    fn put_string_preserves_outputs_on_short_capacity_and_decodes_lossy() {
        let mut scratch = [0x55u8; 5];
        let mut written = 77usize;
        assert_eq!(
            put_string("xbox", 4, scratch.as_mut_ptr(), &mut written),
            xasync::E_NOT_SUFFICIENT_BUFFER
        );
        assert_eq!(scratch, [0x55; 5]);
        assert_eq!(written, 77);

        assert_eq!(
            put_string("xbox", 5, scratch.as_mut_ptr(), &mut written),
            S_OK
        );
        assert_eq!(&scratch, b"xbox\0");
        assert_eq!(written, 5);

        assert_eq!(put_string("ok", 3, scratch.as_mut_ptr(), null_mut()), S_OK);
        assert_eq!(&scratch[..3], b"ok\0");
        assert_eq!(text(null()), None);
        assert_eq!(text(c"\xfe".as_ptr()).as_deref(), Some("\u{fffd}"));
    }

    #[test]
    fn vtable_builder_binds_iunknown_and_requested_offsets() {
        extern "system" fn dummy(_: *const Object) -> HRESULT {
            S_OK
        }
        let table = VtableBuilder::<5>::with_iunknown()
            .bind(0x20, dummy as *const ())
            .finish();
        assert_eq!(table.0[0], missing::<0> as *const ());
        assert_eq!(table.0[1], add_ref as *const ());
        assert_eq!(table.0[2], add_ref as *const ());
        assert_eq!(table.0[3], missing::<3> as *const ());
        assert_eq!(table.0[4], dummy as *const ());
    }
}
