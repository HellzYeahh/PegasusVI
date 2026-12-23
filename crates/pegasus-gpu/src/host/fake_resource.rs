//! A stand-in buffer for unit tests: a COM object shaped like a D3D12
//! resource that answers reference counting and the GPU address and
//! nothing else. Enough to make host copies of pieces
//! (`crate::shadow::Shadow::pieces`) that tests use as keys: steps and
//! batches name copies by pointer, and no test here reads or writes the
//! copy's bytes.

use std::ffi::c_void;
use std::mem::offset_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
use windows::Win32::Graphics::Direct3D12::{ID3D12Resource, ID3D12Resource_Vtbl};
use windows::core::{GUID, HRESULT, IUnknown, Interface as _};

/// Pointer-sized entries in the resource's method table.
const ENTRIES: usize = size_of::<ID3D12Resource_Vtbl>() / size_of::<*const ()>();

#[repr(C)]
struct Stand {
    table: *const [*const (); ENTRIES],
    count: AtomicU32,
    address: u64,
}

/// # Safety
/// `me` points at a live `Stand`.
unsafe fn stand<'a>(me: *mut c_void) -> &'a Stand {
    // SAFETY: promised by the caller.
    unsafe { &*me.cast::<Stand>() }
}

unsafe extern "system" fn query_interface(
    me: *mut c_void,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: `out` is non-null; `iid` is a valid GUID pointer per COM ABI.
    unsafe {
        if !iid.is_null() && *iid == IUnknown::IID {
            hold(me);
            *out = me;
            S_OK
        } else {
            *out = std::ptr::null_mut();
            E_NOINTERFACE
        }
    }
}

unsafe extern "system" fn hold(me: *mut c_void) -> u32 {
    // SAFETY: COM calls on a live object.
    unsafe { stand(me) }.count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn let_go(me: *mut c_void) -> u32 {
    // SAFETY: COM calls on a live object.
    let left = unsafe { stand(me) }.count.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last holder; the object came from `Box::into_raw`.
        drop(unsafe { Box::from_raw(me.cast::<Stand>()) });
    }
    left
}

unsafe extern "system" fn card_address(me: *mut c_void) -> u64 {
    // SAFETY: COM calls on a live object.
    unsafe { stand(me) }.address
}

/// Any method the stand-in does not answer: a test that reaches one is
/// testing more than this object can stand for.
unsafe extern "system" fn unanswered(_me: *mut c_void) -> usize {
    panic!("the stand-in resource was asked for a method it does not answer");
}

struct Table([*const (); ENTRIES]);
// SAFETY: a table of function pointers that never changes.
unsafe impl Sync for Table {}

static TABLE: Table = Table({
    let mut entries = [unanswered as *const (); ENTRIES];
    entries[0] = query_interface as *const ();
    entries[1] = hold as *const ();
    entries[2] = let_go as *const ();
    entries[offset_of!(ID3D12Resource_Vtbl, GetGPUVirtualAddress) / size_of::<*const ()>()] =
        card_address as *const ();
    entries
});

/// A stand-in resource whose GPU address is `address`.
pub(crate) fn stand_in(address: u64) -> ID3D12Resource {
    let raw = Box::into_raw(Box::new(Stand {
        table: &raw const TABLE.0,
        count: AtomicU32::new(1),
        address,
    }));
    // SAFETY: a COM-shaped object holding the one reference handed over.
    unsafe { ID3D12Resource::from_raw(raw.cast()) }
}

/// A host copy of pieces over title addresses `[start, start + len)` on a
/// stand-in buffer: a key for steps and batches, never read or written.
pub(crate) fn key_copy(start: u64, len: u64) -> Arc<crate::shadow::Shadow> {
    Arc::new(crate::shadow::Shadow::pieces(
        stand_in(0x1_0000_0000 + start),
        start,
        len,
    ))
}
