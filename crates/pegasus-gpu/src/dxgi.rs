//! Emulated DXGI hierarchy (`IDXGIDevice` -> `IDXGIAdapter` -> `IDXGIFactory` / `IDXGIOutput`).
//!
//! Exposes a single virtual console adapter with one 4K 60/120 Hz display output,
//! reachable from the D3D12.X device via `QueryInterface` using standard PC COM layouts.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::OnceLock;

use crate::device::parse_com_iid;
use crate::object::{
    self, ADAPTER, DXGI_DEVICE, E_INVALIDARG, FACTORY, HRESULT, Iid, MORE_DATA, NOT_FOUND, OUTPUT,
    Object, S_OK, Table, This,
};

/// `IDXGIDevice`, `IDXGIDevice1`, and `IDXGIDevice2` interface identifiers.
pub(crate) const DEVICE_IIDS: [Iid; 3] = [
    parse_com_iid("54ec77fa-1377-44e6-8c32-88fd5f44c84c"),
    parse_com_iid("77db970f-6276-48ba-ba28-070143b4392c"),
    parse_com_iid("05008617-fbfd-4051-a790-144884b4f6a9"),
];

/// `IDXGIAdapter`, `IDXGIAdapter1`, and `IDXGIAdapter2` interface identifiers.
const ADAPTER_IIDS: [Iid; 3] = [
    parse_com_iid("2411e7e1-12ac-4ccf-bd14-9798e8534dc0"),
    parse_com_iid("29038f61-3839-4626-91fd-086879011a05"),
    parse_com_iid("0aa1ae0a-fa0e-4b84-8644-e05ff8e5acb5"),
];

/// `IDXGIFactory`, `IDXGIFactory1`, and `IDXGIFactory2` interface identifiers.
const FACTORY_IIDS: [Iid; 3] = [
    parse_com_iid("7b7166ec-21c7-44ae-b21a-c9ae321ae369"),
    parse_com_iid("770aae78-f26f-4dba-a829-253c83d1b387"),
    parse_com_iid("50c83a1c-e072-4c48-87b0-3630fa36a6d0"),
];

/// `IDXGIOutput` interface identifier.
const OUTPUT_IIDS: [Iid; 1] = [parse_com_iid("ae02eedb-c735-4690-8d52-5a8dc20213aa")];

const AMD_VENDOR_ID: u32 = 0x1002;
const VIRTUAL_GPU_NAME: &[u8] = b"PegasusVI Virtual Console GPU";

/// Encodes an ASCII constant into a NUL-padded UTF-16 fixed buffer at compile time.
const fn ascii_to_utf16_array<const N: usize>(ascii: &[u8]) -> [u16; N] {
    assert!(ascii.len() < N, "UTF-16 label must leave space for NUL");
    let mut out = [0u16; N];
    let mut idx = 0;
    while idx < ascii.len() {
        out[idx] = ascii[idx] as u16;
        idx += 1;
    }
    out
}

/// Win32 `DXGI_ADAPTER_DESC` binary layout (`0x130` bytes).
#[repr(C)]
struct DxgiAdapterDesc {
    description: [u16; 128],
    vendor_id: u32,
    device_id: u32,
    sub_sys_id: u32,
    revision: u32,
    dedicated_video_memory: usize,
    dedicated_system_memory: usize,
    shared_system_memory: usize,
    adapter_luid: [u32; 2],
}

const _: () = assert!(size_of::<DxgiAdapterDesc>() == 0x130);

const BASE_ADAPTER_DESC: DxgiAdapterDesc = DxgiAdapterDesc {
    description: ascii_to_utf16_array::<128>(VIRTUAL_GPU_NAME),
    vendor_id: AMD_VENDOR_ID,
    device_id: 0,
    sub_sys_id: 0,
    revision: 0,
    dedicated_video_memory: 0,
    dedicated_system_memory: 0,
    shared_system_memory: 0,
    adapter_luid: [1, 0],
};

/// Console `DXGI_MODE_DESC` binary layout (32 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct DxgiModeDesc {
    width: u32,
    height: u32,
    refresh_rate: [u32; 2],
    format: u32,
    scanline_ordering: u32,
    scaling: u32,
    flags: u32,
}

const _: () = assert!(size_of::<DxgiModeDesc>() == 32);

static DXGI_DEVICE_OBJ: Object = Object::new(&DXGI_DEVICE_VTABLE);
static DXGI_ADAPTER_OBJ: Object = Object::new(&DXGI_ADAPTER_VTABLE);
static DXGI_FACTORY_OBJ: Object = Object::new(&DXGI_FACTORY_VTABLE);
static DXGI_OUTPUT_OBJ: Object = Object::new(&DXGI_OUTPUT_VTABLE);

/// Returns the singleton `IDXGIDevice` COM view paired with [`crate::device::device`].
pub(crate) fn device() -> This {
    &raw const DXGI_DEVICE_OBJ
}

#[inline]
fn answer_if_known(
    kind: usize,
    iid: *const Iid,
    accepted: &[Iid],
    target: This,
    out: *mut This,
) -> HRESULT {
    let matched = object::is(iid, accepted).then_some(target);
    object::answer(kind, iid, matched, out)
}

#[inline]
fn answer_single_child(
    kind: usize,
    index: u32,
    child_iid: &Iid,
    child_obj: This,
    out: *mut This,
) -> HRESULT {
    if index != 0 {
        return NOT_FOUND;
    }
    object::answer(kind, child_iid, Some(child_obj), out)
}

extern "system" fn dxgi_device_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let resolved = crate::device::device_interface(iid, crate::device::device(), this);
    object::answer(DXGI_DEVICE, iid, resolved, out)
}

extern "system" fn dxgi_device_get_parent(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    answer_if_known(
        DXGI_DEVICE,
        iid,
        &ADAPTER_IIDS,
        &raw const DXGI_ADAPTER_OBJ,
        out,
    )
}

extern "system" fn dxgi_device_get_adapter(_: This, out: *mut This) -> HRESULT {
    answer_single_child(
        DXGI_DEVICE,
        0,
        &ADAPTER_IIDS[0],
        &raw const DXGI_ADAPTER_OBJ,
        out,
    )
}

extern "system" fn adapter_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    answer_if_known(ADAPTER, iid, &ADAPTER_IIDS, this, out)
}

extern "system" fn adapter_get_parent(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    answer_if_known(
        ADAPTER,
        iid,
        &FACTORY_IIDS,
        &raw const DXGI_FACTORY_OBJ,
        out,
    )
}

extern "system" fn adapter_enum_outputs(_: This, index: u32, out: *mut This) -> HRESULT {
    answer_single_child(
        ADAPTER,
        index,
        &OUTPUT_IIDS[0],
        &raw const DXGI_OUTPUT_OBJ,
        out,
    )
}

extern "system" fn adapter_get_desc(_: This, out_desc: *mut DxgiAdapterDesc) -> HRESULT {
    if out_desc.is_null() {
        return E_INVALIDARG;
    }
    let (dedicated_video_memory, shared_system_memory) = crate::console::current().title_memory();
    let populated = DxgiAdapterDesc {
        dedicated_video_memory,
        shared_system_memory,
        ..BASE_ADAPTER_DESC
    };
    // SAFETY: Non-null `out_desc` provides writable storage for one `DxgiAdapterDesc`.
    unsafe { out_desc.write(populated) };
    S_OK
}

extern "system" fn factory_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    answer_if_known(FACTORY, iid, &FACTORY_IIDS, this, out)
}

extern "system" fn factory_enum_adapters(_: This, index: u32, out: *mut This) -> HRESULT {
    answer_single_child(
        FACTORY,
        index,
        &ADAPTER_IIDS[0],
        &raw const DXGI_ADAPTER_OBJ,
        out,
    )
}

extern "system" fn output_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    answer_if_known(OUTPUT, iid, &OUTPUT_IIDS, this, out)
}

extern "system" fn output_get_parent(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    answer_if_known(OUTPUT, iid, &ADAPTER_IIDS, &raw const DXGI_ADAPTER_OBJ, out)
}

fn virtual_display_dimensions() -> (u32, u32) {
    static LOGGED_DIMS: OnceLock<(u32, u32)> = OnceLock::new();
    *LOGGED_DIMS.get_or_init(|| {
        let dims = (3840u32, 2160u32);
        tracing::info!(
            width = dims.0,
            height = dims.1,
            "advertising virtual console DXGI display dimensions"
        );
        dims
    })
}

fn build_console_modes((width, height): (u32, u32)) -> [DxgiModeDesc; 2] {
    [60u32, 120u32].map(|hz| DxgiModeDesc {
        width,
        height,
        refresh_rate: [hz, 1],
        format: 0,
        scanline_ordering: 1, // DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE
        scaling: 0,
        flags: 0,
    })
}

/// Console `IDXGIOutput::GetDisplayModeListX` (vtable slot 21, offset `0xA8`).
/// Exposes 4K@60 Hz and 4K@120 Hz modes so the title enables 120 Hz pacing options.
extern "system" fn output_get_display_modes(
    _: This,
    _format: u32,
    _flags: u32,
    num_modes: *mut u32,
    desc_out: *mut DxgiModeDesc,
) -> HRESULT {
    if num_modes.is_null() {
        return E_INVALIDARG;
    }
    let list = build_console_modes(virtual_display_dimensions());
    let needed = list.len() as u32;
    if desc_out.is_null() {
        // SAFETY: `num_modes` is non-null and writable.
        unsafe { num_modes.write(needed) };
        return S_OK;
    }
    // SAFETY: `num_modes` holds caller buffer capacity and receives required count.
    let capacity = unsafe { num_modes.replace(needed) };
    if capacity < needed {
        return MORE_DATA;
    }
    // SAFETY: Caller confirmed room for all `list.len()` records.
    unsafe { desc_out.copy_from_nonoverlapping(list.as_ptr(), list.len()) };
    S_OK
}

const fn build_dxgi_device_vtable() -> Table<32> {
    let mut vt = object::missing_table::<DXGI_DEVICE, 32>();
    vt[0] = dxgi_device_query as *const ();
    vt[6] = dxgi_device_get_parent as *const ();
    vt[7] = dxgi_device_get_adapter as *const ();
    Table(vt)
}

const fn build_adapter_vtable() -> Table<24> {
    let mut vt = object::missing_table::<ADAPTER, 24>();
    vt[0] = adapter_query as *const ();
    vt[6] = adapter_get_parent as *const ();
    vt[7] = adapter_enum_outputs as *const ();
    vt[8] = adapter_get_desc as *const ();
    Table(vt)
}

const fn build_factory_vtable() -> Table<32> {
    let mut vt = object::missing_table::<FACTORY, 32>();
    vt[0] = factory_query as *const ();
    vt[7] = factory_enum_adapters as *const ();
    vt[12] = factory_enum_adapters as *const (); // EnumAdapters1
    Table(vt)
}

const fn build_output_vtable() -> Table<32> {
    let mut vt = object::missing_table::<OUTPUT, 32>();
    vt[0] = output_query as *const ();
    vt[6] = output_get_parent as *const ();
    vt[21] = output_get_display_modes as *const ();
    Table(vt)
}

static DXGI_DEVICE_VTABLE: Table<32> = build_dxgi_device_vtable();
static DXGI_ADAPTER_VTABLE: Table<24> = build_adapter_vtable();
static DXGI_FACTORY_VTABLE: Table<32> = build_factory_vtable();
static DXGI_OUTPUT_VTABLE: Table<32> = build_output_vtable();

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    #[test]
    fn dxgi_iids_match_published_uuids() {
        let pairs = [
            (DEVICE_IIDS[0], "54ec77fa-1377-44e6-8c32-88fd5f44c84c"),
            (DEVICE_IIDS[1], "77db970f-6276-48ba-ba28-070143b4392c"),
            (DEVICE_IIDS[2], "05008617-fbfd-4051-a790-144884b4f6a9"),
            (ADAPTER_IIDS[0], "2411e7e1-12ac-4ccf-bd14-9798e8534dc0"),
            (ADAPTER_IIDS[1], "29038f61-3839-4626-91fd-086879011a05"),
            (ADAPTER_IIDS[2], "0aa1ae0a-fa0e-4b84-8644-e05ff8e5acb5"),
            (FACTORY_IIDS[0], "7b7166ec-21c7-44ae-b21a-c9ae321ae369"),
            (FACTORY_IIDS[1], "770aae78-f26f-4dba-a829-253c83d1b387"),
            (FACTORY_IIDS[2], "50c83a1c-e072-4c48-87b0-3630fa36a6d0"),
            (OUTPUT_IIDS[0], "ae02eedb-c735-4690-8d52-5a8dc20213aa"),
        ];
        for (iid, want) in pairs {
            assert_eq!(object::guid_text(&iid), want);
        }
    }

    #[test]
    fn console_modes_report_60hz_and_120hz() {
        let list = build_console_modes((3840, 2160));
        assert_eq!(list.map(|m| m.refresh_rate), [[60, 1], [120, 1]]);
    }

    #[test]
    fn dxgi_device_query_separates_dxgi_d3d_and_unknown_interfaces() {
        let local = Object::new(&DXGI_DEVICE_VTABLE);
        let mut out = null();
        assert_eq!(dxgi_device_query(&local, &DEVICE_IIDS[2], &mut out), S_OK);
        assert_eq!(out, &raw const local);
        assert_eq!(object::release(out), 0);

        assert_eq!(
            dxgi_device_query(&local, &crate::device::IID, &mut out),
            S_OK
        );
        assert_eq!(out, crate::device::device());
        object::release(out);

        assert_eq!(
            dxgi_device_query(&local, &ADAPTER_IIDS[0], &mut out),
            object::E_NOINTERFACE
        );
        assert!(out.is_null());
    }

    #[test]
    fn adapter_output_and_parent_enumeration_chain() {
        let mut adapter = null();
        assert_eq!(factory_enum_adapters(null(), 0, &mut adapter), S_OK);
        assert_eq!(adapter, &raw const DXGI_ADAPTER_OBJ);
        // Out-of-range enumeration leaves existing output pointer intact.
        assert_eq!(factory_enum_adapters(null(), 1, &mut adapter), NOT_FOUND);
        assert_eq!(adapter, &raw const DXGI_ADAPTER_OBJ);

        let mut output = null();
        assert_eq!(adapter_enum_outputs(adapter, 0, &mut output), S_OK);
        let mut parent = null();
        assert_eq!(
            output_get_parent(output, &ADAPTER_IIDS[2], &mut parent),
            S_OK
        );
        assert_eq!(parent, adapter);

        for ptr in [parent, output, adapter] {
            object::release(ptr);
        }
        assert_eq!(adapter_enum_outputs(null(), 1, null_mut()), NOT_FOUND);
        assert_eq!(
            adapter_enum_outputs(null(), 0, null_mut()),
            object::E_POINTER
        );
    }

    #[test]
    fn adapter_desc_populates_label_vendor_and_memory_split() {
        assert_eq!(adapter_get_desc(null(), null_mut()), E_INVALIDARG);
        let mut raw = std::mem::MaybeUninit::uninit();
        assert_eq!(adapter_get_desc(null(), raw.as_mut_ptr()), S_OK);
        // SAFETY: `adapter_get_desc` wrote the full struct on `S_OK`.
        let desc = unsafe { raw.assume_init() };
        let label = "PegasusVI Virtual Console GPU";
        assert!(
            desc.description[..label.len()]
                .iter()
                .copied()
                .eq(label.encode_utf16())
        );
        assert!(desc.description[label.len()..].iter().all(|&u| u == 0));
        assert_eq!(desc.vendor_id, AMD_VENDOR_ID);
        assert_eq!(desc.adapter_luid, [1, 0]);
        assert_eq!(
            (desc.dedicated_video_memory, desc.shared_system_memory),
            crate::console::current().title_memory()
        );
    }

    #[test]
    fn display_mode_list_checks_record_capacity_before_copying() {
        let mut count = 0u32;
        let mut buf = build_console_modes((1, 2));
        let call = |n, out| output_get_display_modes(null(), 87, u32::MAX, n, out);

        assert_eq!(call(null_mut(), null_mut()), E_INVALIDARG);
        assert_eq!(call(&mut count, null_mut()), S_OK);
        assert_eq!(count, 2);

        count = 1;
        assert_eq!(call(&mut count, buf.as_mut_ptr()), MORE_DATA);
        assert_eq!(count, 2);
        assert!(buf.iter().all(|m| m.width == 1));

        count = 3;
        assert_eq!(call(&mut count, buf.as_mut_ptr()), S_OK);
        assert_eq!(count, 2);
        for (mode, hz) in buf.iter().zip([60, 120]) {
            assert_eq!(
                (mode.width, mode.height, mode.refresh_rate),
                (3840, 2160, [hz, 1])
            );
            assert_eq!(
                (
                    mode.format,
                    mode.scanline_ordering,
                    mode.scaling,
                    mode.flags
                ),
                (0, 1, 0, 0)
            );
        }
    }
}
