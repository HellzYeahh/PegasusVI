//! Emulated `ID3D12CommandSignature` objects capturing indirect-argument layouts
//! for subsequent host `ExecuteIndirect` translation.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::device::parse_com_iid;
use crate::object::{self, COMMAND_SIGNATURE, E_INVALIDARG, HRESULT, Iid, Object, Table, This};
use crate::resource::PAGEABLE_IIDS;

/// Binary layout matching `D3D12_COMMAND_SIGNATURE_DESC`.
#[repr(C)]
pub(crate) struct Desc {
    byte_stride: u32,
    num_argument_descs: u32,
    /// Array of `D3D12_INDIRECT_ARGUMENT_DESC` records (type DWORD + up to 3 parameter DWORDs).
    argument_descs: *const [u32; 4],
    node_mask: u32,
}

const _: () = assert!(size_of::<Desc>() == 24);

/// `ID3D12CommandSignature`, `ID3D12Pageable`, `ID3D12DeviceChild`, and `ID3D12Object`.
const CMD_SIGNATURE_IIDS: [Iid; 4] = [
    parse_com_iid("c36a797c-ec80-4f0a-8985-a7b2475082d1"),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// Heap-allocated COM command signature storing an owned copy of its indirect argument layout.
#[repr(C)]
struct CommandSignatureObj {
    header: Object,
    byte_stride: u32,
    argument_descs: Vec<[u32; 4]>,
}

/// Evaluates null-output creation probes (`out == null`) without heap allocation,
/// matching `object::hand_out` IID precedence (`S_FALSE` if recognized, `E_POINTER` otherwise).
pub(super) fn probe(iid: *const Iid, accepted: &[Iid]) -> HRESULT {
    match object::is(iid, accepted) {
        true => object::S_FALSE,
        false => object::E_POINTER,
    }
}

fn validate_argument_descs<'a>(desc: &'a Desc) -> Result<&'a [[u32; 4]], HRESULT> {
    if desc.num_argument_descs == 0 {
        return Ok(&[]);
    }
    if desc.argument_descs.is_null() {
        return Err(E_INVALIDARG);
    }
    // SAFETY: Non-null pointer paired with caller-declared `num_argument_descs` records.
    Ok(
        unsafe {
            std::slice::from_raw_parts(desc.argument_descs, desc.num_argument_descs as usize)
        },
    )
}

/// Device vtable slot 41 (`ID3D12Device::CreateCommandSignature`).
pub(crate) extern "system" fn create(
    _: This,
    desc_ptr: *const Desc,
    _root_sig: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: Caller supplies a readable `Desc` or null.
    let Some(desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let records = match validate_argument_descs(desc) {
        Ok(slice) => slice,
        Err(hr) => return hr,
    };

    tracing::debug!(
        byte_stride = desc.byte_stride,
        num_args = records.len(),
        ?records,
        "creating command signature"
    );

    if out.is_null() {
        return probe(iid, &CMD_SIGNATURE_IIDS);
    }

    let instance = Box::new(CommandSignatureObj {
        header: Object::new(&CMD_SIG_VTABLE),
        byte_stride: desc.byte_stride,
        argument_descs: records.to_vec(),
    });
    object::hand_out(COMMAND_SIGNATURE, instance, iid, &CMD_SIGNATURE_IIDS, out)
}

/// Inspects a live command signature's `(byte_stride, argument_descs)` layout.
pub(crate) fn layout<'a>(this: This) -> Option<(u32, &'a [[u32; 4]])> {
    // SAFETY: Non-null `this` points to a live `CommandSignatureObj` retained by the draw caller.
    let sig = unsafe { this.cast::<CommandSignatureObj>().as_ref() }?;
    Some((sig.byte_stride, sig.argument_descs.as_slice()))
}

extern "system" fn sig_query_interface(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let target = object::is(iid, &CMD_SIGNATURE_IIDS).then_some(this);
    object::answer(COMMAND_SIGNATURE, iid, target, out)
}

extern "system" fn sig_release(this: This) -> u32 {
    object::release_boxed::<CommandSignatureObj>(this)
}

const fn build_signature_vtable() -> Table<24> {
    let mut vt = object::d3d12_object(object::missing_table::<COMMAND_SIGNATURE, 24>());
    vt[0] = sig_query_interface as *const ();
    vt[2] = sig_release as *const ();
    vt[7] = object::parent_device as *const ();
    Table(vt)
}

static CMD_SIG_VTABLE: Table<24> = build_signature_vtable();

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{E_NOINTERFACE, E_POINTER, S_FALSE, S_OK};
    use std::ptr::{null, null_mut};

    #[test]
    fn validates_desc_before_probing_and_handles_empty_signature() {
        assert_eq!(
            object::guid_text(&CMD_SIGNATURE_IIDS[0]),
            "c36a797c-ec80-4f0a-8985-a7b2475082d1"
        );
        let mut desc = Desc {
            byte_stride: 0,
            num_argument_descs: 1,
            argument_descs: null(),
            node_mask: 0,
        };
        let invoke = |d, iid, out| create(null(), d, null(), iid, out);
        let primary_iid = &CMD_SIGNATURE_IIDS[0];
        let mut handle = null();

        assert_eq!(invoke(null(), primary_iid, null_mut()), E_INVALIDARG);
        assert_eq!(invoke(&desc, null(), null_mut()), E_INVALIDARG);

        desc.num_argument_descs = 0;
        assert_eq!(invoke(&desc, primary_iid, null_mut()), S_FALSE);
        assert_eq!(invoke(&desc, null(), null_mut()), E_POINTER);
        assert_eq!(invoke(&desc, null(), &mut handle), E_NOINTERFACE);
        assert_eq!(layout(handle), None);

        assert_eq!(invoke(&desc, primary_iid, &mut handle), S_OK);
        assert_eq!(layout(handle), Some((0, &[][..])));
        assert_eq!(sig_release(handle), 0);
    }

    #[test]
    fn clones_argument_records_independently_of_caller_buffer() {
        let mut args = [[1u32, 2, 3, 4], [5, 6, 7, 8]];
        let expected = args;
        let desc = Desc {
            byte_stride: 48,
            num_argument_descs: 2,
            argument_descs: args.as_ptr(),
            node_mask: 1,
        };
        let mut handle = null();
        assert_eq!(
            create(null(), &desc, null(), &CMD_SIGNATURE_IIDS[0], &mut handle),
            S_OK
        );
        args.fill([0; 4]);

        let mut pageable = null();
        assert_eq!(
            sig_query_interface(handle, &PAGEABLE_IIDS[0], &mut pageable),
            S_OK
        );
        assert_eq!(sig_release(handle), 1);
        assert_eq!(layout(pageable), Some((48, expected.as_slice())));
        assert_eq!(sig_release(pageable), 0);
    }
}
