//! Render target and depth views: recorded in their slots as the title
//! made them, made on the host when a command uses them.

use crate::object::This;

pub(super) const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
pub(super) const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// What a render target or depth view slot holds: a tag, whether the title
/// gave a description, the resource, and the description.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}

// SAFETY: plain words; `resource` is a title object's address that the
// record itself never follows (a draw state keeps the records of the
// targets it set, and spare states move between threads).
unsafe impl Send for RtvRecord {}

const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The render target view description as the host's D3D12 struct,
    /// which has an identical layout.
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const RTV_TEXTURE_2D: u32 = 4;
        self.as_host(RTV_TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const DSV_TEXTURE_2D: u32 = 3;
        self.as_host(DSV_TEXTURE_2D)
    }

    /// The description words as host type `D`, in the format the host
    /// writes the target in. With no description, a 2D view (`plain_2d`, the
    /// dimension's number in `D`) in the resource's own format, which a
    /// typeless host copy needs spelled out.
    fn as_host<D>(&self, plain_2d: u32) -> Option<D> {
        assert!(size_of::<D>() <= size_of::<[u32; 6]>());
        let mut words = self.desc;
        if self.described == 0 {
            words = [0; 6];
            words[0] = crate::resource::view_format(self.resource)?;
            words[1] = plain_2d;
        }
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host descriptions are 24 bytes or fewer in this layout.
        Some(unsafe { words.as_ptr().cast::<D>().read_unaligned() })
    }
}

/// Device method: records the render target view at `handle`.
pub(crate) extern "system" fn create_rtv(
    _device: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let given = unsafe { desc.as_ref() }.copied();
    let record = RtvRecord {
        tag: RTV_TAG,
        described: given.is_some().into(),
        resource,
        desc: given.unwrap_or([0; 6]),
    };
    // SAFETY: the handle is a slot of a target heap, 128 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as a render target view is, under
/// its own tag.
pub(crate) extern "system" fn create_dsv(
    device: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(device, resource, desc, handle);
    if handle == 0 {
        return;
    }
    // SAFETY: the record `create_rtv` just wrote.
    unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
}

/// The render target view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    record_tagged(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    record_tagged(handle, DSV_TAG)
}

fn record_tagged(handle: u64, wanted: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record: RtvRecord = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == wanted).then_some(record)
}
