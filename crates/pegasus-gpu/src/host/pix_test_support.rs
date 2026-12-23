//! A fake command list for unit tests: a COM object with the command
//! list's method table in which only reference counting, `Close`,
//! `OMSetRenderTargets` and the three PIX calls do anything. Those record
//! what they were given; any other method notes a failure. A [`HostList`]
//! built on it lets the PIX scope and close logic run without a device.

use std::ffi::c_void;
use std::mem::offset_of;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_RESOURCE_BARRIER, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList_Vtbl, ID3D12GraphicsCommandList7, ID3D12GraphicsCommandList7_Vtbl,
};
use windows::core::Interface as _;

use super::HostList;

/// A call the fake list recorded.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum FakePixCall {
    Marker(String),
    Begin(String),
    End,
    Close,
    Dispatch(u32, u32, u32),
    ResourceBarrier {
        count: u32,
        first_type: i32,
        uav_is_global: bool,
    },
    CopyBufferRegion {
        dst_offset: u64,
        src_offset: u64,
        bytes: u64,
    },
}

/// What a fake list was asked to do, and what went wrong.
pub(crate) struct FakeListJournal {
    pub(crate) ops: Arc<Mutex<Vec<FakePixCall>>>,
    problems: Arc<Mutex<Vec<String>>>,
}

/// Calls of methods the fake does not implement, by any fake list.
static STRAY_CALLS: AtomicU32 = AtomicU32::new(0);

impl FakeListJournal {
    /// Fails the test if a PIX call carried a bad string or any method
    /// outside the fake's few was called.
    pub(crate) fn assert_clean(&self) {
        let problems = self
            .problems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(
            problems.is_empty(),
            "the fake command list saw problems: {problems:?}"
        );
        let stray = STRAY_CALLS.load(Ordering::Relaxed);
        assert_eq!(
            stray, 0,
            "a command list method the fake does not implement was called"
        );
    }
}

/// Method table slot of a method of `ID3D12GraphicsCommandList`.
macro_rules! slot_of {
    ($method:ident) => {
        offset_of!(ID3D12GraphicsCommandList_Vtbl, $method) / size_of::<*const ()>()
    };
}

/// Slots in the newest command list's method table, which the fake fills.
const SLOTS: usize = size_of::<ID3D12GraphicsCommandList7_Vtbl>() / size_of::<*const ()>();

/// The fake object: its method table first, as COM lays it out.
#[repr(C)]
struct FakeList {
    methods: *const [*const (); SLOTS],
    references: AtomicU32,
    calls: Arc<Mutex<Vec<FakePixCall>>>,
    problems: Arc<Mutex<Vec<String>>>,
}

/// # Safety
/// `this` is a live `FakeList`.
unsafe fn fake<'a>(this: *mut c_void) -> &'a FakeList {
    // SAFETY: the caller promises a live fake.
    unsafe { &*this.cast::<FakeList>() }
}

fn record(into: &Mutex<Vec<FakePixCall>>, call: FakePixCall) {
    into.lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(call);
}

fn fail(into: &Mutex<Vec<String>>, why: String) {
    into.lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(why);
}

/// The text of a PIX call's argument. The host list must pass UTF-16
/// (metadata 0) with a terminating zero inside `size` bytes.
fn wide_text(metadata: u32, data: *const c_void, size: u32) -> Result<String, String> {
    if metadata > 0 {
        return Err(format!(
            "expected UTF-16 text (metadata 0), got metadata {metadata}"
        ));
    }
    let no_pointer = data.is_null();
    if no_pointer || size < 2 || !size.is_multiple_of(2) {
        return Err(format!(
            "a bad text argument: null {no_pointer}, {size} bytes"
        ));
    }
    // SAFETY: non-null, and `size` is a whole number of UTF-16 units.
    let units = unsafe { std::slice::from_raw_parts(data.cast::<u16>(), size as usize / 2) };
    let text = units.split(|&unit| unit == 0).next().unwrap_or(&[]);
    Ok(String::from_utf16_lossy(text))
}

unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: COM calls this on a live fake.
    let list = unsafe { fake(this) };
    list.references.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
    // SAFETY: COM calls this on a live fake.
    let left = unsafe { fake(this) }
        .references
        .fetch_sub(1, Ordering::AcqRel)
        - 1;
    if left == 0 {
        // SAFETY: the last reference; the fake was made by `Box::into_raw`.
        drop(unsafe { Box::from_raw(this.cast::<FakeList>()) });
    }
    left
}

unsafe extern "system" fn close(this: *mut c_void) -> windows::core::HRESULT {
    // SAFETY: COM calls this on a live fake.
    record(&unsafe { fake(this) }.calls, FakePixCall::Close);
    windows::Win32::Foundation::S_OK
}

unsafe extern "system" fn set_render_targets(
    _list: *mut c_void,
    _count: u32,
    _targets: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    _one_range: i32,
    _depth: *const D3D12_CPU_DESCRIPTOR_HANDLE,
) {
}

/// The shared body of `SetMarker` and `BeginEvent`.
///
/// # Safety
/// `this` is a live `FakeList`; `data` holds `size` bytes if not null.
unsafe fn pix_text(
    this: *mut c_void,
    meta: u32,
    data: *const c_void,
    size: u32,
    call: fn(String) -> FakePixCall,
    name: &str,
) {
    // SAFETY: the caller promises a live fake.
    let list = unsafe { fake(this) };
    match wide_text(meta, data, size) {
        Ok(text) => record(&list.calls, call(text)),
        Err(why) => fail(&list.problems, format!("{name}: {why}")),
    }
}

unsafe extern "system" fn set_marker(
    this: *mut c_void,
    encoding: u32,
    data: *const c_void,
    size: u32,
) {
    // SAFETY: COM calls this on a live fake with its argument.
    unsafe { pix_text(this, encoding, data, size, FakePixCall::Marker, "SetMarker") }
}

unsafe extern "system" fn begin_event(
    this: *mut c_void,
    encoding: u32,
    data: *const c_void,
    size: u32,
) {
    // SAFETY: COM calls this on a live fake with its argument.
    unsafe { pix_text(this, encoding, data, size, FakePixCall::Begin, "BeginEvent") }
}

unsafe extern "system" fn end_event(this: *mut c_void) {
    // SAFETY: COM calls this on a live fake.
    record(&unsafe { fake(this) }.calls, FakePixCall::End);
}

unsafe extern "system" fn dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    // SAFETY: COM calls this on a live fake.
    record(&unsafe { fake(this) }.calls, FakePixCall::Dispatch(x, y, z));
}

unsafe extern "system" fn resource_barrier(
    this: *mut c_void,
    num_barriers: u32,
    barriers: *const D3D12_RESOURCE_BARRIER,
) {
    let (first_type, uav_is_global) = if num_barriers > 0 && !barriers.is_null() {
        // SAFETY: caller passed `num_barriers` live `D3D12_RESOURCE_BARRIER` entries.
        let first = unsafe { &*barriers };
        let ty = first.Type.0;
        let is_global = ty
            == windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER_TYPE_UAV.0
            && unsafe { first.Anonymous.UAV.pResource.is_none() };
        (ty, is_global)
    } else {
        (-1, false)
    };
    // SAFETY: COM calls this on a live fake.
    record(
        &unsafe { fake(this) }.calls,
        FakePixCall::ResourceBarrier {
            count: num_barriers,
            first_type,
            uav_is_global,
        },
    );
}

unsafe extern "system" fn copy_buffer_region(
    this: *mut c_void,
    _dst: *mut c_void,
    dst_offset: u64,
    _src: *mut c_void,
    src_offset: u64,
    bytes: u64,
) {
    // SAFETY: COM calls this on a live fake.
    record(
        &unsafe { fake(this) }.calls,
        FakePixCall::CopyBufferRegion {
            dst_offset,
            src_offset,
            bytes,
        },
    );
}

/// Every other slot. Returns 0 whatever the method's return type.
unsafe extern "system" fn stray(this: *mut c_void) -> usize {
    STRAY_CALLS.fetch_add(1, Ordering::Relaxed);
    if !this.is_null() {
        // SAFETY: COM calls this on a live fake.
        fail(
            &unsafe { fake(this) }.problems,
            "a method the fake does not implement was called".to_owned(),
        );
    }
    0
}

/// The fake's method table, shared by every fake list.
#[repr(C)]
struct MethodTable([*const (); SLOTS]);
// SAFETY: immutable function pointers.
unsafe impl Sync for MethodTable {}

static METHODS: MethodTable = MethodTable({
    let mut table = [stray as *const (); SLOTS];
    // IUnknown: QueryInterface (0) stays stray.
    table[1] = fake_add_ref as *const ();
    table[2] = fake_release as *const ();
    table[slot_of!(Close)] = close as *const ();
    table[slot_of!(Dispatch)] = dispatch as *const ();
    table[slot_of!(CopyBufferRegion)] = copy_buffer_region as *const ();
    table[slot_of!(ResourceBarrier)] = resource_barrier as *const ();
    table[slot_of!(OMSetRenderTargets)] = set_render_targets as *const ();
    table[slot_of!(SetMarker)] = set_marker as *const ();
    table[slot_of!(BeginEvent)] = begin_event as *const ();
    table[slot_of!(EndEvent)] = end_event as *const ();
    table
});

/// A [`HostList`] on a fake command list, and the log of what was done to
/// that list.
pub(crate) fn mock_host_list() -> (HostList, FakeListJournal) {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let problems = Arc::new(Mutex::new(Vec::new()));
    let object = Box::into_raw(Box::new(FakeList {
        methods: &raw const METHODS.0,
        // One for each interface wrapper made below.
        references: AtomicU32::new(2),
        calls: calls.clone(),
        problems: problems.clone(),
    }));
    // SAFETY: a COM-shaped object holding a reference for each wrapper.
    let (list, list7) = unsafe {
        (
            ID3D12GraphicsCommandList::from_raw(object.cast()),
            ID3D12GraphicsCommandList7::from_raw(object.cast()),
        )
    };
    let host_list = HostList::assemble(list, list7, false, None);
    // Fake lists start open for recording even without an allocator lease.
    host_list.coalesce.mark_opened(false);
    (
        host_list,
        FakeListJournal {
            ops: calls,
            problems,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calls(log: &FakeListJournal) -> Vec<FakePixCall> {
        log.ops.lock().unwrap().clone()
    }

    #[test]
    fn scopes_are_counted_and_the_open_ones_are_ended_at_close() {
        let (list, journal) = mock_host_list();
        assert_eq!(list.open_pix_events(), 0);

        // An end with nothing open does nothing and does not go below 0.
        list.end_pix_event();
        assert_eq!(list.open_pix_events(), 0);
        assert!(calls(&journal).is_empty());

        list.pix_begin_event("Frame");
        list.pix_set_marker("Checkpoint");
        list.pix_begin_event("GBuffer");
        list.pix_begin_event("Opaque");
        assert_eq!(list.open_pix_events(), 3);
        list.end_pix_event();
        assert_eq!(list.open_pix_events(), 2);

        // Close ends the two still open, then closes; the depth is 0 again.
        list.close();
        assert_eq!(list.open_pix_events(), 0);
        journal.assert_clean();
        use FakePixCall::*;
        let begin = |name: &str| Begin(name.to_owned());
        let mut want = vec![
            begin("Frame"),
            Marker("Checkpoint".to_owned()),
            begin("GBuffer"),
            begin("Opaque"),
        ];
        want.extend(std::iter::repeat_n(End, 3));
        want.push(Close);
        assert_eq!(calls(&journal), want);
    }

    #[test]
    fn barriers_and_queries_stop_a_title_list_from_being_skipped() {
        let (mut fake, _log) = mock_host_list();
        assert!(!fake.records_for_title());
        assert!(fake.untouched());
        assert!(fake.skippable_after_steps());

        fake.mark_for_title();
        assert!(fake.records_for_title());

        // A barrier leaves the list untouched but no longer skippable,
        // until it is cleared.
        fake.barrier_recorded();
        assert!(fake.untouched());
        assert!(!fake.skippable_after_steps());
        fake.forget_recording();
        assert!(fake.skippable_after_steps());

        // The same for a query, until the queries are reset.
        fake.queries().touch_for_test();
        assert!(fake.untouched());
        assert!(!fake.skippable_after_steps());
        crate::query::reset(&fake);
        assert!(fake.skippable_after_steps());
    }

    #[test]
    fn recycled_list_can_become_pure_barrier_only_after_prior_texture_uses() {
        let (mut fake, _log) = mock_host_list();
        fake.mark_for_title();
        // Simulate a prior frame where this pooled list had texture uses and pipelines.
        fake.use_changes
            .fetch_add(7, std::sync::atomic::Ordering::Relaxed);
        fake.mark_non_pure_barrier();
        fake.used_pipeline("opaque");
        assert!(!fake.is_pure_barrier_only());

        // After recycling via `forget_recording`, monotonic `use_changes` stays > 0,
        // yet a fresh pure-barrier recording must still classify as `is_pure_barrier_only`.
        fake.forget_recording();
        fake.coalesce.mark_opened(false);
        assert!(fake.is_gpu_empty());

        let g = crate::barriers::test_global_barrier([0x200, 0x200], [0x0, 0x0]);
        fake.barrier_recorded();
        fake.capture_coalesce_barriers(&[g], &[]);
        assert!(!fake.is_gpu_empty());
        assert!(fake.is_pure_barrier_only());

        // Recording a non-pure-barrier GPU command (such as inline RT copy)
        // after an enhanced barrier must disqualify the list from pure-barrier folding.
        fake.mark_non_pure_barrier();
        assert!(!fake.is_pure_barrier_only());
        assert!(!fake.is_gpu_empty());

        // A list carrying a pipeline (e.g. host RT builds) without barriers must
        // never classify as `is_gpu_empty`.
        fake.forget_recording();
        fake.coalesce.mark_opened(false);
        fake.used_pipeline("[layer: host ray-tracing builds]");
        assert!(!fake.is_gpu_empty());
    }
}
