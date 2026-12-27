//! Behaviour pins for the command list object, written against the code
//! before its rewrite. The cases reach the module only through the adapter
//! below, which is the one place that names its private items; when the
//! module's insides change, the adapter follows and the cases and their
//! expected values stay as they are. No case needs a graphics card: host
//! lists are the in-memory mocks of `crate::host::pix_test_support`.

use crate::host::pix_test_support::FakeListJournal;
use crate::object::{E_INVALIDARG, E_NOINTERFACE, HRESULT, Iid, S_OK, This};

// ---- adapter: the only place that names the list module's private items ----

mod adapter {
    use super::super::copies::{self, *};
    use super::super::draws::{self, *};
    use super::super::handoff::pool_access;
    use super::super::markers::*;
    use super::super::split::*;
    use super::super::values::*;
    use super::super::*;
    use crate::host::HostList;
    use crate::host::pix_test_support::{FakeListJournal, mock_host_list};
    use crate::queue::Written;
    use windows::core::Interface;

    pub(super) fn base_table() -> [*const (); 160] {
        object::d3d12_object(object::missing_table::<{ object::LIST }, 160>())
    }

    pub(super) fn tables() -> [[*const (); 160]; 2] {
        [list_methods(false), list_methods(true)]
    }

    pub(super) fn allocator_base() -> [*const (); 24] {
        object::d3d12_object(object::missing_table::<{ object::ALLOCATOR }, 24>())
    }

    pub(super) fn allocator_table() -> [*const (); 24] {
        ALLOCATOR_FUNCTIONS.0
    }

    /// The methods by name, to say which one a slot holds.
    pub(super) fn named() -> Vec<(*const (), &'static str)> {
        vec![
            (list_query as *const (), "query"),
            (list_release as *const (), "release"),
            (object::parent_device as *const (), "parent_device"),
            (list_type as *const (), "type"),
            (close as *const (), "close"),
            (reset as *const (), "reset"),
            (draws::draw as *const (), "draw"),
            (draw_indexed as *const (), "draw_indexed"),
            (dispatch as *const (), "dispatch"),
            (copy_buffer_region as *const (), "copy_buffer_region"),
            (copy_texture_region as *const (), "copy_texture_region"),
            (copy_resource as *const (), "copy_resource"),
            (resolve as *const (), "resolve"),
            (topology as *const (), "topology"),
            (viewports as *const (), "viewports"),
            (scissors as *const (), "scissors"),
            (blend_factor as *const (), "blend_factor"),
            (stencil_ref as *const (), "stencil_ref"),
            (set_pipeline as *const (), "set_pipeline"),
            (copies::barrier as *const (), "barrier"),
            (begin_query as *const (), "begin_query"),
            (end_query as *const (), "end_query"),
            (resolve_queries as *const (), "resolve_queries"),
            (heaps as *const (), "heaps"),
            (ignored as *const (), "ignored"),
            (compute_table as *const (), "compute_table"),
            (graphics_table as *const (), "graphics_table"),
            (compute_constant as *const (), "compute_constant"),
            (graphics_constant as *const (), "graphics_constant"),
            (compute_constants as *const (), "compute_constants"),
            (graphics_constants as *const (), "graphics_constants"),
            (compute_cbv as *const (), "compute_cbv"),
            (graphics_cbv as *const (), "graphics_cbv"),
            (compute_srv as *const (), "compute_srv"),
            (graphics_srv as *const (), "graphics_srv"),
            (compute_uav as *const (), "compute_uav"),
            (graphics_uav as *const (), "graphics_uav"),
            (index_buffer as *const (), "index_buffer"),
            (vertex_buffers as *const (), "vertex_buffers"),
            (targets as *const (), "targets"),
            (clear_dsv as *const (), "clear_dsv"),
            (clear_rtv as *const (), "clear_rtv"),
            (clear_uav_uint as *const (), "clear_uav_uint"),
            (clear_uav_float as *const (), "clear_uav_float"),
            (set_marker as *const (), "set_marker"),
            (begin_event as *const (), "begin_event"),
            (end_event as *const (), "end_event"),
            (execute_indirect as *const (), "execute_indirect"),
            (copy_memory as *const (), "copy_memory"),
            (depth_bounds as *const (), "depth_bounds"),
            (write32 as *const (), "write32"),
            (write64 as *const (), "write64"),
            (wait32 as *const (), "wait32"),
            (wait64 as *const (), "wait64"),
            (dispatch_x as *const (), "dispatch_x"),
            (copy_texture_region_x as *const (), "copy_texture_region_x"),
            (copy_resource_x as *const (), "copy_resource_x"),
            (dispatch_mesh_x as *const (), "dispatch_mesh_x"),
            (driver_hint as *const (), "driver_hint"),
            (dispatch_mesh as *const (), "dispatch_mesh"),
            (sync_cache as *const (), "sync_cache"),
            (sync_wait as *const (), "sync_wait"),
            (reset_x as *const (), "reset_x"),
            (insert_gpu_marker as *const (), "insert_gpu_marker"),
            (insert_timing_marker as *const (), "insert_timing_marker"),
            (quad_mask as *const (), "quad_mask"),
            (barrier_groups as *const (), "barrier_groups"),
            (allocate_upload as *const (), "allocate_upload"),
            (allocator_query as *const (), "allocator_query"),
            (allocator_release as *const (), "allocator_release"),
            (allocator_reset as *const (), "allocator_reset"),
            (object::ignore as *const (), "object_ignore"),
        ]
    }

    pub(super) fn allocator_iids() -> &'static [Iid] {
        &ALLOCATOR_IIDS
    }

    pub(super) fn list_iids() -> &'static [Iid] {
        &LIST_IIDS
    }

    /// Where the fields the title's inlined code reads sit, then where the
    /// layer's own fields begin.
    pub(super) fn layout() -> [usize; 8] {
        let console = offset_of!(TitleList, console);
        [
            offset_of!(TitleList, kind),
            console + offset_of!(Console, limits),
            console + offset_of!(Console, spare),
            console + offset_of!(Console, graphics_roots),
            console + offset_of!(Console, compute_roots),
            console + offset_of!(Console, pipeline),
            console + offset_of!(Console, beyond),
            offset_of!(TitleList, blocks),
        ]
    }

    /// A title list of `kind` on the newer table, recording into `host`.
    pub(super) fn title_list(kind: u32, host: Option<HostList>) -> Box<TitleList> {
        test_list(kind, host)
    }

    pub(super) struct Mocked {
        pub(super) list: Box<TitleList>,
        pub(super) log: FakeListJournal,
    }

    impl Mocked {
        pub(super) fn open() -> Self {
            let (recording, log) = mock_host_list();
            Self {
                list: title_list(0, Some(recording)),
                log,
            }
        }

        pub(super) fn open_compute() -> Self {
            let (recording, log) = mock_host_list();
            Self {
                list: title_list(2, Some(recording)),
                log,
            }
        }

        pub(super) fn has_blocks(&self) -> bool {
            self.list
                .has_blocks
                .load(std::sync::atomic::Ordering::Acquire)
        }

        pub(super) fn this(&mut self) -> This {
            std::ptr::from_mut::<TitleList>(&mut *self.list).cast()
        }

        fn current(&self) -> &HostList {
            self.list.host.as_ref().unwrap()
        }

        /// Something that does work recorded into the current host list.
        pub(super) fn touch(&self, at: u64) {
            self.current()
                .defer_write(at as *mut u8, Written::Value(1), 4);
        }

        pub(super) fn untouched(&self) -> bool {
            self.current().untouched()
        }

        pub(super) fn ends_at_write(&self) -> bool {
            self.current().closes_at_write()
        }

        pub(super) fn host_id(&self) -> usize {
            self.list.host.as_ref().map_or(0, host_id)
        }

        /// The addresses of the waits before the current host list.
        pub(super) fn gate(&self) -> Vec<usize> {
            self.list.split.gate.iter().map(|w| w.place().0).collect()
        }

        /// Per earlier part: the addresses of its waits, and whether its
        /// host list ends at a write.
        pub(super) fn parts(&self) -> Vec<(Vec<usize>, bool)> {
            let addresses = |waits: &[ValueWait]| waits.iter().map(|w| w.place().0).collect();
            self.list
                .split
                .closed
                .iter()
                .map(|part| (addresses(&part.waits), part.host.closes_at_write()))
                .collect()
        }

        pub(super) fn uploads(&self) -> usize {
            self.list.blocks.lock().unwrap().len()
        }
    }

    pub(super) fn mock() -> (HostList, FakeListJournal) {
        mock_host_list()
    }

    pub(super) fn host_id(host: &HostList) -> usize {
        host.raw_d3d_list().as_raw() as usize
    }

    pub(super) fn wait(
        address: u64,
        comparison: u32,
        reference: u64,
        low: Option<u32>,
    ) -> ValueWait {
        ValueWait::pinned(address, comparison, reference, low)
    }

    pub(super) fn cut(this: This, wait: ValueWait, fresh: Option<HostList>) {
        cut_using(this, wait, false, move |_| fresh);
    }

    pub(super) fn end_at_write(this: This, address: u64, value: u64, fresh: Option<HostList>) {
        write_ends_part(this, address, Written::Value(value), 4, false, move |_| {
            fresh
        });
    }

    pub(super) fn note_waited(wait: &ValueWait) {
        split::note_waited(wait);
    }

    pub(super) fn waited_now(address: u64, bytes: usize) -> bool {
        is_waited(address, bytes)
    }

    pub(super) fn waits(this: This) -> bool {
        cut_list(this)
    }

    pub(super) fn idle_count() -> usize {
        pool_access::idle_count()
    }

    /// Puts `hosts` among the idle host lists of the graphics queue, as
    /// lists given back after their run.
    pub(super) fn seed_idle(hosts: Vec<HostList>) {
        pool_access::park(hosts);
    }

    pub(super) fn seed_idle_compute(hosts: Vec<HostList>) {
        pool_access::park_compute(hosts);
    }

    pub(super) fn drain_idle() {
        pool_access::empty();
    }

    pub(super) fn spare_states() -> usize {
        pool_access::cleared_count()
    }

    pub(super) fn seed_cleared(count: usize) {
        pool_access::seed_cleared(count);
    }

    pub(super) fn reset_list(this: This) -> HRESULT {
        // Non-null sentinel allocator pointer: `reset` only checks `allocator.is_null()`.
        reset(this, 1 as This, std::ptr::null())
    }

    pub(super) type Taken = Vec<Detached>;

    pub(super) fn detach_all(lists: &[This]) -> (Taken, Vec<usize>) {
        detach(lists)
    }

    /// Per entry: the addresses of its waits, its host lists, and the
    /// order they run in.
    pub(super) fn detach_in_parts(lists: &[This]) -> Vec<(Vec<usize>, Taken, Vec<usize>)> {
        detach_parts(lists)
            .into_iter()
            .map(|(waits, taken, order)| {
                (waits.iter().map(|w| w.place().0).collect(), taken, order)
            })
            .collect()
    }

    pub(super) fn taken_host(taken: &Detached) -> usize {
        host_id(taken.host())
    }

    /// Whether the draw state and upload memory went with this host list.
    pub(super) fn carries_state(taken: &Detached) -> bool {
        pool_access::carries_state(taken)
    }

    pub(super) fn carried_uploads(taken: &Detached) -> usize {
        pool_access::carried_blocks(taken)
    }

    pub(super) fn give_back(taken: Taken, ran: &[usize]) {
        recycle(taken, ran);
    }

    pub(super) fn hosts_of(this: This) -> Vec<usize> {
        host_lists_of(this).into_iter().map(host_id).collect()
    }

    pub(super) fn host_of(this: This) -> Option<usize> {
        host_list(this).map(host_id)
    }

    pub(super) fn upload(this: This, size: u32, alignment: u32) -> *mut u8 {
        allocate_upload(this, size, alignment)
    }

    pub(super) fn recording(this: This) -> bool {
        with_recording(this, |_, _| ()).is_some()
    }

    pub(super) fn make_allocator(kind: u32, iid: &Iid, out: *mut This) -> HRESULT {
        create_allocator(std::ptr::null(), kind, iid, out)
    }

    pub(super) fn make_list(allocator: This, out: *mut This) -> HRESULT {
        create_list(
            std::ptr::null(),
            0,
            0,
            allocator,
            std::ptr::null(),
            &LIST_IIDS[0],
            out,
        )
    }

    pub(super) fn make_list_x(desc: *const [u32; 4], allocator: This, out: *mut This) -> HRESULT {
        create_list_x(
            std::ptr::null(),
            desc.cast(),
            allocator,
            std::ptr::null(),
            &LIST_IIDS[0],
            out,
        )
    }

    pub(super) fn write_word32(this: This, address: u64, value: u32) {
        write32(this, address, value, 0, 0);
    }

    pub(super) fn write_word64(this: This, address: u64, value: u64, flags: u32) {
        write64(this, address, value, 0, flags);
    }

    /// Tests that touch the module's shared pools take this.
    pub(super) fn serial() -> std::sync::MutexGuard<'static, ()> {
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        ONE.lock().unwrap_or_else(|e| e.into_inner())
    }
}

use adapter::Mocked;

fn slot_fn(this: This, index: usize) -> *const () {
    // SAFETY: a live object; the index is inside its table.
    unsafe { *(*this).table().add(index) }
}

fn name_of(method: *const ()) -> &'static str {
    adapter::named()
        .into_iter()
        .find(|(f, _)| *f == method)
        .map_or("?", |(_, n)| n)
}

/// The address of the method named `name`, from the same list as `name_of`.
/// The pins compare a slot with this address rather than naming the slot's
/// address: an optimised build folds methods with identical bodies (for
/// example `compute_cbv` and `compute_srv`) into one address, so the slot's
/// address names whichever of them is listed first, while the address of
/// the expected method is still the one the slot holds.
fn address_of(name: &str) -> *const () {
    adapter::named()
        .into_iter()
        .find(|(_, n)| *n == name)
        .map(|(f, _)| f)
        .unwrap_or_else(|| panic!("no method named {name}"))
}

fn clean(journal: &FakeListJournal) {
    journal.assert_clean();
}

/// The words a test owns, for addresses no other test names.
struct Words([std::sync::atomic::AtomicU64; 4]);

impl Words {
    const fn new() -> Self {
        Self([const { std::sync::atomic::AtomicU64::new(0) }; 4])
    }

    fn at(&self, index: usize) -> u64 {
        self.0[index].as_ptr() as u64
    }
}

// ---- method tables ----

const OLDER: [(usize, &str); 66] = [
    (0, "query"),
    (2, "release"),
    (7, "parent_device"),
    (8, "type"),
    (9, "close"),
    (10, "reset"),
    (12, "draw"),
    (13, "draw_indexed"),
    (14, "dispatch"),
    (15, "copy_buffer_region"),
    (16, "copy_texture_region"),
    (17, "copy_resource"),
    (19, "resolve"),
    (20, "topology"),
    (21, "viewports"),
    (22, "scissors"),
    (23, "blend_factor"),
    (24, "stencil_ref"),
    (25, "set_pipeline"),
    (26, "barrier"),
    (28, "begin_query"),
    (29, "end_query"),
    (30, "resolve_queries"),
    (32, "heaps"),
    (33, "ignored"),
    (34, "ignored"),
    (35, "compute_table"),
    (36, "graphics_table"),
    (37, "compute_constant"),
    (38, "graphics_constant"),
    (39, "compute_constants"),
    (40, "graphics_constants"),
    (41, "compute_cbv"),
    (42, "graphics_cbv"),
    (43, "compute_srv"),
    (44, "graphics_srv"),
    (45, "compute_uav"),
    (46, "graphics_uav"),
    (47, "index_buffer"),
    (48, "vertex_buffers"),
    (50, "targets"),
    (51, "clear_dsv"),
    (52, "clear_rtv"),
    (53, "clear_uav_uint"),
    (54, "clear_uav_float"),
    (56, "set_marker"),
    (57, "begin_event"),
    (58, "end_event"),
    (59, "execute_indirect"),
    (60, "copy_memory"),
    (68, "depth_bounds"),
    (69, "write32"),
    (70, "write64"),
    (71, "wait32"),
    (72, "wait64"),
    (73, "ignored"),
    (78, "dispatch_x"),
    (83, "copy_texture_region_x"),
    (84, "copy_resource_x"),
    (98, "dispatch_mesh_x"),
    (99, "driver_hint"),
    (124, "ignored"),
    (127, "dispatch_mesh"),
    (129, "sync_cache"),
    (130, "sync_wait"),
    (137, "reset_x"),
];

const NEWER_ONLY: [(usize, &str); 5] = [
    (59, "insert_gpu_marker"),
    (60, "insert_timing_marker"),
    (142, "quad_mask"),
    (146, "barrier_groups"),
    (148, "allocate_upload"),
];

fn expected(newer: bool) -> Vec<(usize, &'static str)> {
    let mut all: Vec<(usize, &str)> = OLDER
        .iter()
        .map(|&(slot, name)| (if newer && slot >= 59 { slot + 2 } else { slot }, name))
        .collect();
    if newer {
        all.extend(NEWER_ONLY);
    }
    all
}

#[test]
fn list_tables_by_slot() {
    let base = adapter::base_table();
    for (which, table) in adapter::tables().iter().enumerate() {
        let want = expected(which == 1);
        for (slot, &method) in table.iter().enumerate() {
            match want.iter().find(|(s, _)| *s == slot) {
                Some((_, name)) => assert_eq!(
                    method,
                    address_of(name),
                    "table {which} slot {slot}: want {name}, holds {}",
                    name_of(method)
                ),
                None => assert_eq!(
                    method, base[slot],
                    "table {which} slot {slot} is not the base's"
                ),
            }
        }
    }
}

#[test]
fn allocator_table_by_slot() {
    let base = adapter::allocator_base();
    let want = [
        (0, "allocator_query"),
        (2, "allocator_release"),
        (7, "parent_device"),
        (8, "allocator_reset"),
        (9, "object_ignore"),
    ];
    for (slot, &method) in adapter::allocator_table().iter().enumerate() {
        match want.iter().find(|(s, _)| *s == slot) {
            Some((_, name)) => assert_eq!(
                method,
                address_of(name),
                "slot {slot}: want {name}, holds {}",
                name_of(method)
            ),
            None => assert_eq!(method, base[slot], "slot {slot} is not the base's"),
        }
    }
}

// ---- interface ids and object layout ----

fn first_word(iid: &Iid) -> u32 {
    u32::from_le_bytes([iid[0], iid[1], iid[2], iid[3]])
}

#[test]
fn interface_ids() {
    let allocator: Vec<u32> = adapter::allocator_iids().iter().map(first_word).collect();
    assert_eq!(allocator, [0x6102dee4, 0x63ee58fb, 0x905db94b, 0xc4fec28f]);
    let list: Vec<u32> = adapter::list_iids().iter().map(first_word).collect();
    assert_eq!(
        list,
        [
            0x7116d91c, 0x5b160d0f, 0x553103fb, 0x38c3e585, 0x6fda83a7, 0x8754318e, 0x55050859,
            0xc3827890, 0x905db94b, 0xc4fec28f
        ]
    );
    assert_eq!(adapter::list_iids()[6][4..], adapter::list_iids()[7][4..]);
}

#[test]
fn title_layout() {
    let [kind, put, reserved, graphics, compute, shadow, newer, own] = adapter::layout();
    assert_eq!(
        [kind, put, reserved, graphics, compute, shadow, newer],
        [0x10, 0x18, 0x40, 0x140, 0x340, 0x540, 0x560]
    );
    assert!(own >= 0x960, "the layer's fields start at {own:#x}");
}

#[test]
fn allocators_answer_their_ids_only() {
    let mut allocator: This = std::ptr::null();
    for iid in adapter::allocator_iids() {
        let mut made: This = std::ptr::null();
        assert_eq!(adapter::make_allocator(0, iid, &mut made), S_OK);
        assert!(!made.is_null());
        if allocator.is_null() {
            allocator = made;
        } else {
            let release: extern "system" fn(This) -> u32 =
                unsafe { std::mem::transmute(slot_fn(made, 2)) };
            assert_eq!(release(made), 0);
        }
    }
    let query: extern "system" fn(This, *const Iid, *mut This) -> HRESULT =
        unsafe { std::mem::transmute(slot_fn(allocator, 0)) };
    for iid in adapter::allocator_iids() {
        let mut answer: This = std::ptr::null();
        assert_eq!(query(allocator, iid, &mut answer), S_OK);
        assert_eq!(answer, allocator);
    }
    let mut answer: This = 1 as This;
    assert_eq!(
        query(allocator, &adapter::list_iids()[0], &mut answer),
        E_NOINTERFACE
    );
    assert!(answer.is_null());
    let reset: extern "system" fn(This) -> HRESULT =
        unsafe { std::mem::transmute(slot_fn(allocator, 8)) };
    assert_eq!(reset(allocator), S_OK);
    // One reference made, four taken by the queries above.
    let release: extern "system" fn(This) -> u32 =
        unsafe { std::mem::transmute(slot_fn(allocator, 2)) };
    for left in (0..5).rev() {
        assert_eq!(release(allocator), left);
    }
}

#[test]
fn lists_answer_their_ids_and_kind() {
    let (host, log) = adapter::mock();
    let mut list = adapter::title_list(7, Some(host));
    let this: This = std::ptr::from_mut(&mut *list).cast();
    let query: extern "system" fn(This, *const Iid, *mut This) -> HRESULT =
        unsafe { std::mem::transmute(slot_fn(this, 0)) };
    for iid in adapter::list_iids() {
        let mut answer: This = std::ptr::null();
        assert_eq!(query(this, iid, &mut answer), S_OK);
        assert_eq!(answer, this);
    }
    let mut answer: This = 1 as This;
    assert_eq!(
        query(this, &adapter::allocator_iids()[0], &mut answer),
        E_NOINTERFACE
    );
    assert!(answer.is_null());
    let kind: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(slot_fn(this, 8)) };
    assert_eq!(kind(this), 7);
    clean(&log);
}

#[test]
fn creation_refuses_missing_arguments() {
    let mut answer: This = std::ptr::null();
    assert_eq!(
        adapter::make_list(std::ptr::null(), &mut answer),
        E_INVALIDARG
    );
    assert!(answer.is_null());
    let desc = [0u32; 4];
    assert_eq!(
        adapter::make_list_x(std::ptr::null(), 1 as This, &mut answer),
        E_INVALIDARG
    );
    assert_eq!(
        adapter::make_list_x(&desc, std::ptr::null(), &mut answer),
        E_INVALIDARG
    );
    assert!(answer.is_null());

    let mut listed = Mocked::open();
    let this = listed.this();
    for slot in [10usize, 139] {
        let reset: extern "system" fn(This, This, This) -> HRESULT =
            unsafe { std::mem::transmute(slot_fn(this, slot)) };
        assert_eq!(
            reset(this, std::ptr::null(), std::ptr::null()),
            E_INVALIDARG,
            "slot {slot}"
        );
    }
    clean(&listed.log);
}

#[test]
fn recording_is_only_for_our_lists_with_a_host() {
    assert!(!adapter::recording(std::ptr::null()));
    let mut allocator: This = std::ptr::null();
    assert_eq!(
        adapter::make_allocator(0, &adapter::allocator_iids()[0], &mut allocator),
        S_OK
    );
    assert!(!adapter::recording(allocator));
    let mut listed = Mocked::open();
    assert!(adapter::recording(listed.this()));
    let mut bare = adapter::title_list(0, None);
    assert!(!adapter::recording(std::ptr::from_mut(&mut *bare).cast()));
    assert_eq!(
        adapter::host_of(std::ptr::from_mut(&mut *bare).cast()),
        None
    );
    assert_eq!(adapter::host_of(std::ptr::null()), None);
    clean(&listed.log);
}

// ---- waits for memory values ----

#[test]
fn comparison_codes() {
    // value against reference: below, equal, above.
    let table: [(u32, [bool; 3]); 10] = [
        (0, [true, true, true]),
        (1, [false, false, false]),
        (2, [true, false, false]),
        (3, [false, true, false]),
        (4, [true, true, false]),
        (5, [false, false, true]),
        (6, [true, false, true]),
        (7, [false, true, true]),
        (8, [true, true, true]),
        (9, [true, true, true]),
    ];
    for (code, want) in table {
        let wait = adapter::wait(0x1000, code, 2, None);
        let got = [1, 2, 3].map(|v| wait.holds_for(v));
        assert_eq!(got, want, "code {code}");
    }
}

#[test]
fn masks_apply_to_the_low_word() {
    let masked = adapter::wait(0x1000, 3, 2, Some(0xff));
    assert!(masked.holds_for(0x1_0000_0102));
    assert!(!masked.holds_for(0x1_0000_0103));
    let plain = adapter::wait(0x1000, 3, 2, None);
    assert!(!plain.holds_for(0x1_0000_0102));
    // The reference is not masked.
    let wide_reference = adapter::wait(0x1000, 3, 0x102, Some(0xff));
    assert!(!wide_reference.holds_for(0x102));
    assert_eq!(masked.place(), (0x1000, 4));
    assert_eq!(plain.place(), (0x1000, 8));
}

#[test]
fn reading_the_value_waited_for() {
    static WORD: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0xAAAA_BBBB_CCCC_DDDD);
    let at = WORD.as_ptr() as u64;
    assert_eq!(
        adapter::wait(at, 3, 0, None).current_word(),
        Some(0xAAAA_BBBB_CCCC_DDDD)
    );
    assert_eq!(
        adapter::wait(at, 3, 0, Some(0)).current_word(),
        Some(0xCCCC_DDDD)
    );
    assert_eq!(adapter::wait(0, 3, 0, None).current_word(), None);
    // Never met, unless there is nothing to read.
    assert!(!adapter::wait(at, 1, 0, None).met());
    assert!(adapter::wait(0, 1, 0, None).met());
    assert!(adapter::wait(0x1000, 1, 0, None).met());
    assert!(adapter::wait(at, 3, 0xCCCC_DDDD, Some(u32::MAX)).met());
    assert!(adapter::wait(at, 3, 0xAAAA_BBBB_CCCC_DDDD, None).met());
}

#[test]
fn waits_name_the_words_they_read() {
    static WORDS: Words = Words::new();
    assert!(!adapter::waited_now(WORDS.at(0), 32));
    // A 4-byte wait in the upper half of the first word names that word.
    adapter::note_waited(&adapter::wait(WORDS.at(0) + 4, 3, 0, Some(u32::MAX)));
    assert!(adapter::waited_now(WORDS.at(0), 1));
    assert!(adapter::waited_now(WORDS.at(0) + 7, 1));
    assert!(!adapter::waited_now(WORDS.at(1), 8));
    // An 8-byte wait across two words names both.
    adapter::note_waited(&adapter::wait(WORDS.at(1) + 4, 3, 0, None));
    assert!(adapter::waited_now(WORDS.at(1), 8));
    assert!(adapter::waited_now(WORDS.at(2), 8));
    assert!(!adapter::waited_now(WORDS.at(3), 8));
    // A range is named if any of its words is.
    assert!(adapter::waited_now(WORDS.at(2) + 4, 12));
    // A wait at address 0 names nothing.
    adapter::note_waited(&adapter::wait(0, 3, 0, None));
    assert!(!adapter::waited_now(0, 8));
}

#[test]
fn a_wait_on_no_list_is_still_noted() {
    static WORDS: Words = Words::new();
    adapter::cut(
        std::ptr::null(),
        adapter::wait(WORDS.at(0), 3, 0, None),
        None,
    );
    assert!(adapter::waited_now(WORDS.at(0), 8));
    assert!(!adapter::waits(std::ptr::null()));
}

#[test]
fn waits_before_work_join_the_gate_and_waits_after_work_cut() {
    static WORDS: Words = Words::new();
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| WORDS.at(i) as usize);
    let mut listed = Mocked::open();
    let this = listed.this();
    let first = listed.host_id();

    adapter::cut(
        this,
        adapter::wait(a as u64, 3, 0, None),
        adapter::mock().0.into(),
    );
    assert_eq!(listed.gate(), [a]);
    assert!(listed.parts().is_empty());
    assert_eq!(listed.host_id(), first, "a wait before work cuts nothing");
    assert!(adapter::waits(this));

    listed.touch(WORDS.at(3));
    let (second, second_log) = adapter::mock();
    let second_id = adapter::host_id(&second);
    adapter::cut(this, adapter::wait(b as u64, 3, 0, None), Some(second));
    assert_eq!(listed.parts(), [(vec![a], false)]);
    assert_eq!(listed.gate(), [b]);
    assert_eq!(listed.host_id(), second_id);
    assert!(listed.untouched());

    adapter::cut(this, adapter::wait(c as u64, 3, 0, None), None);
    assert_eq!(listed.gate(), [b, c], "a wait right after another joins it");
    assert_eq!(listed.parts().len(), 1);

    // Without a host list for the part after it, the wait joins the gate of
    // the part it was recorded in.
    listed.touch(WORDS.at(3));
    adapter::cut(this, adapter::wait(d as u64, 3, 0, None), None);
    assert_eq!(listed.gate(), [b, c, d]);
    assert_eq!(listed.parts().len(), 1);
    assert_eq!(listed.host_id(), second_id);
    assert_eq!(adapter::hosts_of(this), [first, second_id]);
    clean(&listed.log);
    clean(&second_log);
}

#[test]
fn waited_writes_end_their_host_list() {
    static WORDS: Words = Words::new();
    let mut listed = Mocked::open();
    let this = listed.this();
    let first = listed.host_id();

    listed.touch(WORDS.at(3));
    let (second, _second_log) = adapter::mock();
    let second_id = adapter::host_id(&second);
    adapter::end_at_write(this, WORDS.at(0), 1, Some(second));
    assert_eq!(listed.parts(), [(vec![], true)]);
    assert!(listed.gate().is_empty());
    assert_eq!(listed.host_id(), second_id);
    assert!(listed.untouched());
    assert!(!listed.ends_at_write());

    // Nothing recorded since and no wait between: the write joins that part.
    adapter::end_at_write(this, WORDS.at(1), 2, adapter::mock().0.into());
    assert_eq!(listed.parts(), [(vec![], true)]);
    assert_eq!(listed.host_id(), second_id);
    assert!(listed.untouched());

    // A wait between: the write is recorded where the list stands, and the
    // wait goes with the part it ends.
    let wait = WORDS.at(2) as usize;
    adapter::cut(this, adapter::wait(wait as u64, 3, 0, None), None);
    let (third, _third_log) = adapter::mock();
    let third_id = adapter::host_id(&third);
    adapter::end_at_write(this, WORDS.at(1), 3, Some(third));
    assert_eq!(listed.parts(), [(vec![], true), (vec![wait], true)]);
    assert!(listed.gate().is_empty());
    assert_eq!(listed.host_id(), third_id);

    // Without a host list for the part after it, the write stays in the
    // current one, which does not end there.
    listed.touch(WORDS.at(3));
    adapter::end_at_write(this, WORDS.at(0), 4, None);
    assert_eq!(listed.parts().len(), 2);
    assert_eq!(listed.host_id(), third_id);
    assert!(!listed.untouched());
    assert!(!listed.ends_at_write());
    assert!(adapter::waits(this));
    assert_eq!(adapter::hosts_of(this), [first, second_id, third_id]);
    clean(&listed.log);
}

#[test]
fn a_write_after_a_wait_keeps_the_gate_without_a_host_list() {
    static WORDS: Words = Words::new();
    let mut listed = Mocked::open();
    let this = listed.this();
    let wait = WORDS.at(0) as usize;
    adapter::cut(this, adapter::wait(wait as u64, 3, 0, None), None);
    adapter::end_at_write(this, WORDS.at(1), 1, None);
    assert_eq!(listed.gate(), [wait]);
    assert!(listed.parts().is_empty());
    assert!(!listed.untouched());
    clean(&listed.log);
}

// ---- submissions take the host side ----

#[test]
fn detach_takes_every_part_once_in_order() {
    let _one = adapter::serial();
    static WORDS: Words = Words::new();
    let mut split = Mocked::open();
    let mut plain = Mocked::open();
    let (split_this, plain_this) = (split.this(), plain.this());
    split.touch(WORDS.at(3));
    let (second, _second_log) = adapter::mock();
    adapter::end_at_write(split_this, WORDS.at(0), 1, Some(second));
    let split_hosts = adapter::hosts_of(split_this);
    let plain_hosts = adapter::hosts_of(plain_this);
    assert!(!adapter::upload(split_this, 64, 16).is_null());

    let spares: Vec<_> = (0..2).map(|_| adapter::mock()).collect();
    let spare_ids: Vec<usize> = spares.iter().map(|(h, _)| adapter::host_id(h)).collect();
    let before = adapter::idle_count();
    adapter::seed_idle(spares.into_iter().map(|(h, _)| h).collect());

    let (taken, order) = adapter::detach_all(&[
        split_this,
        std::ptr::null(),
        split_this,
        plain_this,
        split_this,
    ]);
    assert_eq!(adapter::idle_count(), before, "one spare taken per list");
    let ids: Vec<usize> = taken.iter().map(adapter::taken_host).collect();
    assert_eq!(ids, [split_hosts[0], split_hosts[1], plain_hosts[0]]);
    assert_eq!(order, [0, 1, 0, 1, 2, 0, 1]);
    assert_eq!(
        taken.iter().map(adapter::carries_state).collect::<Vec<_>>(),
        [false, true, true]
    );
    assert_eq!(
        taken
            .iter()
            .map(adapter::carried_uploads)
            .collect::<Vec<_>>(),
        [0, 1, 0]
    );
    // Each list is left one spare, closed, and nothing else.
    assert!(split.parts().is_empty() && split.gate().is_empty());
    assert_eq!(split.uploads(), 0);
    let left = [split.host_id(), plain.host_id()];
    assert!(left.iter().all(|id| spare_ids.contains(id)) && left[0] != left[1]);

    // Given back: those that ran go idle, the others do not; the draw
    // states are kept for the next lists.
    let states = adapter::spare_states();
    adapter::give_back(taken, &[0, 2]);
    assert_eq!(adapter::idle_count(), before + 2);
    assert_eq!(adapter::spare_states(), states + 2);
    adapter::drain_idle();
    clean(&split.log);
    clean(&plain.log);
}

#[test]
fn detach_in_parts_starts_an_entry_at_every_wait() {
    let _one = adapter::serial();
    static WORDS: Words = Words::new();
    let (w1, w2) = (WORDS.at(0) as usize, WORDS.at(1) as usize);
    let mut plain = Mocked::open();
    let mut cut = Mocked::open();
    let mut gated = Mocked::open();
    let (plain_this, cut_this, gated_this) = (plain.this(), cut.this(), gated.this());
    cut.touch(WORDS.at(3));
    let (second, _second_log) = adapter::mock();
    adapter::cut(cut_this, adapter::wait(w1 as u64, 3, 0, None), Some(second));
    adapter::cut(gated_this, adapter::wait(w2 as u64, 3, 0, None), None);
    let plain_hosts = adapter::hosts_of(plain_this);
    let cut_hosts = adapter::hosts_of(cut_this);
    let gated_hosts = adapter::hosts_of(gated_this);
    assert!(!adapter::waits(plain_this) && adapter::waits(cut_this) && adapter::waits(gated_this));

    let before = adapter::idle_count();
    adapter::seed_idle((0..3).map(|_| adapter::mock().0).collect());
    let entries = adapter::detach_in_parts(&[
        plain_this,
        std::ptr::null(),
        cut_this,
        gated_this,
        plain_this,
        gated_this,
        cut_this,
    ]);
    assert_eq!(adapter::idle_count(), before);
    let got: Vec<(Vec<usize>, Vec<usize>, Vec<usize>)> = entries
        .iter()
        .map(|(waits, taken, order)| {
            (
                waits.clone(),
                taken.iter().map(adapter::taken_host).collect(),
                order.clone(),
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            (vec![], vec![plain_hosts[0], cut_hosts[0]], vec![0, 1]),
            (vec![w1], vec![cut_hosts[1]], vec![0]),
            (vec![w2], vec![gated_hosts[0]], vec![0]),
        ]
    );
    assert!(!adapter::waits(cut_this) && !adapter::waits(gated_this));
    drop(entries);

    // A list without waits named again while its entry is the last one
    // runs again; a list with waits named again does not.
    let mut first = Mocked::open();
    let mut second = Mocked::open();
    let (first_this, second_this) = (first.this(), second.this());
    first.touch(WORDS.at(3));
    adapter::cut(
        first_this,
        adapter::wait(w1 as u64, 3, 0, None),
        adapter::mock().0.into(),
    );
    let first_hosts = adapter::hosts_of(first_this);
    let second_hosts = adapter::hosts_of(second_this);
    adapter::seed_idle((0..2).map(|_| adapter::mock().0).collect());
    let entries = adapter::detach_in_parts(&[first_this, second_this, second_this, first_this]);
    let got: Vec<(Vec<usize>, Vec<usize>, Vec<usize>)> = entries
        .iter()
        .map(|(waits, taken, order)| {
            (
                waits.clone(),
                taken.iter().map(adapter::taken_host).collect(),
                order.clone(),
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            (vec![], vec![first_hosts[0]], vec![0]),
            (
                vec![w1],
                vec![first_hosts[1], second_hosts[0]],
                vec![0, 1, 1]
            ),
        ]
    );
    drop(entries);
    clean(&first.log);
    clean(&second.log);

    // A submission that begins with a wait has no entry before it.
    let mut again = Mocked::open();
    let again_this = again.this();
    adapter::cut(again_this, adapter::wait(w2 as u64, 3, 0, None), None);
    adapter::seed_idle(vec![adapter::mock().0]);
    let entries = adapter::detach_in_parts(&[again_this]);
    assert_eq!(entries.len(), 1, "one entry");
    assert_eq!(entries[0].0, [w2]);
    assert_eq!(entries[0].2, [0]);
    drop(entries);
    adapter::drain_idle();
    for log in [&plain.log, &cut.log, &gated.log, &again.log] {
        clean(log);
    }
}

#[test]
fn detach_skips_null_lists() {
    let _one = adapter::serial();
    let (_, empty) = adapter::detach_all(&[std::ptr::null(), std::ptr::null()]);
    assert!(empty.is_empty());
    assert!(adapter::detach_in_parts(&[std::ptr::null()]).is_empty());
}

#[test]
fn detach_and_detach_parts_batch_pool_reuse_and_has_blocks_fast_path() {
    let _one = adapter::serial();
    static WORDS: Words = Words::new();
    adapter::drain_idle();

    // 1. `has_blocks` tracks upload mutations cleanly across `detach` and `reset`.
    let mut gfx1 = Mocked::open();
    let mut gfx2 = Mocked::open();
    let mut cmp1 = Mocked::open_compute();
    let (gfx1_this, gfx2_this, cmp1_this) = (gfx1.this(), gfx2.this(), cmp1.this());
    assert!(!gfx1.has_blocks());
    assert!(!gfx2.has_blocks());
    assert!(!cmp1.has_blocks());

    assert!(!adapter::upload(gfx1_this, 64, 16).is_null());
    assert!(gfx1.has_blocks());
    assert_eq!(gfx1.uploads(), 1);

    // Seed exact spares (2 graphics + 1 compute) and 3 cleared draw states.
    adapter::seed_idle((0..2).map(|_| adapter::mock().0).collect());
    adapter::seed_idle_compute(vec![adapter::mock().0]);
    let states_before = adapter::spare_states();
    adapter::seed_cleared(3);
    assert_eq!(adapter::spare_states(), states_before + 3);
    assert_eq!(adapter::idle_count(), 3);

    let (taken, order) = adapter::detach_all(&[
        gfx1_this,
        cmp1_this,
        std::ptr::null(),
        gfx1_this,
        gfx2_this,
        cmp1_this,
    ]);
    assert_eq!(taken.len(), 3, "each unique list detached once");
    assert_eq!(order, [0, 1, 0, 2, 1]);
    assert_eq!(
        adapter::idle_count(),
        0,
        "all 3 spares consumed in one batch"
    );
    assert_eq!(
        adapter::spare_states(),
        states_before,
        "all 3 cleared states consumed in one batch"
    );
    assert_eq!(adapter::carried_uploads(&taken[0]), 1);
    assert_eq!(adapter::carried_uploads(&taken[1]), 0);
    assert_eq!(adapter::carried_uploads(&taken[2]), 0);
    assert!(!gfx1.has_blocks(), "strip clears has_blocks");
    assert_eq!(gfx1.uploads(), 0);
    drop(taken);

    // `reset` clears `has_blocks` and drains `blocks` when dirty, and skips locking `blocks`
    // completely when clean (tested on a hostless list so `FakeList::Reset` is not invoked).
    let mut bare = adapter::title_list(0, None);
    let bare_this: This = std::ptr::from_mut(&mut *bare).cast();
    assert!(!adapter::upload(bare_this, 32, 16).is_null());
    assert!(bare.has_blocks.load(std::sync::atomic::Ordering::Acquire));
    assert_eq!(bare.blocks.lock().unwrap().len(), 1);
    assert_eq!(adapter::reset_list(bare_this), S_OK);
    assert!(!bare.has_blocks.load(std::sync::atomic::Ordering::Acquire));
    assert_eq!(bare.blocks.lock().unwrap().len(), 0);
    {
        let _hold_blocks = bare.blocks.lock().unwrap();
        assert_eq!(adapter::reset_list(bare_this), S_OK);
    }
    assert!(!bare.has_blocks.load(std::sync::atomic::Ordering::Acquire));

    // 2. `detach_parts` duplicates multi-part waitless lists via `extend_from_within`.
    let mut multi = Mocked::open();
    let multi_this = multi.this();
    multi.touch(WORDS.at(0));
    adapter::end_at_write(multi_this, WORDS.at(1), 7, Some(adapter::mock().0));
    adapter::seed_idle(vec![adapter::mock().0]);
    let entries = adapter::detach_in_parts(&[multi_this, multi_this]);
    assert_eq!(entries.len(), 1);
    assert!(entries[0].0.is_empty());
    assert_eq!(entries[0].1.len(), 2);
    assert_eq!(entries[0].2, [0, 1, 0, 1]);
    drop(entries);

    // 3. Shortfall safety: if only 1 spare exists for 2 lists (and no host GPU makes a second),
    //    `DetachBatch::drop` returns the unused pre-popped cleared draw state cleanly.
    let mut a = Mocked::open();
    let mut b = Mocked::open();
    let (a_this, b_this) = (a.this(), b.this());
    adapter::seed_idle(vec![adapter::mock().0]);
    let before = adapter::spare_states();
    adapter::seed_cleared(2);
    let (shortfall_taken, _) = adapter::detach_all(&[a_this, b_this]);
    assert_eq!(
        adapter::spare_states(),
        before + 2 - shortfall_taken.len(),
        "unconsumed pre-popped cleared draw states must be returned on shortfall"
    );
    drop(shortfall_taken);
    adapter::drain_idle();

    for log in [&gfx1.log, &gfx2.log, &cmp1.log, &multi.log, &a.log, &b.log] {
        clean(log);
    }
}

// ---- upload memory ----

#[test]
fn upload_memory_is_aligned_and_kept_by_the_list() {
    let mut listed = Mocked::open();
    let this = listed.this();
    assert!(adapter::upload(std::ptr::null(), 64, 16).is_null());
    assert!(adapter::upload(this, 64, 24).is_null());
    assert!(adapter::upload(this, 64, 48).is_null());
    assert_eq!(listed.uploads(), 0);
    let wide = adapter::upload(this, 100, 256);
    assert!(!wide.is_null() && (wide as usize).is_multiple_of(256));
    let narrow = adapter::upload(this, 8, 4);
    assert!(!narrow.is_null() && (narrow as usize).is_multiple_of(16));
    let unaligned = adapter::upload(this, 8, 0);
    assert!(!unaligned.is_null() && (unaligned as usize).is_multiple_of(16));
    // Below 16 any alignment is taken as 16, power of two or not.
    let odd = adapter::upload(this, 8, 3);
    assert!(!odd.is_null() && (odd as usize).is_multiple_of(16));
    assert_eq!(listed.uploads(), 4);
    // SAFETY: the blocks are the list's, `size` bytes each.
    unsafe {
        wide.write_bytes(0xab, 100);
        narrow.write_bytes(0xcd, 8);
    }
    clean(&listed.log);
}

// ---- bottom-of-pipe writes ----

#[test]
fn writes_without_a_list_land_at_once_at_their_width() {
    static WORDS: Words = Words::new();
    for word in &WORDS.0 {
        word.store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
    }
    let read = |i: usize| WORDS.0[i].load(std::sync::atomic::Ordering::Relaxed);
    adapter::write_word32(std::ptr::null(), WORDS.at(0), 0x1234_5678);
    assert_eq!(read(0), 0xFFFF_FFFF_1234_5678);
    adapter::write_word64(std::ptr::null(), WORDS.at(1), 0x0102_0304_0506_0708, 0);
    assert_eq!(read(1), 0x0102_0304_0506_0708);
    // Flags other than one clock alone write the value.
    adapter::write_word64(std::ptr::null(), WORDS.at(2), 5, 3);
    assert_eq!(read(2), 5);
    // The system clock.
    adapter::write_word64(std::ptr::null(), WORDS.at(3), 5, 2);
    assert!(read(3) != 5 && read(3) != u64::MAX && read(3) != 0);
    // Address 0 is skipped.
    adapter::write_word32(std::ptr::null(), 0, 1);
    adapter::write_word64(std::ptr::null(), 0, 1, 0);
}

/// Added after the rewrite, which builds the ids from their registry text:
/// every byte of each id, read back through the crate's own formatter.
#[test]
fn interface_ids_in_full() {
    let texts = |ids: &[Iid]| ids.iter().map(crate::object::guid_text).collect::<Vec<_>>();
    assert_eq!(
        texts(&adapter::allocator_iids()[..1]),
        ["6102dee4-af59-4b09-b999-b44d73f09b24"]
    );
    assert_eq!(
        texts(&adapter::list_iids()[..8]),
        [
            "7116d91c-e7e4-47ce-b8c6-ec8168f437e5",
            "5b160d0f-ac1b-4185-8ba8-b3ae42a5a455",
            "553103fb-1fe7-4557-bb38-946d7d0e7ca7",
            "38c3e585-ff17-412c-9150-4fc6f9d72a28",
            "6fda83a7-b84c-4e38-9ac8-c7bd22016b3d",
            "8754318e-d3a9-4541-98cf-645b50dc4874",
            "55050859-4024-474c-98cf-645b51dc4874",
            "c3827890-4024-474c-98cf-645b51dc4874",
        ]
    );
}
