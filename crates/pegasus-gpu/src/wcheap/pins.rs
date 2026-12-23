//! Pinned behaviour of the write-combined heap's bookkeeping, run with fake
//! heaps: leaked host allocations registered as the title's reservations.
//! Every test takes `SERIAL`, since the heap's tables are process-wide.

use super::*;
use crate::finals::{self, FinalKind};
use crate::shadow::RegisteredAs as Became;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex as TestMutex, MutexGuard};

static SERIAL: TestMutex<()> = TestMutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

const SPAN: usize = 0x1_0000;

/// A fresh span of host memory that the regions table counts as the
/// title's WC heap.
fn wc_span() -> usize {
    let bytes: &'static mut [u8] = Box::leak(vec![0u8; SPAN].into_boxed_slice());
    let base = bytes.as_mut_ptr() as usize;
    crate::regions::reserved(base, SPAN, 0x2000_3000, 0x283, 0x2404, false);
    base
}

/// A fresh span labelled GPU coherent.
fn coherent_span() -> usize {
    let bytes: &'static mut [u8] = Box::leak(vec![0u8; SPAN].into_boxed_slice());
    let base = bytes.as_mut_ptr() as usize;
    crate::regions::reserved(base, SPAN, 0x2000, 0x183, 0x22004, false);
    base
}

/// A fresh span in no heap at all.
fn plain_span() -> usize {
    let bytes: &'static mut [u8] = Box::leak(vec![0u8; SPAN].into_boxed_slice());
    bytes.as_mut_ptr() as usize
}

// ----- Probes: the only places that reach the module's private items -----

/// The open write window at `ptr`: its end and how many openers it has.
fn open_at(ptr: usize) -> Option<(usize, u32)> {
    window::windows().at(ptr).map(|w| (w.end, w.holders))
}

fn stale_take_count() -> u64 {
    LOST_RELEASES.load(Relaxed)
}

fn read_locks_on_taken() -> u64 {
    TAKEN_READ_LOCKS.load(Relaxed)
}

fn forget_borrowed_releases() {
    BORROWED_WATCHED.store(false, Relaxed);
}

fn takes_bind(bind: u16) -> bool {
    gpu_write_bind(bind)
}

fn gpu_owned(r: &TitleResource) -> bool {
    super::gpu_owned(r)
}

#[cfg(not(feature = "diagnostics"))]
fn in_registry(at: usize) -> bool {
    registry().contains_key(&at)
}

fn empty_buf(bytes: usize) -> BookEntry {
    BookEntry {
        bytes,
        ..Default::default()
    }
}

trait Kinds {
    #[allow(clippy::wrong_self_convention)]
    fn from_heap(&self) -> bool;
}

impl Kinds for TitleResource {
    fn from_heap(&self) -> bool {
        self.from_this_heap()
    }
}

// ----- Fixtures -----

fn res(flags: u16, binds: u16, at: usize, bytes: usize) -> TitleResource {
    TitleResource {
        memory_flags: flags,
        bind_flags: binds,
        address: at,
        bytes,
    }
}

fn lock(ptr: usize, size: usize, mode: u8, resource: Option<TitleResource>) -> TitleLock {
    TitleLock {
        address: ptr,
        bytes: size,
        mode,
        locked_resource: resource,
    }
}

/// What a registration became, as a word.
fn word(r: Became) -> &'static str {
    match r {
        Became::TitleCopied => "mirrored",
        Became::GpuOwned(false) => "taken",
        Became::GpuOwned(true) => "taken+data",
        Became::Uploaded(_) => "object",
    }
}

/// One creation from `creating` to `create_ended(ok)` with one registration
/// of `[start, start + len)`; what the registration became.
fn create_once(
    binds: u16,
    flags: u16,
    allocating: bool,
    filled: bool,
    at: usize,
    bytes: usize,
    ok: bool,
) -> &'static str {
    creating(binds, flags, allocating, filled);
    let how = word(registering(at, bytes));
    create_ended(ok);
    how
}

fn taken(start: usize, len: usize) -> bool {
    crate::regions::in_taken(start, len)
}

fn final_at(at: usize) -> bool {
    finals::in_class(FinalKind::WriteCombined, at)
}

#[test]
fn nothing_is_taken_outside_a_creation() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(word(registering(base, 0x1000)), "mirrored");
    assert!(!taken(base, 0x1000));
    // A creation's end with none under way does nothing.
    create_ended(true);
    create_ended(false);
}

#[test]
fn an_unordered_access_buffer_is_taken_until_its_release() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 0, true, false, base, 0x1000, true),
        "taken"
    );
    assert!(taken(base, 0x1000));
    assert!(gpu_owned(&res(4, 0x80, base, 0x1000)));
    assert!(!gpu_owned(&res(4, 0x80, base, 0)));
    assert!(!gpu_owned(&res(4, 0x80, base + 0x1000, 0x10)));
    released(base, 0);
    assert!(!taken(base, 0x1000));
    assert!(!gpu_owned(&res(4, 0x80, base, 0x1000)));
    // With initial data the take says so; a release of cpu_kind 1 gives it back too.
    assert_eq!(
        create_once(0x80, 1, true, true, base + 0x2000, 0x800, true),
        "taken+data"
    );
    assert!(taken(base + 0x2000, 0x800));
    released(base + 0x2000, 1);
    assert!(!taken(base + 0x2000, 0x800));
}

#[test]
fn a_release_of_another_cpu_kind_keeps_the_take() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 0, true, false, base, 0x1000, true),
        "taken"
    );
    released(base, 2);
    assert!(taken(base, 0x1000));
    released(base, 0);
    assert!(!taken(base, 0x1000));
    // Memory 0 is never released.
    released(0, 0);
}

#[test]
fn copy_destination_binds_are_taken_and_other_binds_are_objects() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x104, 0, true, false, base, 0x100, true),
        "taken"
    );
    assert_eq!(
        create_once(0x108, 0, true, false, base + 0x100, 0x100, true),
        "taken"
    );
    assert_eq!(
        create_once(0x180, 0, true, false, base + 0x200, 0x100, true),
        "taken"
    );
    assert_eq!(
        create_once(0x100, 0, true, false, base + 0x300, 0x100, true),
        "object"
    );
    assert_eq!(
        create_once(0x0, 0, true, false, base + 0x400, 0x100, true),
        "object"
    );
    assert_eq!(
        create_once(0x8, 0, true, true, base + 0x500, 0x100, true),
        "object"
    );
    assert_eq!(
        create_once(0x10C, 0, true, false, base + 0x600, 0x100, true),
        "object"
    );
    // Each take is its own range: three side by side are not one.
    assert!(taken(base, 0x100) && taken(base + 0x100, 0x100) && taken(base + 0x200, 0x100));
    assert!(!taken(base, 0x300));
    assert!(!taken(base + 0x300, 0x100));
    // An object made inside a creation is only named at the creation's return.
    assert!(crate::bufobj::at(base + 0x300).is_none());
    for at in [base, base + 0x100, base + 0x200] {
        released(at, 0);
    }
    assert!(!taken(base, 0x100) && !taken(base + 0x100, 0x100) && !taken(base + 0x200, 0x100));
}

#[test]
fn the_object_a_registration_makes_spans_the_registration() {
    let _g = serial();
    let base = wc_span();
    creating(0x0, 0, true, false);
    match registering(base + 0x40, 0x80) {
        Became::Uploaded(object) => {
            assert_eq!((object.base, object.bytes), (base + 0x40, 0x80));
            assert!(object.still_in_class());
        }
        _ => panic!("expected a buffer object"),
    }
    create_ended(true);
    let coherent = coherent_span();
    creating(0x0, 2, true, false);
    match registering(coherent, 0x80) {
        Became::Uploaded(object) => assert_eq!((object.base, object.bytes), (coherent, 0x80)),
        _ => panic!("expected a buffer object in the coherent heap"),
    }
    create_ended(true);
}

#[test]
fn only_the_first_registration_of_a_creation_counts() {
    let _g = serial();
    let base = wc_span();
    creating(0x80, 0, true, false);
    assert_eq!(word(registering(base, 0x100)), "taken");
    assert_eq!(word(registering(base + 0x100, 0x100)), "mirrored");
    create_ended(true);
    assert!(taken(base, 0x100));
    assert!(!taken(base + 0x100, 0x100));
    released(base, 0);
}

#[test]
fn cpu_kinds_two_and_three_are_never_taken() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 2, true, false, base, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x80, 3, true, false, base + 0x100, 0x100, true),
        "mirrored"
    );
    assert!(!taken(base, 0x200));
    // The object rule does not look at cpu_kind.
    assert_eq!(
        create_once(0x0, 2, true, false, base + 0x200, 0x100, true),
        "object"
    );
    assert_eq!(
        create_once(0x0, 3, true, false, base + 0x300, 0x100, true),
        "object"
    );
}

#[test]
fn a_creation_that_does_not_allocate_is_mirrored() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 0, false, false, base, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x0, 0, false, true, base + 0x100, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x80, 0x10, false, false, base + 0x200, 0x100, true),
        "mirrored"
    );
    assert!(!taken(base, 0x300));
}

#[test]
fn textures_are_mirrored() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 0x980, true, false, base, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x0, 0x980, true, false, base + 0x100, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x80, 0x990, true, false, base + 0x200, 0x100, true),
        "mirrored"
    );
    // Other formats are buffers.
    assert_eq!(
        create_once(0x80, 0x900, true, false, base + 0x300, 0x100, true),
        "taken"
    );
    assert_eq!(
        create_once(0x0, 0x180, true, false, base + 0x400, 0x100, true),
        "object"
    );
    assert!(!taken(base, 0x300));
    released(base + 0x300, 0);
}

#[test]
fn outside_the_heaps_nothing_is_taken_or_an_object() {
    let _g = serial();
    let base = plain_span();
    assert_eq!(
        create_once(0x80, 0, true, false, base, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x0, 0, true, false, base + 0x100, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x80, 0x10, true, false, base + 0x200, 0x100, true),
        "mirrored"
    );
    assert!(!taken(base, 0x300));
    // Straddling the heap's end.
    let wc = wc_span();
    assert_eq!(
        create_once(0x80, 0, true, false, wc + SPAN - 0x80, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x0, 0, true, false, wc + SPAN - 0x80, 0x100, true),
        "mirrored"
    );
}

#[test]
fn ring_members_follow_the_ring_makers() {
    let _g = serial();
    let base = wc_span();
    // A plain ring member with a GPU-write bind is left to title memory.
    ring_filling(true);
    assert_eq!(
        create_once(0x80, 0, true, false, base, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x108, 0, true, false, base + 0x100, 0x100, true),
        "mirrored"
    );
    // Inside a taken-rings maker it is taken.
    taken_rings_making(true);
    assert_eq!(
        create_once(0x80, 0, true, true, base + 0x200, 0x100, true),
        "taken+data"
    );
    assert_eq!(
        create_once(0x0, 0, true, false, base + 0x300, 0x100, true),
        "object"
    );
    taken_rings_making(false);
    // Inside an object-rings maker a copy destination is asked without 0x100.
    object_rings_making(true);
    assert_eq!(
        create_once(0x108, 0, true, false, base + 0x400, 0x100, true),
        "object"
    );
    assert_eq!(
        create_once(0x104, 0, true, false, base + 0x500, 0x100, true),
        "object"
    );
    assert_eq!(
        create_once(0x180, 0, true, false, base + 0x600, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x80, 0, true, false, base + 0x700, 0x100, true),
        "mirrored"
    );
    // Both makers open: the taken rule wins for a GPU-write bind.
    taken_rings_making(true);
    assert_eq!(
        create_once(0x180, 0, true, false, base + 0x800, 0x100, true),
        "taken"
    );
    assert_eq!(
        create_once(0x108, 0, true, false, base + 0x900, 0x100, true),
        "object"
    );
    taken_rings_making(false);
    object_rings_making(false);
    ring_filling(false);
    // The makers alone, outside `gbuf_ring_fill`, change nothing.
    taken_rings_making(true);
    object_rings_making(true);
    assert_eq!(
        create_once(0x108, 0, true, false, base + 0xA00, 0x100, true),
        "taken"
    );
    assert_eq!(
        create_once(0x100, 0, true, false, base + 0xB00, 0x100, true),
        "object"
    );
    object_rings_making(false);
    taken_rings_making(false);
    assert!(taken(base + 0x200, 0x100));
    assert!(taken(base + 0x800, 0x100));
    assert!(taken(base + 0xA00, 0x100));
    assert!(!taken(base, 0x200));
    for at in [base + 0x200, base + 0x800, base + 0xA00] {
        released(at, 0);
    }
}

#[test]
fn ring_depths_nest_and_never_go_below_zero() {
    let _g = serial();
    let base = wc_span();
    ring_filling(false);
    ring_filling(false);
    ring_filling(true);
    assert_eq!(
        create_once(0x80, 0, true, false, base, 0x100, true),
        "mirrored"
    );
    ring_filling(true);
    ring_filling(false);
    assert_eq!(
        create_once(0x80, 0, true, false, base + 0x100, 0x100, true),
        "mirrored"
    );
    ring_filling(false);
    assert_eq!(
        create_once(0x80, 0, true, false, base + 0x200, 0x100, true),
        "taken"
    );
    taken_rings_making(false);
    ring_filling(true);
    taken_rings_making(true);
    assert_eq!(
        create_once(0x80, 0, true, false, base + 0x300, 0x100, true),
        "taken"
    );
    taken_rings_making(false);
    ring_filling(false);
    object_rings_making(false);
    released(base + 0x200, 0);
    released(base + 0x300, 0);
}

#[test]
fn readback_objects_are_taken_in_either_heap() {
    let _g = serial();
    let wc = wc_span();
    assert_eq!(
        create_once(0x80, 0x10, true, false, wc, 0x100, true),
        "taken+data"
    );
    assert!(taken(wc, 0x100));
    assert!(crate::copyback::readbacks::at(wc).is_some());
    released(wc, 3);
    assert!(!taken(wc, 0x100));
    assert!(crate::copyback::readbacks::at(wc).is_none());

    let coherent = coherent_span();
    assert_eq!(
        create_once(0x80, 0x12, true, false, coherent, 0x100, true),
        "taken+data"
    );
    assert!(taken(coherent, 0x100));
    assert!(crate::copyback::readbacks::at(coherent).is_some());
    released(coherent, 2);
    assert!(!taken(coherent, 0x100));
    assert!(crate::copyback::readbacks::at(coherent).is_none());

    // A failed creation gives the readback object back.
    assert_eq!(
        create_once(0x80, 0x10, true, false, wc + 0x100, 0x100, false),
        "taken+data"
    );
    assert!(!taken(wc + 0x100, 0x100));
    assert!(crate::copyback::readbacks::at(wc + 0x100).is_none());
}

#[test]
fn readback_marks_without_the_unordered_bind_are_left() {
    let _g = serial();
    let wc = wc_span();
    assert_eq!(
        create_once(0x104, 0x10, true, false, wc, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x0, 0x10, true, false, wc + 0x100, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x80, 0x10, false, false, wc + 0x200, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x80, 0x990, true, false, wc + 0x300, 0x100, true),
        "mirrored"
    );
    let coherent = coherent_span();
    assert_eq!(
        create_once(0x104, 0x12, true, false, coherent, 0x100, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x80, 0x2, true, false, coherent + 0x100, 0x100, true),
        "mirrored"
    );
    assert!(!taken(wc, 0x400));
    assert!(!taken(coherent, 0x200));
    assert!(crate::copyback::readbacks::at(wc).is_none());
}

#[test]
fn a_take_over_a_take_is_left() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 0, true, false, base, 0x1000, true),
        "taken"
    );
    assert_eq!(
        create_once(0x80, 0, true, false, base + 0x800, 0x1000, true),
        "mirrored"
    );
    assert_eq!(
        create_once(0x80, 0x10, true, false, base + 0x800, 0x100, true),
        "mirrored"
    );
    assert_eq!(create_once(0x80, 0, true, false, base, 0, true), "mirrored");
    assert!(!taken(base + 0x1000, 0x800));
    released(base, 0);
    assert!(!taken(base, 0x1000));
}

#[test]
fn a_failed_creation_gives_its_take_back() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 0, true, false, base, 0x1000, false),
        "taken"
    );
    assert!(!taken(base, 0x1000));
    assert_eq!(
        create_once(0x104, 0, true, true, base, 0x1000, false),
        "taken+data"
    );
    assert!(!taken(base, 0x1000));
}

#[test]
fn a_creation_over_an_unreleased_take_gives_it_back() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 0, true, false, base, 0x1000, true),
        "taken"
    );
    let before = stale_take_count();
    // A creation that allocated (mem_flags bit 2) over it, with no registration.
    creating(0x0, 0, true, false);
    created(res(4, 0x0, base, 0x1000), false);
    create_ended(true);
    assert!(!taken(base, 0x1000));
    assert_eq!(stale_take_count() - before, 1);
    // It became a buffer object, registered at the return.
    let object = crate::bufobj::at(base).expect("object registered at the return");
    assert_eq!((object.base, object.bytes), (base, 0x1000));
    released(base, 0);
    assert!(crate::bufobj::at(base).is_none());

    // A creation that did not allocate over a take leaves it alone.
    assert_eq!(
        create_once(0x80, 0, true, false, base + 0x2000, 0x1000, true),
        "taken"
    );
    created(res(0, 0x80, base + 0x2000, 0x1000), false);
    assert!(taken(base + 0x2000, 0x1000));
    assert_eq!(stale_take_count() - before, 1);
    // Nor does a resource of no length.
    created(res(4, 0x80, base + 0x2000, 0), false);
    assert!(taken(base + 0x2000, 0x1000));

    // A creation's own take is kept; the old one beside it under the new
    // memory goes.
    assert_eq!(
        create_once(0x80, 0, true, false, base + 0x4000, 0x100, true),
        "taken"
    );
    creating(0x80, 0, true, false);
    assert_eq!(word(registering(base + 0x4100, 0x100)), "taken");
    created(res(4, 0x80, base + 0x4000, 0x200), false);
    create_ended(true);
    assert!(!taken(base + 0x4000, 0x100));
    assert!(taken(base + 0x4100, 0x100));
    assert_eq!(stale_take_count() - before, 2);
    released(base + 0x2000, 0);
    released(base + 0x4100, 0);
}

#[test]
fn a_created_taken_buffer_has_no_final_range() {
    let _g = serial();
    let base = wc_span();
    creating(0x80, 0, true, true);
    assert_eq!(word(registering(base, 0x1000)), "taken+data");
    created(res(4, 0x80, base, 0x1000), true);
    create_ended(true);
    assert!(!final_at(base));
    assert!(taken(base, 0x1000));
    released(base, 0);
}

#[test]
fn creations_with_initial_data_are_final_until_release() {
    let _g = serial();
    let base = wc_span();
    // Outside a creation hook: no object, so the range is final.
    created(res(4, 0x80, base, 0x1000), true);
    assert!(final_at(base));
    assert!(final_at(base + 0xFFF));
    assert!(!final_at(base + 0x1000));
    // A release of another cpu_kind leaves it.
    released(base, 2);
    assert!(final_at(base));
    released(base, 0);
    assert!(!final_at(base));

    // Without initial data a fresh allocation ends what was final there.
    created(res(5, 0x80, base, 0x1000), true);
    assert!(final_at(base + 0x800));
    created(res(4, 0x80, base + 0x800, 0x100), false);
    assert!(!final_at(base));
    assert!(!final_at(base + 0x800));

    // Not owned here, a texture, outside the heap, empty: nothing.
    created(res(6, 0x80, base + 0x2000, 0x100), true);
    created(res(0, 0x80, base + 0x2100, 0x100), true);
    created(res(4 | 0x980, 0x80, base + 0x2200, 0x100), true);
    created(res(4, 0x80, base + SPAN - 0x10, 0x100), true);
    created(res(4, 0x80, base + 0x2300, 0), true);
    created(res(4, 0x80, 0, 0x100), true);
    for at in [0x2000, 0x2100, 0x2300, SPAN - 0x10] {
        assert!(!final_at(base + at), "{at:#x}");
    }
    // A texture's allocation is in the heap and owned here: final.
    assert!(final_at(base + 0x2200));
    released(base + 0x2200, 0);
    assert!(!final_at(base + 0x2200));

    // Through the creation hook a GPU-write buffer that was not taken (a
    // ring member) is final with its initial data.
    ring_filling(true);
    creating(0x80, 0, true, true);
    assert_eq!(word(registering(base + 0x3000, 0x100)), "mirrored");
    created(res(4, 0x80, base + 0x3000, 0x100), true);
    create_ended(true);
    ring_filling(false);
    assert!(final_at(base + 0x3000));
    released(base + 0x3000, 0);
    assert!(!final_at(base + 0x3000));
}

#[test]
fn an_object_created_has_no_final_range_and_goes_at_release() {
    let _g = serial();
    let base = wc_span();
    creating(0x0, 0, true, true);
    assert_eq!(word(registering(base, 0x1000)), "object");
    created(res(4, 0x0, base, 0x1000), true);
    create_ended(true);
    assert!(!final_at(base));
    let object = crate::bufobj::at(base).expect("object at its memory");
    assert!(object.still_in_class());
    released(base, 0);
    assert!(crate::bufobj::at(base).is_none());

    // Registered away from the buffer's memory: the object is named where it
    // was registered, and the buffer is handled as any other.
    creating(0x0, 0, true, true);
    assert_eq!(word(registering(base + 0x2100, 0x100)), "object");
    created(res(4, 0x0, base + 0x2000, 0x1000), true);
    create_ended(true);
    assert!(crate::bufobj::at(base + 0x2100).is_some());
    assert!(final_at(base + 0x2000));
    released(base + 0x2000, 0);
    assert!(!final_at(base + 0x2000));
    released(base + 0x2100, 0);
    assert!(crate::bufobj::at(base + 0x2100).is_none());

    // A coherent-heap object, made at the return.
    let coherent = coherent_span();
    creating(0x0, 2, true, false);
    created(res(6, 0x0, coherent, 0x100), false);
    create_ended(true);
    assert!(crate::bufobj::at(coherent).is_some());
    released(coherent, 2);
    assert!(crate::bufobj::at(coherent).is_none());

    // A failed creation: its object is not named.
    creating(0x0, 0, true, false);
    assert_eq!(word(registering(base + 0x4000, 0x100)), "object");
    create_ended(false);
    assert!(crate::bufobj::at(base + 0x4000).is_none());
}

#[test]
fn an_object_at_the_return_needs_a_decision() {
    let _g = serial();
    let base = wc_span();
    // A GPU-write bind with no registration: no object, and final data.
    ring_filling(true);
    creating(0x80, 0, true, true);
    created(res(4, 0x80, base, 0x100), true);
    create_ended(true);
    ring_filling(false);
    assert!(crate::bufobj::at(base).is_none());
    assert!(final_at(base));
    released(base, 0);
    // A texture: no object.
    creating(0x0, 0x980, true, true);
    created(res(4 | 0x980, 0x0, base + 0x100, 0x100), true);
    create_ended(true);
    assert!(crate::bufobj::at(base + 0x100).is_none());
    released(base + 0x100, 0);
    // A readback mark: no object.
    creating(0x0, 0x10, true, true);
    created(res(4 | 0x10, 0x0, base + 0x200, 0x100), true);
    create_ended(true);
    assert!(crate::bufobj::at(base + 0x200).is_none());
    released(base + 0x200, 0);
    // A mirrored registration inside the creation: no object at the return.
    creating(0x80, 2, true, false);
    assert_eq!(word(registering(base + 0x300, 0x100)), "mirrored");
    created(res(6, 0x0, base + 0x300, 0x100), false);
    create_ended(true);
    assert!(crate::bufobj::at(base + 0x300).is_none());
}

#[test]
fn write_locks_end_finals_and_their_unlock_makes_the_locked_part_final() {
    let _g = serial();
    let base = wc_span();
    let r = res(4, 0x0, base, 0x1000);
    created(r, true);
    assert!(final_at(base));
    let l = lock(base + 0x100, 0x100, 2, Some(r));
    locked(l);
    assert!(!final_at(base));
    assert_eq!(open_at(base + 0x100), Some((base + 0x200, 1)));
    unlocking(l);
    assert!(open_at(base + 0x100).is_none());
    assert!(!final_at(base));
    assert!(final_at(base + 0x100));
    assert!(final_at(base + 0x1FF));
    assert!(!final_at(base + 0x200));

    // A lock reaching past the buffer: the unlock's final part is clamped.
    let l = lock(base + 0xF00, 0x400, 2, Some(r));
    locked(l);
    unlocking(l);
    assert!(final_at(base + 0xFFF));
    assert!(!final_at(base + 0x1000));
    // A lock that starts before the buffer.
    let r2 = res(4, 0x0, base + 0x2000, 0x100);
    let l = lock(base + 0x1F00, 0x200, 2, Some(r2));
    locked(l);
    unlocking(l);
    assert!(!final_at(base + 0x1F00));
    assert!(final_at(base + 0x2000));
    assert!(final_at(base + 0x20FF));
    released(base, 0);
    released(base + 0x2000, 0);
    assert!(!final_at(base + 0x100));
    assert!(!final_at(base + 0xF00));
    assert!(!final_at(base + 0x2000));
}

#[test]
fn an_unlock_makes_nothing_final_without_a_lone_write_lock() {
    let _g = serial();
    let base = wc_span();
    let r = res(4, 0x0, base, 0x1000);
    // No lock seen.
    unlocking(lock(base, 0x100, 2, Some(r)));
    assert!(!final_at(base));
    // Two openers at one pointer: only the last unlock counts; the entry
    // keeps the farthest end.
    let short = lock(base, 0x100, 2, Some(r));
    let long = lock(base, 0x300, 2, Some(r));
    locked(short);
    locked(long);
    assert_eq!(open_at(base), Some((base + 0x300, 2)));
    unlocking(short);
    assert!(!final_at(base));
    assert_eq!(open_at(base).map(|w| w.1), Some(1));
    unlocking(short);
    assert!(final_at(base));
    assert!(!final_at(base + 0x100));
    released(base, 0);
    // Read-write: the lock ends finals, the unlock makes none.
    created(r, true);
    let rw = lock(base, 0x100, 3, Some(r));
    locked(rw);
    assert!(!final_at(base));
    unlocking(rw);
    assert!(!final_at(base));
    assert!(open_at(base).is_none());
    released(base, 0);
    // Discard and no-overwrite locks also end finals.
    for mode in [4u8, 5] {
        created(r, true);
        locked(lock(base, 0x10, mode, Some(r)));
        assert!(!final_at(base), "mode {mode}");
        unlocking(lock(base, 0x10, mode, Some(r)));
        assert!(!final_at(base), "mode {mode}");
        released(base, 0);
    }
    // Memory not owned from this heap: nothing.
    let foreign = res(0, 0x0, base + 0x2000, 0x100);
    locked(lock(base + 0x2000, 0x100, 2, Some(foreign)));
    unlocking(lock(base + 0x2000, 0x100, 2, Some(foreign)));
    assert!(!final_at(base + 0x2000));
    let kind2 = res(6, 0x0, base + 0x2000, 0x100);
    locked(lock(base + 0x2000, 0x100, 2, Some(kind2)));
    unlocking(lock(base + 0x2000, 0x100, 2, Some(kind2)));
    assert!(!final_at(base + 0x2000));
    // A texture: nothing.
    let texture = res(4 | 0x980, 0x0, base + 0x3000, 0x100);
    locked(lock(base + 0x3000, 0x100, 2, Some(texture)));
    unlocking(lock(base + 0x3000, 0x100, 2, Some(texture)));
    assert!(!final_at(base + 0x3000));
    // A lock beside the buffer: the clamped part is empty.
    let small = res(4, 0x0, base + 0x4000, 0x100);
    locked(lock(base + 0x4200, 0x100, 2, Some(small)));
    unlocking(lock(base + 0x4200, 0x100, 2, Some(small)));
    assert!(!final_at(base + 0x4000));
    assert!(!final_at(base + 0x4200));
    assert!(open_at(base + 0x4200).is_none());
}

#[test]
fn locks_that_say_nothing_are_ignored() {
    let _g = serial();
    let base = wc_span();
    let r = res(4, 0x0, base, 0x1000);
    created(r, true);
    // Null pointer, no size, a read lock: the final range stays.
    locked(lock(0, 0x100, 2, Some(r)));
    locked(lock(base, 0, 2, Some(r)));
    locked(lock(base, 0x100, 1, Some(r)));
    assert!(final_at(base));
    assert!(open_at(base).is_none());
    // A read lock's unlock makes nothing.
    unlocking(lock(base, 0x100, 1, Some(r)));
    assert!(final_at(base));
    // A lock outside the heap is not noted.
    let plain = plain_span();
    locked(lock(plain, 0x100, 2, Some(res(4, 0, plain, 0x100))));
    assert!(open_at(plain).is_none());
    // A lock with no resource still ends finals and is noted open; its
    // unlock returns before the open entry is touched.
    locked(lock(base, 0x100, 2, None));
    assert!(!final_at(base));
    assert_eq!(open_at(base).map(|w| w.1), Some(1));
    unlocking(lock(base, 0x100, 2, None));
    assert_eq!(open_at(base).map(|w| w.1), Some(1));
    unlocking(lock(base, 0x100, 2, Some(r)));
    assert!(open_at(base).is_none());
    assert!(final_at(base));
    // A lock reaching past the address space is dropped.
    locked(lock(usize::MAX - 0x10, 0x100, 2, None));
    assert!(open_at(usize::MAX - 0x10).is_none());
    released(base, 0);
}

#[test]
fn a_lock_that_straddles_the_heap_is_noted() {
    let _g = serial();
    let base = wc_span();
    let r = res(4, 0x0, base + SPAN - 0x100, 0x100);
    created(r, true);
    assert!(final_at(base + SPAN - 0x100));
    let l = lock(base + SPAN - 0x80, 0x100, 2, Some(r));
    locked(l);
    assert!(!final_at(base + SPAN - 0x100));
    assert_eq!(
        open_at(base + SPAN - 0x80).map(|w| w.0),
        Some(base + SPAN + 0x80)
    );
    unlocking(l);
    assert!(open_at(base + SPAN - 0x80).is_none());
    assert!(final_at(base + SPAN - 0x80));
    assert!(!final_at(base + SPAN - 0x81));
    released(base + SPAN - 0x100, 0);
}

#[test]
fn locks_on_taken_buffers_make_no_final_range() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 0, true, false, base, 0x1000, true),
        "taken"
    );
    let r = res(4, 0x80, base, 0x1000);
    let before = read_locks_on_taken();
    locked(lock(base, 0x1000, 1, Some(r)));
    assert_eq!(read_locks_on_taken() - before, 1);
    assert!(open_at(base).is_none());
    // A read lock beside the take is not counted.
    locked(lock(
        base + 0x2000,
        0x100,
        1,
        Some(res(4, 0x80, base + 0x2000, 0x100)),
    ));
    assert_eq!(read_locks_on_taken() - before, 1);
    let l = lock(base + 0x100, 0x100, 2, Some(r));
    locked(l);
    assert_eq!(open_at(base + 0x100).map(|w| w.1), Some(1));
    unlocking(l);
    assert!(open_at(base + 0x100).is_none());
    assert!(!final_at(base + 0x100));
    // Unlocked with no lock seen: no final either.
    unlocking(l);
    assert!(!final_at(base + 0x100));
    released(base, 0);
    assert!(!taken(base, 0x1000));
}

#[test]
fn locks_on_buffer_objects_stay_with_the_object() {
    let _g = serial();
    let base = wc_span();
    creating(0x0, 0, true, false);
    assert_eq!(word(registering(base, 0x1000)), "object");
    let r = res(4, 0x0, base, 0x1000);
    created(r, false);
    create_ended(true);
    let object = crate::bufobj::at(base).expect("object");
    // A write lock is the object's: not noted open here.
    let l = lock(base + 0x100, 0x100, 2, Some(r));
    locked(l);
    assert!(open_at(base + 0x100).is_none());
    unlocking(l);
    assert!(!final_at(base + 0x100));
    // Found by its pointer when the lock has no resource.
    locked(lock(base + 0x200, 0x10, 2, None));
    assert!(open_at(base + 0x200).is_none());
    assert!(crate::bufobj::lock_closing(&object));
    assert!(!crate::bufobj::lock_closing(&object));
    // A read lock takes it out of the class; later locks are the heap's.
    locked(lock(base, 0x100, 1, Some(r)));
    assert!(!object.still_in_class());
    let l = lock(base + 0x300, 0x100, 2, Some(r));
    locked(l);
    assert_eq!(open_at(base + 0x300).map(|w| w.1), Some(1));
    unlocking(l);
    assert!(final_at(base + 0x300));
    released(base, 0);
    assert!(crate::bufobj::at(base).is_none());
    assert!(!final_at(base + 0x300));
}

#[test]
fn readback_object_locks_are_the_readbacks() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 0x10, true, false, base, 0x100, true),
        "taken+data"
    );
    let r = res(4 | 0x10, 0x80, base, 0x100);
    let before = read_locks_on_taken();
    locked(lock(base, 0x100, 1, Some(r)));
    locked(lock(base, 0x100, 2, Some(r)));
    assert_eq!(read_locks_on_taken(), before);
    assert!(open_at(base).is_none());
    unlocking(lock(base, 0x100, 2, Some(r)));
    assert!(!final_at(base));
    released(base, 0);
    assert!(!taken(base, 0x100));
}

#[test]
fn borrowed_buffers_become_objects_once_their_releases_are_seen() {
    let _g = serial();
    let base = wc_span();
    let r = res(0, 0x0, base, 0x100);
    forget_borrowed_releases();
    creating(0x0, 0, false, false);
    created_borrowed(r);
    create_ended(true);
    assert!(crate::bufobj::at(base).is_none());

    release_hook_installed();
    creating(0x0, 0, false, false);
    created_borrowed(r);
    create_ended(true);
    let object = crate::bufobj::at(base).expect("borrowed object");
    assert_eq!((object.base, object.bytes), (base, 0x100));
    // A release with bit 2 is not a borrowed one.
    buffer_releasing(res(4, 0, base, 0x100));
    assert!(crate::bufobj::at(base).is_some());
    buffer_releasing(res(0, 0, 0, 0x100));
    assert!(crate::bufobj::at(base).is_some());
    // One over it is left out.
    creating(0x0, 0, false, false);
    created_borrowed(res(0, 0x0, base + 0x80, 0x100));
    create_ended(true);
    assert!(crate::bufobj::at(base + 0x80).is_none());
    buffer_releasing(r);
    assert!(crate::bufobj::at(base).is_none());

    // No creation under way, a GPU-write bind, a texture, outside the
    // heaps, a registration inside the creation, no memory: nothing.
    created_borrowed(res(0, 0x0, base + 0x400, 0x100));
    creating(0x80, 0, false, false);
    created_borrowed(res(0, 0x80, base + 0x500, 0x100));
    create_ended(true);
    creating(0x0, 0x980, false, false);
    created_borrowed(res(0x980, 0x0, base + 0x600, 0x100));
    create_ended(true);
    let plain = plain_span();
    creating(0x0, 0, false, false);
    created_borrowed(res(0, 0x0, plain, 0x100));
    create_ended(true);
    creating(0x0, 0, false, false);
    assert_eq!(word(registering(base + 0x700, 0x100)), "mirrored");
    created_borrowed(res(0, 0x0, base + 0x700, 0x100));
    create_ended(true);
    creating(0x0, 0, false, false);
    created_borrowed(res(0, 0x0, base + 0x800, 0));
    create_ended(true);
    for at in [0x400, 0x500, 0x600, 0x700, 0x800] {
        assert!(crate::bufobj::at(base + at).is_none(), "{at:#x}");
    }
    assert!(crate::bufobj::at(plain).is_none());
    // In the coherent heap, starting there is enough to be asked.
    let coherent = coherent_span();
    creating(0x0, 2, false, false);
    created_borrowed(res(2, 0x0, coherent, 0x100));
    create_ended(true);
    assert!(crate::bufobj::at(coherent).is_some());
    buffer_releasing(res(2, 0x0, coherent, 0x100));
    assert!(crate::bufobj::at(coherent).is_none());
}

#[test]
fn take_binds_and_resource_kinds() {
    let _g = serial();
    for (bind, want) in [
        (0x80u16, true),
        (0x180, true),
        (0xFF, true),
        (0x104, true),
        (0x108, true),
        (0x100, false),
        (0x10C, false),
        (0x4, false),
        (0x8, false),
        (0, false),
    ] {
        assert_eq!(takes_bind(bind), want, "{bind:#x}");
    }
    assert!(res(0x980, 0, 1, 1).is_texture());
    assert!(res(0x987, 0, 1, 1).is_texture());
    assert!(!res(0x900, 0, 1, 1).is_texture());
    assert!(!res(0x1980, 0, 1, 1).is_texture());
    assert!(res(4, 0, 1, 1).from_heap());
    assert!(res(5, 0, 1, 1).from_heap());
    assert!(!res(6, 0, 1, 1).from_heap());
    assert!(!res(7, 0, 1, 1).from_heap());
    assert!(!res(1, 0, 1, 1).from_heap());
    assert!(res(0x984, 0, 1, 1).from_heap());
}

#[cfg(not(feature = "diagnostics"))]
#[test]
fn the_registry_is_kept_only_in_diagnostics_builds() {
    let _g = serial();
    let base = wc_span();
    created(res(4, 0x80, base, 0x100), true);
    assert!(!in_registry(base));
    released(base, 0);
}

#[test]
fn meeting_finds_the_buffers_sharing_a_byte() {
    let _g = serial();
    let mut map = BTreeMap::new();
    map.insert(0x1000usize, empty_buf(0x100));
    map.insert(0x1200, empty_buf(0x200));
    map.insert(0x2000, empty_buf(0x10));
    let starts =
        |from: usize, to: usize| meeting(&map, from, to).map(|(m, _)| m).collect::<Vec<_>>();
    assert_eq!(starts(0x0, 0x1000), Vec::<usize>::new());
    assert_eq!(starts(0x0, 0x1001), vec![0x1000]);
    assert_eq!(starts(0x10FF, 0x1100), vec![0x1000]);
    assert_eq!(starts(0x1100, 0x1200), Vec::<usize>::new());
    assert_eq!(starts(0x1050, 0x1250), vec![0x1000, 0x1200]);
    assert_eq!(starts(0x1300, 0x2001), vec![0x1200, 0x2000]);
    assert_eq!(starts(0x1400, 0x2000), Vec::<usize>::new());
    assert_eq!(starts(0x0, 0x3000), vec![0x1000, 0x1200, 0x2000]);
    assert_eq!(starts(0x2005, 0x2006), vec![0x2000]);
    // An empty range inside a buffer meets it only by the one before.
    assert_eq!(starts(0x1050, 0x1050), vec![0x1000]);
    assert_eq!(starts(0x1000, 0x1000), Vec::<usize>::new());
    assert_eq!(
        meeting(&map, 0x1201, 0x1202)
            .map(|(_, b)| b.bytes)
            .collect::<Vec<_>>(),
        vec![0x200]
    );
}

#[test]
fn ring_watch_calls_are_inert_without_diagnostics() {
    let _g = serial();
    watch_rings(RingInputs {
        tls_slot: None,
        flags_offset: 0x12D8,
        flags_bits: 0x40,
        live_tick_at: 0,
        snapshot_tick_at: 0,
    });
    watched_ring_locked(0, 0, None, [0; 3], 0, 0);
    stale_entry(true);
    stale_entry(false);
}

#[test]
fn a_read_unlock_uses_up_an_open_write_window() {
    let _g = serial();
    let base = wc_span();
    let r = res(4, 0x0, base, 0x1000);
    locked(lock(base, 0x100, 2, Some(r)));
    assert_eq!(open_at(base), Some((base + 0x100, 1)));
    // The read unlock closes the window and makes nothing final.
    unlocking(lock(base, 0x100, 1, Some(r)));
    assert!(open_at(base).is_none());
    assert!(!final_at(base));
    // The write unlock after it finds no window.
    unlocking(lock(base, 0x100, 2, Some(r)));
    assert!(!final_at(base));
}

#[test]
fn a_window_keeps_the_farthest_end_in_either_order() {
    let _g = serial();
    let base = wc_span();
    let r = res(4, 0x0, base, 0x1000);
    locked(lock(base, 0x400, 2, Some(r)));
    locked(lock(base, 0x100, 2, Some(r)));
    assert_eq!(open_at(base), Some((base + 0x400, 2)));
    unlocking(lock(base, 0x100, 2, Some(r)));
    assert_eq!(open_at(base), Some((base + 0x400, 1)));
    // The last unlock's own size decides the final part.
    unlocking(lock(base, 0x100, 2, Some(r)));
    assert!(open_at(base).is_none());
    assert!(final_at(base + 0xFF));
    assert!(!final_at(base + 0x100));
    released(base, 0);
}

#[test]
fn taken_buffer_unlocks_by_mode() {
    let _g = serial();
    let base = wc_span();
    assert_eq!(
        create_once(0x80, 0, true, false, base, 0x1000, true),
        "taken"
    );
    let r = res(4, 0x80, base, 0x1000);
    // Read-write: the taken path, no final range.
    locked(lock(base, 0x100, 3, Some(r)));
    unlocking(lock(base, 0x100, 3, Some(r)));
    assert!(open_at(base).is_none());
    assert!(!final_at(base));
    // A write window closed by a read unlock: not the taken path, and not a
    // write, so nothing final either.
    locked(lock(base, 0x100, 2, Some(r)));
    unlocking(lock(base, 0x100, 1, Some(r)));
    assert!(open_at(base).is_none());
    assert!(!final_at(base));
    // Every close sends a taken buffer up, not only the last opener's.
    locked(lock(base, 0x100, 2, Some(r)));
    locked(lock(base, 0x100, 2, Some(r)));
    unlocking(lock(base, 0x100, 2, Some(r)));
    assert_eq!(open_at(base).map(|w| w.1), Some(1));
    unlocking(lock(base, 0x100, 2, Some(r)));
    assert!(open_at(base).is_none());
    assert!(!final_at(base));
    released(base, 0);
}

/// A hooked title call can arrive while a thread is being torn down, after
/// some of its thread-locals are gone. With no creation under way, the ring
/// depths, a registration, a creation's return and a borrowed creation must
/// then answer quietly as they do at any other time: the cells they read
/// hold plain values and have no destructor. Only the start and end of a
/// creation touch the object's cell, which does.
#[test]
fn calls_with_no_creation_under_way_stay_quiet_during_thread_teardown() {
    use std::sync::atomic::{AtomicU8, Ordering::SeqCst};
    /// 0: never ran, 1: quiet and mirrored, 2: panicked, 3: another answer.
    static OUTCOME: AtomicU8 = AtomicU8::new(0);
    struct LateCaller;
    impl Drop for LateCaller {
        fn drop(&mut self) {
            let answer = std::panic::catch_unwind(|| {
                ring_filling(true);
                ring_filling(false);
                taken_rings_making(true);
                taken_rings_making(false);
                object_rings_making(true);
                object_rings_making(false);
                let became = word(registering(0x1000, 0x100));
                created(res(0, 0, 0, 0), false);
                created_borrowed(res(0, 0, 0, 0));
                became
            });
            let code = match answer {
                Ok("mirrored") => 1,
                Ok(_) => 3,
                Err(_) => 2,
            };
            OUTCOME.store(code, SeqCst);
        }
    }
    thread_local! {
        static LATE: LateCaller = const { LateCaller };
    }
    let _g = serial();
    let worker = std::thread::spawn(|| {
        // The late caller's destructor is registered first; the object's
        // cell, made live by a whole creation, after it. The standard
        // library runs thread-local destructors last registered first, so
        // the late caller runs once the object's cell is gone.
        LATE.with(|_| {});
        creating(0, 0, false, false);
        create_ended(false);
    });
    assert!(worker.join().is_ok());
    assert_eq!(OUTCOME.load(SeqCst), 1);
}
