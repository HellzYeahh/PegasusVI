//! Waits for memory values, end to end: title lists that wait are made and
//! submitted through the title's own tables to title queues, and a counter
//! the list bumps after its wait tells whether the list ran. The hardware
//! case needs a D3D12 device and two host queues.

use std::sync::atomic::{AtomicU64, Ordering::Acquire, Ordering::Release};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE as COMPUTE_TYPE, D3D12_COMMAND_LIST_TYPE_DIRECT as DIRECT_TYPE,
    D3D12_COMMAND_QUEUE_DESC, D3D12_COMPARISON_FUNC_EQUAL as EQUAL_FUNC,
};

use super::values::write_later;
use super::{
    ALLOCATOR_IIDS, LIST_FUNCTIONS, LIST_IIDS, NEWER_LIST_FUNCTIONS, Object, PAGEABLE_IIDS, S_OK,
    This, TitleList, ValueWait, close, create_allocator, make_list,
};
use crate::host::wait_test_support::{self as support, HostQueueHold};
use crate::host::{Host, sending_ahead};
use crate::queue::{PassReleaser, Written, release_held};
use crate::queues::{self, COMPUTE, MAIN};

const GRAPHICS_LIST: u32 = DIRECT_TYPE.0 as u32;
const COMPUTE_LIST: u32 = COMPUTE_TYPE.0 as u32;
const EQUALS: u32 = EQUAL_FUNC.0 as u32;
const PATIENCE: Duration = Duration::from_secs(5);

/// Slots of the title's tables these cases call.
const QUEUE_EXECUTE: usize = 10;
const RELEASE: usize = 2;
const WRITE32: usize = 69;
const OLDER_WAIT32: usize = 71;
const OLDER_WAIT64: usize = 72;
const NEWER_WAIT32: usize = 73;

type Wait32 = extern "system" fn(This, u64, u32, u32, u32, u32);
type Wait64 = extern "system" fn(This, u64, u32, u64, u32);

/// A title object made here, released through its table when dropped.
struct Made(This);

impl Made {
    /// The method at `slot` of the object's table, as `F`.
    fn method<F: Copy>(&self, slot: usize) -> F {
        assert_eq!(size_of::<F>(), size_of::<*const ()>());
        // SAFETY: a live object of ours; the cases name slots its table has
        // and the method's own signature.
        unsafe {
            let entry = *(*self.0).table().add(slot);
            std::mem::transmute_copy(&entry)
        }
    }
}

impl Drop for Made {
    fn drop(&mut self) {
        let release: extern "system" fn(This) -> u32 = self.method(RELEASE);
        let _left = release(self.0);
    }
}

fn title_queue(list_type: u32) -> Made {
    let kind = match list_type {
        COMPUTE_LIST => COMPUTE_TYPE,
        _ => DIRECT_TYPE,
    };
    let queue_desc = D3D12_COMMAND_QUEUE_DESC {
        Type: kind,
        ..Default::default()
    };
    let mut made: This = std::ptr::null();
    let made_ok = crate::queue::create(
        std::ptr::null(),
        (&raw const queue_desc).cast(),
        PAGEABLE_IIDS.first().unwrap(),
        &mut made,
    );
    assert_eq!(made_ok, S_OK);
    Made(made)
}

/// An open title list of `list_type` on the older or newer table, whatever
/// the title profile says.
fn title_list(list_type: u32, newer: bool) -> Made {
    let mut allocator: This = std::ptr::null();
    let allocator_ok = create_allocator(
        std::ptr::null(),
        list_type,
        &ALLOCATOR_IIDS[0],
        &mut allocator,
    );
    assert_eq!(allocator_ok, S_OK);
    let pool = Made(allocator);
    let mut made: This = std::ptr::null();
    let list_ok = make_list(
        list_type,
        pool.0,
        std::ptr::null(),
        &LIST_IIDS[0],
        &mut made,
    );
    assert_eq!(list_ok, S_OK);
    let functions = match newer {
        true => &NEWER_LIST_FUNCTIONS,
        false => &LIST_FUNCTIONS,
    };
    // SAFETY: the case holds the only reference to the new list, and adds
    // the one `Made` gives back when dropped.
    unsafe { (*made.cast_mut().cast::<TitleList>()).base = Object::new(functions) };
    crate::object::add_ref(made);
    assert!(super::host_list(made).is_some());
    Made(made)
}

fn close_and_submit(queue: &Made, list: &Made) {
    let closed = close(list.0);
    assert_eq!(closed, S_OK);
    let execute: extern "system" fn(This, u32, *const This) = queue.method(QUEUE_EXECUTE);
    let lists = [list.0];
    execute(queue.0, 1, lists.as_ptr());
}

/// A word a list waits on, and a counter the list bumps after its wait.
/// Static: the relay may still hold their addresses after a case fails.
struct Watched {
    value: AtomicU64,
    runs: AtomicU64,
}

impl Watched {
    const fn holding(word: u64) -> Self {
        Self {
            value: AtomicU64::new(word),
            runs: AtomicU64::new(0),
        }
    }

    fn at(&self) -> u64 {
        self.value.as_ptr() as u64
    }

    fn runs(&self) -> u64 {
        self.runs.load(Acquire)
    }

    /// The list adds one to the counter where it stands.
    fn bumped_by(&'static self, list: &Made) {
        static INCREMENT: u64 = 1;
        let add = Written::OwnPlusMapped((&raw const INCREMENT) as usize);
        write_later(list.0, self.runs.as_ptr() as u64, add, 8);
    }
}

/// Submits to `queue` a list that waits for the low half of `watched`'s
/// word, masked by `mask`, to equal 1, then bumps its counter.
fn submit_masked_wait(queue: &Made, newer: bool, watched: &'static Watched, mask: u32) {
    let list = title_list(GRAPHICS_LIST, newer);
    let wait32: Wait32 = list.method(if newer { NEWER_WAIT32 } else { OLDER_WAIT32 });
    wait32(list.0, watched.at(), EQUALS, 1, mask, 0);
    watched.bumped_by(&list);
    close_and_submit(queue, &list);
}

/// Lets the queues send what they can.
fn release_ready() {
    let forced = false;
    release_held(forced, PassReleaser::QueueCall);
}

fn signalled(gpu: &Host) -> u64 {
    support::queue_state(gpu, MAIN).signalled
}

fn expect_one_run(gpu: &Host, watched: &Watched, case: &str) {
    let give_up = Instant::now() + PATIENCE;
    while watched.runs() == 0 && Instant::now() < give_up {
        release_ready();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(watched.runs(), 1, "{case}");
    let before = signalled(gpu);
    release_ready();
    assert_eq!(signalled(gpu), before, "{case}: repeat poll");
    assert_eq!(watched.runs(), 1, "{case}: repeat poll");
    println!("{case}: the list ran once, and not again on a second poll");
}

fn expect_held(gpu: &Host, watched: &Watched, signalled_before: u64, case: &str) {
    release_ready();
    assert_eq!(watched.runs(), 0, "{case}");
    assert_eq!(
        signalled(gpu),
        signalled_before,
        "{case}: the waiting list was sent"
    );
    println!("{case}: the list has not run after the ready work was sent");
}

/// A compute list writes the value a graphics list waits for: the graphics
/// list waits on the GPU for the compute queue's fence, and runs only once
/// the compute list has.
fn producer_on_the_gpu(gpu: &Host, consumer: &Made) {
    static WATCHED: Watched = Watched::holding(0x0001_0000);

    let producer = title_queue(COMPUTE_LIST);
    let writer = title_list(COMPUTE_LIST, false);
    let graphics_at_start = signalled(gpu);
    submit_masked_wait(consumer, false, &WATCHED, 0xffff);
    expect_held(
        gpu,
        &WATCHED,
        graphics_at_start,
        "cross-queue wait, producer not yet submitted",
    );

    let write32: extern "system" fn(This, u64, u32, u32, u32) = writer.method(WRITE32);
    write32(writer.0, WATCHED.at(), 0x1234_0001, 0, 0);

    let compute_at_start = support::queue_state(gpu, COMPUTE).signalled;
    let hold = HostQueueHold::new(gpu, COMPUTE, PATIENCE);
    close_and_submit(&producer, &writer);

    let compute_now = support::queue_state(gpu, COMPUTE);
    let graphics_now = support::queue_state(gpu, MAIN);
    assert!(
        compute_now.signalled > compute_at_start,
        "the producing list was not sent"
    );
    assert!(
        graphics_now.signalled > graphics_at_start,
        "the write in flight did not let the waiting list be sent"
    );
    let behind = graphics_now.waited_for_other;
    assert!(
        compute_at_start < behind && behind <= compute_now.signalled,
        "the waiting list is not behind the producer's fence: {compute_now:?}, {graphics_now:?}",
    );
    assert!(
        compute_now.completed < behind,
        "the producer ran before the hold opened"
    );
    assert!(
        graphics_now.completed < graphics_now.signalled,
        "the waiting list ran with the hold closed"
    );
    assert_eq!(
        WATCHED.runs(),
        0,
        "the waiting list bumped its counter with the hold closed"
    );
    assert!(
        hold.holding(),
        "the hold opened on its own (timeout) while lists were sent"
    );
    println!("cross-queue wait: both lists submitted, and the waiting one has not run");

    // Dropping the hold opens it.
    std::mem::drop(hold);
    expect_one_run(gpu, &WATCHED, "cross-queue wait after producer completion");
}

#[test]
#[ignore = "needs a D3D12 device with enhanced barriers and two host queues"]
fn wait32_mask_on_guest_queues() {
    let gpu = crate::host::host().expect("a D3D12 device with enhanced barriers");
    println!("D3D12 adapter: {}", support::adapter_name(gpu));
    assert!(
        sending_ahead(),
        "submissions must be sent ahead (no PEGASUS_GPU_TIMING)"
    );
    assert_eq!(
        queues::for_kind(COMPUTE_LIST),
        queues::COMPUTE,
        "compute lists must have a host queue of their own"
    );
    let consumer = title_queue(GRAPHICS_LIST);

    // The low half matches under the mask at once, on either table.
    static OLDER: Watched = Watched::holding(0xabcd_0001);
    static NEWER: Watched = Watched::holding(0xabcd_0001);
    submit_masked_wait(&consumer, false, &OLDER, 0xffff);
    expect_one_run(gpu, &OLDER, "legacy table masked EQUAL");
    submit_masked_wait(&consumer, true, &NEWER, 0xffff);
    expect_one_run(gpu, &NEWER, "newer table masked EQUAL");

    // Only high bits set: held until the CPU writes a match.
    static FROM_CPU: Watched = Watched::holding(0x0001_0000);
    let before = signalled(gpu);
    submit_masked_wait(&consumer, false, &FROM_CPU, 0xffff);
    expect_held(
        gpu,
        &FROM_CPU,
        before,
        "masked EQUAL, the match only above the mask",
    );
    FROM_CPU.value.store(0x1234_0001, Release);
    expect_one_run(gpu, &FROM_CPU, "masked EQUAL after CPU publication");

    // A 64-bit wait compares all of the word.
    static WHOLE: Watched = Watched::holding(0x0000_0002_0000_0001);
    let list = title_list(GRAPHICS_LIST, false);
    let wait64: Wait64 = list.method(OLDER_WAIT64);
    let wanted = 0x0000_0001_0000_0001;
    wait64(list.0, WHOLE.at(), EQUALS, wanted, 0);
    WHOLE.bumped_by(&list);
    let before = signalled(gpu);
    close_and_submit(&consumer, &list);
    expect_held(gpu, &WHOLE, before, "64-bit EQUAL with differing high bits");
    WHOLE.value.store(wanted, Release);
    expect_one_run(gpu, &WHOLE, "64-bit EQUAL after exact CPU publication");

    producer_on_the_gpu(gpu, &consumer);

    // A zero mask sees zero, which never equals 1.
    static MASKED_OUT: Watched = Watched::holding(0xffff_ffff);
    let before = signalled(gpu);
    submit_masked_wait(&consumer, false, &MASKED_OUT, 0);
    expect_held(
        gpu,
        &MASKED_OUT,
        before,
        "zero mask against a reference of 1",
    );
}

#[test]
fn only_the_word_read_is_masked() {
    let word: u64 = 0x0000_0002_ABCD_0001;
    let at = std::ptr::from_ref(&word) as u64;

    let low_half = ValueWait::pinned(at, 3, 1, Some(0xffff));
    assert!(low_half.met());
    assert!(low_half.holds_for(word));

    // The reference is not masked.
    let wide_reference = ValueWait::pinned(at, 3, 0xABCD_0001, Some(0xffff));
    assert!(!wide_reference.met());
    assert!(!wide_reference.holds_for(word));

    let nothing_seen = ValueWait::pinned(at, 3, 1, Some(0));
    assert!(!nothing_seen.holds_for(u64::MAX));
    let zero_wanted = ValueWait::pinned(at, 3, 0, Some(0));
    assert!(zero_wanted.holds_for(u64::MAX));
}
