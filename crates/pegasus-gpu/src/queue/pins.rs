//! Behaviour pins for the queue object, written against the code before its
//! rewrite. Everything a case does goes through the queue's method table,
//! the fence module or the small adapter below; only the adapter names
//! private items of the queue module, so the cases and their expected
//! values stay as they are when the module's insides change.

use std::sync::atomic::AtomicU64;

use crate::object::{E_INVALIDARG, HRESULT, S_OK, This};

// ---- adapter: the only place that names the queue module's private items ----

pub(super) mod adapter {
    use super::super::*;

    pub(super) fn base_table() -> [*const (); 38] {
        object::d3d12_object(object::missing_table::<QUEUE, 38>())
    }

    pub(super) fn tables() -> [[*const (); 38]; 2] {
        [method_table(false), method_table(true)]
    }

    /// The methods by name, to say which one a slot holds.
    pub(super) fn named() -> Vec<(*const (), &'static str)> {
        vec![
            (query as *const (), "query"),
            (release as *const (), "release"),
            (object::parent_device as *const (), "parent_device"),
            (execute as *const (), "execute"),
            (pix_marker as *const (), "set_marker"),
            (pix_begin as *const (), "begin_event"),
            (pix_end as *const (), "end_event"),
            (pix_gpu_marker as *const (), "insert_gpu_marker"),
            (pix_timing_marker as *const (), "insert_timing_marker"),
            (signal as *const (), "signal"),
            (wait as *const (), "wait"),
            (ticks_per_second as *const (), "timestamp_frequency"),
            (suspend_x as *const (), "suspend"),
            (resume_x as *const (), "resume"),
            (get_desc as *const (), "desc"),
            (present::present as *const (), "present"),
            (signal_x as *const (), "signal2_x"),
            (execute_x as *const (), "execute_x"),
        ]
    }

    pub(super) fn first_iid() -> &'static Iid {
        &QUEUE_IIDS[0]
    }

    pub(super) fn is_newer(q: This) -> bool {
        // SAFETY: a live queue object.
        unsafe { (*q).table() == NEWER_TABLE.0.as_ptr() }
    }

    pub(super) fn create_pc(desc: *const [u32; 4], out: *mut This) -> HRESULT {
        create(std::ptr::null(), desc.cast(), first_iid(), out)
    }

    pub(super) fn create_console(desc: *const [u32; 4], out: *mut This) -> HRESULT {
        create_x(std::ptr::null(), desc.cast(), first_iid(), out)
    }

    pub(super) fn is_waiting(q: This) -> bool {
        line::standing().contains(&(q as usize))
    }

    /// Puts a wait for a memory value at the end of what the queue holds,
    /// as a submission whose list waits does.
    pub(super) fn hold_value(q: This, address: u64, comparison: u32, reference: u64) {
        let wait = crate::list::ValueWait::pinned(address, comparison, reference, None);
        lock(&queue(q).line).push_back(Pending::Memory(wait));
        line::stand(q);
    }

    /// Whether `hold` adds to the queue (it holds something already); what
    /// it adds is a wait for `fence` to reach 0, met by any fence.
    pub(super) fn holds_more(q: This, fence: This) -> bool {
        line::join_if_standing(q, || Pending::Fence {
            fence: fence as usize,
            value: 0,
        })
    }

    /// One pass over the queues, advancing only satisfied waits.
    pub(super) fn pass() {
        let _one = line::take_pass(PassReleaser::Fence);
        line::run_lines_with(send_mark);
    }

    /// Runs `release_at_present`, waiting cleanly until all standing waits are met.
    pub(super) fn present_release() {
        line::release_at_present();
    }

    /// Tests that give queues something to hold take this: a forced pass
    /// runs every queue on, so two such tests at once would see each
    /// other's.
    pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        lock(&ONE)
    }

    pub(super) fn releasers() -> [usize; 5] {
        [
            PassReleaser::QueueCall as usize,
            PassReleaser::TitlePresent as usize,
            PassReleaser::Fence as usize,
            PassReleaser::Helper as usize,
            PassReleaser::Watcher as usize,
        ]
    }
}

// ---- helpers through stable names ----

fn slot(q: This, index: usize) -> *const () {
    // SAFETY: a live object; the index is inside its 38-slot table.
    unsafe { *(*q).table().add(index) }
}

/// The slot of a method in older titles' tables, moved for newer ones.
fn place(q: This, older: usize) -> usize {
    if adapter::is_newer(q) && older >= 14 {
        older + 2
    } else {
        older
    }
}

fn drop_ref(object: This) {
    let release: extern "system" fn(This) -> u32 =
        // SAFETY: slot 2 of every object is its release.
        unsafe { std::mem::transmute(slot(object, 2)) };
    release(object);
}

fn new_queue(kind: u32) -> This {
    let desc = [kind, 0, 0, 0];
    let mut handed: This = std::ptr::null();
    assert_eq!(adapter::create_pc(&desc, &mut handed), S_OK);
    handed_out(handed)
}

/// What a creation handed back, checked to be something.
fn handed_out(handed: This) -> This {
    assert!(!handed.is_null());
    handed.cast()
}

fn new_fence(start: u64) -> This {
    let mut handed: This = std::ptr::null();
    let iid = &crate::fence::FENCE_IIDS[0];
    let made = crate::fence::create(std::ptr::null(), start, 0, iid, &mut handed);
    assert_eq!(made, S_OK);
    handed_out(handed)
}

/// A pass as a fence signal asks for it.
fn fence_pass() {
    crate::queue::release_held(crate::queue::PassReleaser::Fence)
}

fn wait_on(q: This, fence: This, value: u64) -> HRESULT {
    let wait: extern "system" fn(This, This, u64) -> HRESULT =
        // SAFETY: the queue's wait method.
        unsafe { std::mem::transmute(slot(q, place(q, 15))) };
    wait(q, fence, value)
}

fn signal_on(q: This, fence: This, value: u64) -> HRESULT {
    let signal: extern "system" fn(This, This, u64) -> HRESULT =
        // SAFETY: the queue's signal method.
        unsafe { std::mem::transmute(slot(q, place(q, 14))) };
    signal(q, fence, value)
}

fn fence_at(fence: This) -> u64 {
    crate::fence::value(fence)
}

// ---- the method tables ----

#[test]
fn method_tables_by_slot() {
    let _serial = adapter::serial();
    let base = adapter::base_table();
    let named = adapter::named();
    let name = |f: *const ()| {
        named
            .iter()
            .find(|(m, _)| *m == f)
            .map_or("unknown", |(_, n)| *n)
    };
    let [older, newer] = adapter::tables();
    let differs = |t: &[*const (); 38]| -> Vec<(usize, &str)> {
        (0..38)
            .filter(|&i| t[i] != base[i])
            .map(|i| (i, name(t[i])))
            .collect()
    };
    let older_expected = vec![
        (0, "query"),
        (2, "release"),
        (7, "parent_device"),
        (10, "execute"),
        (11, "set_marker"),
        (12, "begin_event"),
        (13, "end_event"),
        (14, "signal"),
        (15, "wait"),
        (16, "timestamp_frequency"),
        (21, "suspend"),
        (22, "resume"),
        (26, "desc"),
        (30, "present"),
        (32, "signal2_x"),
        (33, "execute_x"),
    ];
    let newer_expected = vec![
        (0, "query"),
        (2, "release"),
        (7, "parent_device"),
        (10, "execute"),
        (11, "set_marker"),
        (12, "begin_event"),
        (13, "end_event"),
        (14, "insert_gpu_marker"),
        (15, "insert_timing_marker"),
        (16, "signal"),
        (17, "wait"),
        (18, "timestamp_frequency"),
        (23, "suspend"),
        (24, "resume"),
        (28, "desc"),
        (32, "present"),
        (34, "signal2_x"),
        (35, "execute_x"),
    ];
    assert_eq!(differs(&older), older_expected);
    assert_eq!(differs(&newer), newer_expected);
}

// ---- creation and the description ----

fn desc_of(q: This) -> [u32; 4] {
    let get: extern "system" fn(This, *mut [u32; 4]) =
        // SAFETY: the queue's description getter.
        unsafe { std::mem::transmute(slot(q, place(q, 26))) };
    let mut filled = [0xdead_beef_u32; 4];
    get(q, &mut filled);
    // A null out pointer is ignored.
    get(q, std::ptr::null_mut());
    filled
}

#[test]
fn creation_and_description() {
    let _serial = adapter::serial();
    let mut handed: This = std::ptr::null();
    assert_eq!(
        adapter::create_pc(std::ptr::null(), &mut handed),
        E_INVALIDARG
    );
    assert_eq!(
        adapter::create_console(std::ptr::null(), &mut handed),
        E_INVALIDARG
    );

    // The title reads the queue's list type at offset 0x10.
    let kind_word = |q: This| {
        // SAFETY: a live queue object, larger than 0x14 bytes.
        unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }
    };

    let pc = [1, (-3i32) as u32, 7, 2];
    let mut made: This = std::ptr::null();
    assert_eq!(adapter::create_pc(&pc, &mut made), S_OK);
    assert_eq!(desc_of(made), pc);
    assert_eq!(kind_word(made), 1);
    drop_ref(made);

    // The console's description: kind, flags, engine or pipe, queue.
    let console = [2, 5, 9, 3];
    let mut console_made: This = std::ptr::null();
    assert_eq!(adapter::create_console(&console, &mut console_made), S_OK);
    assert_eq!(desc_of(console_made), [2, 0, 5, 1]);
    assert_eq!(kind_word(console_made), 2);
    drop_ref(console_made);
}

#[test]
fn timestamp_frequency_resume_and_null_arguments() {
    let _serial = adapter::serial();
    let q = new_queue(0);
    let frequency: extern "system" fn(This, *mut u64) -> HRESULT =
        // SAFETY: the queue's timestamp frequency method.
        unsafe { std::mem::transmute(slot(q, place(q, 16))) };
    let mut ticks = 0u64;
    assert_eq!(frequency(q, &mut ticks), S_OK);
    assert_eq!(ticks, 100_000_000);
    assert_eq!(frequency(q, std::ptr::null_mut()), E_INVALIDARG);

    let resume: extern "system" fn(This) -> HRESULT =
        // SAFETY: the queue's resume method.
        unsafe { std::mem::transmute(slot(q, place(q, 22))) };
    assert_eq!(resume(q), S_OK);

    assert_eq!(wait_on(q, std::ptr::null(), 1), E_INVALIDARG);
    assert_eq!(signal_on(q, std::ptr::null(), 1), E_INVALIDARG);

    // A submission with no lists does nothing.
    let execute: extern "system" fn(This, u32, *const This) =
        // SAFETY: the queue's submission method.
        unsafe { std::mem::transmute(slot(q, 10)) };
    execute(q, 3, std::ptr::null());
    assert!(!adapter::is_waiting(q));
    drop_ref(q);
}

// ---- waits for fences, signals and the order they run in ----

#[test]
fn fence_waits_hold_signals_in_order() {
    let _serial = adapter::serial();
    let q = new_queue(0);
    let gate = new_fence(0);
    let gate2 = new_fence(0);
    let progress = new_fence(0);

    // A wait for a value the fence has reached, with nothing held, is
    // nothing; the signal behind it is made at once.
    assert_eq!(wait_on(q, gate, 0), S_OK);
    assert!(!adapter::is_waiting(q));
    assert!(!adapter::holds_more(q, gate));
    assert_eq!(signal_on(q, progress, 4), S_OK);
    assert_eq!(fence_at(progress), 4);

    // A wait for a value not reached holds what comes after it.
    assert_eq!(wait_on(q, gate, 1), S_OK);
    assert!(adapter::is_waiting(q));
    assert_eq!(signal_on(q, progress, 7), S_OK);
    // A wait for a reached value behind a held one is held too.
    assert_eq!(wait_on(q, progress, 0), S_OK);
    assert_eq!(wait_on(q, gate2, 3), S_OK);
    assert_eq!(signal_on(q, progress, 9), S_OK);
    assert_eq!(fence_at(progress), 4);

    let report = crate::queue::standing_report();
    let line = report
        .iter()
        .find(|l| l.contains(&format!("{:#x}", q as usize)))
        .expect("the queue is in the report while it holds something");
    assert!(line.contains(&format!("{:#x}", gate as usize)));

    // A pass with the first fence short of its value moves nothing.
    adapter::pass();
    assert_eq!(fence_at(progress), 4);
    assert!(adapter::is_waiting(q));

    // The first fence reached: up to the second wait.
    crate::fence::set(gate, 1);
    fence_pass();
    assert_eq!(fence_at(progress), 7);
    assert!(adapter::is_waiting(q));

    // The second reached: the rest, and the queue leaves the list.
    crate::fence::set(gate2, 3);
    fence_pass();
    assert_eq!(fence_at(progress), 9);
    assert!(!adapter::is_waiting(q));
    assert!(
        !crate::queue::standing_report()
            .iter()
            .any(|l| l.contains(&format!("{:#x}", q as usize)))
    );

    for o in [q, gate, gate2, progress] {
        drop_ref(o);
    }
}

#[test]
fn release_at_present_waits_for_concurrent_fence_and_memory_waits_without_forced_bypass() {
    let _serial = adapter::serial();
    static WORD: AtomicU64 = AtomicU64::new(0);
    WORD.store(0, std::sync::atomic::Ordering::Release);
    let address = WORD.as_ptr() as u64;

    // 1. Concurrent Pending::Memory satisfaction: release_at_present must NOT
    //    bypass the unmet memory wait, and must release PASS so a concurrent
    //    writer can publish the value and let the queued signal run afterward.
    let q = new_queue(0);
    let progress = new_fence(0);
    adapter::hold_value(q, address, EQUAL, 0xCAFE);
    assert_eq!(signal_on(q, progress, 10), S_OK);
    adapter::pass();
    assert_eq!(fence_at(progress), 0);
    assert!(adapter::is_waiting(q));

    let progress_addr = progress as usize;
    let mem_writer = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        // Before publication, the dependent signal MUST NOT have fired.
        assert_eq!(
            fence_at(progress_addr as This),
            0,
            "present must not bypass an unmet memory wait"
        );
        WORD.store(0xCAFE, std::sync::atomic::Ordering::Release);
    });
    adapter::present_release();
    mem_writer.join().expect("memory writer thread panicked");
    assert_eq!(fence_at(progress), 10);
    assert!(!adapter::is_waiting(q));

    // 2. Concurrent Pending::Fence satisfaction via ID3D12Fence::Signal:
    //    release_at_present must drop PASS while waiting so the signalling
    //    thread can acquire PASS without deadlocking and never skips the wait.
    let gate = new_fence(0);
    assert_eq!(wait_on(q, gate, 5), S_OK);
    assert_eq!(signal_on(q, progress, 20), S_OK);
    adapter::pass();
    assert_eq!(fence_at(progress), 10);
    assert!(adapter::is_waiting(q));

    let gate_addr = gate as usize;
    let fence_signaller = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        // Before the fence reaches 5, the signal behind it MUST NOT have run.
        assert_eq!(
            fence_at(progress_addr as This),
            10,
            "present must not bypass an unmet fence wait"
        );
        // Calls crate::fence::signal which acquires PASS via release_held.
        assert_eq!(crate::fence::signal(gate_addr as This, 5), S_OK);
    });
    adapter::present_release();
    fence_signaller
        .join()
        .expect("fence signaller thread panicked");
    assert_eq!(fence_at(gate), 5);
    assert_eq!(fence_at(progress), 20);
    assert!(!adapter::is_waiting(q));

    for o in [q, gate, progress] {
        drop_ref(o);
    }
}

#[test]
fn a_null_queue_signals_at_once_and_never_holds() {
    let _serial = adapter::serial();
    let progress = new_fence(0);
    let gate = new_fence(0);
    let q = new_queue(0);
    let signal: extern "system" fn(This, This, u64) -> HRESULT =
        // SAFETY: the queue's signal method, called with no queue.
        unsafe { std::mem::transmute(slot(q, place(q, 14))) };
    let wait: extern "system" fn(This, This, u64) -> HRESULT =
        // SAFETY: the queue's wait method, called with no queue.
        unsafe { std::mem::transmute(slot(q, place(q, 15))) };
    assert_eq!(wait(std::ptr::null(), gate, 10), S_OK);
    assert_eq!(signal(std::ptr::null(), progress, 3), S_OK);
    assert_eq!(fence_at(progress), 3);
    assert!(!adapter::holds_more(std::ptr::null(), gate));
    for o in [q, gate, progress] {
        drop_ref(o);
    }
}

#[test]
fn releasing_a_waiting_queue_drops_what_it_holds() {
    let _serial = adapter::serial();
    let q = new_queue(0);
    let gate = new_fence(0);
    let progress = new_fence(0);
    assert_eq!(wait_on(q, gate, 1), S_OK);
    assert_eq!(signal_on(q, progress, 2), S_OK);
    assert!(adapter::is_waiting(q));
    let address = q as usize;
    drop_ref(q);
    assert!(
        !crate::queue::standing_report()
            .iter()
            .any(|l| l.contains(&format!("{address:#x} ")))
    );
    crate::fence::set(gate, 1);
    fence_pass();
    assert_eq!(fence_at(progress), 0);
    for o in [gate, progress] {
        drop_ref(o);
    }
}

// ---- waits for memory values ----

const EQUAL: u32 = 3;

#[test]
fn memory_value_waits_stand_until_met() {
    let _serial = adapter::serial();
    static WORD: AtomicU64 = AtomicU64::new(0);
    WORD.store(0, std::sync::atomic::Ordering::Release);
    let address = WORD.as_ptr() as u64;

    // Met later: nothing moves before, everything after.
    let q = new_queue(0);
    let progress = new_fence(0);
    adapter::hold_value(q, address, EQUAL, 0x51);
    assert!(adapter::holds_more(q, progress));
    assert_eq!(signal_on(q, progress, 3), S_OK);
    adapter::pass();
    assert_eq!(fence_at(progress), 0);
    assert!(adapter::is_waiting(q));
    WORD.store(0x51, std::sync::atomic::Ordering::Release);
    adapter::pass();
    assert_eq!(fence_at(progress), 3);
    assert!(!adapter::is_waiting(q));

    // A fence wait for a reached value behind an unmet value wait is held,
    // and both pass once the value is there.
    let reached = new_fence(2);
    adapter::hold_value(q, address, EQUAL, 0x99);
    assert_eq!(wait_on(q, reached, 1), S_OK);
    assert_eq!(signal_on(q, progress, 8), S_OK);
    adapter::pass();
    assert_eq!(fence_at(progress), 3);
    WORD.store(0x99, std::sync::atomic::Ordering::Release);
    adapter::pass();
    assert_eq!(fence_at(progress), 8);
    assert!(!adapter::is_waiting(q));

    // A wait at address 0 counts as met.
    adapter::hold_value(q, 0, EQUAL, 1);
    assert_eq!(signal_on(q, progress, 11), S_OK);
    adapter::pass();
    assert_eq!(fence_at(progress), 11);
    assert!(!adapter::is_waiting(q));

    for o in [q, progress, reached] {
        drop_ref(o);
    }
}

// ---- bottom-of-pipe writes ----

#[test]
fn bottom_of_pipe_writes_store_what_they_name() {
    let _serial = adapter::serial();
    use crate::queue::Written;
    let value = 0x1122_3344_5566_7788_u64;

    let mut bytes = [0xaa_u8; 16];
    Written::Value(value).write(bytes.as_mut_ptr().wrapping_add(1), 4);
    assert_eq!(
        bytes,
        [
            0xaa, 0x88, 0x77, 0x66, 0x55, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
            0xaa, 0xaa
        ]
    );
    let mut bytes = [0xaa_u8; 16];
    Written::Value(value).write(bytes.as_mut_ptr().wrapping_add(3), 8);
    assert_eq!(&bytes[3..11], &value.to_le_bytes());
    assert_eq!(bytes[2], 0xaa);
    assert_eq!(bytes[11], 0xaa);
    // Any width but 4 is a qword.
    let mut bytes = [0xaa_u8; 16];
    Written::Value(value).write(bytes.as_mut_ptr(), 2);
    assert_eq!(&bytes[..8], &value.to_le_bytes());
    assert_eq!(bytes[8], 0xaa);

    let mapped = 0x0bad_f00d_u64;
    let mut word = [0u8; 8];
    Written::MappedQword(std::ptr::from_ref(&mapped) as usize).write(word.as_mut_ptr(), 8);
    assert_eq!(u64::from_le_bytes(word), mapped);

    let own = AtomicU64::new(5);
    Written::OwnValue(41).write(own.as_ptr().cast(), 8);
    assert_eq!(own.load(std::sync::atomic::Ordering::Relaxed), 41);
    let add = 9u64;
    Written::OwnPlusMapped(std::ptr::from_ref(&add) as usize).write(own.as_ptr().cast(), 4);
    assert_eq!(own.load(std::sync::atomic::Ordering::Relaxed), 50);

    let clock = |what: Written| {
        let mut read = [0u8; 8];
        what.write(read.as_mut_ptr(), 8);
        u64::from_le_bytes(read)
    };
    let (cpu_before, cpu_after) = (clock(Written::CpuClock), clock(Written::CpuClock));
    assert!(cpu_before > 0);
    assert!(cpu_after >= cpu_before);
    let gpu_before = clock(Written::GpuClock);
    std::thread::sleep(std::time::Duration::from_millis(2));
    let gpu_after = clock(Written::GpuClock);
    // 100 MHz ticks: 2 ms is at least 200,000 of them.
    assert!(gpu_after >= gpu_before + 200_000);
}

#[test]
fn releaser_places_and_their_count() {
    let _serial = adapter::serial();
    assert_eq!(adapter::releasers(), [0, 1, 2, 3, 4]);
    assert_eq!(crate::queue::pass_waits().len(), 5);
}
