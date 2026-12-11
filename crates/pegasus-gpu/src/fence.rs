//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, LockResult, Mutex, MutexGuard};

use crate::object::{FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::queue::{self, PassReleaser};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 4] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// A Win32 event the title asked to have set once the fence reaches `at`.
#[derive(Clone, Copy)]
struct EventAt {
    at: u64,
    /// The event handle, kept as an integer so the fence stays `Send` and `Sync`.
    event: usize,
}

impl EventAt {
    /// Sets the event when `reached` is at or past its value. True when it was set.
    fn fire_if_reached(self, reached: u64) -> bool {
        if self.at > reached {
            return false;
        }
        raise(self.event);
        true
    }
}

/// The object behind the title's `ID3D12Fence`. It starts with its COM header.
#[repr(C)]
struct FenceObject {
    object: Object,
    /// The current value. Titles also read it straight from memory, at the
    /// address `GetGPUVirtualAddress` hands out.
    value: AtomicU64,
    flags: u32,
    /// Events still waiting for their value. A new value is stored under this
    /// lock, so a caller checking the value under it cannot miss a move.
    events: Mutex<Vec<EventAt>>,
    /// Woken after every move, for callers that block without an event.
    moved: Condvar,
    /// How many callers without an event sleep on `moved` right now (tests
    /// wait for it). Changed only under `events`.
    #[cfg(test)]
    sleepers: std::sync::atomic::AtomicUsize,
}

impl FenceObject {
    /// The fence behind a pointer the title or the layer holds.
    fn of<'a>(this: This) -> &'a FenceObject {
        // SAFETY: only fence methods and the layer's fence calls pass a fence here.
        unsafe { &*this.cast::<FenceObject>() }
    }

    fn now(&self) -> u64 {
        self.value.load(Ordering::Acquire)
    }

    fn lock_events(&self) -> MutexGuard<'_, Vec<EventAt>> {
        unpoisoned(self.events.lock())
    }

    /// `SetEventOnCompletion` without an event: returns once the value is at
    /// least `wanted`. When it is not there yet, `before_sleep` runs once
    /// without the lock (it may move the fence itself), and then the caller
    /// sleeps on `moved` under the lock, rechecking after every wake.
    fn block_until(&self, wanted: u64, before_sleep: impl FnOnce()) -> HRESULT {
        if self.now() >= wanted {
            return S_OK;
        }
        before_sleep();
        let held = self.lock_events();
        #[cfg(test)]
        self.sleepers.fetch_add(1, Ordering::Relaxed);
        let held = unpoisoned(self.moved.wait_while(held, |_| self.now() < wanted));
        #[cfg(test)]
        self.sleepers.fetch_sub(1, Ordering::Relaxed);
        drop(held);
        S_OK
    }
}

/// A lock's guard, also when another thread panicked while holding it: the
/// fence's state stays consistent between statements.
fn unpoisoned<G>(result: LockResult<G>) -> G {
    result.unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn raise(handle: usize) {
    // SAFETY: the title handed this event handle to `SetEventOnCompletion`.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(handle as *mut c_void) };
}

/// The device's `CreateFence`.
pub(crate) extern "system" fn create(
    _device: This,
    start_at: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(start_at, flags, "fence: created");
    let made = Box::new(FenceObject {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(start_at),
        flags,
        events: Mutex::default(),
        moved: Condvar::new(),
        #[cfg(test)]
        sleepers: Default::default(),
    });
    crate::object::hand_out(FENCE, made, iid, &FENCE_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let known = crate::object::is(iid, &FENCE_IIDS);
    crate::object::answer(FENCE, iid, known.then_some(this), out)
}

extern "system" fn release(this: This) -> u32 {
    crate::object::release_boxed::<FenceObject>(this)
}

/// The title's `GetCompletedValue`.
extern "system" fn completed_value(this: This) -> u64 {
    let _zone = pegasus_tracy::zone_fine!("fence: GetCompletedValue");
    FenceObject::of(this).now()
}

/// The fence's current value, for the layer's own reads.
pub(crate) fn value(fence: This) -> u64 {
    FenceObject::of(fence).now()
}

/// The title's `SetEventOnCompletion`. Without an event the call blocks until
/// the value is reached; with one, the event is set now or once it is reached.
extern "system" fn set_event_on_completion(this: This, wanted: u64, event: *mut c_void) -> HRESULT {
    let _zone = pegasus_tracy::zone!("fence: event at a value");
    let fence = FenceObject::of(this);
    if event.is_null() {
        return fence.block_until(wanted, || {
            // Work sent to the card and not yet waited for (`crate::host::sending_ahead`)
            // may be what signals this fence. Settle it first, without the
            // fence's lock, or the caller could sleep forever.
            if crate::host::sending_ahead() {
                crate::host::settle_for_fence();
            }
        });
    }
    let handle = event as usize;
    let mut events = fence.lock_events();
    let request = EventAt {
        at: wanted,
        event: handle,
    };
    if request.fire_if_reached(fence.now()) {
        return S_OK;
    }
    events.push(request);
    #[cfg(feature = "diagnostics")]
    crate::copystat::fence_asked(handle);
    S_OK
}

/// Moves the fence to `reached`, sets every event waiting for it and wakes the
/// callers blocked without an event.
pub(crate) fn set(this: This, reached: u64) {
    let fence = FenceObject::of(this);
    {
        let mut events = fence.lock_events();
        fence.value.store(reached, Ordering::Release);
        crate::framewaits::reached(this as usize, reached);
        events.retain(|request| {
            let fired = request.fire_if_reached(reached);
            #[cfg(feature = "diagnostics")]
            if fired {
                crate::copystat::fence_set(request.event);
            }
            !fired
        });
    }
    // Wake the sleepers only after the lock is let go.
    fence.moved.notify_all();
}

/// The title's `ID3D12Fence::Signal` (from the CPU).
pub(crate) extern "system" fn signal(this: This, reached: u64) -> HRESULT {
    set(this, reached);
    // Work a queue held back for this fence can go now.
    queue::release_held(false, PassReleaser::Fence);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    FenceObject::of(this).flags
}

/// The value's address; on this machine a GPU address is a CPU address.
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const FenceObject::of(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut slots = crate::object::d3d12_object(crate::object::missing_table::<FENCE, 24>());
    slots[0] = query as *const ();
    slots[2] = release as *const ();
    // Byte offsets in the table: 0x38 GetDevice, 0x40 GetCompletedValue,
    // 0x48 SetEventOnCompletion, 0x50 Signal, 0x58 creation flags, 0x60 GPU address.
    slots[7] = crate::object::parent_device as *const ();
    slots[8] = completed_value as *const ();
    slots[9] = set_event_on_completion as *const ();
    slots[10] = signal as *const ();
    slots[11] = creation_flags as *const ();
    slots[12] = gpu_address as *const ();
    Table(slots)
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
    use std::sync::{Arc, atomic::AtomicUsize};
    use std::time::{Duration, Instant};

    /// Only a guard against a hang: how long a blocked caller may take to
    /// return once its value is reached. The first blocking wait in the
    /// process creates the host device (`crate::host::settle_for_fence`),
    /// which has taken seconds on a loaded runner, so no test asserts how
    /// soon a caller returns.
    const GIVE_UP_AFTER: Duration = Duration::from_secs(120);

    /// Time for a caller woken too early to come back before a test checks
    /// that it is still blocked. A fence that wakes no one early never fails
    /// on this, however slow the machine is.
    const EARLY_WAKE_GRACE: Duration = Duration::from_millis(20);

    /// A fence made through `create` and released when dropped.
    struct OwnedFence(This);

    // SAFETY: every field the fence changes is an atomic or behind its mutex.
    unsafe impl Send for OwnedFence {}
    // SAFETY: as above.
    unsafe impl Sync for OwnedFence {}

    impl OwnedFence {
        fn starting_at(start: u64) -> Arc<Self> {
            let mut made: This = std::ptr::null();
            let result = create(std::ptr::null(), start, 0, &FENCE_IIDS[0], &mut made);
            assert_eq!(result, S_OK);
            assert!(!made.is_null(), "create handed out no fence");
            Arc::new(OwnedFence(made))
        }

        fn raw(&self) -> This {
            self.0
        }

        /// Returns once exactly `expected` callers sleep inside the fence.
        /// The count is read under the fence's lock, which a caller holds
        /// from counting itself until it sleeps, so each one counted really
        /// sleeps on `moved`.
        fn await_sleepers(&self, expected: usize) {
            let fence = FenceObject::of(self.0);
            let since = Instant::now();
            loop {
                let sleeping = {
                    let _held = fence.lock_events();
                    fence.sleepers.load(Ordering::Relaxed)
                };
                if sleeping == expected {
                    return;
                }
                assert!(
                    since.elapsed() < GIVE_UP_AFTER,
                    "wanted {expected} callers asleep, still {sleeping} after {GIVE_UP_AFTER:?}"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    impl Drop for OwnedFence {
        fn drop(&mut self) {
            let _references_left = release(self.0);
        }
    }

    /// A thread inside `SetEventOnCompletion(wanted, NULL)`.
    struct BlockedCall {
        wanted: u64,
        answer: Receiver<HRESULT>,
    }

    impl BlockedCall {
        fn start(fence: &Arc<OwnedFence>, wanted: u64) -> Self {
            let fence = Arc::clone(fence);
            let (reply, answer) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = reply.send(ask_without_event(&fence, wanted));
            });
            BlockedCall { wanted, answer }
        }

        /// The call has not come back. Only meaningful once the caller sleeps
        /// (`OwnedFence::await_sleepers`) and after `EARLY_WAKE_GRACE`.
        fn expect_still_blocked(&self) {
            let not_back = matches!(self.answer.try_recv(), Err(TryRecvError::Empty));
            assert!(
                not_back,
                "the call waiting for {} came back too early",
                self.wanted
            );
        }

        /// The call comes back with S_OK; waits for it.
        fn expect_ok(&self) {
            let wanted = self.wanted;
            match self.answer.recv_timeout(GIVE_UP_AFTER) {
                Ok(result) => assert_eq!(result, S_OK),
                Err(RecvTimeoutError::Timeout) => {
                    panic!("the call waiting for {wanted} still blocks {GIVE_UP_AFTER:?} later")
                }
                Err(RecvTimeoutError::Disconnected) => {
                    panic!("the call waiting for {wanted} panicked")
                }
            }
        }
    }

    fn ask_without_event(fence: &OwnedFence, wanted: u64) -> HRESULT {
        set_event_on_completion(fence.raw(), wanted, std::ptr::null_mut())
    }

    #[test]
    fn no_event_and_value_reached_returns_at_once() {
        let fence = OwnedFence::starting_at(5);
        // Equal to the value and below it: neither call blocks.
        assert_eq!(ask_without_event(&fence, 5), S_OK);
        assert_eq!(ask_without_event(&fence, 3), S_OK);
    }

    #[test]
    fn no_event_blocks_until_the_value_is_reached() {
        let fence = OwnedFence::starting_at(0);
        let call = BlockedCall::start(&fence, 5);
        fence.await_sleepers(1);

        // A move that stops short of 5 leaves the caller asleep.
        set(fence.raw(), 3);
        std::thread::sleep(EARLY_WAKE_GRACE);
        call.expect_still_blocked();

        set(fence.raw(), 5);
        call.expect_ok();
    }

    #[test]
    fn no_event_callers_wake_each_at_their_own_value() {
        let fence = OwnedFence::starting_at(0);
        let at_three = BlockedCall::start(&fence, 3);
        let at_five = [BlockedCall::start(&fence, 5), BlockedCall::start(&fence, 5)];
        fence.await_sleepers(3);

        set(fence.raw(), 3);
        at_three.expect_ok();
        std::thread::sleep(EARLY_WAKE_GRACE);
        for call in &at_five {
            call.expect_still_blocked();
        }

        set(fence.raw(), 5);
        for call in &at_five {
            call.expect_ok();
        }
    }

    #[test]
    fn no_event_caller_never_misses_a_move_before_sleeping() {
        let fence = OwnedFence::starting_at(0);
        let raw = fence.raw();

        // The hook before sleeping runs once, without the lock: moving the
        // fence from inside it neither deadlocks nor leaves the caller asleep.
        let hook_runs = AtomicUsize::new(0);
        let result = FenceObject::of(raw).block_until(7, || {
            hook_runs.fetch_add(1, Ordering::Relaxed);
            set(raw, 7);
        });
        assert_eq!(result, S_OK);
        assert_eq!(hook_runs.load(Ordering::Relaxed), 1);

        // Race a move from another thread against the caller going to sleep,
        // 64 times, at the values 11 to 74.
        for wanted in (1..=64u64).map(|round| round + 10) {
            let mover_fence = Arc::clone(&fence);
            let mover = std::thread::spawn(move || set(mover_fence.raw(), wanted));
            let result = FenceObject::of(raw).block_until(wanted, std::thread::yield_now);
            assert_eq!(result, S_OK);
            mover.join().expect("the moving thread panicked");
        }
    }

    #[test]
    fn events_are_set_now_or_when_the_value_arrives() {
        use windows_sys::Win32::Foundation as win;
        use windows_sys::Win32::System::Threading as threads;

        let new_event = || {
            // SAFETY: an unnamed manual-reset event, not yet set.
            let handle = unsafe { threads::CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            assert!(!handle.is_null(), "CreateEventW failed");
            handle
        };
        // SAFETY (all `WaitForSingleObject` calls): the handles are open until the end.
        let state_after =
            |handle, wait_ms| unsafe { threads::WaitForSingleObject(handle, wait_ms) };

        let fence = OwnedFence::starting_at(1);
        let at_one = new_event();
        let at_four = new_event();

        // Asked for a value already reached: the event is set at once.
        assert_eq!(set_event_on_completion(fence.raw(), 1, at_one), S_OK);
        assert_eq!(state_after(at_one, 0), win::WAIT_OBJECT_0);

        // Asked for a value still ahead: set only once the fence gets there.
        assert_eq!(set_event_on_completion(fence.raw(), 4, at_four), S_OK);
        assert_eq!(state_after(at_four, 0), win::WAIT_TIMEOUT);
        set(fence.raw(), 4);
        assert_eq!(state_after(at_four, 1000), win::WAIT_OBJECT_0);

        for handle in [at_one, at_four] {
            // SAFETY: made above and closed once.
            unsafe { win::CloseHandle(handle) };
        }
    }
}
