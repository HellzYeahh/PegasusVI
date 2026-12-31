//! Emulated `ID3D12Fence` / `ID3D12Fence1` objects with 64-bit monotonic values,
//! Win32 event notification lists, and synchronous null-event blocking waits.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use crate::object::{self, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::queue::{self, PassReleaser};
use crate::resource;

/// Console `ID3D12Fence` IID (`0a753dcf-c4d8-4b91-adf6-be5a60d95a76`) plus inherited
/// `ID3D12Pageable` / `ID3D12DeviceChild` / `ID3D12Object` / `IUnknown` interfaces.
pub(crate) const FENCE_IIDS: [Iid; 4] = [
    guid(
        0x0a75_3dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    resource::PAGEABLE_IIDS[0],
    resource::PAGEABLE_IIDS[1],
    resource::PAGEABLE_IIDS[2],
];

/// Pending Win32 event registered by `SetEventOnCompletion`.
#[derive(Clone, Copy)]
struct PendingEvent {
    target_value: u64,
    /// Raw Win32 `HANDLE` stored as `usize` so [`ConsoleFence`] remains `Send + Sync`.
    raw_handle: usize,
}

impl PendingEvent {
    fn trigger_if_satisfied(self, completed: u64) -> bool {
        if completed < self.target_value {
            return false;
        }
        signal_win32_event(self.raw_handle);
        true
    }
}

#[derive(Default)]
struct WaiterList {
    events: Vec<PendingEvent>,
    #[cfg(test)]
    blocked_waiters: usize,
}

/// Emulated D3D12.X fence object (`Object` at offset `0` for direct COM calls).
#[repr(C)]
struct ConsoleFence {
    header: Object,
    /// Completed fence value; also exposed directly to title memory reads via
    /// `GetGPUVirtualAddress`.
    completed: AtomicU64,
    creation_flags: u32,
    waiters: Mutex<WaiterList>,
    advanced_cv: Condvar,
}

impl ConsoleFence {
    #[inline]
    fn from_com<'a>(ptr: This) -> &'a Self {
        // SAFETY: Invoked exclusively from fence COM slots and internal fence helpers.
        unsafe { &*ptr.cast::<Self>() }
    }

    #[inline]
    fn completed_value(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }

    fn lock_waiters(&self) -> MutexGuard<'_, WaiterList> {
        self.waiters.lock().unwrap_or_else(|err| err.into_inner())
    }

    /// Blocks until `completed >= threshold` (null-event `SetEventOnCompletion`).
    /// Runs `flush_pending_gpu` unlocked once before entering the condvar loop so
    /// deferred host submissions can signal this fence without deadlocking.
    fn wait_until_reached(&self, threshold: u64, flush_pending_gpu: impl FnOnce()) -> HRESULT {
        if self.completed_value() >= threshold {
            return S_OK;
        }
        let _stall = crate::stall_prof::scope(crate::stall_prof::StallBucket::FenceWait);
        let _inq_fence = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::FenceWait,
            "ConsoleFence::wait_until_reached",
            threshold,
        );
        flush_pending_gpu();

        let mut guard = self.lock_waiters();
        #[cfg(test)]
        {
            guard.blocked_waiters += 1;
        }
        guard = self
            .advanced_cv
            .wait_while(guard, |_| self.completed_value() < threshold)
            .unwrap_or_else(|err| err.into_inner());
        #[cfg(test)]
        {
            guard.blocked_waiters -= 1;
        }
        drop(guard);
        S_OK
    }

    fn register_or_fire_event(&self, threshold: u64, raw_handle: usize) {
        let entry = PendingEvent {
            target_value: threshold,
            raw_handle,
        };
        let mut guard = self.lock_waiters();
        if entry.trigger_if_satisfied(self.completed_value()) {
            return;
        }
        guard.events.push(entry);
        #[cfg(feature = "diagnostics")]
        crate::copystat::fence_asked(raw_handle);
    }

    fn advance_and_notify(&self, this_addr: usize, next_value: u64) {
        {
            let mut guard = self.lock_waiters();
            self.completed.store(next_value, Ordering::Release);
            wake_address_all((&raw const self.completed).cast());
            crate::framewaits::reached(this_addr, next_value);
            guard.events.retain(|entry| {
                let fired = entry.trigger_if_satisfied(next_value);
                #[cfg(feature = "diagnostics")]
                if fired {
                    crate::copystat::fence_set(entry.raw_handle);
                }
                !fired
            });
        }
        self.advanced_cv.notify_all();
    }
}

/// Wakes any thread parked inside Win32 `WaitOnAddress` watching this fence's
/// `completed` GPU virtual address word (paired with our zero-spin GPU fence wait
/// hook at `+0x04FB_0A90`), loaded dynamically to avoid extra linker requirements.
fn wake_address_all(addr: *const c_void) {
    type WakeAllFn = unsafe extern "system" fn(*const c_void);
    static WAKE_FN: OnceLock<Option<WakeAllFn>> = OnceLock::new();
    let func = *WAKE_FN.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GetModuleHandleA, GetProcAddress, LoadLibraryA,
        };
        for dll in [
            c"api-ms-win-core-synch-l1-2-0.dll",
            c"kernelbase.dll",
            c"kernel32.dll",
        ] {
            // SAFETY: Static NUL-terminated ASCII DLL and symbol names.
            let module = unsafe {
                let h = GetModuleHandleA(dll.as_ptr().cast());
                if !h.is_null() {
                    h
                } else {
                    LoadLibraryA(dll.as_ptr().cast())
                }
            };
            if module.is_null() {
                continue;
            }
            // SAFETY: Valid loaded module handle and NUL-terminated export name.
            if let Some(sym) =
                unsafe { GetProcAddress(module, c"WakeByAddressAll".as_ptr().cast()) }
            {
                // SAFETY: `WakeByAddressAll` matches `unsafe extern "system" fn(*const c_void)`.
                return Some(unsafe {
                    std::mem::transmute::<unsafe extern "system" fn() -> isize, WakeAllFn>(sym)
                });
            }
        }
        None
    });
    if let Some(wake) = func {
        // SAFETY: `addr` points to a live aligned 8-byte `AtomicU64` inside `ConsoleFence`.
        unsafe { wake(addr) };
    }
}

fn signal_win32_event(raw_handle: usize) {
    // SAFETY: `raw_handle` is a valid Win32 event passed by the title to `SetEventOnCompletion`.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(raw_handle as *mut c_void);
    }
}

/// `ID3D12Device::CreateFence`.
pub(crate) extern "system" fn create(
    _device: This,
    initial_value: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial_value, flags, "fence: created");
    let boxed = Box::new(ConsoleFence {
        header: Object::new(&FENCE_VTABLE),
        completed: AtomicU64::new(initial_value),
        creation_flags: flags,
        waiters: Mutex::new(WaiterList::default()),
        advanced_cv: Condvar::new(),
    });
    object::hand_out(FENCE, boxed, iid, &FENCE_IIDS, out)
}

/// Internal reader returning the fence's current completed value.
pub(crate) fn value(fence_ptr: This) -> u64 {
    ConsoleFence::from_com(fence_ptr).completed_value()
}

/// Advances a fence to `reached`, signalling eligible Win32 events and waking
/// threads blocked inside null-event `SetEventOnCompletion`.
pub(crate) fn set(fence_ptr: This, reached: u64) {
    ConsoleFence::from_com(fence_ptr).advance_and_notify(fence_ptr as usize, reached);
}

/// `ID3D12Fence::Signal` (CPU-side signal from title).
pub(crate) extern "system" fn signal(this: This, reached: u64) -> HRESULT {
    set(this, reached);
    queue::release_held(PassReleaser::Fence);
    S_OK
}

extern "system" fn com_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let matched = object::is(iid, &FENCE_IIDS).then_some(this);
    object::answer(FENCE, iid, matched, out)
}

extern "system" fn com_release(this: This) -> u32 {
    object::release_boxed::<ConsoleFence>(this)
}

extern "system" fn com_get_completed_value(this: This) -> u64 {
    let _zone = pegasus_tracy::zone_fine!("fence: GetCompletedValue");
    ConsoleFence::from_com(this).completed_value()
}

extern "system" fn com_set_event_on_completion(
    this: This,
    threshold: u64,
    event_handle: *mut c_void,
) -> HRESULT {
    let _zone = pegasus_tracy::zone!("fence: event at a value");
    let fence = ConsoleFence::from_com(this);
    if event_handle.is_null() {
        return fence.wait_until_reached(threshold, || {
            if crate::host::sending_ahead() {
                crate::host::settle_for_fence();
            }
        });
    }
    fence.register_or_fire_event(threshold, event_handle as usize);
    S_OK
}

extern "system" fn com_get_creation_flags(this: This) -> u32 {
    ConsoleFence::from_com(this).creation_flags
}

extern "system" fn com_get_gpu_va(this: This) -> u64 {
    (&raw const ConsoleFence::from_com(this).completed) as u64
}

const fn build_fence_vtable() -> Table<24> {
    let mut slots = object::d3d12_object(object::missing_table::<FENCE, 24>());
    slots[0] = com_query as *const ();
    slots[2] = com_release as *const ();
    slots[7] = object::parent_device as *const (); // 0x38 GetDevice
    slots[8] = com_get_completed_value as *const (); // 0x40 GetCompletedValue
    slots[9] = com_set_event_on_completion as *const (); // 0x48 SetEventOnCompletion
    slots[10] = signal as *const (); // 0x50 Signal
    slots[11] = com_get_creation_flags as *const (); // 0x58 GetCreationFlags
    slots[12] = com_get_gpu_va as *const (); // 0x60 GetGPUVirtualAddress
    Table(slots)
}

static FENCE_VTABLE: Table<24> = build_fence_vtable();

#[cfg(test)]
mod unit_tests {
    use super::{
        ConsoleFence, FENCE_IIDS, HRESULT, S_OK, This, com_release, com_set_event_on_completion,
        create, set,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
    use std::time::{Duration, Instant};

    const WAIT_TIMEOUT_GUARD: Duration = Duration::from_secs(120);
    const POLL_BACKOFF: Duration = Duration::from_millis(1);
    const SPURIOUS_WAKE_GRACE: Duration = Duration::from_millis(20);

    struct FenceGuard(This);

    // SAFETY: Interior state of `ConsoleFence` is exclusively atomic or mutex-protected.
    unsafe impl Send for FenceGuard {}
    // SAFETY: Same synchronization guarantee as `Send`.
    unsafe impl Sync for FenceGuard {}

    impl FenceGuard {
        fn new(initial: u64) -> Arc<Self> {
            let mut ptr: This = std::ptr::null();
            let status = create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut ptr);
            assert_eq!(status, S_OK);
            assert!(!ptr.is_null());
            Arc::new(Self(ptr))
        }

        fn ptr(&self) -> This {
            self.0
        }

        fn wait_for_blocked_count(&self, expected: usize) {
            let fence = ConsoleFence::from_com(self.0);
            let started = Instant::now();
            loop {
                let count = fence.lock_waiters().blocked_waiters;
                if count == expected {
                    return;
                }
                assert!(
                    started.elapsed() < WAIT_TIMEOUT_GUARD,
                    "expected {expected} blocked waiters, observed {count}"
                );
                std::thread::sleep(POLL_BACKOFF);
            }
        }
    }

    impl Drop for FenceGuard {
        fn drop(&mut self) {
            let _ = com_release(self.0);
        }
    }

    struct WaiterThread {
        target: u64,
        rx: Receiver<HRESULT>,
    }

    impl WaiterThread {
        fn spawn(fence: &Arc<FenceGuard>, target: u64) -> Self {
            let cloned = Arc::clone(fence);
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let hr = com_set_event_on_completion(cloned.ptr(), target, std::ptr::null_mut());
                let _ = tx.send(hr);
            });
            Self { target, rx }
        }

        fn assert_still_waiting(&self) {
            assert!(
                matches!(self.rx.try_recv(), Err(TryRecvError::Empty)),
                "waiter for {} returned before target was reached",
                self.target
            );
        }

        fn assert_completed_ok(&self) {
            match self.rx.recv_timeout(WAIT_TIMEOUT_GUARD) {
                Ok(hr) => assert_eq!(hr, S_OK),
                Err(RecvTimeoutError::Timeout) => {
                    panic!("waiter for {} timed out", self.target)
                }
                Err(RecvTimeoutError::Disconnected) => {
                    panic!("waiter for {} panicked", self.target)
                }
            }
        }
    }

    // Exercise synchronous null-event fast path.
    #[test]
    fn null_event_satisfied_immediately_does_not_block() {
        let fence = FenceGuard::new(5);
        assert_eq!(
            com_set_event_on_completion(fence.ptr(), 5, std::ptr::null_mut()),
            S_OK
        );
        assert_eq!(
            com_set_event_on_completion(fence.ptr(), 3, std::ptr::null_mut()),
            S_OK
        );
    }

    #[test]
    fn null_event_blocks_until_target_reached() {
        let fence = FenceGuard::new(0);
        let waiter = WaiterThread::spawn(&fence, 5);
        fence.wait_for_blocked_count(1);

        set(fence.ptr(), 3);
        std::thread::sleep(SPURIOUS_WAKE_GRACE);
        waiter.assert_still_waiting();

        set(fence.ptr(), 5);
        waiter.assert_completed_ok();
    }

    #[test]
    fn distinct_null_event_waiters_wake_at_their_respective_targets() {
        let fence = FenceGuard::new(0);
        let w3 = WaiterThread::spawn(&fence, 3);
        let w5 = [
            WaiterThread::spawn(&fence, 5),
            WaiterThread::spawn(&fence, 5),
        ];
        fence.wait_for_blocked_count(3);

        set(fence.ptr(), 3);
        w3.assert_completed_ok();
        std::thread::sleep(SPURIOUS_WAKE_GRACE);
        for w in &w5 {
            w.assert_still_waiting();
        }

        set(fence.ptr(), 5);
        for w in &w5 {
            w.assert_completed_ok();
        }
    }

    #[test]
    fn null_event_wait_handles_concurrent_advance_without_lost_wakeup() {
        let fence = FenceGuard::new(0);
        let ptr = fence.ptr();
        let flushes = AtomicUsize::new(0);
        let status = ConsoleFence::from_com(ptr).wait_until_reached(7, || {
            flushes.fetch_add(1, Ordering::Relaxed);
            set(ptr, 7);
        });
        assert_eq!(status, S_OK);
        assert_eq!(flushes.load(Ordering::Relaxed), 1);

        for target in 11..=74u64 {
            let shared = Arc::clone(&fence);
            let t = std::thread::spawn(move || set(shared.ptr(), target));
            let res =
                ConsoleFence::from_com(ptr).wait_until_reached(target, std::thread::yield_now);
            assert_eq!(res, S_OK);
            t.join().expect("signalling thread panicked");
        }
    }

    #[test]
    fn win32_events_signal_immediately_or_on_future_advance() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let make_evt = || {
            // SAFETY: Unnamed manual-reset unsignalled Win32 event.
            let h = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            assert!(!h.is_null(), "CreateEventW returned null");
            h
        };
        let fence = FenceGuard::new(1);
        let e1 = make_evt();
        let e4 = make_evt();

        assert_eq!(com_set_event_on_completion(fence.ptr(), 1, e1), S_OK);
        // SAFETY: `e1` is open.
        assert_eq!(unsafe { WaitForSingleObject(e1, 0) }, WAIT_OBJECT_0);

        assert_eq!(com_set_event_on_completion(fence.ptr(), 4, e4), S_OK);
        // SAFETY: `e4` is open.
        assert_eq!(unsafe { WaitForSingleObject(e4, 0) }, WAIT_TIMEOUT);
        set(fence.ptr(), 4);
        // SAFETY: `e4` is open.
        assert_eq!(unsafe { WaitForSingleObject(e4, 1000) }, WAIT_OBJECT_0);

        for h in [e1, e4] {
            // SAFETY: Handle created above and closed once.
            unsafe { CloseHandle(h) };
        }
    }

    #[test]
    fn gpu_va_wait_on_address_wakes_immediately_on_fence_advance() {
        use windows_sys::Win32::System::LibraryLoader::{
            GetModuleHandleA, GetProcAddress, LoadLibraryA,
        };
        type WaitOnAddressFn = unsafe extern "system" fn(
            *const std::ffi::c_void,
            *const std::ffi::c_void,
            usize,
            u32,
        ) -> i32;

        type RawProc = unsafe extern "system" fn() -> isize;
        let wait_fn: Option<WaitOnAddressFn> =
            [c"api-ms-win-core-synch-l1-2-0.dll", c"kernelbase.dll"]
                .into_iter()
                .find_map(|dll| unsafe {
                    let h = GetModuleHandleA(dll.as_ptr().cast());
                    let h = if !h.is_null() {
                        h
                    } else {
                        LoadLibraryA(dll.as_ptr().cast())
                    };
                    if h.is_null() {
                        return None;
                    }
                    GetProcAddress(h, c"WaitOnAddress".as_ptr().cast())
                        .map(|sym| std::mem::transmute::<RawProc, WaitOnAddressFn>(sym))
                });
        let Some(wait_on_address) = wait_fn else {
            return;
        };

        let fence = FenceGuard::new(0);
        let word_addr = super::com_get_gpu_va(fence.ptr()) as usize;
        let shared = Arc::clone(&fence);
        let signaller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            set(shared.ptr(), 42);
        });

        let started = Instant::now();
        loop {
            // SAFETY: `word_addr` is `ConsoleFence::completed` (`AtomicU64`).
            let cur = unsafe {
                (*(word_addr as *const std::sync::atomic::AtomicU64)).load(Ordering::Acquire)
            };
            if cur >= 42 {
                break;
            }
            // SAFETY: Valid 8-byte aligned address and comparison snapshot.
            let _ = unsafe {
                wait_on_address(
                    word_addr as *const std::ffi::c_void,
                    (&raw const cur).cast(),
                    8,
                    2_000,
                )
            };
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "WaitOnAddress timed out waiting for WakeByAddressAll"
            );
        }
        signaller.join().expect("signalling thread panicked");
    }
}
