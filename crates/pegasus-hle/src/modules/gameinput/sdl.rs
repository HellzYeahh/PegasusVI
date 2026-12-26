//! Runtime-loaded SDL3 gamepad backend (`SDL3.dll`).
//!
//! When `SDL3.dll` is present in `PEGASUS_SDL_PATH` or adjacent to the PegasusVI
//! binary, a dedicated owner thread initializes SDL3's gamepad subsystem (without
//! video), pumps hidden message-only windows, tracks hotplug slots, publishes
//! snapshots to the poll thread, and forwards rumble with duration keepalive.

use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::UI::WindowsAndMessaging as win_msg;

use super::{
    A, B, DOWN, HostPacketTracker, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PADS, PadState,
    RIGHT, RIGHT_SHOULDER, RIGHT_STICK, RumbleSink, Source, UP, VIEW, X, Y, host, lock,
};

const WORKER_POLL_PERIOD: Duration = Duration::from_millis(1);
const INIT_TIMEOUT: Duration = Duration::from_secs(10);
const RUMBLE_DURATION_MS: u32 = 2_000;
const RUMBLE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(1);
const TRIGGER_EDGE_THRESHOLD: i16 = 16_384;
const SDL_SUBSYSTEM_GAMEPAD: u32 = 0x0000_2000;
const SDL_AXIS_COUNT: usize = 6;

struct ButtonBinding {
    sdl_code: c_int,
    pad_bit: u32,
}

const fn bind_btn(sdl_code: c_int, pad_bit: u32) -> ButtonBinding {
    ButtonBinding { sdl_code, pad_bit }
}

/// Maps SDL3 `SDL_GamepadButton` indices onto PegasusVI `PadState` button bits.
/// Touchpad click (20) aliases `VIEW` alongside Back (4) to match native Sony HID.
const SDL_BUTTON_BINDINGS: [ButtonBinding; 15] = [
    bind_btn(0, A),
    bind_btn(1, B),
    bind_btn(2, X),
    bind_btn(3, Y),
    bind_btn(4, VIEW),
    bind_btn(6, MENU),
    bind_btn(7, LEFT_STICK),
    bind_btn(8, RIGHT_STICK),
    bind_btn(9, LEFT_SHOULDER),
    bind_btn(10, RIGHT_SHOULDER),
    bind_btn(11, UP),
    bind_btn(12, DOWN),
    bind_btn(13, LEFT),
    bind_btn(14, RIGHT),
    bind_btn(20, VIEW),
];

struct HintEntry {
    key: &'static CStr,
    val: &'static CStr,
}

/// Non-intrusive SDL3 startup hints applied before `SDL_Init`.
const SDL_STARTUP_HINTS: [HintEntry; 3] = [
    HintEntry {
        key: c"SDL_TIMER_RESOLUTION",
        val: c"0",
    },
    HintEntry {
        key: c"SDL_NO_SIGNAL_HANDLERS",
        val: c"1",
    },
    HintEntry {
        key: c"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS",
        val: c"1",
    },
];

type RawGamepadPtr = *mut c_void;
type RawFarProc = unsafe extern "system" fn() -> isize;
type DriverResult<T = ()> = Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SdlVersion {
    major: i32,
    minor: i32,
    patch: i32,
}

impl SdlVersion {
    const fn from_packed(packed: c_int) -> Self {
        Self {
            major: packed / 1_000_000,
            minor: (packed / 1_000) % 1_000,
            patch: packed % 1_000,
        }
    }
}

/// Resolved C-ABI function pointers from `SDL3.dll`.
struct Sdl3Library {
    get_version: unsafe extern "C" fn() -> c_int,
    set_main_ready: unsafe extern "C" fn(),
    set_hint: unsafe extern "C" fn(*const c_char, *const c_char) -> bool,
    init: unsafe extern "C" fn(u32) -> bool,
    quit: unsafe extern "C" fn(),
    get_error: unsafe extern "C" fn() -> *const c_char,
    free: unsafe extern "C" fn(*mut c_void),
    set_joystick_events_enabled: unsafe extern "C" fn(bool),
    set_gamepad_events_enabled: unsafe extern "C" fn(bool),
    update_gamepads: unsafe extern "C" fn(),
    get_gamepads: unsafe extern "C" fn(*mut c_int) -> *mut u32,
    open_gamepad: unsafe extern "C" fn(u32) -> RawGamepadPtr,
    close_gamepad: unsafe extern "C" fn(RawGamepadPtr),
    gamepad_connected: unsafe extern "C" fn(RawGamepadPtr) -> bool,
    get_gamepad_name: unsafe extern "C" fn(RawGamepadPtr) -> *const c_char,
    get_gamepad_button: unsafe extern "C" fn(RawGamepadPtr, c_int) -> bool,
    get_gamepad_axis: unsafe extern "C" fn(RawGamepadPtr, c_int) -> i16,
    rumble_gamepad: unsafe extern "C" fn(RawGamepadPtr, u16, u16, u32) -> bool,
}

/// Resolves an exported symbol from `module` and reinterprets it as function pointer `T`.
///
/// # Safety
/// Caller must ensure `symbol` matches the exact C-ABI signature `T`.
unsafe fn resolve_export<T: Copy>(
    module: HMODULE,
    dll_path: &Path,
    symbol: &CStr,
) -> Result<T, String> {
    const {
        assert!(size_of::<T>() == size_of::<RawFarProc>());
    }
    // SAFETY: `module` is a live HMODULE and `symbol` is NUL-terminated.
    let proc = unsafe { GetProcAddress(module, symbol.as_ptr().cast()) }.ok_or_else(|| {
        format!(
            "missing export `{}` in {}",
            symbol.to_string_lossy(),
            dll_path.display()
        )
    })?;
    // SAFETY: pointer size verified above; signature contract upheld by caller.
    Ok(unsafe { std::mem::transmute_copy::<RawFarProc, T>(&proc) })
}

fn locate_sdl3_dll() -> DriverResult<PathBuf> {
    let dir = if let Some(custom_dir) =
        pegasus_core::env::var_os("PEGASUS_SDL_PATH").filter(|v| !v.is_empty())
    {
        PathBuf::from(custom_dir)
    } else {
        let binary_path = pegasus_core::runtime_exe_path()
            .map_err(|err| format!("failed to locate executable directory for SDL3.dll ({err})"))?;
        binary_path
            .parent()
            .map(PathBuf::from)
            .unwrap_or_else(PathBuf::new)
    };
    Ok(dir.join("SDL3.dll"))
}

/// Converts a nullable NUL-terminated C string from SDL into an owned Rust `String`.
///
/// # Safety
/// `ptr` must be null or point to a valid NUL-terminated C string.
unsafe fn read_c_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: guaranteed valid NUL-terminated string by caller contract.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

impl Sdl3Library {
    fn open_from_disk() -> Result<(Self, PathBuf), String> {
        let dll_path = locate_sdl3_dll()?;
        let utf16: Vec<u16> = dll_path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: `utf16` is NUL-terminated.
        let module = unsafe { LoadLibraryW(utf16.as_ptr()) };
        if module.is_null() {
            return Err(format!(
                "could not load {} ({}; override directory with PEGASUS_SDL_PATH)",
                dll_path.display(),
                std::io::Error::last_os_error()
            ));
        }

        // SAFETY: All symbol names and signatures match the SDL 3.x C ABI.
        let lib = unsafe {
            Self {
                get_version: resolve_export(module, &dll_path, c"SDL_GetVersion")?,
                set_main_ready: resolve_export(module, &dll_path, c"SDL_SetMainReady")?,
                set_hint: resolve_export(module, &dll_path, c"SDL_SetHint")?,
                init: resolve_export(module, &dll_path, c"SDL_Init")?,
                quit: resolve_export(module, &dll_path, c"SDL_Quit")?,
                get_error: resolve_export(module, &dll_path, c"SDL_GetError")?,
                free: resolve_export(module, &dll_path, c"SDL_free")?,
                set_joystick_events_enabled: resolve_export(
                    module,
                    &dll_path,
                    c"SDL_SetJoystickEventsEnabled",
                )?,
                set_gamepad_events_enabled: resolve_export(
                    module,
                    &dll_path,
                    c"SDL_SetGamepadEventsEnabled",
                )?,
                update_gamepads: resolve_export(module, &dll_path, c"SDL_UpdateGamepads")?,
                get_gamepads: resolve_export(module, &dll_path, c"SDL_GetGamepads")?,
                open_gamepad: resolve_export(module, &dll_path, c"SDL_OpenGamepad")?,
                close_gamepad: resolve_export(module, &dll_path, c"SDL_CloseGamepad")?,
                gamepad_connected: resolve_export(module, &dll_path, c"SDL_GamepadConnected")?,
                get_gamepad_name: resolve_export(module, &dll_path, c"SDL_GetGamepadName")?,
                get_gamepad_button: resolve_export(module, &dll_path, c"SDL_GetGamepadButton")?,
                get_gamepad_axis: resolve_export(module, &dll_path, c"SDL_GetGamepadAxis")?,
                rumble_gamepad: resolve_export(module, &dll_path, c"SDL_RumbleGamepad")?,
            }
        };
        Ok((lib, dll_path))
    }

    fn last_error(&self) -> String {
        // SAFETY: SDL_GetError returns a valid thread-local C string.
        unsafe { read_c_string((self.get_error)()) }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RawSample {
    button_mask: u32,
    axes: [i16; SDL_AXIS_COUNT],
}

fn translate_buttons(mut query: impl FnMut(c_int) -> bool) -> u32 {
    let mut mask = 0u32;
    for entry in &SDL_BUTTON_BINDINGS {
        if query(entry.sdl_code) {
            mask |= entry.pad_bit;
        }
    }
    mask
}

fn normalize_stick(raw: i16) -> f32 {
    (f32::from(raw) / 32767.0).clamp(-1.0, 1.0)
}

fn normalize_trigger(raw: i16) -> f32 {
    (f32::from(raw) / 32767.0).clamp(0.0, 1.0)
}

impl RawSample {
    fn to_pad_state(self) -> PadState {
        // SDL3 Y axes increase downward; GameInput sticks increase upward.
        PadState {
            buttons: self.button_mask,
            left_trigger: normalize_trigger(self.axes[4]),
            right_trigger: normalize_trigger(self.axes[5]),
            left_x: normalize_stick(self.axes[0]),
            left_y: normalize_stick(self.axes[1].saturating_neg()),
            right_x: normalize_stick(self.axes[2]),
            right_y: normalize_stick(self.axes[3].saturating_neg()),
        }
    }

    fn to_edge_bits(self) -> u32 {
        let mut bits = u32::from(host::to_xinput_buttons(self.button_mask));
        if self.axes[4] >= TRIGGER_EDGE_THRESHOLD {
            bits |= 1 << 16;
        }
        if self.axes[5] >= TRIGGER_EDGE_THRESHOLD {
            bits |= 1 << 17;
        }
        bits
    }
}

/// Abstraction over the underlying SDL3 driver so hotplug, slot reuse, and
/// rumble keepalive logic can be exhaustively verified in unit tests.
trait GamepadDriver {
    type Handle: Copy;

    fn pump_and_update(&mut self);
    fn list_ids(&mut self) -> Option<Vec<u32>>;
    fn open(&mut self, instance_id: u32) -> DriverResult<(Self::Handle, String)>;
    fn close(&mut self, handle: Self::Handle);
    fn is_connected(&mut self, handle: Self::Handle) -> bool;
    fn sample(&mut self, handle: Self::Handle) -> RawSample;
    fn set_rumble(
        &mut self,
        handle: Self::Handle,
        low: u16,
        high: u16,
        duration_ms: u32,
    ) -> DriverResult;
    fn shutdown(&mut self);
}

struct Sdl3Driver {
    lib: Sdl3Library,
}

impl Sdl3Driver {
    fn initialize() -> DriverResult<(Self, String)> {
        let (lib, dll_path) = Sdl3Library::open_from_disk()?;
        // SAFETY: Called exclusively on the dedicated SDL owner thread.
        unsafe {
            (lib.set_main_ready)();
            for hint in &SDL_STARTUP_HINTS {
                (lib.set_hint)(hint.key.as_ptr(), hint.val.as_ptr());
            }
            if !(lib.init)(SDL_SUBSYSTEM_GAMEPAD) {
                let err = lib.last_error();
                (lib.quit)();
                return Err(format!("SDL_Init(GAMEPAD) failed: {err}"));
            }
            (lib.set_joystick_events_enabled)(false);
            (lib.set_gamepad_events_enabled)(false);
        }
        // SAFETY: SDL is initialized on this thread.
        let ver = SdlVersion::from_packed(unsafe { (lib.get_version)() });
        let banner = format!(
            "SDL3 {}.{}.{} [{}]",
            ver.major,
            ver.minor,
            ver.patch,
            dll_path.display()
        );
        Ok((Self { lib }, banner))
    }
}

fn drain_thread_messages() {
    // SAFETY: Standard Win32 non-blocking message pump for SDL's hidden windows.
    unsafe {
        let mut msg = win_msg::MSG::default();
        while win_msg::PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, win_msg::PM_REMOVE) != 0 {
            win_msg::TranslateMessage(&msg);
            win_msg::DispatchMessageW(&msg);
        }
    }
}

impl GamepadDriver for Sdl3Driver {
    type Handle = RawGamepadPtr;

    fn pump_and_update(&mut self) {
        drain_thread_messages();
        // SAFETY: SDL owner thread.
        unsafe { (self.lib.update_gamepads)() };
    }

    fn list_ids(&mut self) -> Option<Vec<u32>> {
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid out pointer; returned array is freed with SDL_free.
        let ptr = unsafe { (self.lib.get_gamepads)(&mut count) };
        if ptr.is_null() {
            return None;
        }
        let len = usize::try_from(count).unwrap_or(0);
        // SAFETY: SDL guarantees `len` readable u32 elements.
        let found = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
        // SAFETY: Pointer came directly from SDL_GetGamepads.
        unsafe { (self.lib.free)(ptr.cast()) };
        Some(found)
    }

    fn open(&mut self, instance_id: u32) -> DriverResult<(Self::Handle, String)> {
        // SAFETY: `instance_id` came from SDL_GetGamepads on this thread.
        let handle = unsafe { (self.lib.open_gamepad)(instance_id) };
        if handle.is_null() {
            return Err(self.lib.last_error());
        }
        // SAFETY: `handle` is open; returned name is nullable C string.
        let name = unsafe { read_c_string((self.lib.get_gamepad_name)(handle)) };
        Ok((handle, name))
    }

    fn close(&mut self, handle: Self::Handle) {
        // SAFETY: `handle` is open and closed once.
        unsafe { (self.lib.close_gamepad)(handle) };
    }

    fn is_connected(&mut self, handle: Self::Handle) -> bool {
        // SAFETY: `handle` is open.
        unsafe { (self.lib.gamepad_connected)(handle) }
    }

    fn sample(&mut self, handle: Self::Handle) -> RawSample {
        let button_mask = translate_buttons(|btn| {
            // SAFETY: `handle` is open and `btn` is a valid SDL_GamepadButton.
            unsafe { (self.lib.get_gamepad_button)(handle, btn) }
        });
        let axes = std::array::from_fn(|axis| {
            // SAFETY: `handle` is open and `axis` is in 0..6.
            unsafe { (self.lib.get_gamepad_axis)(handle, axis as c_int) }
        });
        RawSample { button_mask, axes }
    }

    fn set_rumble(
        &mut self,
        handle: Self::Handle,
        low: u16,
        high: u16,
        duration_ms: u32,
    ) -> DriverResult {
        // SAFETY: `handle` is open.
        let ok = unsafe { (self.lib.rumble_gamepad)(handle, low, high, duration_ms) };
        if ok {
            Ok(())
        } else {
            Err(self.lib.last_error())
        }
    }

    fn shutdown(&mut self) {
        // SAFETY: Called on the SDL owner thread after all pads are closed.
        unsafe { (self.lib.quit)() };
    }
}

#[derive(Clone, Copy)]
struct SlotFrame {
    pad: PadState,
    edge_bits: u32,
    revision: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MotorSpeeds {
    low: u16,
    high: u16,
}

impl MotorSpeeds {
    const fn is_zero(self) -> bool {
        self.low == 0 && self.high == 0
    }
}

struct BridgeState {
    slots: Mutex<[Option<SlotFrame>; PADS]>,
    pending_rumble: Mutex<[Option<MotorSpeeds>; PADS]>,
}

impl BridgeState {
    fn new() -> Self {
        Self {
            slots: Mutex::new([None; PADS]),
            pending_rumble: Mutex::new([None; PADS]),
        }
    }
}

struct OpenSlot<H> {
    instance_id: u32,
    handle: H,
    name: String,
    last_sample: RawSample,
    held_rumble: Option<(MotorSpeeds, Instant)>,
}

struct ControllerHub<D: GamepadDriver> {
    driver: D,
    slots: [Option<OpenSlot<D::Handle>>; PADS],
    revisions: [u32; PADS],
    rejected_ids: Vec<u32>,
    logged_rumble_error: bool,
}

impl<D: GamepadDriver> ControllerHub<D> {
    fn new(driver: D) -> Self {
        Self {
            driver,
            slots: [const { None }; PADS],
            revisions: [0; PADS],
            rejected_ids: Vec::new(),
            logged_rumble_error: false,
        }
    }

    fn step(&mut self, bridge: &BridgeState, now: Instant) {
        self.driver.pump_and_update();
        self.reconcile_devices(bridge);
        self.sample_open_slots(bridge);
        self.dispatch_rumble(bridge, now);
    }

    fn reconcile_devices(&mut self, bridge: &BridgeState) {
        let Some(present_ids) = self.driver.list_ids() else {
            return;
        };

        // Evict disconnected controllers first so newly attached devices can reuse their slots.
        for (slot_idx, slot_entry) in self.slots.iter_mut().enumerate() {
            let still_alive = match slot_entry.as_ref() {
                Some(dev) => {
                    present_ids.contains(&dev.instance_id) && self.driver.is_connected(dev.handle)
                }
                None => true,
            };
            if !still_alive && let Some(dev) = slot_entry.take() {
                tracing::info!(slot = slot_idx, device = %dev.name, "sdl gamepad: disconnected");
                self.driver.close(dev.handle);
                lock(&bridge.slots)[slot_idx] = None;
            }
        }

        // Forget previously rejected instance IDs once SDL stops reporting them.
        self.rejected_ids.retain(|id| present_ids.contains(id));

        // Assign any newly seen controller to the lowest vacant slot.
        for instance_id in present_ids {
            if self.rejected_ids.contains(&instance_id)
                || self
                    .slots
                    .iter()
                    .flatten()
                    .any(|dev| dev.instance_id == instance_id)
            {
                continue;
            }
            let Some(free_slot) = self.slots.iter().position(Option::is_none) else {
                break;
            };
            match self.driver.open(instance_id) {
                Ok((handle, name)) => {
                    tracing::info!(slot = free_slot, device = %name, "sdl gamepad: connected");
                    let initial = self.driver.sample(handle);
                    self.revisions[free_slot] = self.revisions[free_slot].wrapping_add(1);
                    lock(&bridge.slots)[free_slot] = Some(SlotFrame {
                        pad: initial.to_pad_state(),
                        edge_bits: initial.to_edge_bits(),
                        revision: self.revisions[free_slot],
                    });
                    self.slots[free_slot] = Some(OpenSlot {
                        instance_id,
                        handle,
                        name,
                        last_sample: initial,
                        held_rumble: None,
                    });
                }
                Err(reason) => {
                    tracing::warn!(
                        instance_id,
                        error = %reason,
                        "sdl gamepad: failed to open device; skipping until reconnected"
                    );
                    self.rejected_ids.push(instance_id);
                }
            }
        }
    }

    fn sample_open_slots(&mut self, bridge: &BridgeState) {
        let mut updates: [Option<SlotFrame>; PADS] = [None; PADS];
        let mut any_changed = false;
        for (slot, entry) in self.slots.iter_mut().enumerate() {
            let Some(dev) = entry else {
                continue;
            };
            let current = self.driver.sample(dev.handle);
            if current != dev.last_sample {
                dev.last_sample = current;
                self.revisions[slot] = self.revisions[slot].wrapping_add(1);
                updates[slot] = Some(SlotFrame {
                    pad: current.to_pad_state(),
                    edge_bits: current.to_edge_bits(),
                    revision: self.revisions[slot],
                });
                any_changed = true;
            }
        }
        if any_changed {
            let mut shared = lock(&bridge.slots);
            for (slot, frame) in updates.into_iter().enumerate() {
                if let Some(frame) = frame {
                    shared[slot] = Some(frame);
                }
            }
        }
    }

    fn dispatch_rumble(&mut self, bridge: &BridgeState, now: Instant) {
        let requests = std::mem::take(&mut *lock(&bridge.pending_rumble));
        for (slot, entry) in self.slots.iter_mut().enumerate() {
            let Some(dev) = entry else {
                continue;
            };
            let keepalive = dev.held_rumble.and_then(|(speeds, sent_at)| {
                (now.saturating_duration_since(sent_at) >= RUMBLE_KEEPALIVE_INTERVAL)
                    .then_some(speeds)
            });
            let Some(speeds) = requests[slot].or(keepalive) else {
                continue;
            };
            let duration_ms = if speeds.is_zero() {
                0
            } else {
                RUMBLE_DURATION_MS
            };
            if let Err(err) =
                self.driver
                    .set_rumble(dev.handle, speeds.low, speeds.high, duration_ms)
                && !self.logged_rumble_error
            {
                self.logged_rumble_error = true;
                tracing::warn!(slot, error = %err, "sdl gamepad: rumble command rejected");
            }
            dev.held_rumble = (!speeds.is_zero()).then_some((speeds, now));
        }
    }

    fn shutdown(&mut self) {
        for slot in &mut self.slots {
            if let Some(dev) = slot.take() {
                self.driver.close(dev.handle);
            }
        }
        self.driver.shutdown();
    }
}

pub(super) struct SdlSource {
    bridge: Arc<BridgeState>,
    packets: HostPacketTracker,
}

impl Source for SdlSource {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        let Some(frame) = lock(&self.bridge.slots)[slot] else {
            self.packets.mark_disconnected(slot);
            return None;
        };
        self.packets
            .record_sample(slot, frame.revision, frame.edge_bits, &frame.pad);
        Some(frame.pad)
    }

    fn keys(&mut self) -> Vec<KeyState> {
        host::poll_focused_keys()
    }

    fn create_rumble_sink(&self) -> RumbleSink {
        let bridge = Arc::clone(&self.bridge);
        Box::new(move |slot, low, high| {
            lock(&bridge.pending_rumble)[slot] = Some(MotorSpeeds { low, high });
        })
    }
}

fn worker_main(handshake: SyncSender<Result<String, String>>, bridge: &BridgeState) {
    let (driver, banner) = match Sdl3Driver::initialize() {
        Ok(ready) => ready,
        Err(err) => {
            let _ = handshake.send(Err(err));
            return;
        }
    };
    let mut hub = ControllerHub::new(driver);
    // Perform one synchronous scan before signalling ready so initial polls see connected pads.
    hub.step(bridge, Instant::now());
    if handshake.send(Ok(banner)).is_err() {
        hub.shutdown();
        return;
    }
    loop {
        std::thread::sleep(WORKER_POLL_PERIOD);
        hub.step(bridge, Instant::now());
    }
}

/// Attempts to launch the SDL3 gamepad owner thread and return an input `Source`.
pub(super) fn try_start() -> Result<Box<dyn Source>, String> {
    let bridge = Arc::new(BridgeState::new());
    let (tx, rx) = mpsc::sync_channel(0);
    let worker_bridge = Arc::clone(&bridge);
    std::thread::spawn(move || {
        pegasus_tracy::thread_name("pegasus-gameinput-sdl");
        worker_main(tx, &worker_bridge);
    });

    let outcome = rx.recv_timeout(INIT_TIMEOUT);
    match outcome {
        Ok(Ok(banner)) => {
            tracing::info!(backend = %banner, "host gamepads: SDL3 active");
            let source = SdlSource {
                bridge,
                packets: HostPacketTracker::default(),
            };
            Ok(Box::new(source))
        }
        Ok(Err(reason)) => Err(reason),
        Err(RecvTimeoutError::Timeout) => {
            let secs = INIT_TIMEOUT.as_secs();
            Err(format!("SDL3 gamepad worker timed out after {secs} s"))
        }
        Err(RecvTimeoutError::Disconnected) => Err(String::from(
            "SDL3 gamepad worker terminated before reporting ready",
        )),
    }
}

#[cfg(test)]
mod sdl_unit_tests {
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    use super::{
        A, BridgeState, ControllerHub, DriverResult, GamepadDriver, MENU, MotorSpeeds,
        RUMBLE_DURATION_MS, RawSample, SDL_AXIS_COUNT, TRIGGER_EDGE_THRESHOLD, VIEW, lock,
        translate_buttons,
    };

    #[derive(Default)]
    struct FakeDriver {
        listed: Vec<u32>,
        fail_open: Vec<u32>,
        samples: HashMap<u32, RawSample>,
        connected: HashMap<u32, bool>,
        closed_handles: Vec<u32>,
        rumbles: Vec<(u32, u16, u16, u32)>,
        shut_down: bool,
    }

    impl GamepadDriver for FakeDriver {
        type Handle = u32;

        fn pump_and_update(&mut self) {}

        fn list_ids(&mut self) -> Option<Vec<u32>> {
            Some(self.listed.clone())
        }

        fn open(&mut self, instance_id: u32) -> DriverResult<(Self::Handle, String)> {
            if self.fail_open.contains(&instance_id) {
                return Err(String::from("mock open failure"));
            }
            self.connected.insert(instance_id, true);
            Ok((instance_id, format!("MockPad#{instance_id}")))
        }

        fn close(&mut self, handle: Self::Handle) {
            self.closed_handles.push(handle);
        }

        fn is_connected(&mut self, handle: Self::Handle) -> bool {
            self.connected.get(&handle).copied().unwrap_or(false)
        }

        fn sample(&mut self, handle: Self::Handle) -> RawSample {
            self.samples.get(&handle).copied().unwrap_or_default()
        }

        fn set_rumble(
            &mut self,
            handle: Self::Handle,
            low: u16,
            high: u16,
            duration_ms: u32,
        ) -> DriverResult {
            self.rumbles.push((handle, low, high, duration_ms));
            Ok(())
        }

        fn shutdown(&mut self) {
            self.shut_down = true;
        }
    }

    #[test]
    fn button_translation_maps_touchpad_and_back_to_view_without_leaking_extra_buttons() {
        assert_eq!(translate_buttons(|b| b == 20), VIEW);
        assert_eq!(translate_buttons(|b| b == 4), VIEW);
        assert_eq!(translate_buttons(|b| b == 4 || b == 20), VIEW);
        assert_eq!(translate_buttons(|b| matches!(b, 5 | 15..=19 | 21..=25)), 0);
        assert_eq!(
            translate_buttons(|b| b == 0 || b == 6 || b == 20),
            A | MENU | VIEW
        );

        let raw = RawSample {
            button_mask: translate_buttons(|b| b == 20),
            axes: [0, -32768, 32767, 16384, TRIGGER_EDGE_THRESHOLD, 100],
        };
        let state = raw.to_pad_state();
        assert_eq!(state.buttons, VIEW);
        assert_eq!(state.left_y, 1.0);
        assert_eq!(state.right_x, 1.0);
        assert!(state.right_y < -0.49);
        assert!(state.left_trigger > 0.49);
        // XINPUT_GAMEPAD_BACK (0x0020) + left trigger edge bit (1 << 16).
        assert_eq!(raw.to_edge_bits(), 0x0020 | (1 << 16));

        // Touchpad click with every axis at rest: VIEW alone, and only the
        // XINPUT_GAMEPAD_BACK edge bit.
        let resting = RawSample {
            button_mask: translate_buttons(|b| b == 20),
            axes: [0; SDL_AXIS_COUNT],
        };
        assert_eq!(resting.to_pad_state().buttons, VIEW);
        assert_eq!(resting.to_edge_bits(), 0x0020);
    }

    #[test]
    fn hotplug_reuses_lowest_slot_tracks_changes_and_refreshes_rumble() {
        let driver = FakeDriver {
            listed: vec![10, 20],
            fail_open: vec![99],
            ..Default::default()
        };
        let bridge = BridgeState::new();
        let mut hub = ControllerHub::new(driver);
        let t0 = Instant::now();

        hub.step(&bridge, t0);
        assert_eq!(lock(&bridge.slots)[0].map(|f| f.revision), Some(1));
        assert_eq!(lock(&bridge.slots)[1].map(|f| f.revision), Some(1));

        // Update pad 10 state -> revision increments to 2.
        hub.driver.samples.insert(
            10,
            RawSample {
                button_mask: A,
                axes: [0; SDL_AXIS_COUNT],
            },
        );
        hub.step(&bridge, t0 + Duration::from_millis(5));
        let slot0 = lock(&bridge.slots)[0].expect("slot 0 connected");
        assert_eq!(slot0.pad.buttons, A);
        assert_eq!(slot0.revision, 2);

        // Queue rumble on slot 0 -> sent immediately, resent after 1s, stopped on (0, 0).
        lock(&bridge.pending_rumble)[0] = Some(MotorSpeeds {
            low: 30_000,
            high: 12_000,
        });
        hub.step(&bridge, t0 + Duration::from_millis(10));
        assert_eq!(
            hub.driver.rumbles,
            vec![(10, 30_000, 12_000, RUMBLE_DURATION_MS)]
        );

        hub.step(&bridge, t0 + Duration::from_millis(1_020));
        assert_eq!(hub.driver.rumbles.len(), 2);

        lock(&bridge.pending_rumble)[0] = Some(MotorSpeeds { low: 0, high: 0 });
        hub.step(&bridge, t0 + Duration::from_millis(1_050));
        assert_eq!(hub.driver.rumbles.last(), Some(&(10, 0, 0, 0)));

        // Disconnect pad 10, attach pad 30 + refused pad 99 -> pad 30 takes slot 0.
        hub.driver.listed = vec![20, 99, 30];
        hub.step(&bridge, t0 + Duration::from_millis(1_100));
        assert!(hub.driver.closed_handles.contains(&10));
        assert_eq!(hub.slots[0].as_ref().map(|s| s.instance_id), Some(30));
        assert_eq!(hub.rejected_ids, vec![99]);

        hub.shutdown();
        assert!(hub.driver.shut_down);
        assert!(hub.driver.closed_handles.contains(&20));
        assert!(hub.driver.closed_handles.contains(&30));
    }
}
