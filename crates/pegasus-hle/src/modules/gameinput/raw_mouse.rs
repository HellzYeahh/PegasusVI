//! Dedicated `HWND_MESSAGE` Win32 Raw Input mouse thread (`PEGASUS_RAW_MOUSE_THREAD`).
//!
//! Offloads high-polling-rate (`1000–8000 Hz`) `WM_INPUT` `RIM_TYPEMOUSE` packets from
//! the main presenter window loop onto an isolated, above-normal-priority message-only
//! window thread. Packets are accumulated into lock-free `AtomicI64` counters and strictly
//! gated on foreground focus, active mouse capture, hidden-window mode, and menu/map state
//! so the sink never steals focus or leaks deltas when alt-tabbed or running hidden gates.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};

use pegasus_core::warp_input::{self, BypassReason};

use super::mouse::ControlsMode;

/// Environment switch controlling the dedicated raw-mouse thread (`default: on`).
pub const RAW_MOUSE_THREAD_ENV: &str = "PEGASUS_RAW_MOUSE_THREAD";

/// Parses `PEGASUS_RAW_MOUSE_THREAD` (`default: true`; `0`/`off`/`false`/`no` disables).
pub fn parse_raw_mouse_thread_enabled(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => true,
        Some(v) if v.is_empty() => true,
        Some(v) => !matches!(v.as_str(), "0" | "off" | "false" | "no" | "disabled"),
    }
}

/// Returns whether the dedicated `HWND_MESSAGE` raw-mouse thread is enabled by config.
#[inline]
pub fn is_enabled() -> bool {
    #[cfg(not(test))]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            parse_raw_mouse_thread_enabled(
                pegasus_core::env::var(RAW_MOUSE_THREAD_ENV).ok().as_deref(),
            )
        })
    }
    #[cfg(test)]
    {
        parse_raw_mouse_thread_enabled(pegasus_core::env::var(RAW_MOUSE_THREAD_ENV).ok().as_deref())
    }
}

/// Returns whether hidden-window mode (`PEGASUS_HIDDEN_WINDOW=1`) is active (cached in
/// `OnceLock` so 1000–8000 Hz `WM_INPUT` raw-mouse packets never hit the process PEB lock).
#[inline]
pub fn is_hidden_window() -> bool {
    #[cfg(not(test))]
    {
        static HIDDEN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HIDDEN.get_or_init(|| pegasus_core::switch::on("PEGASUS_HIDDEN_WINDOW"))
    }
    #[cfg(test)]
    {
        pegasus_core::switch::on("PEGASUS_HIDDEN_WINDOW")
    }
}

/// Pure gating inputs evaluated for every incoming `RIM_TYPEMOUSE` raw packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawPacketGate {
    pub hidden_window: bool,
    pub controls_mode: ControlsMode,
    pub captured: bool,
    pub settings_open: bool,
    pub map_open: bool,
    pub absolute_coords: bool,
    pub target_hwnd: usize,
    pub foreground_hwnd: usize,
}

/// Determines whether a raw mouse packet should be accumulated into gameplay look/wheel state.
///
/// Even though the `HWND_MESSAGE` sink uses `RIDEV_INPUTSINK` (required by Win32 for
/// message-only windows to receive `WM_INPUT`), packets are strictly accepted ONLY when
/// the game window is visible, captured, in the foreground, and not inside `F1` settings
/// or the world map.
pub fn should_accept_raw_packet(gate: RawPacketGate) -> bool {
    !gate.hidden_window
        && gate.controls_mode != ControlsMode::Pad
        && gate.captured
        && !gate.settings_open
        && !gate.map_open
        && !gate.absolute_coords
        && gate.target_hwnd != 0
        && gate.foreground_hwnd == gate.target_hwnd
}

/// Classifies why a raw mouse packet was gated out for WarpForge auto-bypass telemetry.
pub fn bypass_reason_for_gate(gate: RawPacketGate) -> BypassReason {
    if gate.settings_open {
        BypassReason::Menu
    } else if gate.map_open {
        BypassReason::Map
    } else if !gate.captured {
        BypassReason::Cursor
    } else if gate.target_hwnd == 0 || gate.foreground_hwnd != gate.target_hwnd {
        BypassReason::Unfocused
    } else {
        BypassReason::Inactive
    }
}

/// Lock-free high-rate telemetry & delta accumulators owned by the raw-mouse thread.
static ACTIVE: AtomicBool = AtomicBool::new(false);
static TARGET_GAME_HWND: AtomicUsize = AtomicUsize::new(0);
static RAW_ACCUM_DX: AtomicI64 = AtomicI64::new(0);
static RAW_ACCUM_DY: AtomicI64 = AtomicI64::new(0);
static RAW_ACCUM_WHEEL: AtomicI64 = AtomicI64::new(0);
static RAW_PACKETS_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static RAW_PACKETS_DROPPED: AtomicU64 = AtomicU64::new(0);

/// Whether the dedicated `HWND_MESSAGE` raw-mouse thread is currently live and receiving `WM_INPUT`.
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Updates the presenter HWND that must hold foreground focus for raw packets to be accepted.
pub fn set_target_hwnd(hwnd: usize) {
    if hwnd != 0 {
        TARGET_GAME_HWND.store(hwnd, Ordering::Release);
    }
}

/// Records an accepted relative raw mouse packet into the lock-free `AtomicI64` accumulators.
pub fn record_accumulated_delta(dx: i64, dy: i64, wheel: i64) {
    if dx != 0 {
        RAW_ACCUM_DX.fetch_add(dx, Ordering::Relaxed);
    }
    if dy != 0 {
        RAW_ACCUM_DY.fetch_add(dy, Ordering::Relaxed);
    }
    if wheel != 0 {
        RAW_ACCUM_WHEEL.fetch_add(wheel, Ordering::Relaxed);
    }
    RAW_PACKETS_ACCEPTED.fetch_add(1, Ordering::Relaxed);
}

/// Atomically drains accumulated raw-thread counters `(dx, dy, wheel)`.
pub fn drain_accumulated_deltas() -> (i64, i64, i64) {
    let dx = RAW_ACCUM_DX.swap(0, Ordering::AcqRel);
    let dy = RAW_ACCUM_DY.swap(0, Ordering::AcqRel);
    let wheel = RAW_ACCUM_WHEEL.swap(0, Ordering::AcqRel);
    (dx, dy, wheel)
}

/// Returns `(accepted_packets, dropped_packets)` diagnostics from the raw-mouse thread.
pub fn packet_counts() -> (u64, u64) {
    (
        RAW_PACKETS_ACCEPTED.load(Ordering::Relaxed),
        RAW_PACKETS_DROPPED.load(Ordering::Relaxed),
    )
}

/// Applies mouse wheel sign inversion cleanly in `i64`.
pub fn signed_wheel_delta(raw_button_data: u16, invert: bool) -> i64 {
    let delta = i64::from(raw_button_data as i16);
    if invert { -delta } else { delta }
}

#[cfg(windows)]
mod win {
    use std::mem::size_of;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    use std::sync::{Mutex, Once, mpsc};
    use std::thread::JoinHandle;

    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT,
        RIDEV_INPUTSINK, RIDEV_REMOVE, RIM_TYPEMOUSE, RegisterRawInputDevices,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetForegroundWindow,
        GetMessageW, HWND_MESSAGE, MSG, PostMessageW, PostQuitMessage, PostThreadMessageW,
        RegisterClassW, TranslateMessage, WM_CLOSE, WM_DESTROY, WM_INPUT, WM_QUIT, WNDCLASSW,
    };

    use super::{
        ACTIVE, RAW_PACKETS_DROPPED, RawPacketGate, TARGET_GAME_HWND, bypass_reason_for_gate,
        is_enabled, is_hidden_window, record_accumulated_delta, set_target_hwnd,
        should_accept_raw_packet, signed_wheel_delta, warp_input,
    };
    use crate::modules::gameinput::mouse;

    const RI_MOUSE_WHEEL: u16 = 0x0400;
    const MOUSE_MOVE_ABSOLUTE: u16 = 0x0001;

    struct WorkerState {
        handle: Option<JoinHandle<()>>,
        attempted: bool,
    }

    static WORKER: Mutex<WorkerState> = Mutex::new(WorkerState {
        handle: None,
        attempted: false,
    });
    static SINK_HWND: AtomicUsize = AtomicUsize::new(0);
    static SINK_TID: AtomicU32 = AtomicU32::new(0);
    static CLASS_ONCE: Once = Once::new();

    const CLASS_NAME: [u16; 20] = [
        b'P' as u16,
        b'e' as u16,
        b'g' as u16,
        b'a' as u16,
        b's' as u16,
        b'u' as u16,
        b's' as u16,
        b'R' as u16,
        b'a' as u16,
        b'w' as u16,
        b'M' as u16,
        b'o' as u16,
        b'u' as u16,
        b's' as u16,
        b'e' as u16,
        b'S' as u16,
        b'i' as u16,
        b'n' as u16,
        b'k' as u16,
        0,
    ];

    unsafe extern "system" fn raw_mouse_wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        match msg {
            WM_INPUT => {
                handle_raw_input(lparam as HRAWINPUT);
                0
            }
            WM_CLOSE => {
                // SAFETY: `hwnd` is our owned message-only window on this thread.
                unsafe { DestroyWindow(hwnd) };
                0
            }
            WM_DESTROY => {
                // SAFETY: signals our thread's `GetMessageW` loop to exit cleanly.
                unsafe { PostQuitMessage(0) };
                0
            }
            // SAFETY: default Win32 dispatch for unhandled messages.
            _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        }
    }

    fn handle_raw_input(handle: HRAWINPUT) {
        let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
        let mut size = size_of::<RAWINPUT>() as u32;
        // SAFETY: `raw` is properly aligned and sized for `RAWINPUT`.
        let bytes = unsafe {
            GetRawInputData(
                handle,
                RID_INPUT,
                raw.as_mut_ptr().cast(),
                &mut size,
                size_of::<RAWINPUTHEADER>() as u32,
            )
        };
        if bytes == u32::MAX {
            return;
        }
        // SAFETY: `GetRawInputData` populated `raw` on success.
        let raw = unsafe { raw.assume_init() };
        if raw.header.dwType != RIM_TYPEMOUSE {
            return;
        }
        // SAFETY: `dwType == RIM_TYPEMOUSE` guarantees the `mouse` union arm is active.
        let m = unsafe { raw.data.mouse };
        let fg = unsafe { GetForegroundWindow() } as usize;
        let gate = RawPacketGate {
            hidden_window: is_hidden_window(),
            controls_mode: mouse::controls_mode(),
            captured: mouse::mouse_captured(),
            settings_open: crate::settings::is_open(),
            map_open: mouse::map_open_hint(),
            absolute_coords: (m.usFlags & MOUSE_MOVE_ABSOLUTE) != 0,
            target_hwnd: TARGET_GAME_HWND.load(Ordering::Acquire),
            foreground_hwnd: fg,
        };
        if !should_accept_raw_packet(gate) {
            RAW_PACKETS_DROPPED.fetch_add(1, Ordering::Relaxed);
            warp_input::set_gameplay_camera_active(false, bypass_reason_for_gate(gate));
            return;
        }

        let dx = i64::from(m.lLastX);
        let dy = i64::from(m.lLastY);
        // SAFETY: `Anonymous` union contains `usButtonFlags` / `usButtonData`.
        let (btn_flags, btn_data) = unsafe {
            (
                m.Anonymous.Anonymous.usButtonFlags,
                m.Anonymous.Anonymous.usButtonData,
            )
        };
        let wheel = if (btn_flags & RI_MOUSE_WHEEL) != 0 {
            signed_wheel_delta(btn_data, mouse::wheel_inverted())
        } else {
            0
        };
        if dx == 0 && dy == 0 && wheel == 0 {
            return;
        }
        record_accumulated_delta(dx, dy, wheel);
        // Feed the lock-free 8 kHz monotonic accumulator & lookback ring for WarpForge.
        if (dx | dy) != 0 {
            warp_input::push_raw_mouse_delta(dx, dy);
        }
        mouse::ingest_raw_mouse_delta(dx, dy, wheel);
    }

    /// Ensures the dedicated `HWND_MESSAGE` raw-mouse thread is running for `target_hwnd`.
    ///
    /// Returns `true` when the dedicated thread owns Raw Input mouse registration; returns
    /// `false` if disabled via `PEGASUS_RAW_MOUSE_THREAD=0`, running under
    /// `PEGASUS_HIDDEN_WINDOW=1`, in gamepad-only mode, or if OS registration failed
    /// (allowing seamless fallback to main-window `WM_INPUT`).
    pub fn ensure_started(target_hwnd: usize) -> bool {
        set_target_hwnd(target_hwnd);
        if target_hwnd == 0
            || !is_enabled()
            || is_hidden_window()
            || mouse::controls_mode() == super::ControlsMode::Pad
        {
            return false;
        }
        if ACTIVE.load(Ordering::Acquire) {
            return true;
        }
        let mut guard = WORKER.lock().unwrap_or_else(|e| e.into_inner());
        if ACTIVE.load(Ordering::Acquire) {
            return true;
        }
        if guard.attempted {
            return false;
        }
        guard.attempted = true;

        let (tx, rx) = mpsc::sync_channel::<Result<(), &'static str>>(1);
        let spawned = std::thread::Builder::new()
            .name("pegasus-raw-mouse".into())
            .spawn(move || run_thread(tx));
        match spawned {
            Ok(handle) => {
                guard.handle = Some(handle);
                match rx.recv() {
                    Ok(Ok(())) => {
                        tracing::info!(
                            "kbm: dedicated HWND_MESSAGE raw-mouse thread started (RIDEV_INPUTSINK, foreground-gated)"
                        );
                        true
                    }
                    Ok(Err(reason)) => {
                        tracing::warn!(
                            reason,
                            "kbm: dedicated raw-mouse thread unavailable; falling back to main-window WM_INPUT"
                        );
                        false
                    }
                    Err(_) => false,
                }
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "kbm: failed to spawn dedicated raw-mouse thread; falling back to main-window WM_INPUT"
                );
                false
            }
        }
    }

    fn run_thread(ready: mpsc::SyncSender<Result<(), &'static str>>) {
        // SAFETY: elevating our dedicated raw-input pump keeps 1000-8000 Hz mouse packets
        // responsive even during heavy frame-submission spikes.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }

        // SAFETY: `GetModuleHandleW(null)` returns the current executable's HINSTANCE.
        let hinstance = unsafe { GetModuleHandleW(null()) };
        CLASS_ONCE.call_once(|| {
            let wc = WNDCLASSW {
                lpfnWndProc: Some(raw_mouse_wnd_proc),
                hInstance: hinstance,
                lpszClassName: CLASS_NAME.as_ptr(),
                ..unsafe { std::mem::zeroed() }
            };
            // SAFETY: `CLASS_NAME` is static NUL-terminated UTF-16.
            unsafe { RegisterClassW(&wc) };
        });

        // SAFETY: creates a lightweight message-only window (`HWND_MESSAGE`) that is invisible,
        // non-activating, and never steals focus from the title or other desktop apps.
        let hwnd = unsafe {
            CreateWindowExW(
                0,
                CLASS_NAME.as_ptr(),
                CLASS_NAME.as_ptr(),
                0,
                0,
                0,
                0,
                0,
                HWND_MESSAGE,
                null_mut(),
                hinstance,
                null(),
            )
        };
        if hwnd.is_null() {
            let _ = ready.send(Err("CreateWindowExW(HWND_MESSAGE) failed"));
            return;
        }

        let dev = RAWINPUTDEVICE {
            usUsagePage: 0x01,
            usUsage: 0x02,
            dwFlags: RIDEV_INPUTSINK,
            hwndTarget: hwnd,
        };
        // SAFETY: `dev` is a valid `RAWINPUTDEVICE` targeting our message-only HWND.
        let registered =
            unsafe { RegisterRawInputDevices(&dev, 1, size_of::<RAWINPUTDEVICE>() as u32) != 0 };
        if !registered {
            unsafe { DestroyWindow(hwnd) };
            let _ = ready.send(Err("RegisterRawInputDevices(RIDEV_INPUTSINK) failed"));
            return;
        }

        SINK_HWND.store(hwnd as usize, Ordering::Release);
        SINK_TID.store(unsafe { GetCurrentThreadId() }, Ordering::Release);
        ACTIVE.store(true, Ordering::Release);
        let _ = ready.send(Ok(()));

        let mut msg: MSG = unsafe { std::mem::zeroed() };
        // SAFETY: standard Win32 message pump for our owned message-only window.
        while unsafe { GetMessageW(&mut msg, null_mut(), 0, 0) } > 0 {
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }

        ACTIVE.store(false, Ordering::Release);
        SINK_HWND.store(0, Ordering::Release);
        SINK_TID.store(0, Ordering::Release);
        let remove = RAWINPUTDEVICE {
            usUsagePage: 0x01,
            usUsage: 0x02,
            dwFlags: RIDEV_REMOVE,
            hwndTarget: null_mut(),
        };
        // SAFETY: unregisters mouse Raw Input cleanly on shutdown.
        unsafe {
            let _ = RegisterRawInputDevices(&remove, 1, size_of::<RAWINPUTDEVICE>() as u32);
        }
    }

    /// Gracefully stops the dedicated raw-mouse thread and joins it.
    pub fn shutdown() {
        let hwnd = SINK_HWND.load(Ordering::Acquire);
        let tid = SINK_TID.load(Ordering::Acquire);
        if hwnd != 0 {
            // SAFETY: `WM_CLOSE` destroys the message-only window on its owning thread.
            unsafe {
                let _ = PostMessageW(hwnd as HWND, WM_CLOSE, 0, 0);
            }
        } else if tid != 0 {
            // SAFETY: fallback quit signal if window was already destroyed.
            unsafe {
                let _ = PostThreadMessageW(tid, WM_QUIT, 0, 0);
            }
        }
        let handle = {
            let mut guard = WORKER.lock().unwrap_or_else(|e| e.into_inner());
            guard.attempted = false;
            guard.handle.take()
        };
        if let Some(h) = handle {
            let _ = h.join();
            let (accepted, unfocused_ignored) = super::packet_counts();
            let (dx, dy, wheel) = super::drain_accumulated_deltas();
            tracing::info!(
                accepted,
                unfocused_ignored,
                net_dx = dx,
                net_dy = dy,
                net_wheel = wheel,
                "kbm: dedicated HWND_MESSAGE raw-mouse thread stopped"
            );
        }
        ACTIVE.store(false, Ordering::Release);
    }
}

#[cfg(windows)]
pub use win::{ensure_started, shutdown};

#[cfg(not(windows))]
pub fn ensure_started(target_hwnd: usize) -> bool {
    set_target_hwnd(target_hwnd);
    false
}

#[cfg(not(windows))]
pub fn shutdown() {
    ACTIVE.store(false, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_raw_mouse_thread_enabled_defaults_on_and_respects_opt_out() {
        assert!(parse_raw_mouse_thread_enabled(None));
        assert!(parse_raw_mouse_thread_enabled(Some("")));
        assert!(parse_raw_mouse_thread_enabled(Some("1")));
        assert!(parse_raw_mouse_thread_enabled(Some("on")));
        assert!(!parse_raw_mouse_thread_enabled(Some("0")));
        assert!(!parse_raw_mouse_thread_enabled(Some("off")));
        assert!(!parse_raw_mouse_thread_enabled(Some("false")));
        assert!(!parse_raw_mouse_thread_enabled(Some("no")));
        assert!(!parse_raw_mouse_thread_enabled(Some(" DISABLED ")));
    }

    #[test]
    fn packet_gate_enforces_focus_capture_menu_map_pad_hidden_and_relative_only() {
        let base = RawPacketGate {
            hidden_window: false,
            controls_mode: ControlsMode::Auto,
            captured: true,
            settings_open: false,
            map_open: false,
            absolute_coords: false,
            target_hwnd: 0x1234,
            foreground_hwnd: 0x1234,
        };
        assert!(should_accept_raw_packet(base));
        assert!(should_accept_raw_packet(RawPacketGate {
            controls_mode: ControlsMode::Mnk,
            ..base
        }));
        // Hidden window runs (bench_gate) MUST NEVER accept raw mouse packets.
        assert!(!should_accept_raw_packet(RawPacketGate {
            hidden_window: true,
            ..base
        }));
        // Alt-tabbed / unfocused window MUST NEVER accept raw packets even with RIDEV_INPUTSINK.
        assert!(!should_accept_raw_packet(RawPacketGate {
            foreground_hwnd: 0x9999,
            ..base
        }));
        assert!(!should_accept_raw_packet(RawPacketGate {
            target_hwnd: 0,
            foreground_hwnd: 0,
            ..base
        }));
        // Uncaptured, settings menu open, map open, gamepad-only, or absolute tablet coords rejected.
        assert!(!should_accept_raw_packet(RawPacketGate {
            captured: false,
            ..base
        }));
        assert!(!should_accept_raw_packet(RawPacketGate {
            settings_open: true,
            ..base
        }));
        assert!(!should_accept_raw_packet(RawPacketGate {
            map_open: true,
            ..base
        }));
        assert!(!should_accept_raw_packet(RawPacketGate {
            controls_mode: ControlsMode::Pad,
            ..base
        }));
        assert!(!should_accept_raw_packet(RawPacketGate {
            absolute_coords: true,
            ..base
        }));
    }

    #[test]
    fn lock_free_high_rate_atomic_accumulation_drops_zero_counts() {
        let _ = drain_accumulated_deltas();
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    // Simulate 8,000 Hz bursts per thread (2,000 packets each = 8,000 total).
                    for _ in 0..2_000 {
                        record_accumulated_delta(3, -2, 120);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let (dx, dy, wheel) = drain_accumulated_deltas();
        assert_eq!(dx, 8_000 * 3);
        assert_eq!(dy, 8_000 * -2);
        assert_eq!(wheel, 8_000 * 120);
        // Subsequent drain must be cleanly zeroed.
        assert_eq!(drain_accumulated_deltas(), (0, 0, 0));
    }

    #[test]
    fn signed_wheel_delta_handles_positive_negative_and_invert() {
        assert_eq!(signed_wheel_delta(120u16, false), 120);
        assert_eq!(signed_wheel_delta((-120i16) as u16, false), -120);
        assert_eq!(signed_wheel_delta(120u16, true), -120);
        assert_eq!(signed_wheel_delta((-120i16) as u16, true), 120);
    }

    #[test]
    fn bypass_reason_classifies_menu_map_cursor_and_focus_gates() {
        let base = RawPacketGate {
            hidden_window: false,
            controls_mode: ControlsMode::Auto,
            captured: true,
            settings_open: false,
            map_open: false,
            absolute_coords: false,
            target_hwnd: 0x1234,
            foreground_hwnd: 0x1234,
        };
        assert_eq!(
            bypass_reason_for_gate(RawPacketGate {
                settings_open: true,
                ..base
            }),
            BypassReason::Menu
        );
        assert_eq!(
            bypass_reason_for_gate(RawPacketGate {
                map_open: true,
                ..base
            }),
            BypassReason::Map
        );
        assert_eq!(
            bypass_reason_for_gate(RawPacketGate {
                captured: false,
                ..base
            }),
            BypassReason::Cursor
        );
        assert_eq!(
            bypass_reason_for_gate(RawPacketGate {
                foreground_hwnd: 0x9999,
                ..base
            }),
            BypassReason::Unfocused
        );
    }
}
