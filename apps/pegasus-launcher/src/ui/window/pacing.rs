//! UI-thread frame deadlines. No periodic timer, timer-resolution change or frame backlog.
use std::cell::RefCell;
use std::time::{Duration, Instant};

use anyhow::Result;
use windows::Win32::Foundation::{HANDLE, HWND, WAIT_FAILED, WAIT_OBJECT_0};
use windows::Win32::Graphics::Gdi::{
    DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW, GetMonitorInfoW,
    MONITOR_DEFAULTTONEAREST, MONITORINFOEXW, MonitorFromWindow, UpdateWindow,
};
use windows::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CancelWaitableTimer, CreateWaitableTimerExW, INFINITE,
    SYNCHRONIZATION_SYNCHRONIZE, SetWaitableTimer, TIMER_MODIFY_STATE,
};
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, MSG, MWMO_INPUTAVAILABLE, MsgWaitForMultipleObjectsEx, PM_REMOVE,
    PeekMessageW, QS_ALLINPUT, TranslateMessage, WM_QUIT,
};
use windows_core::{Owned, PCWSTR};

use super::{STRIP_MS, WindowApp};

#[cfg(test)]
mod smoke;

pub(super) fn refresh_rate(hwnd: HWND) -> u32 {
    let mut info = MONITORINFOEXW::default();
    info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
    let mut mode = DEVMODEW {
        dmSize: size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };
    // SAFETY: The extended monitor record includes the terminated device name.
    unsafe {
        let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        if GetMonitorInfoW(monitor, &mut info.monitorInfo).as_bool()
            && EnumDisplaySettingsW(
                PCWSTR(info.szDevice.as_ptr()),
                ENUM_CURRENT_SETTINGS,
                &mut mode,
            )
            .as_bool()
            && mode.dmDisplayFrequency > 1
        {
            return mode.dmDisplayFrequency;
        }
    }
    60
}

pub(super) struct FrameClock {
    pub refresh_hz: u32,
    pub interval: u32,
    next: Option<Instant>,
}

impl FrameClock {
    pub fn new(refresh_hz: u32) -> Self {
        Self {
            refresh_hz,
            interval: 0,
            next: None,
        }
    }

    fn period(&self, interval: u32) -> Duration {
        let hz = match interval {
            8 => 120,
            16 => 60,
            STRIP_MS => 30,
            _ => return Duration::from_millis(u64::from(interval)),
        };
        Duration::from_nanos(1_000_000_000 / u64::from(hz.min(self.refresh_hz.max(1))))
    }

    pub fn stop(&mut self) {
        self.interval = 0;
        self.next = None;
    }

    // Pace from frame start, never EndDraw (which can already have waited for vblank).
    // Preserve phase across small wake jitter. Rebase after a stall or an input paint.
    pub fn painted(&mut self, start: Instant, interval: u32) {
        if interval == 0 {
            self.stop();
            return;
        }
        let period = self.period(interval);
        let base = self
            .next
            .filter(|&due| self.interval == interval && start >= due && start - due < period / 2)
            .unwrap_or(start);
        self.interval = interval;
        self.next = Some(base + period);
    }

    // Pointer changes are sampled together at the next interaction frame, even when
    // the last paint was an ambient navigation strip. Clicks still invalidate at once.
    pub fn request_hover(&mut self) -> bool {
        let Some(due) = self.next else { return false };
        if self.interval != 8 {
            self.next = Some(due - self.period(self.interval) + self.period(8));
            self.interval = 8;
        }
        true
    }
}

struct FrameWait {
    timer: Option<Owned<HANDLE>>,
    armed: Option<Instant>,
}

impl FrameWait {
    fn new() -> Self {
        // SAFETY: Private auto-reset timer, no callback, owned for the pump's lifetime.
        let timer = unsafe {
            CreateWaitableTimerExW(
                None,
                PCWSTR::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                (SYNCHRONIZATION_SYNCHRONIZE | TIMER_MODIFY_STATE).0,
            )
            .ok()
            .map(|handle| Owned::new(handle))
        };
        Self { timer, armed: None }
    }

    fn wait(&mut self, deadline: Option<Instant>) -> Result<()> {
        // SAFETY: No application borrow crosses this wait. Only this thread accesses the timer.
        unsafe {
            let mut timeout = INFINITE;
            if let Some(due) = deadline {
                let left = due.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Ok(());
                }
                if self.armed != deadline
                    && let Some(timer) = &self.timer
                {
                    let ticks = -(left.as_nanos().div_ceil(100) as i64);
                    if SetWaitableTimer(**timer, &ticks, 0, None, None, false).is_ok() {
                        self.armed = deadline;
                    } else {
                        self.timer = None;
                        self.armed = None;
                    }
                }
                // High-resolution timers may be unavailable. Round the message
                // timeout up so even the fallback never polls a partial millisecond.
                timeout = left
                    .as_nanos()
                    .div_ceil(1_000_000)
                    .min((INFINITE - 1) as u128) as u32;
            } else if self.armed.take().is_some()
                && let Some(timer) = &self.timer
            {
                let _ = CancelWaitableTimer(**timer);
            }
            if self.armed.is_some()
                && let Some(timer) = &self.timer
            {
                let result = MsgWaitForMultipleObjectsEx(
                    Some(&[**timer]),
                    INFINITE,
                    QS_ALLINPUT,
                    MWMO_INPUTAVAILABLE,
                );
                if result == WAIT_OBJECT_0 {
                    self.armed = None;
                }
                if result != WAIT_FAILED {
                    return Ok(());
                }
                self.timer = None;
                self.armed = None;
            }
            if MsgWaitForMultipleObjectsEx(None, timeout, QS_ALLINPUT, MWMO_INPUTAVAILABLE)
                == WAIT_FAILED
            {
                return Err(windows_core::Error::from_thread().into());
            }
        }
        Ok(())
    }
}

fn dispatch_pending() -> bool {
    // Bound each batch so continuous input/progress posts cannot starve a frame.
    // MWMO_INPUTAVAILABLE also wakes for messages already seen by PeekMessage.
    let mut msg = MSG::default();
    for _ in 0..32 {
        // SAFETY: Dispatch on the window's owning thread with no RefCell borrow.
        unsafe {
            if !PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                break;
            }
            if msg.message == WM_QUIT {
                return false;
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    true
}

pub(super) fn pump(app: &RefCell<WindowApp>) -> Result<()> {
    let mut wait = FrameWait::new();
    while dispatch_pending() {
        let due = app.borrow().clock.next;
        if due.is_some_and(|time| Instant::now() >= time) {
            let hwnd = app.borrow().hwnd;
            let paint = app.borrow_mut().request_frame();
            if paint {
                // SAFETY: Synchronous WM_PAINT coalesces existing damage. Do not hold
                // the window borrow across UpdateWindow.
                unsafe {
                    let _ = UpdateWindow(hwnd);
                }
                if app.borrow().clock.next == due {
                    app.borrow_mut().stop_animation();
                }
            }
        }
        let next = app.borrow().clock.next;
        wait.wait(next)?;
    }
    Ok(())
}
