//! Host C-ABI bridge (`PegasusModHostApi`), shared-memory `trainer_bridge`
//! (`0x5A52_4F58_0000`) synchronization, and file logging.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Fixed virtual address of PegasusVI's shared-memory `trainer_bridge` IPC page.
pub const TRAINER_IPC_ADDR: usize = 0x5A52_4F58_0000;
pub const TRAINER_IPC_SIG: u32 = 0x5A52_4F58;

#[repr(C)]
pub struct TrainerIpcPage {
    pub signature: AtomicU32,
    pub version: AtomicU32,
    pub host_buttons: AtomicU32,
    pub capture_active: AtomicU32,
    pub liveness_counter: AtomicU32,
}

/// C-ABI input snapshot matching `pegasus_hle::modules::gameinput::mod_bridge::ModInputSnapshot`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ModInputSnapshot {
    pub key_count: u32,
    pub keys: [u8; 32],
    pub pad_buttons: u32,
    pub mouse_x: i32,
    pub mouse_y: i32,
    pub client_w: u32,
    pub client_h: u32,
    pub mouse_buttons: u32,
    pub mouse_lclick_seq: u32,
    pub mouse_rclick_seq: u32,
    pub mouse_wheel_accum: i32,
    pub flags: u32,
}

impl ModInputSnapshot {
    #[inline]
    pub fn has_key(&self, vk: u8) -> bool {
        let n = (self.key_count as usize).min(self.keys.len());
        self.keys[..n].contains(&vk)
    }

    #[inline]
    pub fn settings_menu_open(&self) -> bool {
        (self.flags & 1) != 0
    }

    #[inline]
    pub fn hidden_window(&self) -> bool {
        (self.flags & (1 << 2)) != 0
    }
}

/// Versioned C-ABI host interface received from `apps/pegasus/src/mods.rs::pegasus_mod_init`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PegasusModHostApi {
    pub version: u32,
    pub struct_size: u32,
    pub get_title_image_base: extern "C" fn() -> usize,
    pub get_trainer_ipc_page: extern "C" fn() -> usize,
    pub get_output_size: extern "C" fn(*mut u32, *mut u32) -> bool,
    pub get_mod_overlay_rect: extern "C" fn(*mut i32, *mut i32, *mut u32, *mut u32) -> bool,
    pub submit_overlay_rgb: extern "C" fn(*const u8, u32, u32, u32, i32, i32),
    pub clear_overlay: extern "C" fn(),
    pub set_input_capture: extern "C" fn(bool),
    pub set_cursor_hand: extern "C" fn(bool),
    pub poll_input: extern "C" fn(*mut ModInputSnapshot) -> bool,
    pub get_runtime_dir: extern "C" fn(*mut u8, usize) -> usize,
}

const _: () = {
    assert!(std::mem::size_of::<TrainerIpcPage>() == 20);
    assert!(std::mem::offset_of!(TrainerIpcPage, signature) == 0x00);
    assert!(std::mem::offset_of!(TrainerIpcPage, version) == 0x04);
    assert!(std::mem::offset_of!(TrainerIpcPage, host_buttons) == 0x08);
    assert!(std::mem::offset_of!(TrainerIpcPage, capture_active) == 0x0C);
    assert!(std::mem::offset_of!(TrainerIpcPage, liveness_counter) == 0x10);
    assert!(std::mem::size_of::<ModInputSnapshot>() == 76);
    assert!(std::mem::size_of::<PegasusModHostApi>() == 8 + 10 * std::mem::size_of::<usize>());
};

static HOST_API: OnceLock<PegasusModHostApi> = OnceLock::new();
static IPC_PAGE_ADDR: AtomicUsize = AtomicUsize::new(0);
static LOG_FILE: Mutex<Option<File>> = Mutex::new(None);
static MODS_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn install_host_api(api: PegasusModHostApi) {
    let _ = HOST_API.set(api);
    let ipc = (api.get_trainer_ipc_page)();
    if ipc != 0 {
        IPC_PAGE_ADDR.store(ipc, Ordering::Release);
    }
    init_logging();
    log_line(&format!(
        "host_bridge: connected PegasusModHostApi v{} (ipc_page={:#x})",
        api.version, ipc
    ));
}

pub fn api() -> Option<&'static PegasusModHostApi> {
    HOST_API.get()
}

pub fn runtime_dir() -> PathBuf {
    if let Some(a) = api() {
        let needed = (a.get_runtime_dir)(std::ptr::null_mut(), 0);
        if needed > 0 && needed < 32_768 {
            let mut buf = vec![0u8; needed + 1];
            let written = (a.get_runtime_dir)(buf.as_mut_ptr(), buf.len());
            let len = written.min(needed);
            if let Ok(s) = std::str::from_utf8(&buf[..len]) {
                return PathBuf::from(s);
            }
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().and_then(|d| d.parent()).map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn mods_dir() -> &'static PathBuf {
    MODS_DIR.get_or_init(|| {
        let d = runtime_dir().join("mods");
        let _ = std::fs::create_dir_all(&d);
        d
    })
}

fn init_logging() {
    let mut guard = LOG_FILE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        return;
    }
    let logs_dir = runtime_dir().join("logs");
    let _ = std::fs::create_dir_all(&logs_dir);
    let path = logs_dir.join("pegasus_trainer.log");
    if let Ok(f) = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
    {
        *guard = Some(f);
    }
}

pub fn log_line(msg: &str) {
    init_logging();
    eprintln!("[pegasus_trainer] {msg}");
    if let Ok(mut guard) = LOG_FILE.lock() {
        if let Some(file) = guard.as_mut() {
            let _ = writeln!(file, "{msg}");
            let _ = file.flush();
        }
    }
}

pub fn title_image_base() -> Option<usize> {
    if let Some(a) = api() {
        let base = (a.get_title_image_base)();
        if base != 0 {
            return Some(base);
        }
    }
    None
}

pub fn output_size() -> (u32, u32) {
    if let Some(a) = api() {
        let (mut w, mut h) = (0u32, 0u32);
        if (a.get_output_size)(&mut w, &mut h) && w >= 320 && h >= 200 {
            return (w, h);
        }
    }
    (1920, 1080)
}

pub fn mod_overlay_rect() -> Option<(i32, i32, u32, u32)> {
    let a = api()?;
    let (mut x, mut y, mut w, mut h) = (0, 0, 0, 0);
    if (a.get_mod_overlay_rect)(&mut x, &mut y, &mut w, &mut h) && w > 0 && h > 0 {
        Some((x, y, w, h))
    } else {
        None
    }
}

pub fn submit_overlay_rgb(rgb: &[u8], w: u32, h: u32, pos_mode: u32, ox: i32, oy: i32) {
    if let Some(a) = api() {
        (a.submit_overlay_rgb)(rgb.as_ptr(), w, h, pos_mode, ox, oy);
    }
}

pub fn clear_overlay() {
    if let Some(a) = api() {
        (a.clear_overlay)();
    }
}

pub fn set_cursor_hand(hand: bool) {
    if let Some(a) = api() {
        (a.set_cursor_hand)(hand);
    }
}

/// Syncs menu focus capture with BOTH `PegasusModHostApi` AND the shared-memory
/// `trainer_bridge` page at `0x5A52_4F58_0000` (incrementing `liveness_counter`
/// every tick while active so PegasusVI's watchdog stays green).
pub fn sync_input_capture(active: bool) {
    if let Some(a) = api() {
        (a.set_input_capture)(active);
    }
    let addr = IPC_PAGE_ADDR.load(Ordering::Acquire);
    if addr == TRAINER_IPC_ADDR {
        // SAFETY: `addr` was returned by `ensure_ipc_page` and verified as `TRAINER_IPC_ADDR`.
        let page = unsafe { &*(addr as *const TrainerIpcPage) };
        if page.signature.load(Ordering::Acquire) == TRAINER_IPC_SIG {
            page.capture_active
                .store(u32::from(active), Ordering::Release);
            if active {
                page.liveness_counter.fetch_add(1, Ordering::Release);
            }
        }
    }
}

pub fn poll_input() -> ModInputSnapshot {
    let mut snap = ModInputSnapshot::default();
    if let Some(a) = api() {
        let _ = (a.poll_input)(&mut snap);
    }
    // Also OR in host gamepad buttons published on `trainer_bridge` when mapped.
    let addr = IPC_PAGE_ADDR.load(Ordering::Acquire);
    if addr == TRAINER_IPC_ADDR {
        // SAFETY: Validated shared IPC page.
        let page = unsafe { &*(addr as *const TrainerIpcPage) };
        if page.signature.load(Ordering::Acquire) == TRAINER_IPC_SIG {
            snap.pad_buttons |= page.host_buttons.load(Ordering::Acquire);
        }
    }
    snap
}

/// Returns `true` if the active foreground window belongs to the current PegasusVI process.
fn current_process_is_foreground() -> bool {
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };
    // SAFETY: Plain Win32 foreground window and PID queries.
    unsafe {
        let fg = GetForegroundWindow();
        if fg.is_null() {
            return false;
        }
        let mut pid = 0u32;
        let _ = GetWindowThreadProcessId(fg, &mut pid);
        pid != 0 && pid == GetCurrentProcessId()
    }
}

/// Returns `true` if `GetAsyncKeyState` reports `vk` down while PegasusVI owns foreground focus.
pub fn async_key_down(vk: i32) -> bool {
    if !current_process_is_foreground() {
        return false;
    }
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    // SAFETY: Plain Win32 key-state query.
    unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accept_host_api;

    extern "C" fn stub_usize() -> usize {
        0
    }
    extern "C" fn stub_u32_pair(_: *mut u32, _: *mut u32) -> bool {
        false
    }
    extern "C" fn stub_rect(_: *mut i32, _: *mut i32, _: *mut u32, _: *mut u32) -> bool {
        false
    }
    extern "C" fn stub_submit(_: *const u8, _: u32, _: u32, _: u32, _: i32, _: i32) {}
    extern "C" fn stub_void() {}
    extern "C" fn stub_bool(_: bool) {}
    extern "C" fn stub_poll(_: *mut ModInputSnapshot) -> bool {
        false
    }
    extern "C" fn stub_dir(_: *mut u8, _: usize) -> usize {
        0
    }

    fn make_table(version: u32, struct_size: u32) -> PegasusModHostApi {
        PegasusModHostApi {
            version,
            struct_size,
            get_title_image_base: stub_usize,
            get_trainer_ipc_page: stub_usize,
            get_output_size: stub_u32_pair,
            get_mod_overlay_rect: stub_rect,
            submit_overlay_rgb: stub_submit,
            clear_overlay: stub_void,
            set_input_capture: stub_bool,
            set_cursor_hand: stub_bool,
            poll_input: stub_poll,
            get_runtime_dir: stub_dir,
        }
    }

    #[test]
    fn host_api_abi_validation_guards_version_and_struct_size() {
        let exact = std::mem::size_of::<PegasusModHostApi>() as u32;
        assert_eq!(exact, 88);
        assert!(accept_host_api(std::ptr::null()).is_none());

        let v0 = make_table(0, exact);
        assert!(accept_host_api(&v0).is_none());

        let too_small = make_table(1, exact - 8);
        assert!(accept_host_api(&too_small).is_none());

        let valid = make_table(1, exact);
        assert!(accept_host_api(&valid).is_some());

        // Forward-compatible larger v2 host table is accepted safely.
        let future = make_table(2, exact + 16);
        assert!(accept_host_api(&future).is_some());
    }

    #[test]
    fn mod_input_snapshot_layout_and_flag_helpers_match_host() {
        assert_eq!(std::mem::offset_of!(ModInputSnapshot, key_count), 0);
        assert_eq!(std::mem::offset_of!(ModInputSnapshot, keys), 4);
        assert_eq!(std::mem::offset_of!(ModInputSnapshot, pad_buttons), 36);
        assert_eq!(std::mem::offset_of!(ModInputSnapshot, flags), 72);
        let mut snap = ModInputSnapshot {
            key_count: 2,
            flags: 1 | (1 << 2),
            ..Default::default()
        };
        snap.keys[0] = 0x74;
        snap.keys[1] = 0x1B;
        assert!(snap.has_key(0x74));
        assert!(snap.has_key(0x1B));
        assert!(!snap.has_key(0x70));
        assert!(snap.settings_menu_open());
        assert!(snap.hidden_window());
    }
}
