//! PegasusVI Built-in Cheat & Director Menu (`pegasus_trainer.dll`).
//!
//! Auto-loaded by `apps/pegasus/src/mods.rs` straight from `mods\pegasus_trainer.dll`
//! (zero external injector executable, 1-click ON/OFF toggle in `pegasus-launcher.exe`).

mod catalog;
mod catalog_data;
mod collectibles_data;
mod config;
mod hash;
mod host_bridge;
mod rage;
mod ui;

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use host_bridge::PegasusModHostApi;

const DLL_PROCESS_ATTACH: u32 = 1;
const DLL_PROCESS_DETACH: u32 = 0;

static WORKER_STARTED: AtomicBool = AtomicBool::new(false);
static SHUTDOWN: AtomicBool = AtomicBool::new(false);

fn spawn_trainer_threads() {
    if std::env::var_os("PEGASUS_NO_MODS").is_some_and(|v| v == "1") {
        return;
    }
    if WORKER_STARTED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("pegasus-trainer-rage".into())
        .spawn(|| {
            let _ = std::panic::catch_unwind(rage::attach_and_hook);
        });
    let _ = std::thread::Builder::new()
        .name("pegasus-trainer-ui".into())
        .spawn(|| {
            let _ = std::panic::catch_unwind(|| {
                let mut menu = ui::TrainerUi::new();
                while !SHUTDOWN.load(Ordering::Relaxed) {
                    menu.tick();
                    std::thread::sleep(Duration::from_millis(16));
                }
            });
        });
}

fn accept_host_api(api: *const PegasusModHostApi) -> Option<PegasusModHostApi> {
    if api.is_null() {
        return None;
    }
    // SAFETY: Host ABI header begins with `version: u32` and `struct_size: u32`; verify both
    // before reading the full table so a smaller or incompatible host struct never over-reads.
    let (version, struct_size) = unsafe {
        let base = api.cast::<u32>();
        (base.read(), base.add(1).read())
    };
    if version < 1 || (struct_size as usize) < std::mem::size_of::<PegasusModHostApi>() {
        return None;
    }
    // SAFETY: Verified non-null, version >= 1, and struct_size covers `PegasusModHostApi`.
    Some(unsafe { *api })
}

/// Host handshake exported for PegasusVI (`apps/pegasus/src/mods.rs`).
#[unsafe(no_mangle)]
pub extern "C" fn pegasus_mod_init(api: *const PegasusModHostApi) {
    if let Some(table) = accept_host_api(api) {
        host_bridge::install_host_api(table);
    }
    spawn_trainer_threads();
}

/// Standard Win32 DLL entry point. Spawns no work under the loader lock unless needed;
/// starts threads asynchronously so `LoadLibraryW` always returns immediately.
#[unsafe(no_mangle)]
pub extern "system" fn DllMain(_module: *mut c_void, reason: u32, _reserved: *mut c_void) -> i32 {
    match reason {
        DLL_PROCESS_ATTACH => {
            // Defer thread startup if `pegasus_mod_init` is about to run, or spawn safely.
            // Note: spawning a Rust thread inside `DllMain` is avoided by doing nothing here
            // if `pegasus_mod_init` runs right after `LoadLibraryW`; for standalone loaders,
            // call `pegasus_mod_init(null)` or queue lightweight thread.
            1
        }
        DLL_PROCESS_DETACH => {
            SHUTDOWN.store(true, Ordering::Release);
            1
        }
        _ => 1,
    }
}
