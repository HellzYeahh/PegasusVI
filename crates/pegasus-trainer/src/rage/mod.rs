//! RAGE 1.0.2.1 integration facade: title discovery, native table scan,
//! script-thread hook installation, and feature runtime.

pub mod features;
pub mod memory_ops;
pub mod natives;
pub mod pe_scan;
pub mod script_hook;

use std::time::Duration;

use crate::host_bridge;

/// Waits safely for `game_scarlett_master.exe` to be mapped, resolves all RAGE
/// natives + engine patterns, and installs the `PLAYER_PED_ID` script-thread hook.
pub fn attach_and_hook() {
    host_bridge::log_line("rage: waiting for game_scarlett_master.exe image base...");
    let mut base = 0usize;
    for attempt in 0..600 {
        if let Some(b) = host_bridge::title_image_base() {
            base = b;
            break;
        }
        if attempt >= 10 {
            if let Some(b) = pe_scan::locate_title_base_fallback() {
                base = b;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    if base == 0 {
        host_bridge::log_line("rage: timed out waiting for title image base (UI remains degraded)");
        features::push_toast("Title image not detected — UI running in standalone mode");
        return;
    }

    host_bridge::log_line(&format!(
        "rage: title image detected at {base:#x}; scanning natives..."
    ));
    // Short settle delay so PegasusVI finishes PE import binding before patching `PLAYER_PED_ID`.
    std::thread::sleep(Duration::from_millis(400));

    match script_hook::install(base, features::on_script_tick) {
        Ok((count, spawn_ready)) => {
            features::push_toast(format!(
                "Hooked GTA VI 1.0.2.1 ({count} natives, spawner {})",
                if spawn_ready { "READY" } else { "LIMITED" }
            ));
        }
        Err(err) => {
            host_bridge::log_line(&format!("rage: hook install failed: {err}"));
            features::push_toast(format!("Script hook unavailable: {err}"));
        }
    }
}
