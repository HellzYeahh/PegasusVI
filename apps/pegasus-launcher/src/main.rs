//! `pegasus-launcher`: 100% clean-room pure-Rust native Win32 + Direct2D + DirectWrite + WinHTTP
//! flagship launcher for PegasusVI (Obsidian & Gold edition, zero WebView2 / Electron).

#![cfg_attr(not(test), windows_subsystem = "windows")]

mod crash_doctor;
mod crypto;
mod diagnostics;
mod first_run;
mod hardware;
mod health;
#[allow(dead_code)]
pub mod hyperion;
mod json;
mod runtime;
mod saves_mods;
mod settings_io;
mod shaders;
mod theme;
mod ui;
mod updater;
mod zip_extract;

use std::path::PathBuf;

use anyhow::Result;
use windows::Win32::Foundation::{CloseHandle, ERROR_ALREADY_EXISTS, GetLastError, HANDLE};
use windows::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
use windows::Win32::System::Threading::CreateMutexW;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows_core::w;

struct MutexGuard(HANDLE);
impl Drop for MutexGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: Valid Win32 mutex handle created in `acquire_single_instance`.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

fn acquire_single_instance() -> Option<MutexGuard> {
    // SAFETY: Valid static wide mutex name.
    unsafe {
        let Ok(h) = CreateMutexW(None, true, w!("Local\\PegasusVILauncherSingleton_v2")) else {
            return None;
        };
        if GetLastError() == ERROR_ALREADY_EXISTS {
            let _ = CloseHandle(h);
            return None;
        }
        Some(MutexGuard(h))
    }
}

fn suppress_system_error_dialogs() {
    const SEM_FAILCRITICALERRORS: u32 = 0x0001;
    const SEM_NOGPFAULTERRORBOX: u32 = 0x0002;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetErrorMode(mode: u32) -> u32;
    }
    // SAFETY: Process-wide Win32 error mode prevents modal OS error dialogs from blocking
    // headless CLI/preview commands or startup probes on missing/corrupt DLLs.
    unsafe {
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    }
}

fn attach_parent_console_if_available() {
    // SAFETY: Harmless no-op if not launched from a console host.
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

fn print_usage() {
    println!(
        "PegasusVI Launcher v{}\n\
         Native Win32 + Direct2D + DirectWrite + WinHTTP launcher (Obsidian & Gold)\n\n\
         Usage:\n\
           pegasus-launcher.exe                                Launch interactive GUI\n\
           pegasus-launcher.exe --version                      Print version and exit\n\
           pegasus-launcher.exe --render-preview <DIR>         Render all 7 tabs offscreen to PNGs (zero window)\n\
             [--runtime-dir <DIR>] [--dpi <96|120|144>]        Optional runtime root and DPI override\n\
           pegasus-launcher.exe --help                         Show this help text",
        pegasus_core::VERSION
    );
}

fn main() -> Result<()> {
    suppress_system_error_dialogs();
    // SAFETY: Called before any window creation to opt into crisp PerMonitorV2 DPI scaling.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    runtime::cleanup_self_update_remnant();

    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.is_empty() {
        attach_parent_console_if_available();
    }

    let mut preview_dir: Option<PathBuf> = None;
    let mut runtime_override: Option<PathBuf> = None;
    let mut preview_dpi: f32 = 96.0;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--version" | "-V" => {
                println!("pegasus-launcher {}", pegasus_core::VERSION);
                return Ok(());
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            "--render-preview" => {
                i += 1;
                let dir = args.get(i).ok_or_else(|| {
                    anyhow::anyhow!("--render-preview requires an output directory")
                })?;
                preview_dir = Some(PathBuf::from(dir));
            }
            "--runtime-dir" => {
                i += 1;
                let dir = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("--runtime-dir requires a directory path"))?;
                runtime_override = Some(PathBuf::from(dir));
            }
            "--dpi" => {
                i += 1;
                let val = args.get(i).ok_or_else(|| {
                    anyhow::anyhow!("--dpi requires a numeric DPI value (e.g. 96 or 120)")
                })?;
                preview_dpi = val.parse::<f32>().unwrap_or(96.0).clamp(96.0, 288.0);
            }
            other => {
                eprintln!("Unknown argument: {other}");
                print_usage();
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let runtime_root = runtime::resolve_runtime_root(runtime_override.as_deref());

    // Zero-popup offscreen Direct2D + WIC PNG preview mode (never opens a window!).
    if let Some(out_dir) = preview_dir {
        let mut state = ui::preview::load_state(runtime_root);
        let generated = ui::preview::render_all_tab_previews(
            &out_dir,
            &mut state,
            theme::DEFAULT_WIDTH as u32,
            theme::DEFAULT_HEIGHT as u32,
            preview_dpi,
        )?;
        for p in &generated {
            println!("rendered {}", p.display());
        }
        return Ok(());
    }

    // Single-instance guard for interactive GUI mode.
    let Some(_instance_guard) = acquire_single_instance() else {
        ui::window::focus_existing_instance();
        return Ok(());
    };

    ui::window::run_gui_window(runtime_root)
}
