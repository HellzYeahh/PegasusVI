//! Zero-popup offscreen Direct2D + WIC PNG renderer (`--render-preview <output_dir>`).
//!
//! Uses `ID2D1Factory::CreateWicBitmapRenderTarget` against an in-memory `IWICBitmap`
//! (`GUID_WICPixelFormat32bppPBGRA`), sharing the exact same `ui::render::draw_launcher` code
//! path as the live HWND without creating any desktop window or taskbar flash.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_FEATURE_LEVEL_DEFAULT, D2D1_RENDER_TARGET_PROPERTIES,
    D2D1_RENDER_TARGET_TYPE_SOFTWARE, D2D1_RENDER_TARGET_USAGE_NONE,
    D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE, D2D1CreateFactory, ID2D1Factory,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_ContainerFormatPng, GUID_WICPixelFormat32bppPBGRA,
    IWICImagingFactory, WICBitmapCacheOnDemand,
};
use windows::Win32::Storage::FileSystem::FILE_ATTRIBUTE_NORMAL;
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
};
use windows::Win32::UI::Shell::SHCreateStreamOnFileEx;
use windows_core::PCWSTR;

use crate::runtime::to_wide_null;
use crate::theme;
use crate::ui::render::draw_launcher;
use crate::ui::widgets::{TextStyles, create_dwrite_factory, load_embedded_logo_bitmap};
use crate::ui::{HitBox, LauncherState, Tab};

const STGM_WRITE: u32 = 0x0000_0001;
const STGM_CREATE: u32 = 0x0000_1000;

/// Renders all 6 launcher tabs offscreen at `width x height` (logical DIPs scaled by `dpi / 96.0`)
/// directly to PNG files inside `out_dir`, returning the generated PNG paths.
pub fn render_all_tab_previews(
    out_dir: &Path,
    state: &mut LauncherState,
    logical_w: u32,
    logical_h: u32,
    dpi: f32,
) -> Result<Vec<PathBuf>> {
    render_tabs(out_dir, state, logical_w, logical_h, dpi, &Tab::ALL)
}

fn render_tabs(
    out_dir: &Path,
    state: &mut LauncherState,
    logical_w: u32,
    logical_h: u32,
    dpi: f32,
    tabs: &[Tab],
) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating preview output dir {}", out_dir.display()))?;

    let scale = (dpi / 96.0).max(1.0);
    let phys_w = (logical_w as f32 * scale).round() as u32;
    let phys_h = (logical_h as f32 * scale).round() as u32;

    // SAFETY: Standard COM + WIC + Direct2D offscreen render target setup; zero HWND created.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        let wic: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                .context("CoCreateInstance(CLSID_WICImagingFactory)")?;
        let d2d: ID2D1Factory = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)
            .context("D2D1CreateFactory")?;
        let dwrite = create_dwrite_factory()?;
        let styles = TextStyles::new(&dwrite)?;

        let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: dpi,
            dpiY: dpi,
            usage: D2D1_RENDER_TARGET_USAGE_NONE,
            minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
        };

        let mut outputs = Vec::with_capacity(tabs.len());
        let saved_tab = state.active_tab;

        // Test fixtures can exercise a modal with exactly the same software target.
        let modal = state.setup.visible();
        for &tab in tabs {
            state.active_tab = tab;
            let bitmap = wic
                .CreateBitmap(
                    phys_w,
                    phys_h,
                    &GUID_WICPixelFormat32bppPBGRA,
                    WICBitmapCacheOnDemand,
                )
                .context("IWICImagingFactory::CreateBitmap")?;

            let rt = d2d
                .CreateWicBitmapRenderTarget(&bitmap, &rt_props)
                .context("ID2D1Factory::CreateWicBitmapRenderTarget")?;
            rt.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);

            let brush = rt.CreateSolidColorBrush(&theme::TEXT_PRIMARY, None)?;
            let logo = load_embedded_logo_bitmap(&rt);
            let mut hits: Vec<HitBox> = Vec::new();

            rt.BeginDraw();
            let _max_scroll = draw_launcher(
                &d2d,
                &rt,
                &styles,
                &brush,
                logo.as_ref(),
                state,
                logical_w as f32,
                logical_h as f32,
                &mut hits,
            );
            rt.EndDraw(None, None)
                .context("ID2D1RenderTarget::EndDraw")?;

            #[cfg(test)]
            if modal {
                tests::check_modal_hits(state, &hits, logical_w, logical_h);
            } else if tabs.len() == 1 {
                state.max_scroll_y[tab.index()] = _max_scroll;
                tests::check_prepare_hits(state, &hits, logical_w, logical_h);
            }
            let file_name = match tab {
                _ if state.setup.file_page == Some(0) => "save-files.png",
                _ if state.setup.file_page.is_some() => "save-files-next.png",
                _ if state.setup.preview.is_some() => "save-review.png",
                _ if modal => "easy-setup.png",
                Tab::Play => "tab1_play.png",
                Tab::Health => "tab2_health.png",
                Tab::Shaders => "tab3_shaders.png",
                Tab::ModsSaves => "tab4_mods_saves.png",
                Tab::CrashDoctor => "tab5_crash_doctor.png",
                Tab::Updates => "tab6_updates.png",
            };
            let out_path = out_dir.join(file_name);
            encode_wic_bitmap_to_png(&wic, &bitmap, &out_path, phys_w, phys_h)?;
            outputs.push(out_path);
            if modal {
                break;
            }
        }

        state.active_tab = saved_tab;
        Ok(outputs)
    }
}

unsafe fn encode_wic_bitmap_to_png(
    wic: &IWICImagingFactory,
    bitmap: &windows::Win32::Graphics::Imaging::IWICBitmap,
    out_path: &Path,
    width: u32,
    height: u32,
) -> Result<()> {
    let wide = to_wide_null(out_path.as_os_str());
    // SAFETY: Caller guarantees valid COM/WIC state and NUL-terminated path.
    unsafe {
        let stream = SHCreateStreamOnFileEx(
            PCWSTR(wide.as_ptr()),
            STGM_WRITE | STGM_CREATE,
            FILE_ATTRIBUTE_NORMAL.0,
            true,
            None,
        )
        .with_context(|| format!("creating PNG output stream {}", out_path.display()))?;

        let encoder = wic.CreateEncoder(&GUID_ContainerFormatPng, std::ptr::null())?;
        encoder.Initialize(
            &stream,
            windows::Win32::Graphics::Imaging::WICBitmapEncoderNoCache,
        )?;

        let mut frame = None;
        let mut props = None;
        encoder.CreateNewFrame(&mut frame, &mut props)?;
        let frame = frame.context("WIC CreateNewFrame returned None")?;
        frame.Initialize(props.as_ref())?;
        frame.SetSize(width, height)?;
        let mut fmt = GUID_WICPixelFormat32bppPBGRA;
        frame.SetPixelFormat(&mut fmt)?;
        frame.WriteSource(bitmap, std::ptr::null())?;
        frame.Commit()?;
        encoder.Commit()?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    use crate::hardware::{GpuVendor, HardwareProfile, VramTier};
    use crate::saves_mods::{preview_migration, saves_dir};
    use crate::ui::setup::{Action, Job};
    use crate::ui::{ActionId, ToastTone};

    pub(in crate::ui) fn fixture(root: PathBuf) -> LauncherState {
        let hardware = HardwareProfile {
            gpu_name: "Example GPU".into(),
            gpu_vendor: GpuVendor::Amd,
            vram_total_bytes: 12 << 30,
            vram_budget_bytes: 10 << 30,
            vram_usage_bytes: 0,
            rebar_gpu_upload: None,
            vram_tier: VramTier::Standard,
            cpu_vendor: "Example".into(),
            cpu_brand: "Example CPU".into(),
            cpu_threads: 8,
            has_avx512: false,
            has_clzero: false,
            ram_total_bytes: 16 << 30,
            ram_avail_bytes: 12 << 30,
            pagefile_total_bytes: 32 << 30,
            disk_free_bytes: 100 << 30,
        };
        LauncherState::with_hardware(root, hardware)
    }

    pub(super) fn check_modal_hits(state: &LauncherState, hits: &[HitBox], w: u32, h: u32) {
        let enabled = |action: Action| {
            hits.iter()
                .any(|hit| hit.enabled && hit.action == ActionId::Setup(action))
        };
        if state.setup.file_page.is_some() {
            assert!(enabled(Action::Back));
            assert!(!enabled(Action::Confirm));
            assert_eq!(
                enabled(Action::Previous),
                state.setup.allows(&ActionId::Setup(Action::Previous))
            );
            assert_eq!(
                enabled(Action::Next),
                state.setup.allows(&ActionId::Setup(Action::Next))
            );
        } else if state.setup.preview.is_some() {
            assert_eq!(hits.len(), 3);
            assert!(
                enabled(Action::Back) && enabled(Action::Confirm) && enabled(Action::ViewFiles)
            );
        } else {
            assert_eq!(hits.len(), 6);
            if state.setup.job == Some(Job::Download) {
                assert!(enabled(Action::Cancel));
                assert_eq!(hits.iter().filter(|hit| hit.enabled).count(), 1);
            } else {
                assert!(
                    enabled(Action::Finish) && enabled(Action::Skip) && enabled(Action::Install)
                );
                assert_eq!(enabled(Action::Prepare), state.config.title_exe().is_some());
            }
        }
        for (i, hit) in hits.iter().enumerate() {
            let r = hit.rect;
            assert!(r.left >= 0.0 && r.right <= w as f32 && r.top >= 0.0 && r.bottom <= h as f32);
            assert!(r.left < r.right && r.top < r.bottom);
            for previous in &hits[..i] {
                let p = previous.rect;
                assert!(
                    r.right < p.left || r.left > p.right || r.bottom < p.top || r.top > p.bottom
                );
            }
            assert!(!hit.enabled || state.setup.allows(&hit.action));
            assert_ne!(hit.action, ActionId::LaunchGame);
        }
    }

    #[test]
    fn setup_and_confirmation_use_software_only_at_default_and_scaled_sizes() {
        let root =
            std::env::temp_dir().join(format!("launcher-welcome-preview-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let rt = root.join("runtime");
        let old = root.join("previous");
        fs::create_dir_all(&rt).unwrap();
        let mut state = fixture(rt.clone());
        state.config.game_dir = None;
        assert!(state.can_open_setup());
        state.prewarm.running = true;
        assert!(!state.can_open_setup());
        state.prewarm.running = false;
        state.updates.downloading = true;
        assert!(!state.can_open_setup());
        state.updates.downloading = false;
        state.open_setup();
        assert!(!state.can_open_setup());

        fs::create_dir_all(saves_dir(&old)).unwrap();
        fs::create_dir_all(saves_dir(&rt)).unwrap();
        for i in 1..=10 {
            let path = saves_dir(&old).join(format!("slot-{i:02}.sav"));
            fs::write(path, vec![1; 6451 * i]).unwrap();
        }
        let long = format!("slot-11-{}-last.sav", "日本語".repeat(24));
        fs::write(saves_dir(&old).join(long), b"last save").unwrap();
        fs::write(saves_dir(&rt).join("a.sav"), b"current").unwrap();
        let mut plan = preview_migration(&old, &rt).unwrap();
        // Use fictional paths in the PNGs. The display fixture is never passed to apply.
        plan.source_dir = saves_dir(Path::new(r"<drive>\Games\PegasusVI-previous"));
        plan.target_dir = saves_dir(Path::new(r"<drive>\Games\PegasusVI"));
        plan.backup_dir =
            Some(r"<drive>\Games\PegasusVI\backups\saves_20260101_120000_123456789".into());
        for (w, h, dpi) in [(1280, 800, 96), (1280, 800, 120), (1056, 648, 144)] {
            let out = root.join(dpi.to_string());
            state.open_setup();
            state.setup.preview = None;
            let render = |state: &mut LauncherState| {
                let png = render_all_tab_previews(&out, state, w, h, dpi as f32).unwrap();
                assert_eq!(png.len(), 1);
                let data = fs::read(&png[0]).unwrap();
                assert!(data.len() > 8_000);
                assert_eq!(&data[16..20], &(w * dpi / 96).to_be_bytes());
                assert_eq!(&data[20..24], &(h * dpi / 96).to_be_bytes());
            };
            if dpi == 144 {
                plan.source_dir =
                    format!(r"<drive>\{}\saves", "Long directory 日本語".repeat(64)).into();
                state.setup.job = Some(Job::Download);
                state.setup.progress = 0.6;
                state.set_toast(
                    ToastTone::Info,
                    "Downloading and checking official packages…",
                );
            }
            render(&mut state);
            state.setup.job = None;
            state.setup.preview = Some(plan.clone());
            state.set_toast(
                ToastTone::Info,
                "Check the folders above. No files will change until you confirm.",
            );
            assert!(state.setup.allows(&ActionId::Setup(Action::Confirm)));
            assert!(!state.setup.allows(&ActionId::PickAndMigrateSaves));
            render(&mut state);
            state.setup.browse_files(Action::ViewFiles);
            assert_eq!(state.setup.file_page, Some(0));
            assert!(!state.setup.allows(&ActionId::Setup(Action::Confirm)));
            state.setup.browse_files(Action::Previous);
            assert_eq!(state.setup.file_page, Some(0));
            render(&mut state);
            state.setup.browse_files(Action::Next);
            state.setup.browse_files(Action::Next);
            assert_eq!(state.setup.file_page, Some(1));
            render(&mut state);
            state.setup.browse_files(Action::Previous);
            assert_eq!(state.setup.file_page, Some(0));
            state.setup.browse_files(Action::Back);
            assert!(state.setup.file_page.is_none());
            assert!(state.setup.preview.as_ref() == Some(&plan));
            assert!(state.setup.allows(&ActionId::Setup(Action::Confirm)));
        }
        assert_eq!(fs::read(saves_dir(&rt).join("a.sav")).unwrap(), b"current");
        assert!(!rt.join("pegasus-launcher.ini").exists());
        assert!(!rt.join("backups").exists());
        state.setup.preview = None;
        fs::write(rt.join("game_scarlett_master.exe"), b"fixture").unwrap();
        state.config.game_dir = Some(rt.clone());
        assert!(state.close_setup(Action::Prepare));
        assert_eq!(state.active_tab, Tab::Shaders);
        assert!(!state.prewarm.running);
        assert!(!state.setup.visible());
        if std::env::var_os("PEGASUS_KEEP_SETUP_PREVIEWS").is_none() {
            fs::remove_dir_all(root).unwrap();
        }
    }

    pub(super) fn check_prepare_hits(state: &LauncherState, hits: &[HitBox], w: u32, h: u32) {
        use crate::shaders::prepare::Control;
        use ActionId::*;
        for hit in hits.iter().filter(|hit| hit.enabled) {
            assert!(state.allows(&hit.action), "{:?}", hit.action);
            let r = hit.rect;
            assert!(r.left >= 0.0 && r.right <= w as f32 && r.top >= 0.0 && r.bottom <= h as f32);
            assert!(r.left < r.right && r.top < r.bottom);
        }
        if state.current_scroll() > 0.0 {
            for action in [ToggleD3d12Debug, ToggleSkipIntro] {
                assert!(hits.iter().any(|hit| hit.action == action && hit.enabled));
            }
            assert!(
                !hits
                    .iter()
                    .any(|hit| hit.action == PrepareGame && hit.enabled)
            );
            return;
        }
        let hero_play = state.active_tab == Tab::Play && state.prefer_play();
        assert_eq!(
            hits.iter().any(|hit| hit.enabled
                && hit.action == LaunchGame
                && hit.rect.top >= theme::TOPBAR_H),
            hero_play
        );
        for action in [
            EasySetup,
            LaunchGame,
            PrepareGame,
            PrepareControl(Control::Pause),
            PrepareControl(Control::Resume),
            PrepareControl(Control::Cancel),
        ] {
            let enabled = hits.iter().any(|h| h.enabled && h.action == action);
            let visible = action != PrepareGame || !hero_play;
            assert_eq!(enabled, visible && state.allows(&action), "{action:?}");
        }
    }

    #[test]
    fn detected_game_needs_explicit_prepare_and_keeps_controls_in_sync() {
        use crate::first_run::SetupStatus;
        use crate::shaders::prepare::{Control, View, example_progress};
        let root = std::env::temp_dir().join(format!("launcher-combined-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        for (w, h, dpi) in [(1280, 800, 96), (1280, 800, 120), (1056, 648, 144)] {
            let out = root.join(dpi.to_string());
            let rt = out.join("runtime");
            fs::create_dir_all(&rt).unwrap();
            fs::write(rt.join("game_scarlett_master.exe"), b"fixture").unwrap();
            let mut state = fixture(rt.clone());
            assert_eq!(state.config.setup, SetupStatus::New);
            let render = |state: &mut LauncherState, tab, name: &str| {
                let files = render_tabs(&out, state, w, h, dpi as f32, &[tab]).unwrap();
                fs::rename(&files[0], out.join(name)).unwrap();
            };

            state.open_setup();
            let prepare = ActionId::Setup(Action::Prepare);
            assert_eq!(state.focused_setup_action(), None);
            assert!(state.allows(&prepare));
            assert!(!state.allows(&ActionId::LaunchGame));
            assert!(!state.allows(&ActionId::PrepareGame));
            assert!(!state.allows(&ActionId::SelectTab(Tab::Shaders)));
            render(&mut state, Tab::Play, "setup.png");
            state.setup.focus = Some(prepare.clone());
            state.setup.job = Some(Job::Download);
            assert_eq!(state.focused_setup_action(), None);
            assert!(!state.close_setup(Action::Prepare));
            assert!(!state.close_setup(Action::Skip));
            assert!(state.worker_active());
            state.setup.job = None;
            assert_eq!(state.focused_setup_action(), Some(prepare));
            assert!(state.close_setup(Action::Prepare));
            assert_eq!(state.active_tab, Tab::Shaders);
            assert_eq!(fixture(rt.clone()).config.setup, SetupStatus::Finished);
            assert!(state.allows(&ActionId::PrepareGame));
            assert!(!state.close_setup(Action::Prepare));

            state.prepare = View::begin();
            state.prepare.update(example_progress(false));
            assert!(state.worker_active());
            render(&mut state, Tab::Shaders, "prepare-progress.png");
            state.prepare.pending = Some(Control::Pause);
            assert!(!state.allows(&ActionId::PrepareControl(Control::Pause)));
            assert!(state.allows(&ActionId::PrepareControl(Control::Cancel)));
            state.prepare.update(example_progress(true));
            render(&mut state, Tab::Play, "paused.png");
            state.closing = true;
            assert!(state.worker_active());
            assert!(!state.allows(&ActionId::SelectTab(Tab::Play)));
            assert!(!state.allows(&ActionId::PrepareControl(Control::Resume)));
            state.closing = false;
            state.prepare = View::default();

            for (action, status) in [
                (Action::Skip, SetupStatus::Skipped),
                (Action::Finish, SetupStatus::Finished),
            ] {
                assert!(state.can_open_setup());
                state.open_setup();
                assert_eq!(state.focused_setup_action(), None);
                assert!(!state.close_setup(action));
                assert!(!state.worker_active());
                assert_eq!(fixture(rt.clone()).config.setup, status);
            }
            render(&mut state, Tab::Play, "dashboard.png");
            assert!(!state.prefer_play());
            if dpi == 144 {
                state.scroll_y[Tab::Play.index()] = state.max_scroll_y[Tab::Play.index()];
                assert!(state.scroll_y[Tab::Play.index()] > 0.0);
                render(&mut state, Tab::Play, "dashboard-scrolled.png");
                state.scroll_y[Tab::Play.index()] = 0.0;
            }
            use crate::shaders::{CacheFreshness, prepare::Outcome};
            state.prepare.outcome = Some(Outcome::Ready);
            assert!(state.prefer_play());
            state.set_toast(ToastTone::Success, Outcome::Ready.notice());
            render(&mut state, Tab::Play, "ready.png");
            state.invalidate_preparation();
            assert!(!state.prefer_play());
            state.shaders.freshness = CacheFreshness::WarmAndFresh;
            assert!(!state.prefer_play());
            state.shaders.manifest_entries = 500;
            state.set_toast(ToastTone::Info, "Settings loaded.");
            assert!(state.prefer_play());
            assert!(!state.prepare_status().contains("Ready"));
            render(&mut state, Tab::Play, "warm.png");
            render(&mut state, Tab::Shaders, "prepare-again.png");
            for outcome in [
                Outcome::Cancelled,
                Outcome::Partial("test"),
                Outcome::Failed("test"),
            ] {
                state.prepare.outcome = Some(outcome);
                assert!(!state.prefer_play());
            }
            state.prepare = View::default();
            state.shaders.freshness = CacheFreshness::StaleExeNewer;
            assert!(!state.prefer_play());
            state.game_running = true;
            assert!(!state.can_open_setup());
            assert!(!state.allows(&ActionId::PrepareGame));
            assert!(!state.worker_active());
            render(&mut state, Tab::Play, "playing.png");
        }
        if std::env::var_os("PEGASUS_KEEP_SETUP_PREVIEWS").is_none() {
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn offscreen_direct2d_renders_all_six_tabs_without_window() {
        let dir = std::env::temp_dir().join(format!(
            "pegasus_launcher_d2d_preview_unit-{}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        let rt_dir = dir.join("fake_runtime");
        let out_dir = dir.join("pngs");
        fs::create_dir_all(&rt_dir).unwrap();

        let mut state = fixture(rt_dir);
        let files = render_all_tab_previews(&out_dir, &mut state, 1280, 800, 96.0).unwrap();
        assert_eq!(files.len(), 6);
        for p in &files {
            let meta = fs::metadata(p).unwrap();
            assert!(meta.len() > 8_000, "PNG too small: {}", p.display());
            let head = fs::read(p).unwrap();
            assert_eq!(&head[..8], b"\x89PNG\r\n\x1a\n");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
