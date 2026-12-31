//! Zero-popup offscreen Direct2D + WIC PNG renderer (`--render-preview <output_dir>`).
//!
//! Uses `ID2D1Factory::CreateWicBitmapRenderTarget` against an in-memory `IWICBitmap`
//! (`GUID_WICPixelFormat32bppPBGRA`), sharing the exact same `ui::render::draw_launcher` code
//! path as the live HWND without creating any desktop window or taskbar flash.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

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
use crate::ui::motion::Motion;
use crate::ui::render::{draw_launcher, generator_request};
use crate::ui::widgets::{TextStyles, create_dwrite_factory, load_embedded_logo_bitmap};
use crate::ui::{HitBox, LauncherState, Tab};

const STGM_WRITE: u32 = 0x0000_0001;
const STGM_CREATE: u32 = 0x0000_1000;

pub fn load_state(root: PathBuf) -> LauncherState {
    // Local debug screenshots can use a synthetic adapter and a disposable runtime.
    #[cfg(debug_assertions)]
    if std::env::var_os("PEGASUS_PREVIEW_SAMPLE").is_some() {
        let mut state = sample(root);
        if std::env::var_os("PEGASUS_PREVIEW_SETUP").is_some() {
            state.open_setup();
        }
        return state;
    }
    LauncherState::load_initial(root)
}

#[cfg(any(test, debug_assertions))]
fn sample(root: PathBuf) -> LauncherState {
    use crate::hardware::{GpuVendor, HardwareProfile, VramTier};
    let hardware = HardwareProfile {
        gpu_name: "NVIDIA GeForce RTX 4090".into(),
        gpu_vendor: GpuVendor::Nvidia,
        vram_total_bytes: 24 << 30,
        vram_budget_bytes: 22 << 30,
        vram_usage_bytes: 2 << 30,
        rebar_gpu_upload: Some(true),
        pending_rebar: None,
        vram_tier: VramTier::HighVramResident24G,
        cpu_vendor: "AMD".into(),
        cpu_brand: "AMD Ryzen 9 7900X 12-Core Processor".into(),
        cpu_threads: 24,
        has_avx512: true,
        has_clzero: true,
        ram_total_bytes: 64 << 30,
        ram_avail_bytes: 42 << 30,
        pagefile_total_bytes: 96 << 30,
        disk_free_bytes: 312 << 30,
    };
    LauncherState::with_hardware(root, hardware)
}

/// Renders all 7 launcher tabs offscreen at `width x height` (logical DIPs scaled by `dpi / 96.0`)
/// directly to PNG files inside `out_dir`, returning the generated PNG paths.
pub fn render_all_tab_previews(
    out_dir: &Path,
    state: &mut LauncherState,
    logical_w: u32,
    logical_h: u32,
    dpi: f32,
) -> Result<Vec<PathBuf>> {
    render_tabs(out_dir, state, logical_w, logical_h, dpi, &Tab::ALL, None)
}

// Stills settle independently. A replay retains the exact live animation and hit slots.
struct Frame {
    now: Instant,
    motion: Motion,
    hits: Vec<HitBox>,
}

impl Frame {
    fn new() -> Self {
        Self {
            now: Instant::now(),
            motion: Motion::default(),
            hits: Vec::new(),
        }
    }
}

fn render_tabs(
    out_dir: &Path,
    state: &mut LauncherState,
    logical_w: u32,
    logical_h: u32,
    dpi: f32,
    tabs: &[Tab],
    mut replay: Option<&mut Frame>,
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
        let modal = state.has_modal();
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
            let mut still = Frame::new();
            let frame = replay.as_deref_mut().unwrap_or(&mut still);
            frame.motion.begin(state, frame.now);
            rt.BeginDraw();
            let _max_scroll = draw_launcher(
                &d2d,
                &rt,
                &styles,
                &brush,
                logo.as_ref(),
                state,
                generator_request(state),
                logical_w as f32,
                logical_h as f32,
                &mut frame.hits,
                &mut frame.motion,
            );
            rt.EndDraw(None, None)
                .context("ID2D1RenderTarget::EndDraw")?;

            #[cfg(test)]
            {
                let hits = &frame.hits;
                tests::check_geometry(hits, logical_w, logical_h, scale);
                if modal {
                    tests::check_modal_hits(state, hits, logical_w, logical_h);
                } else {
                    state.max_scroll_y[tab.index()] = _max_scroll;
                    if tabs.len() == 1 && matches!(tab, Tab::Play | Tab::Shaders) {
                        tests::check_prepare_hits(state, hits, logical_w, logical_h);
                    }
                }
            }
            let file_name = match tab {
                _ if state.hyperion.native_bake_prompt.is_some() => "native-bake-confirm.png",
                _ if state.setup.file_page == Some(0) => "save-files.png",
                _ if state.setup.file_page.is_some() => "save-files-next.png",
                _ if state.setup.preview.is_some() => "save-review.png",
                _ if modal => "easy-setup.png",
                Tab::Play => "tab1_play.png",
                Tab::Health => "tab2_health.png",
                Tab::Shaders => "tab3_shaders.png",
                Tab::ModsSaves => "tab4_mods_saves.png",
                Tab::Diagnostics => "tab5_diagnostics.png",
                Tab::CrashDoctor => "tab6_crash_doctor.png",
                Tab::Updates => "tab7_updates.png",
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
    use crate::ui::{ActionId, QuickPage, ToastTone};

    impl Frame {
        fn enabled(&self, action: ActionId) -> bool {
            self.hits.iter().any(|h| h.enabled && h.action == action)
        }
    }

    pub(in crate::ui) fn fixture(root: PathBuf) -> LauncherState {
        let hardware = HardwareProfile {
            gpu_name: "Example GPU".into(),
            gpu_vendor: GpuVendor::Amd,
            vram_total_bytes: 12 << 30,
            vram_budget_bytes: 10 << 30,
            vram_usage_bytes: 0,
            rebar_gpu_upload: None,
            pending_rebar: None,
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

    pub(super) fn check_geometry(hits: &[HitBox], w: u32, h: u32, scale: f32) {
        for (i, hit) in hits.iter().enumerate().filter(|(_, hit)| hit.enabled) {
            let r = hit.rect;
            assert!(
                r.left >= 0.0 && r.right <= w as f32 && r.top >= 0.0 && r.bottom <= h as f32,
                "{hit:?}"
            );
            assert!(r.left < r.right && r.top < r.bottom);
            for other in hits[..i].iter().filter(|other| other.enabled) {
                let p = other.rect;
                assert!(
                    r.left >= p.right
                        || r.right <= p.left
                        || r.top >= p.bottom
                        || r.bottom <= p.top,
                    "overlapping controls {hit:?} / {other:?}"
                );
            }
            if r.bottom - r.top >= 2.0 {
                let px = ((r.left + r.right) * 0.5 * scale).round() as i32;
                let py = ((r.top + r.bottom) * 0.5 * scale).round() as i32;
                assert_eq!(
                    HitBox::pick(hits, (px, py), 96.0 * scale),
                    Some(i),
                    "{hit:?}"
                );
            }
        }
    }

    pub(super) fn check_modal_hits(state: &LauncherState, hits: &[HitBox], w: u32, h: u32) {
        assert!(state.launch_shortcut(hits).is_none());
        if state.hyperion.native_bake_prompt.is_some() {
            assert_eq!(hits.len(), 4);
            assert!(
                hits.iter()
                    .any(|hit| hit.enabled && hit.action == ActionId::CancelNativeRenderBake)
            );
            assert!(hits.iter().any(|hit| {
                hit.enabled
                    && hit.action
                        == ActionId::HyperionSetBakeMode(
                            crate::hyperion::HyperionBakeMode::TexturesOnly,
                        )
            }));
            assert!(hits.iter().any(|hit| {
                hit.enabled
                    && hit.action
                        == ActionId::HyperionSetBakeMode(
                            crate::hyperion::HyperionBakeMode::TexturesAndPieces,
                        )
            }));
            assert_eq!(
                hits.iter()
                    .any(|hit| hit.enabled && hit.action == ActionId::ConfirmNativeRenderBake),
                state.allows(&ActionId::ConfirmNativeRenderBake)
            );
            for (i, hit) in hits.iter().enumerate() {
                let r = hit.rect;
                assert!(
                    r.left >= 0.0 && r.right <= w as f32 && r.top >= 0.0 && r.bottom <= h as f32
                );
                assert!(r.left < r.right && r.top < r.bottom);
                for previous in &hits[..i] {
                    let p = previous.rect;
                    assert!(
                        r.right < p.left
                            || r.left > p.right
                            || r.bottom < p.top
                            || r.top > p.bottom
                    );
                }
                assert!(!hit.enabled || state.allows(&hit.action));
                assert_ne!(hit.action, ActionId::LaunchGame);
            }
            return;
        }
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
            assert_eq!(hits.len(), 7);
            if state.setup.job == Some(Job::Download) {
                assert!(enabled(Action::Cancel));
                assert_eq!(hits.iter().filter(|hit| hit.enabled).count(), 1);
            } else {
                assert!(
                    enabled(Action::Finish) && enabled(Action::Skip) && enabled(Action::Install)
                );
                assert!(
                    hits.iter()
                        .any(|hit| hit.enabled && hit.action == ActionId::PromptNativeRenderBake)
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
        assert_eq!(
            state.launch_shortcut(hits).is_some(),
            state.play_home() && state.allows(&LaunchGame)
        );
        if state.picker.is_some() {
            assert!(
                hits.iter().all(|h| !h.enabled
                    || !matches!(h.action, LaunchGame | SelectTab(_) | OpenPicker(..)))
            );
            return;
        }
        let view = crate::ui::render::viewport(state, h as f32);
        if state.active_tab == Tab::Play && state.quick_page.is_some() {
            assert!(!hits.iter().any(|h| h.enabled && h.action == LaunchGame));
            return;
        }
        if state.current_scroll() > 0.0 {
            return;
        }
        let hero_play = state.play_home() && state.prefer_play();
        assert_eq!(
            hits.iter()
                .any(|hit| hit.enabled && hit.action == LaunchGame && view.contains(&hit.rect.top)),
            hero_play && state.allows(&LaunchGame)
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

    // Walk overlapping viewports. Only count reachable controls, and open each real selector
    // once without dispatching any action to the window or its workers.
    fn visit_list(
        dir: &Path,
        state: &mut LauncherState,
        tab: Tab,
        w: u32,
        h: u32,
        dpi: f32,
    ) -> Vec<ActionId> {
        use ActionId::*;
        let saved = state.active_tab;
        state.active_tab = tab;
        state.scroll_y[tab.index()] = 0.0;
        let view = crate::ui::render::viewport(state, h as f32);
        let paint = |state: &mut LauncherState, path: &Path| {
            let mut frame = Frame::new();
            render_tabs(path, state, w, h, dpi, &[tab], Some(&mut frame)).unwrap();
            frame.hits
        };
        let mut reached = Vec::new();
        let mut visited = Vec::new();
        loop {
            let y = state.current_scroll();
            let path = if y == 0.0 {
                dir.to_owned()
            } else {
                dir.join(format!("scroll-{y:.0}"))
            };
            let hits = paint(state, &path);
            assert_eq!(
                hits.iter()
                    .filter(|h| h.enabled && h.action == SelectTab(Tab::Play))
                    .count(),
                2,
                "Back to Play on {tab:?}"
            );
            for (slot, hit) in hits.iter().enumerate() {
                if !hit.enabled || hit.rect.bottom - hit.rect.top < 24.0 || visited.contains(&slot)
                {
                    continue;
                }
                visited.push(slot);
                assert!(state.allows(&hit.action), "{:?}", hit.action);
                reached.push(hit.action.clone());
                let OpenPicker(key, focus) = &hit.action else {
                    continue;
                };
                state.picker = Some(((**key).clone(), *focus));
                let open = paint(state, &dir.join(format!("picker-{slot:02}")));
                let (behind, menu) = open.split_at(hits.len());
                assert!(behind.iter().all(|h| !h.enabled), "click through {key:?}");
                assert!(
                    !menu.is_empty() && *focus < menu.len(),
                    "empty picker {key:?}"
                );
                if menu.iter().any(|h| h.action == ClosePicker) {
                    assert!(
                        menu[*focus].enabled && menu[*focus].action == ClosePicker,
                        "selection for {key:?}"
                    );
                }
                assert!(
                    menu.iter().all(|h| h.enabled == state.allows(&h.action)),
                    "gating for {key:?}"
                );
                assert!(
                    menu.iter().any(|h| h.enabled && h.action != ClosePicker),
                    "no choice for {key:?}"
                );
                reached.extend(menu.iter().filter(|h| h.enabled).map(|h| h.action.clone()));
                // Model End while the sensitivity list is open. Focus must move without
                // changing the saved selection, item positions, or the enabled hit order.
                if matches!(**key, SetInquisitorSensitivity(_)) {
                    let end = menu.len() - 1;
                    state.picker = Some(((**key).clone(), end));
                    let focused = paint(state, &dir.join("focus-end"));
                    let targets = focused.iter().filter(|h| h.enabled);
                    assert!(
                        targets
                            .map(|h| (&h.action, h.rect))
                            .eq(menu.iter().map(|h| (&h.action, h.rect)))
                    );
                    assert_ne!(menu[end].action, ClosePicker);
                }
                state.picker = None;
            }
            state.scroll_by((view.end - view.start - 56.0).max(56.0));
            if state.current_scroll() == y {
                break;
            }
        }
        state.scroll_y[tab.index()] = 0.0;
        state.active_tab = saved;
        reached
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
                let files = render_tabs(&out, state, w, h, dpi as f32, &[tab], None).unwrap();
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
            assert_eq!(state.max_scroll_y[Tab::Play.index()], 0.0);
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
    fn compact_viewports_clip_hits_and_clamp_per_tab_scroll() {
        let root = std::env::temp_dir().join(format!("launcher-layout-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let rt = root.join("runtime");
        fs::create_dir(&rt).unwrap();
        fs::write(rt.join("game_scarlett_master.exe"), b"fixture").unwrap();
        let mut state = sample(rt);
        for (w, h, dpi) in [
            (1056, 648, 96),
            (1080, 700, 120),
            (1280, 800, 144),
            (1720, 720, 192),
        ] {
            let out = root.join(dpi.to_string());
            render_all_tab_previews(&out, &mut state, w, h, dpi as f32).unwrap();
            assert_eq!(state.current_scroll(), 0.0);
            assert_eq!(state.max_scroll_y[Tab::Play.index()], 0.0);
            if h < 720 {
                state.active_tab = Tab::Shaders;
                state.scroll_by(f32::MAX);
                assert!(state.current_scroll() > 0.0);
                assert_eq!(
                    state.current_scroll(),
                    state.max_scroll_y[Tab::Shaders.index()]
                );
                let mut frame = Frame::new();
                render_tabs(
                    &out.join("end"),
                    &mut state,
                    w,
                    h,
                    dpi as f32,
                    &[Tab::Shaders],
                    Some(&mut frame),
                )
                .unwrap();
                let top = crate::ui::render::viewport(&state, h as f32).start;
                let prepare = frame
                    .hits
                    .iter()
                    .find(|h| h.action == ActionId::PrepareGame)
                    .unwrap();
                assert_eq!(prepare.enabled, prepare.rect.bottom > top);
                assert!(!prepare.enabled || prepare.rect.top >= top);
                assert!(frame.enabled(ActionId::HyperionRefresh));
                assert!(frame.enabled(ActionId::SelectTab(Tab::Play)));
                state.active_tab = Tab::Health;
                assert_eq!(state.current_scroll(), 0.0);
                state.active_tab = Tab::Shaders;
                state.scroll_by(-f32::MAX);
                assert_eq!(state.current_scroll(), 0.0);
                state.show_play(None);
            }
        }
        if std::env::var_os("PEGASUS_KEEP_SETUP_PREVIEWS").is_none() {
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn motion_keeps_controls_stationary_and_goes_idle() {
        use ActionId::*;
        use std::time::Duration;
        let root = std::env::temp_dir().join(format!("launcher-motion-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let rt = root.join("runtime");
        fs::create_dir(&rt).unwrap();
        fs::write(rt.join("game_scarlett_master.exe"), b"fixture").unwrap();
        let mut state = sample(rt);
        let mut frame = Frame::new();
        let start = frame.now;
        let keep = std::env::var_os("PEGASUS_KEEP_MOTION_PREVIEWS").is_some();
        let mut previous = Vec::new();
        let mut page = None;
        // At 60 Hz, sample the press, release, transition and resting frame of each gesture.
        for n in 0..=324 {
            if !keep && n % 3 != 0 {
                continue;
            }
            frame.now = start + Duration::from_secs_f64(n as f64 / 60.0);
            let hot = match n {
                18..=33 => Some(QuickOptions(QuickPage::Graphics)),
                54..=69 => Some(SelectTab(Tab::Play)),
                90..=114 => Some(SelectTab(Tab::Shaders)),
                144..=165 => Some(PrepareGame),
                186..=200 => Some(EasySetup),
                246..=260 => Some(Setup(Action::Finish)),
                285..=309 => Some(SelectTab(Tab::Play)),
                _ => None,
            };
            frame.motion.hover = hot.map(|a| {
                frame
                    .hits
                    .iter()
                    .position(|h| h.enabled && h.action == a)
                    .unwrap()
            });
            match n {
                27 | 63 | 99 | 153 | 195 | 255 | 294 => frame.motion.down = frame.motion.hover,
                33 | 69 | 105 | 159 | 201 | 261 | 300 => {
                    let slot = frame.motion.down.take().unwrap();
                    frame.motion.tap(slot, frame.now);
                    match n {
                        33 => state.show_play(Some(QuickPage::Graphics)),
                        69 => state.show_play(None),
                        105 => state.active_tab = Tab::Shaders,
                        201 => state.open_setup(),
                        261 => state.setup = Default::default(),
                        300 => state.show_play(None),
                        _ => {}
                    }
                }
                225 => state.setup.focus = Some(Setup(Action::Finish)),
                _ => {}
            }
            let tab = state.active_tab;
            let files =
                render_tabs(&root, &mut state, 1280, 800, 96.0, &[tab], Some(&mut frame)).unwrap();
            let current_page = (tab, state.quick_page, state.has_modal());
            let geometry = frame
                .hits
                .iter()
                .map(|h| (h.action.clone(), h.rect, h.enabled))
                .collect::<Vec<_>>();
            if page == Some(current_page) {
                assert_eq!(previous, geometry);
            }
            page = Some(current_page);
            previous = geometry;
            if matches!(n, 30 | 36 | 72 | 108 | 156 | 204 | 264 | 303) {
                assert!(frame.motion.active, "frame {n}");
            }
            if matches!(n, 0 | 51 | 87 | 135 | 180 | 240 | 279 | 324) {
                assert!(!frame.motion.active, "frame {n}");
            }
            if keep {
                fs::rename(&files[0], root.join(format!("frame-{n:03}.png"))).unwrap();
            }
        }
        if !keep {
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn offscreen_direct2d_renders_all_seven_tabs_without_window() {
        let dir = std::env::temp_dir().join(format!(
            "pegasus_launcher_d2d_preview_unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        let rt_dir = dir.join("fake_runtime");
        let out_dir = dir.join("pngs");
        fs::create_dir_all(&rt_dir).unwrap();

        let mut state = fixture(rt_dir);
        let files = render_all_tab_previews(&out_dir, &mut state, 1280, 800, 96.0).unwrap();
        assert_eq!(files.len(), 7);
        for p in &files {
            let meta = fs::metadata(p).unwrap();
            assert!(meta.len() > 8_000, "PNG too small: {}", p.display());
            let head = fs::read(p).unwrap();
            assert_eq!(&head[..8], b"\x89PNG\r\n\x1a\n");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn diagnostics_tab_hit_boxes_stay_clear_and_play_tab_excludes_diagnostic_controls() {
        use crate::settings_io::{HudMode, InquisitorSensitivity};
        let dir = std::env::temp_dir().join(format!(
            "pegasus_launcher_diag_tab_geom-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let rt_dir = dir.join("runtime");
        let inq_dir = rt_dir.join("captures").join("inquisitor_20261226_200000");
        fs::create_dir_all(&inq_dir).unwrap();
        fs::write(rt_dir.join("game_scarlett_master.exe"), b"fixture").unwrap();
        fs::write(
            inq_dir.join("SUMMARY.md"),
            "# Inquisitor Summary\nTop Verdict: Subrender lock stall (54.2 ms)\n",
        )
        .unwrap();
        fs::write(
            inq_dir.join("incidents.jsonl"),
            r#"{"kind":"cpu_stall","culprit":"subrender_lock","stall_ms":54.2}"#,
        )
        .unwrap();

        let mut state = sample(rt_dir);
        state.diagnostics.captures_dir = PathBuf::from(r"<runtime>\captures");
        state.diagnostics.top_verdict = "Example capture. A rendering task waited for the previous frame to finish before it could submit the next batch of work. Frame time returned to normal after the wait. End of report.".into();
        state.diagnostics.detail_line = "The longest wait occurred during the first pass through the scene. Compare frame times with the same settings after preparation has finished and check whether the wait appears again. End of details.".into();
        state.quick_settings.inquisitor_mode = true;
        state.quick_settings.inquisitor_pause = true;
        state.quick_settings.visual_sentinel = true;
        state.quick_settings.hud_mode = HudMode::Medium;
        state.config.d3d12_debug = true;

        for (w, h, dpi) in [
            (1056, 648, 96),
            (1080, 700, 120),
            (1280, 800, 96),
            (1720, 720, 144),
        ] {
            // 1. Play tab must NOT expose moved diagnostic/debug controls.
            let mut play_frame = Frame::new();
            render_tabs(
                &dir.join(format!("play_{w}x{h}")),
                &mut state,
                w,
                h,
                dpi as f32,
                &[Tab::Play],
                Some(&mut play_frame),
            )
            .unwrap();
            assert!(
                play_frame
                    .hits
                    .iter()
                    .any(|hit| hit.enabled && hit.action == ActionId::SelectTab(Tab::Diagnostics)),
                "navigation must expose Tab::Diagnostics at {w}x{h}"
            );
            for moved in [
                ActionId::ToggleVisualSentinel,
                ActionId::ToggleD3d12Debug,
                ActionId::SetHudMode(HudMode::Off),
                ActionId::ToggleInquisitorMode,
            ] {
                assert!(
                    !play_frame.hits.iter().any(|hit| hit.action == moved
                        || matches!(&hit.action, ActionId::OpenPicker(key, _) if **key == moved)),
                    "{moved:?} must not remain on Tab::Play"
                );
            }

            let diagnostics = visit_list(
                &dir.join(format!("diag_{w}x{h}")),
                &mut state,
                Tab::Diagnostics,
                w,
                h,
                dpi as f32,
            );
            for expected in [
                ActionId::ResetAllDiagnostics,
                ActionId::ToggleInquisitorMode,
                ActionId::ToggleInquisitorPause,
                ActionId::SetInquisitorSensitivity(InquisitorSensitivity::Strict),
                ActionId::SetInquisitorSensitivity(InquisitorSensitivity::Relaxed),
                ActionId::ToggleVisualSentinel,
                ActionId::ToggleD3d12Debug,
                ActionId::SetHudMode(HudMode::Off),
                ActionId::SetHudMode(HudMode::Extended),
                ActionId::OpenCapturesFolder,
                ActionId::OpenLatestVerdict,
                ActionId::CopyLatestVerdict,
                ActionId::RefreshDiagnostics,
            ] {
                assert!(
                    diagnostics.contains(&expected),
                    "missing {expected:?} hit on Tab::Diagnostics at {w}x{h}"
                );
            }
        }

        // 3. Reset All to Off clears every diagnostic toggle and disables the reset button cleanly.
        state.reset_all_diagnostics().unwrap();
        assert!(!state.allows(&ActionId::ResetAllDiagnostics));
        let after_reset = visit_list(
            &dir.join("diag_after_reset"),
            &mut state,
            Tab::Diagnostics,
            1280,
            800,
            96.0,
        );
        assert!(!after_reset.contains(&ActionId::ResetAllDiagnostics));
        if std::env::var_os("PEGASUS_KEEP_SETUP_PREVIEWS").is_none() {
            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn console_preset_and_restore_parity_hit_boxes_stay_clear_across_viewports() {
        use crate::settings_io::ConsoleProfile;
        let dir = std::env::temp_dir().join(format!(
            "pegasus_launcher_console_preset_geom-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let rt_dir = dir.join("runtime");
        let ini = crate::runtime::settings_ini_path(&rt_dir);
        fs::create_dir_all(ini.parent().unwrap()).unwrap();
        fs::write(rt_dir.join("game_scarlett_master.exe"), b"fixture").unwrap();
        fs::write(
            &ini,
            "[display]\nupscaler = dlss\nupscaler_mode = performance\n\
             [graphics]\nconsole_profile = ps5-pro\nlod_scale = 2\n\
             [advanced]\nbvh_quality = extreme\n",
        )
        .unwrap();

        let mut state = sample(rt_dir);
        state.show_play(Some(QuickPage::Graphics));
        assert_eq!(state.quick_settings.console_profile, ConsoleProfile::Ps5Pro);
        assert_eq!(state.quick_settings.fidelity_override_count(), 3);

        for (w, h, dpi) in [
            (1056, 648, 96),
            (1080, 700, 120),
            (1280, 800, 96),
            (1360, 860, 96),
        ] {
            let hits = visit_list(
                &dir.join(format!("{w}x{h}")),
                &mut state,
                Tab::Play,
                w,
                h,
                dpi as f32,
            );
            assert!(hits.contains(&ActionId::RestoreConsoleParity));
            for profile in ConsoleProfile::ALL {
                assert_eq!(
                    hits.contains(&ActionId::SetConsoleProfile(profile)),
                    profile != ConsoleProfile::Ps5Pro,
                    "{profile:?} at {w}x{h}"
                );
            }
        }
        // High/Ultra is a custom override set, not another console button.
        state.quick_settings = crate::settings_io::LosslessIni::parse(
            "[graphics]\nconsole_profile = series-x\nglobal_illumination_quality = high\n\
             volumetrics_raymarch_quality = high\n[advanced]\nbvh_quality = ultra\n\
             rt_local_shadows = on\nrt_directional_shadows = on\n",
        )
        .to_quick_settings();
        assert_eq!(state.quick_settings.fidelity_override_count(), 5);
        let hits = visit_list(
            &dir.join("high-ultra"),
            &mut state,
            Tab::Play,
            1280,
            800,
            96.0,
        );
        assert!(hits.contains(&ActionId::RestoreConsoleParity));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hyperion_controls_stay_clear_and_reachable_after_scrolling() {
        use pegasus_hyperion::{BakeScope, PgtxCodec};

        let dir = std::env::temp_dir().join(format!(
            "pegasus_launcher_hyperion_tab_geom-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let rt_dir = dir.join("runtime");
        fs::create_dir_all(rt_dir.join("bin")).unwrap();
        fs::write(rt_dir.join("game_scarlett_master.exe"), b"fixture").unwrap();

        let mut state = sample(rt_dir.clone());
        state.config.hyperion_packs_dir = Some(dir.join("custom_packs"));
        state.hyperion.status.disk.existing_pack_bytes = 2 << 30;

        for (w, h, dpi) in [
            (1056, 648, 96),
            (1080, 700, 120),
            (1280, 800, 96),
            (1720, 720, 144),
        ] {
            let hits = visit_list(
                &dir.join(format!("shaders_{w}x{h}")),
                &mut state,
                Tab::Shaders,
                w,
                h,
                dpi as f32,
            );
            assert!(state.max_scroll_y[Tab::Shaders.index()] > 0.0);
            for expected in [
                ActionId::HyperionSetLearning(true),
                ActionId::HyperionSetCodec(PgtxCodec::GDeflate),
                ActionId::HyperionSetCodec(PgtxCodec::Zstd),
                ActionId::HyperionSetCodec(PgtxCodec::Zlib),
                ActionId::HyperionSetCodec(PgtxCodec::Uncompressed),
                ActionId::HyperionSetScope(BakeScope::All),
                ActionId::HyperionSetScope(BakeScope::CityCore),
                ActionId::HyperionSetScope(BakeScope::HotDriving),
                ActionId::HyperionSetBakeMode(crate::hyperion::HyperionBakeMode::TexturesOnly),
                ActionId::HyperionSetBakeMode(crate::hyperion::HyperionBakeMode::TexturesAndPieces),
                ActionId::HyperionPickFolder,
                ActionId::HyperionResetFolder,
                ActionId::HyperionOpenFolder,
                ActionId::HyperionStartBake,
                ActionId::HyperionInstallDirectStorage,
                ActionId::HyperionVerify,
                ActionId::HyperionRefresh,
                ActionId::HyperionClearPacks,
            ] {
                let selected = expected
                    == ActionId::HyperionSetCodec(state.hyperion.selected_codec)
                    || expected == ActionId::HyperionSetScope(state.hyperion.selected_scope)
                    || expected == ActionId::HyperionSetBakeMode(state.hyperion.bake_mode);
                assert_eq!(
                    hits.contains(&expected),
                    !selected,
                    "{expected:?} on Tab::Shaders at {w}x{h}"
                );
            }
        }

        state.hyperion.running = true;
        let baking = visit_list(
            &dir.join("shaders_baking"),
            &mut state,
            Tab::Shaders,
            1280,
            800,
            96.0,
        );
        for action in [
            ActionId::HyperionPauseResume,
            ActionId::HyperionCancel,
            ActionId::HyperionRefresh,
        ] {
            assert!(baking.contains(&action), "{action:?}");
        }
        state.hyperion.running = false;
        state.hyperion.status.dstorage_ready = true;
        state.hyperion.status.dstorage_probed = true;
        state.hyperion.status.ds_gdeflate_ready = true;
        state.hyperion.status.ds_zstd_ready = true;
        let installed = visit_list(
            &dir.join("shaders_ds_ready"),
            &mut state,
            Tab::Shaders,
            1280,
            800,
            96.0,
        );
        assert!(!installed.contains(&ActionId::HyperionInstallDirectStorage));

        if std::env::var_os("PEGASUS_KEEP_SETUP_PREVIEWS").is_none() {
            let _ = fs::remove_dir_all(&dir);
        }
    }

    fn native_sample(dir: &Path) -> LauncherState {
        use crate::health::{DlssFiles, HealthStatus};
        use pegasus_hyperion::PgtxCodec;
        let rt_dir = dir.join("runtime");
        fs::create_dir_all(rt_dir.join("bin")).unwrap();
        fs::write(rt_dir.join("game_scarlett_master.exe"), b"fixture").unwrap();

        let mut state = sample(rt_dir.clone());
        state.config.game_dir = Some(rt_dir);
        state.saves.saves_dir = saves_dir(Path::new("<runtime>"));
        state.saves.detected_sources.clear();
        state.diagnostics.captures_dir = PathBuf::from(r"<runtime>\captures");
        // The empty fixture has no real runtime or drivers. Model a healthy installation.
        state.health.dlss = DlssFiles {
            sr: true,
            fg: true,
            rr: true,
            nr: false,
        };
        state.updates.has_dlss_srfg = true;
        state.updates.has_dlss_rr = true;
        for (item, summary) in state.health.items.iter_mut().zip([
            "Located in <drive>\\Games\\Example",
            "Runtime and shader catalog ready",
            "Runtime libraries ready",
            "DLSS Super Resolution, Frame Generation and Ray Reconstruction ready",
            "2 GiB shader heap enabled",
        ]) {
            item.status = HealthStatus::Ok;
            item.action = None;
            item.summary = summary.into();
            item.detail.clear();
        }
        state.health.ok_count = state.health.items.len();
        state.health.missing_count = 0;
        state.health.warn_count = 0;
        state.hyperion.status.dstorage_ready = true;
        state.hyperion.status.dstorage_dll_present = true;
        state.hyperion.status.dstorage_core_present = true;
        state.hyperion.status.dstorage_probed = true;
        state.hyperion.status.ds_gdeflate_ready = true;
        state.hyperion.status.ds_zstd_ready = true;
        state.hyperion.status.total_archives = 57;
        state.hyperion.status.partial_or_pending_archives = 57;
        state.hyperion.status.disk.source_bytes = 62_210_000_000;
        state.hyperion.status.disk.remaining_source_bytes = 62_210_000_000;
        state.hyperion.status.disk.available_disk_bytes = Some(216_251_606_630);
        state.hyperion.selected_codec = PgtxCodec::Zstd;
        state.hyperion.status.reestimate_disk(PgtxCodec::Zstd);
        state
    }

    fn ready_sample(dir: &Path) -> LauncherState {
        use crate::settings_io::{ConsoleProfile, FrameGenPreset, Provider};
        use crate::shaders::{CacheFreshness, prepare::Outcome};

        let mut state = native_sample(dir);
        state.quick_settings.console_profile = ConsoleProfile::Ps5Pro;
        state.quick_settings.upscaler = Provider::Dlss;
        state.quick_settings.frame_generator = Provider::Dlss;
        state.quick_settings.frame_gen = FrameGenPreset::X2;
        state.shaders.freshness = CacheFreshness::WarmAndFresh;
        state.shaders.manifest_entries = 12_480;
        state.shaders.manifest_updated = Some("2026-06-01 18:30".into());
        state.shaders.cache_total_bytes = 892 << 20;
        state.shaders.cache_file_count = 12_481;
        state.prepare.outcome = Some(Outcome::Ready);
        state.set_toast(ToastTone::Success, Outcome::Ready.notice());
        state
    }

    #[test]
    fn fluid_menu_motion() {
        use crate::settings_io::InquisitorSensitivity::{Relaxed, Strict};
        use crate::ui::motion::STRIP_MS;
        use ActionId::*;
        use std::time::Duration;

        let root = std::env::temp_dir().join(format!("launcher-fluid-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let mut state = ready_sample(&root);
        let mut frame = Frame::new();
        let start = frame.now;
        let keep = std::env::var_os("PEGASUS_KEEP_FLUID_PREVIEWS").is_some();
        let mut folder_top = 0.0;
        let sensitivity = OpenPicker(Box::new(SetInquisitorSensitivity(Strict)), 1);
        // Hover, press and release at 60 Hz. The quick reversal includes a complete
        // click between paints. Resolve each target from the previous native layout.
        let gestures = [
            (30, 66, 75, LaunchGame),
            (114, 132, 138, SelectTab(Tab::Health)),
            (186, 204, 210, SelectTab(Tab::Shaders)),
            (306, 324, 330, SelectTab(Tab::Diagnostics)),
            (354, 372, 378, sensitivity),
            (432, 441, 444, ClosePicker),
            (468, 480, 486, SelectTab(Tab::CrashDoctor)),
            (489, 492, 495, SelectTab(Tab::Updates)),
            (498, 501, 501, SelectTab(Tab::ModsSaves)),
            (504, 507, 510, SelectTab(Tab::Health)),
            (534, 543, 549, SelectTab(Tab::Diagnostics)),
            (570, 582, 588, SelectTab(Tab::Play)),
            (624, 720, 720, LaunchGame),
        ];
        for n in 0..720 {
            if !keep && n % 3 != 0 {
                continue;
            }
            frame.now = start + Duration::from_secs_f64(n as f64 / 60.0);
            frame.motion.hover = None;
            if let Some((_, down, up, action)) =
                gestures.iter().find(|(a, _, b, _)| (*a..=*b).contains(&n))
            {
                let slot = frame
                    .hits
                    .iter()
                    .position(|h| h.enabled && &h.action == action)
                    .unwrap_or_else(|| panic!("missing {action:?} at frame {n}"));
                frame.motion.hover = Some(slot);
                if n == *down {
                    frame.motion.down = Some(slot);
                }
                if n == *up {
                    assert_eq!(frame.motion.down.take(), Some(slot));
                    frame.motion.hover = None;
                    // Only change in-memory navigation. Cancel Play without dispatch.
                    if *action != LaunchGame {
                        frame.motion.tap(slot, frame.now);
                    }
                    match action {
                        SelectTab(tab) => state.select_tab(*tab, None),
                        OpenPicker(key, index) => state.picker = Some(((**key).clone(), *index)),
                        ClosePicker => state.picker = None,
                        LaunchGame => {}
                        _ => unreachable!(),
                    }
                }
            }
            if (240..=255).contains(&n) && n % 3 == 0 {
                let before = state.current_scroll();
                state.scroll_by(56.0);
                if state.current_scroll() != before {
                    frame.motion.scroll_input(&state, 56.0, frame.now);
                }
            }
            if matches!(n, 396 | 417) {
                // Down, then Up. Only popup rows may take focus.
                let (_, focus) = state.picker.as_mut().unwrap();
                let items: Vec<_> = frame
                    .hits
                    .iter()
                    .filter(|h| h.enabled)
                    .map(|h| &h.action)
                    .collect();
                assert_eq!(
                    items,
                    [
                        &SetInquisitorSensitivity(Strict),
                        &ClosePicker,
                        &SetInquisitorSensitivity(Relaxed)
                    ]
                );
                *focus = (*focus + if n == 396 { 1 } else { 2 }) % items.len();
            }
            let tab = state.active_tab;
            frame.motion.live_frame(&state, frame.now, true);
            let files =
                render_tabs(&root, &mut state, 1280, 800, 96.0, &[tab], Some(&mut frame)).unwrap();
            let interval = frame.motion.interval_ms();
            let target = tab.index() as f32;
            let (left, right) = frame.motion.rail_edges();
            match n {
                33 | 69 | 141 | 213 | 243 | 333 | 381 | 495 | 501 | 510 | 591 => {
                    assert_eq!(interval, 8, "frame {n}")
                }
                0 | 174 | 300 | 411 | 465 | 714 => {
                    let idle = if state.play_home() {
                        16
                    } else if state.picker.is_some() {
                        0
                    } else {
                        STRIP_MS
                    };
                    assert_eq!(interval, idle, "frame {n}");
                    assert_eq!((left, right), (target, target));
                }
                _ => {}
            }
            if n == 237 || n == 243 {
                let top = frame
                    .hits
                    .iter()
                    .find(|h| h.enabled && h.action == OpenCacheFolder)
                    .unwrap()
                    .rect
                    .top;
                if n == 237 {
                    folder_top = top;
                } else {
                    let shown = frame.motion.scroll_y;
                    assert!(shown > 0.0 && shown < state.current_scroll());
                    assert!((folder_top - top - shown).abs() < 0.01);
                }
            }
            if n == 300 {
                assert_eq!(frame.motion.scroll_y, state.current_scroll());
                assert!(state.current_scroll() > 0.0 && frame.enabled(HyperionOpenFolder));
            }
            if n == 141 {
                assert!(left < right && left > 0.0 && left < target);
            }
            if n == 501 {
                // The underline still has momentum towards Updates on reversal.
                assert!(left > target && right >= left);
            }
            if keep {
                fs::rename(&files[0], root.join(format!("frame-{n:03}.png"))).unwrap();
            }
        }
        assert!(state.play_home() && frame.motion.sky_seconds() > 4.0);
        state.select_tab(Tab::Diagnostics, None);
        frame.motion.live_frame(&state, frame.now, false);
        frame.motion.begin(&state, frame.now);
        let index = state.active_tab.index() as f32;
        assert_eq!(frame.motion.rail_edges(), (index, index));
        assert_eq!(frame.motion.remaining(), 0.0);
        assert_eq!(frame.motion.interval_ms(), 0);
        if !keep {
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn ready_play_quick_options_and_active_texture_bake() {
        use crate::settings_io::{ConsoleProfile, FrameGenPreset, Provider};
        use ActionId::*;

        let root = std::env::temp_dir().join(format!("launcher-play-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        for (w, h, dpi) in [(1280, 800, 96.0), (1080, 700, 120.0), (1056, 648, 144.0)] {
            let dir = root.join(dpi.to_string());
            let mut state = ready_sample(&dir);
            let render = |state: &mut LauncherState, name: &str, tab: Tab| {
                let mut frame = Frame::new();
                let out = dir.join(name);
                render_tabs(&out, state, w, h, dpi, &[tab], Some(&mut frame)).unwrap();
                frame
            };
            let ready = render(&mut state, "tabs", Tab::Play);
            assert!(ready.enabled(LaunchGame));
            assert!(ready.enabled(PromptNativeRenderBake));
            if dpi == 96.0 {
                check_play_motion(&dir.join("motion"), &mut state);
            }
            for (tab, action) in [
                (Tab::Health, RescanHealth),
                (Tab::Shaders, PrepareGame),
                (Tab::ModsSaves, RefreshModsSaves),
                (Tab::Diagnostics, ToggleInquisitorMode),
                (Tab::CrashDoctor, RescanCrashLogs),
                (Tab::Updates, CheckUpdates),
            ] {
                assert!(ready.enabled(SelectTab(tab)), "{tab:?}");
                let hits = visit_list(&dir.join("tabs"), &mut state, tab, w, h, dpi);
                assert!(hits.contains(&action), "{action:?} missing from {tab:?}");
            }
            if dpi == 96.0 {
                let mut phase = Frame::new();
                phase.motion.set_preview_seconds(3.75);
                render_tabs(
                    &dir.join("tab-glow"),
                    &mut state,
                    w,
                    h,
                    dpi,
                    &[Tab::Diagnostics],
                    Some(&mut phase),
                )
                .unwrap();
            }
            for page in QuickPage::ALL {
                assert!(ready.enabled(QuickOptions(page)), "{page:?}");
                state.show_play(Some(page));
                let hits = visit_list(
                    &dir.join(format!("{page:?}")),
                    &mut state,
                    Tab::Play,
                    w,
                    h,
                    dpi,
                );
                let key = match page {
                    QuickPage::Graphics => SetConsoleProfile(ConsoleProfile::SeriesS),
                    QuickPage::Upscaling => SetUpscaler(Provider::Auto),
                    QuickPage::FrameGeneration => SetGenerator(Provider::Auto),
                    QuickPage::All => ToggleSkipIntro,
                };
                assert!(
                    hits.iter()
                        .any(|a| matches!(a, OpenPicker(id, _) if **id == key)),
                    "{page:?} missing {key:?}"
                );
                assert!(hits.contains(&key), "missing option {key:?}");
                if page == QuickPage::Graphics {
                    use crate::settings_io::SolariusGiMode;
                    assert!(
                        hits.contains(&SetSolariusGi(SolariusGiMode::High)),
                        "QuickPage::Graphics missing SetSolariusGi(High)"
                    );
                    assert!(
                        hits.contains(&SetSolariusGi(SolariusGiMode::Overdrive)),
                        "QuickPage::Graphics missing SetSolariusGi(Overdrive)"
                    );
                }
                if page != QuickPage::All {
                    assert!(hits.contains(&QuickOptions(QuickPage::All)));
                    continue;
                }
                assert!(hits.contains(&SetFrameGen(FrameGenPreset::Off)));
                assert!(hits.contains(&OpenSettingsIni));
                for action in [
                    SelectTab(Tab::Shaders),
                    PreparationDetails,
                    ViewTexturePacks,
                ] {
                    assert!(
                        hits.contains(&action),
                        "{action:?} missing from All options"
                    );
                }
                let qs = &state.quick_settings;
                for (i, value) in crate::settings_io::MENU_TRANSPARENCIES
                    .into_iter()
                    .enumerate()
                {
                    for (selected, set) in [
                        (
                            qs.menu_transparency,
                            SetMenuTransparency as fn(u8) -> ActionId,
                        ),
                        (qs.hud_transparency, SetHudTransparency),
                    ] {
                        if value == selected {
                            assert!(hits.contains(&OpenPicker(Box::new(set(0)), i)));
                        }
                        assert_eq!(
                            hits.contains(&set(value)),
                            value != selected,
                            "{:?}",
                            set(value)
                        );
                    }
                }
            }
            state.show_play(None);

            // Keep shaders ready while the texture worker owns the runtime.
            let progress = crate::hyperion::parse_progress_line(
                r#"{
                "event":"progress","phase":"bake","archives_done":23,"archives_total":57,
                "textures_done":16240,"textures_total":40250,"bytes_written":21288337408,
                "skipped":0,"paused":false,"dstorage_gpu":true,"codec":"zstd","scope":"all",
                "current_archive":"city_024.rpf","message":"Building texture packs"
            }"#,
            )
            .unwrap();
            state.hyperion.running = true;
            state.hyperion.status_line = progress.status_line();
            state.hyperion.last_frame = Some(progress);
            let busy = render(&mut state, "baking", Tab::Play);
            if dpi == 96.0 {
                check_play_motion(&dir.join("disabled"), &mut state);
                // Match the reference viewport while the simulated texture job holds Play.
                render_tabs(
                    &dir.join("reference"),
                    &mut state,
                    972,
                    876,
                    dpi,
                    &[Tab::Diagnostics],
                    None,
                )
                .unwrap();
            }
            assert!(
                busy.hits
                    .iter()
                    .any(|h| !h.enabled && h.action == LaunchGame)
            );
            assert!(busy.enabled(SelectTab(Tab::Shaders)));
            for blocked in [LaunchGame, PrepareGame, PromptNativeRenderBake] {
                assert!(!busy.enabled(blocked.clone()), "{blocked:?}");
            }
            let packs = visit_list(&dir.join("baking"), &mut state, Tab::Shaders, w, h, dpi);
            assert!(packs.contains(&HyperionPauseResume) && packs.contains(&HyperionCancel));
            let diagnostics =
                visit_list(&dir.join("baking"), &mut state, Tab::Diagnostics, w, h, dpi);
            assert!(diagnostics.contains(&RefreshDiagnostics));
            assert!(!diagnostics.iter().any(|a| matches!(a, OpenPicker(..))));
        }
        if std::env::var_os("PEGASUS_KEEP_SETUP_PREVIEWS").is_none()
            && std::env::var_os("PEGASUS_KEEP_PLAY_MOTION").is_none()
        {
            fs::remove_dir_all(root).unwrap();
        }
    }

    fn check_play_motion(dir: &Path, state: &mut LauncherState) {
        use std::time::Duration;

        let enabled = state.allows(&ActionId::LaunchGame);
        let mut paint = |frame: &mut Frame, name: &str| {
            let files =
                render_tabs(dir, state, 1280, 800, 96.0, &[Tab::Play], Some(frame)).unwrap();
            let path = dir.join(format!("{name}.png"));
            fs::rename(&files[0], &path).unwrap();
            path
        };
        let mut frame = Frame::new();
        let start = frame.now;
        let idle = fs::read(paint(&mut frame, "idle")).unwrap();
        let slot = frame
            .hits
            .iter()
            .position(|h| h.action == ActionId::LaunchGame)
            .unwrap();
        let rect = frame.hits[slot].rect;
        assert_eq!(frame.hits[slot].enabled, enabled);

        // Freeze the sky. A stale hover over disabled Play must leave every pixel alone.
        frame.motion.hover = Some(slot);
        let mut previous = idle;
        for ms in [0, 130, 260, 390, 520, 750] {
            frame.now = start + Duration::from_millis(ms);
            let current = fs::read(paint(&mut frame, &format!("hover-{ms:03}"))).unwrap();
            assert_eq!(frame.hits[slot].rect, rect);
            assert_eq!(
                current != previous,
                enabled && (1..=520).contains(&ms),
                "{ms} ms"
            );
            previous = current;
        }
        if !enabled {
            return;
        }

        // The ordinary test samples the scene. Only explicit exports render the whole loop.
        let export = std::env::var_os("PEGASUS_KEEP_PLAY_MOTION").is_some();
        let mut frame = Frame::new();
        let start = frame.now;
        let mut previous = Vec::new();
        // Three 10 s wing cycles and four 7.5 s tab pulses. Omit the repeated endpoint.
        const FPS: usize = 24;
        for i in 0..30 * FPS {
            let sample = i % (5 * FPS / 2) == 0 && i < 10 * FPS;
            if !export && !sample {
                continue;
            }
            let seconds = i as f32 / FPS as f32;
            frame.now = start + Duration::from_secs_f32(seconds);
            frame.motion.set_preview_seconds(seconds);
            frame.motion.hover = (export && (1.5..2.25).contains(&seconds)).then_some(slot);
            let path = paint(&mut frame, &format!("frame-{i:03}"));
            assert_eq!(frame.hits[slot].rect, rect);
            if sample {
                let current = fs::read(path).unwrap();
                assert!(current != previous, "static sky at {seconds}s");
                previous = current;
            }
        }
    }

    #[test]
    fn native_render_bake_button_setup_and_confirm_modal_render_cleanly() {
        use crate::ui::NativeBakePrompt;
        use pegasus_hyperion::{BakeScope, CompressionLevel, PgtxCodec};

        let dir = std::env::temp_dir().join(format!(
            "pegasus_launcher_native_bake_geom-{}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        let mut state = native_sample(&dir);
        let default_play_toast = state.toast_text.clone();

        let prompt = NativeBakePrompt {
            from_setup: false,
            codec: PgtxCodec::Zstd,
            scope: BakeScope::All,
            level: CompressionLevel::Default,
            bake_mode: crate::hyperion::HyperionBakeMode::TexturesOnly,
            total_archives: 57,
            remaining_archives: 57,
            estimated_bytes: state.hyperion.status.disk.estimated_required_bytes, // ~55.62 GiB
            available_disk_bytes: Some(216_251_606_630),                          // ~201.40 GiB
            sufficient_space: true,
            packs_dir: PathBuf::from(r"<runtime>\cache\hyperion\packs"),
            pieces_dir: PathBuf::from(r"<runtime>\cache\hyperion\pieces"),
            pieces_pack_count: 0,
            pieces_entry_count: 0,
            pieces_existing_bytes: 0,
            pieces_corrupt_packs: 0,
            pieces_staged_files: 0,
            pieces_additional_bytes: state
                .hyperion
                .status
                .pieces
                .estimate
                .additional_bytes_needed,
            dstorage_gpu: true,
        };

        let export_dir = std::env::var_os("PEGASUS_NATIVE_BAKE_PREVIEW_DIR").map(PathBuf::from);
        if let Some(ref dst) = export_dir {
            fs::create_dir_all(dst).unwrap();
        }

        for (w, h, dpi) in [
            (960, 648, 96),
            (1056, 648, 144),
            (1280, 800, 96),
            (1280, 800, 120),
            (1440, 900, 96),
            (1920, 1080, 96),
        ] {
            let tag = format!("{w}x{h}_{dpi}");

            // 1. Play footer with all four file and bake actions.
            state.setup = Default::default();
            state.hyperion.native_bake_prompt = None;
            state.set_toast(ToastTone::Info, default_play_toast.clone());
            let mut play_frame = Frame::new();
            let play_files = render_tabs(
                &dir.join(format!("play_{tag}")),
                &mut state,
                w,
                h,
                dpi as f32,
                &[Tab::Play],
                Some(&mut play_frame),
            )
            .unwrap();
            for expected in [
                ActionId::LocateGame,
                ActionId::OpenRuntimeFolder,
                ActionId::OpenSettingsIni,
                ActionId::PromptNativeRenderBake,
            ] {
                assert!(
                    play_frame.enabled(expected.clone()),
                    "missing {expected:?} on Tab::Play at {w}x{h} @ {dpi} DPI"
                );
            }

            // 2. Easy Setup modal with Step 04 Native Render Bake.
            state.open_setup();
            let mut setup_frame = Frame::new();
            let setup_files = render_tabs(
                &dir.join(format!("setup_{tag}")),
                &mut state,
                w,
                h,
                dpi as f32,
                &[Tab::Play],
                Some(&mut setup_frame),
            )
            .unwrap();
            assert!(
                setup_frame.enabled(ActionId::PromptNativeRenderBake),
                "missing PromptNativeRenderBake in Easy Setup at {w}x{h} @ {dpi} DPI"
            );

            // 3. Confirmation prompt modal (renders above Easy Setup and owns hit list).
            state.hyperion.native_bake_prompt = Some(NativeBakePrompt {
                from_setup: true,
                ..prompt.clone()
            });
            let mut confirm_frame = Frame::new();
            let confirm_files = render_tabs(
                &dir.join(format!("confirm_{tag}")),
                &mut state,
                w,
                h,
                dpi as f32,
                &[Tab::Play],
                Some(&mut confirm_frame),
            )
            .unwrap();
            assert_eq!(confirm_frame.hits.len(), 4);
            assert!(confirm_frame.enabled(ActionId::ConfirmNativeRenderBake));
            assert!(confirm_frame.enabled(ActionId::CancelNativeRenderBake));
            assert!(confirm_frame.enabled(ActionId::HyperionSetBakeMode(
                crate::hyperion::HyperionBakeMode::TexturesOnly
            )));
            assert!(confirm_frame.enabled(ActionId::HyperionSetBakeMode(
                crate::hyperion::HyperionBakeMode::TexturesAndPieces
            )));

            if w == 1280
                && h == 800
                && dpi == 96
                && let Some(ref dst) = export_dir
            {
                fs::copy(&play_files[0], dst.join("preview_play_native_bake.png")).unwrap();
                fs::copy(
                    &setup_files[0],
                    dst.join("preview_easy_setup_native_bake.png"),
                )
                .unwrap();
                fs::copy(
                    &confirm_files[0],
                    dst.join("preview_confirm_native_bake.png"),
                )
                .unwrap();
            }
        }

        // 4. All textures ready with no geometry input. Keep Play and opt-in available.
        state = ready_sample(&dir);
        state.hyperion.status.partial_or_pending_archives = 0;
        state.hyperion.status.disk.remaining_source_bytes = 0;
        state.hyperion.status.disk.existing_pack_bytes = 54 << 30;
        state.hyperion.status.reestimate_disk(PgtxCodec::Zstd);
        state.hyperion.status.badge = crate::hyperion::PackBadge::Ready;
        state.hyperion.status.scope = BakeScope::All;
        state.hyperion.status.ready_archives = 57;
        state.hyperion.status.total_archives = 57;
        state.hyperion.status.pieces.entry_count = 0;
        state.hyperion.status.pieces.pack_count = 0;
        state.hyperion.status.pieces.corrupt_packs = 0;
        state.hyperion.status.pieces.staged_capture_files = 0;
        state
            .hyperion
            .status
            .pieces
            .estimate
            .additional_bytes_needed = 0;
        assert_eq!(state.hyperion.status.native_label(), "Textures ready");
        assert_eq!(
            state.hyperion.status.pieces.summary(),
            "No geometry captured"
        );
        state.hyperion.status_line = state.hyperion.status.native_summary();
        state.set_toast(ToastTone::Success, state.hyperion.status_line.clone());
        let mut done_frame = Frame::new();
        let done_files = render_tabs(
            &dir.join("play_full_native_ready"),
            &mut state,
            1280,
            800,
            96.0,
            &[Tab::Play],
            Some(&mut done_frame),
        )
        .unwrap();
        let play_hit = done_frame
            .hits
            .iter()
            .find(|h| h.action == ActionId::LaunchGame)
            .expect("Play button must stay present");
        let native_hit = done_frame
            .hits
            .iter()
            .find(|h| h.action == ActionId::PromptNativeRenderBake)
            .expect("Texture status must remain visible below Play");
        assert!(
            native_hit.enabled,
            "The player can opt into learning even with all textures ready"
        );
        assert!(
            native_hit.rect.top > play_hit.rect.bottom,
            "Full Native Prepare must sit directly below Play"
        );
        if let Some(ref dst) = export_dir {
            fs::copy(
                &done_files[0],
                dst.join("preview_play_full_native_ready.png"),
            )
            .unwrap();
        }
        state.open_setup();
        let mut setup_frame = Frame::new();
        let files = render_tabs(
            &dir.join("setup_ready"),
            &mut state,
            960,
            648,
            96.0,
            &[Tab::Play],
            Some(&mut setup_frame),
        )
        .unwrap();
        assert!(setup_frame.enabled(ActionId::PromptNativeRenderBake));
        if let Some(ref dst) = export_dir {
            fs::copy(&files[0], dst.join("setup_ready.png")).unwrap();
        }
        state.setup = Default::default();
        for (name, enabled, entries, w, h) in [
            ("narrow", false, 0, 960, 648),
            ("waiting", true, 0, 1280, 800),
            ("installed", true, 23, 1280, 800),
        ] {
            let pieces = &mut state.hyperion.status.pieces;
            pieces.learning_enabled = enabled;
            pieces.pack_count = usize::from(entries > 0);
            pieces.entry_count = entries;
            pieces.existing_bytes = entries * 4096;
            state.hyperion.status_line = state.hyperion.status.native_summary();
            state.set_toast(ToastTone::Info, state.hyperion.status_line.clone());
            let mut frame = Frame::new();
            let files = render_tabs(
                &dir.join(name),
                &mut state,
                w,
                h,
                96.0,
                &[Tab::Play],
                Some(&mut frame),
            )
            .unwrap();
            assert!(frame.enabled(ActionId::LaunchGame));
            assert_eq!(frame.enabled(ActionId::PromptNativeRenderBake), !enabled);
            if let Some(ref dst) = export_dir {
                fs::copy(&files[0], dst.join(format!("play_{name}.png"))).unwrap();
            }
        }
        state.scroll_y[Tab::Shaders.index()] = super::super::render::HYPERION_CARD_SCROLL_Y;
        let mut frame = Frame::new();
        let files = render_tabs(
            &dir.join("learning"),
            &mut state,
            1280,
            800,
            96.0,
            &[Tab::Shaders],
            Some(&mut frame),
        )
        .unwrap();
        assert!(frame.enabled(ActionId::HyperionSetLearning(false)));
        if let Some(ref dst) = export_dir {
            fs::copy(&files[0], dst.join("prepare_learning.png")).unwrap();
        }
        state = native_sample(&dir);

        // 5. Low disk space, opt-in Geometry Pieces mode, and all-already-built prompt variants render cleanly without overlap.
        for variant in [
            NativeBakePrompt {
                available_disk_bytes: Some(12u64 << 30),
                sufficient_space: false,
                ..prompt.clone()
            },
            NativeBakePrompt {
                bake_mode: crate::hyperion::HyperionBakeMode::TexturesAndPieces,
                remaining_archives: 0,
                estimated_bytes: 0,
                ..prompt.clone()
            },
            NativeBakePrompt {
                remaining_archives: 0,
                estimated_bytes: 0,
                ..prompt
            },
        ] {
            let learning = variant.bake_mode.include_pieces();
            state.hyperion.native_bake_prompt = Some(variant);
            let files = render_all_tab_previews(&dir.join("variants"), &mut state, 1280, 800, 96.0)
                .unwrap();
            assert_eq!(files.len(), 1);
            assert!(fs::metadata(&files[0]).unwrap().len() > 8_000);
            if learning && let Some(ref dst) = export_dir {
                fs::copy(&files[0], dst.join("confirm_learning.png")).unwrap();
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
