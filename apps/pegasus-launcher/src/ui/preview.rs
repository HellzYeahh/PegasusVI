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

        let mut outputs = Vec::with_capacity(Tab::ALL.len());
        let saved_tab = state.active_tab;

        for tab in Tab::ALL {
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
            let _ = draw_launcher(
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

            let file_name = match tab {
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
mod tests {
    use super::*;

    #[test]
    fn offscreen_direct2d_renders_all_six_tabs_without_window() {
        let dir = std::env::temp_dir().join("pegasus_launcher_d2d_preview_unit");
        let _ = fs::remove_dir_all(&dir);
        let rt_dir = dir.join("fake_runtime");
        let out_dir = dir.join("pngs");
        fs::create_dir_all(&rt_dir).unwrap();

        let mut state = LauncherState::load_initial(rt_dir);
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
