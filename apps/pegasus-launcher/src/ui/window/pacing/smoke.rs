//! No HWND or application startup. Compare the previous thread-message timer and
//! the production clock using identical in-memory Direct2D frames.
use super::*;
use crate::ui::window::{
    COINIT_APARTMENTTHREADED, CoInitializeEx, D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_PIXEL_FORMAT,
    D2D1_RENDER_TARGET_PROPERTIES, D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE, D2D1CreateFactory,
    DXGI_FORMAT_B8G8R8A8_UNORM, DrawCtx, ID2D1Factory, Motion, Tab, TextStyles,
    create_dwrite_factory, draw_launcher, generator_request, load_embedded_logo_bitmap,
};
use windows::Win32::Graphics::Direct2D::Common::D2D1_ALPHA_MODE_PREMULTIPLIED;
use windows::Win32::Graphics::Direct2D::D2D1_RENDER_TARGET_TYPE_SOFTWARE;
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_WICPixelFormat32bppPBGRA, IWICImagingFactory,
    WICBitmapCacheOnDemand,
};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, CoUninitialize};
use windows::Win32::UI::WindowsAndMessaging::{KillTimer, SetTimer, WM_TIMER};

#[test]
fn cadence_cap_coalescing_stalls_and_stop() {
    let mut clock = FrameClock::new(240);
    let start = Instant::now();
    for (interval, hz) in [(STRIP_MS, 30), (16, 60), (8, 120)] {
        clock.painted(start, interval);
        assert_eq!(
            clock.next,
            Some(start + Duration::from_nanos(1_000_000_000 / hz))
        );
    }
    clock.painted(start, STRIP_MS);
    for _ in 0..500 {
        assert!(clock.request_hover());
    }
    assert_eq!(clock.next, Some(start + clock.period(8)));
    let late = start + Duration::from_millis(80);
    clock.painted(late, 8);
    assert_eq!(clock.next, Some(late + clock.period(8)));
    clock.refresh_hz = 60;
    clock.painted(late, 8);
    assert_eq!(clock.next, Some(late + clock.period(16)));
    clock.painted(late, 0);
    assert_eq!(clock.next, None);
    assert!(!clock.request_hover());
}

#[test]
fn fallback_wait_reaches_deadline() -> Result<()> {
    let mut wait = FrameWait {
        timer: None,
        armed: None,
    };
    let end = Instant::now() + Duration::from_millis(10);
    while Instant::now() < end {
        assert!(dispatch_pending());
        wait.wait(Some(end))?;
    }
    Ok(())
}

#[test]
fn queue_wakes_wait_and_yields_between_batches() -> Result<()> {
    use windows::Win32::Foundation::{LPARAM, WPARAM};
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::WindowsAndMessaging::{PostThreadMessageW, WM_APP};
    // Create a queue on this test thread. No HWND, worker or cross-thread traffic.
    assert!(dispatch_pending());
    let mut wait = FrameWait::new();
    let mut msg = MSG::default();
    unsafe {
        for i in 0..40 {
            PostThreadMessageW(GetCurrentThreadId(), WM_APP, WPARAM(i), LPARAM(0))?;
        }
        wait.wait(Some(Instant::now() + Duration::from_millis(250)))?;
        assert!(dispatch_pending());
        assert!(PeekMessageW(&mut msg, None, WM_APP, WM_APP, PM_REMOVE).as_bool());
        assert_eq!(msg.wParam.0, 32);
        assert!(dispatch_pending());
        assert!(!PeekMessageW(&mut msg, None, WM_APP, WM_APP, PM_REMOVE).as_bool());
    }
    Ok(())
}

struct Legacy(usize);
impl Drop for Legacy {
    fn drop(&mut self) {
        // SAFETY: The timer belongs to this test thread, with no window or callback.
        unsafe {
            let _ = KillTimer(None, self.0);
        }
    }
}

#[test]
#[ignore = "real-clock comparison, run alone with --ignored --nocapture"]
fn paced_tab_smoke() -> Result<()> {
    // SAFETY: COM is initialized on this dedicated test thread and balanced after WIC drops.
    unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()? };
    let result = measure();
    unsafe { CoUninitialize() };
    result
}

fn measure() -> Result<()> {
    assert!(std::env::var_os("PEGASUS_GAME_DIR").is_none_or(|dir| dir.is_empty()));
    let root = std::env::temp_dir().join(format!("wic-{}", std::process::id()));
    assert!(!root.exists());
    let mut state = crate::ui::preview::tests::fixture(root.join("fixture"));
    let generator = generator_request(&state);
    // SAFETY: STA initialized by the caller. One WIC target reused for every frame.
    let (factory, rt, brush) = unsafe {
        let wic: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)?;
        let factory: ID2D1Factory = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)?;
        let bitmap = wic.CreateBitmap(
            1280,
            800,
            &GUID_WICPixelFormat32bppPBGRA,
            WICBitmapCacheOnDemand,
        )?;
        let rt = factory.CreateWicBitmapRenderTarget(
            &bitmap,
            &D2D1_RENDER_TARGET_PROPERTIES {
                r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
                pixelFormat: D2D1_PIXEL_FORMAT {
                    format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                },
                dpiX: 96.0,
                dpiY: 96.0,
                ..Default::default()
            },
        )?;
        rt.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        let brush = rt.CreateSolidColorBrush(&crate::theme::TEXT_PRIMARY, None)?;
        (factory, rt, brush)
    };
    let styles = TextStyles::new(&create_dwrite_factory()?)?;
    let logo = load_embedded_logo_bitmap(&rt);
    let mut hits = Vec::with_capacity(64);
    // Historical SetTimer periods are comparison inputs, not the motion contract.
    for (scene, expected, old_ms) in [("sky", 16, 33), ("tabs", 8, 16), ("strip", STRIP_MS, 100)] {
        for legacy in [true, false] {
            let mut motion = Motion::default();
            let mut clock = FrameClock::new(120);
            let mut wait = FrameWait::new();
            let mut draw = |tab: Option<Tab>, now, animate| -> Result<u32> {
                if let Some(tab) = tab {
                    state.select_tab(tab, None);
                }
                motion.live_frame(&state, now, animate);
                motion.begin(&state, now);
                // SAFETY: No file encoder or HWND, only the reused software bitmap.
                unsafe {
                    rt.BeginDraw();
                    if animate && expected == STRIP_MS {
                        hits.clear();
                        let mut ctx = DrawCtx {
                            factory: &factory,
                            rt: &rt,
                            text: &styles,
                            brush: &brush,
                            logo: logo.as_ref(),
                            motion: &mut motion,
                            hits: &mut hits,
                            state: &state,
                            popup: None,
                        };
                        crate::ui::render::draw_tabs(&mut ctx, &state, 1280.0);
                    } else {
                        draw_launcher(
                            &factory,
                            &rt,
                            &styles,
                            &brush,
                            logo.as_ref(),
                            &state,
                            generator,
                            1280.0,
                            800.0,
                            &mut hits,
                            &mut motion,
                        );
                    }
                    rt.EndDraw(None, None)?;
                }
                Ok(motion.interval_ms())
            };
            for tab in Tab::ALL.into_iter().rev() {
                assert_eq!(draw(Some(tab), Instant::now(), false)?, 0);
            }
            if expected == STRIP_MS {
                assert_eq!(draw(Some(Tab::Health), Instant::now(), false)?, 0);
            }
            let timer = if legacy {
                // Match the pre-change animation periods on the same drawing path.
                let id = unsafe { SetTimer(None, 0, old_ms, None) };
                anyhow::ensure!(id != 0, "SetTimer failed");
                Some(Legacy(id))
            } else {
                None
            };
            let start = Instant::now();
            let end = start + Duration::from_secs(2);
            let mut gaps = Vec::with_capacity(256);
            let mut costs = Vec::with_capacity(256);
            let mut changes = 0;
            let mut last = start;
            loop {
                let now = Instant::now();
                if now >= end {
                    break;
                }
                let switch =
                    expected == 8 && now.duration_since(start).as_millis() >= changes * 100;
                let tab = switch.then(|| {
                    changes += 1;
                    Tab::ALL[changes as usize % Tab::ALL.len()]
                });
                let interval = draw(tab, now, true)?;
                assert_eq!(interval, expected);
                costs.push(now.elapsed().as_secs_f64() * 1000.0);
                if costs.len() > 1 {
                    gaps.push((now - last).as_secs_f64() * 1000.0);
                }
                last = now;
                if let Some(timer) = &timer {
                    let mut msg = MSG::default();
                    while Instant::now() < end {
                        if unsafe { PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE) }.as_bool() {
                            if msg.message == WM_TIMER && msg.wParam.0 == timer.0 {
                                break;
                            }
                            continue;
                        }
                        wait.wait(Some(end))?;
                    }
                } else {
                    clock.painted(now, interval);
                    let due = clock.next.unwrap().min(end);
                    while Instant::now() < due {
                        assert!(dispatch_pending());
                        wait.wait(Some(due))?;
                    }
                }
            }
            anyhow::ensure!(gaps.len() > 10, "too few frames");
            gaps.sort_by(f64::total_cmp);
            costs.sort_by(f64::total_cmp);
            println!(
                "WIC 1280x800 {} {}: {} frames, {} tab changes, {:.2} fps, interval p50/p95/max {:.3}/{:.3}/{:.3} ms, draw p95 {:.3} ms",
                if legacy {
                    "SetTimer"
                } else if wait.timer.is_some() {
                    "high-res"
                } else {
                    "timeout"
                },
                scene,
                costs.len(),
                changes,
                gaps.len() as f64 * 1000.0 / gaps.iter().sum::<f64>(),
                gaps[gaps.len() / 2],
                gaps[gaps.len() * 95 / 100],
                gaps.last().unwrap(),
                costs[costs.len() * 95 / 100]
            );
        }
    }
    Ok(())
}
