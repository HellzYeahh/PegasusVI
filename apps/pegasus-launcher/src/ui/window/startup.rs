//! Prepare the first full frame without exposing an unpainted HWND.
use super::*;
use windows::Win32::Foundation::{COLORREF, HINSTANCE};
use windows::Win32::Graphics::Direct2D::{
    D2D1_COMPATIBLE_RENDER_TARGET_OPTIONS_NONE, D2D1_FACTORY_TYPE_MULTI_THREADED,
    D2D1_RENDER_TARGET_TYPE_HARDWARE, D2D1_RENDER_TARGET_TYPE_SOFTWARE,
};
use windows::Win32::Graphics::Dwm::{
    DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE,
    DwmSetWindowAttribute,
};
use windows::Win32::Graphics::Gdi::{
    DC_BRUSH, FillRect, GetMonitorInfoW, GetStockObject, HBRUSH, MONITOR_DEFAULTTONEAREST,
    MONITORINFO, MonitorFromWindow, SetDCBrushColor, UpdateWindow,
};
use windows::Win32::System::Com::CoUninitialize;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT, CreateWindowExW, DestroyWindow, GetWindowRect, HICON,
    IMAGE_ICON, LR_DEFAULTSIZE, LR_SHARED, LoadImageW, RegisterClassExW, SW_SHOW, SWP_NOACTIVATE,
    SWP_NOZORDER, SetWindowPos, UnregisterClassW, WNDCLASSEXW,
};

pub(super) fn fill_dark(dc: HDC, area: &RECT) {
    // SAFETY: Borrow the paint DC and its stock brush only for this fill.
    unsafe {
        let old = SetDCBrushColor(dc, COLORREF(theme::DWM_CAPTION_COLORREF));
        FillRect(dc, area, HBRUSH(GetStockObject(DC_BRUSH).0));
        SetDCBrushColor(dc, old);
    }
}

pub(super) fn work_area(hwnd: HWND) -> Option<RECT> {
    let mut monitor = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    unsafe {
        GetMonitorInfoW(
            MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST),
            &mut monitor,
        )
        .as_bool()
        .then_some(monitor.rcWork)
    }
}

fn place(hwnd: HWND) -> Result<()> {
    // Keep Windows' chosen monitor and cascade position, fitting the usable work area.
    unsafe {
        let dpi = GetDpiForWindow(hwnd).max(96);
        let scale = dpi as f32 / 96.0;
        let mut bounds = RECT {
            right: (theme::DEFAULT_WIDTH * scale).round() as i32,
            bottom: (theme::DEFAULT_HEIGHT * scale).round() as i32,
            ..Default::default()
        };
        AdjustWindowRectExForDpi(
            &mut bounds,
            WS_OVERLAPPEDWINDOW,
            false,
            WINDOW_EX_STYLE(0),
            dpi,
        )?;
        let mut pos = RECT::default();
        GetWindowRect(hwnd, &mut pos)?;
        let mut width = bounds.right - bounds.left;
        let mut height = bounds.bottom - bounds.top;
        if let Some(work) = work_area(hwnd) {
            width = width.min(work.right - work.left);
            height = height.min(work.bottom - work.top);
            pos.left = pos.left.clamp(work.left, work.right - width);
            pos.top = pos.top.clamp(work.top, work.bottom - height);
        }
        SetWindowPos(
            hwnd,
            None,
            pos.left,
            pos.top,
            width,
            height,
            SWP_NOACTIVATE | SWP_NOZORDER,
        )?;
    }
    Ok(())
}

// Initialize the graphics driver off the UI thread. No HWND, device context, or
// window state is accessed here. Only the multithreaded factory crosses threads.
fn warm_factory() -> Result<ID2D1Factory> {
    unsafe {
        let factory: ID2D1Factory = D2D1CreateFactory(D2D1_FACTORY_TYPE_MULTI_THREADED, None)?;
        factory.CreateDCRenderTarget(&D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_HARDWARE,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_IGNORE,
            },
            ..Default::default()
        })?;
        Ok(factory)
    }
}

impl WindowApp {
    fn prepare_frame(&mut self) -> Result<()> {
        self.install_target(self.d2d.clone(), D2D1_RENDER_TARGET_TYPE_SOFTWARE)?;
        // A hidden HWND can discard a present as occluded. A compatible bitmap runs the
        // real layout and renderer without presenting or waiting on a second vblank.
        let rt = self.rt.as_ref().context("Missing startup target")?;
        let frame = unsafe {
            let frame = rt.CreateCompatibleRenderTarget(
                None,
                None,
                None,
                D2D1_COMPATIBLE_RENDER_TARGET_OPTIONS_NONE,
            )?;
            frame.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
            frame
        };
        self.try_render(RECT::default(), Some(&frame))?;
        self.first_frame = Some(unsafe { frame.GetBitmap()? });
        Ok(())
    }

    pub(super) fn use_normal_target(&mut self, factory: Option<ID2D1Factory>) {
        if let Some(factory) = factory
            && self
                .install_target(factory, D2D1_RENDER_TARGET_TYPE_HARDWARE)
                .is_ok()
        {
            return;
        }
        // Let Direct2D choose its usual fallback on systems without acceleration.
        let _ = self.install_target(self.d2d.clone(), D2D1_RENDER_TARGET_TYPE_DEFAULT);
    }

    fn after_reveal(&mut self) {
        self.starting = false;
        if self.state.closing {
            return;
        }
        let hwnd = self.hwnd.0 as usize;
        let tx = self.tx.clone();
        if std::thread::Builder::new()
            .name("launcher-graphics".into())
            .spawn(move || {
                let factory = warm_factory().ok();
                preparation::notify(hwnd, &tx, WorkerEvent::GraphicsReady(factory));
            })
            .is_err()
        {
            self.use_normal_target(None);
            self.invalidate();
        }
        if let Some(adapter) = self.state.hardware.pending_rebar {
            let hardware = self.state.hardware.clone();
            let tx = self.tx.clone();
            if std::thread::Builder::new()
                .name("launcher-rebar".into())
                .spawn(move || {
                    let value = hardware.probe_rebar();
                    preparation::notify(hwnd, &tx, WorkerEvent::RebarReady(adapter, value));
                })
                .is_err()
            {
                self.state.finish_rebar(None);
            }
        }
    }
}

struct Window {
    class: PCWSTR,
    instance: HINSTANCE,
    hwnd: HWND,
    app: Option<Box<WindowData>>,
}

impl Drop for Window {
    fn drop(&mut self) {
        // Normal destruction clears USERDATA in WM_NCDESTROY. On setup or pump failure
        // detach before destroying the window, while the boxed application is still alive.
        unsafe {
            if !self.hwnd.is_invalid()
                && self.app.as_ref().is_none_or(|app| {
                    GetWindowLongPtrW(self.hwnd, GWLP_USERDATA)
                        == (&**app as *const WindowData) as isize
                })
            {
                SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                let _ = DestroyWindow(self.hwnd);
            }
            let _ = UnregisterClassW(self.class, Some(self.instance));
        }
    }
}

fn with_window(
    class: PCWSTR,
    state: LauncherState,
    ready: impl FnOnce(HWND, &WindowData) -> Result<()>,
) -> Result<()> {
    // SAFETY: Create, attach, paint and destroy on this same STA thread.
    unsafe {
        let instance = HINSTANCE(GetModuleHandleW(None)?.0);
        let icon = LoadImageW(
            Some(instance),
            PCWSTR(std::ptr::dangling::<u16>()),
            IMAGE_ICON,
            0,
            0,
            LR_DEFAULTSIZE | LR_SHARED,
        )
        .map(|h| HICON(h.0))
        .unwrap_or_default();
        let wc = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wnd_proc),
            hInstance: instance,
            hIcon: icon,
            hIconSm: icon,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            lpszClassName: class,
            ..Default::default()
        };
        anyhow::ensure!(RegisterClassExW(&wc) != 0, "RegisterClassExW failed");
        let mut window = Window {
            class,
            instance,
            hwnd: HWND::default(),
            app: None,
        };
        let title =
            runtime::str_to_wide_null(&format!("PegasusVI Launcher v{}", pegasus_core::VERSION));
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            class,
            PCWSTR(title.as_ptr()),
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            theme::DEFAULT_WIDTH as i32,
            theme::DEFAULT_HEIGHT as i32,
            None,
            None,
            Some(instance),
            None,
        )?;
        window.hwnd = hwnd;
        for (attr, value) in [
            (DWMWA_USE_IMMERSIVE_DARK_MODE, 1u32),
            (DWMWA_CAPTION_COLOR, theme::DWM_CAPTION_COLORREF),
            (DWMWA_BORDER_COLOR, theme::DWM_BORDER_COLORREF),
            (DWMWA_TEXT_COLOR, theme::DWM_TEXT_COLORREF),
        ] {
            let _ = DwmSetWindowAttribute(
                hwnd,
                attr,
                (&raw const value).cast(),
                size_of::<u32>() as u32,
            );
        }
        place(hwnd)?;
        let mut app = WindowApp::new(hwnd, state)?;
        if app.prepare_frame().is_err() {
            // The visible WM_PAINT gets a fresh target and the normal bounded retry.
            app.discard_target();
        }
        let boxed = Box::new(WindowData {
            app: RefCell::new(app),
            presented: Cell::new(false),
            size: Cell::new(None),
            dpi: Cell::new(None),
            repaint: Cell::new(false),
            workers: Cell::new(false),
        });
        let data: &WindowData = window.app.insert(boxed);
        let address = data as *const WindowData as isize;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, address);
        if GetWindowLongPtrW(hwnd, GWLP_USERDATA) != address {
            window.app = None;
            anyhow::bail!("Cannot attach launcher window");
        }
        ready(hwnd, data)
    }
}

pub(super) fn run(runtime_root: PathBuf) -> Result<()> {
    unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()? };
    let result = with_window(
        WINDOW_CLASS_NAME,
        LauncherState::load_for_window(runtime_root),
        |hwnd, data| {
            // No RefCell borrow across calls that can synchronously dispatch messages.
            unsafe {
                let _ = InvalidateRect(Some(hwnd), None, true);
                let _ = ShowWindow(hwnd, SW_SHOW);
                if GetWindowLongPtrW(hwnd, GWLP_USERDATA) != data as *const _ as isize {
                    return Ok(());
                }
                if data.app.borrow().first_frame.is_some() {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
                let _ = UpdateWindow(hwnd);
            }
            if unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } == data as *const _ as isize {
                data.app.borrow_mut().after_reveal();
                data.flush_deferred();
            }
            pacing::pump(&data.app)
        },
    );
    unsafe { CoUninitialize() };
    result
}

#[cfg(test)]
#[test]
#[ignore = "real hidden HWND and Direct2D, run alone with --ignored --nocapture"]
fn hidden_first_frames() -> Result<()> {
    use crate::first_run::SetupStatus;
    use windows::Win32::UI::WindowsAndMessaging::IsWindow;

    assert!(std::env::var_os("PEGASUS_GAME_DIR").is_none_or(|dir| dir.is_empty()));
    assert_eq!(
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from),
        Some(std::env::temp_dir())
    );
    let root = std::env::temp_dir().join(format!("hidden-launcher-{}", std::process::id()));
    assert!(!root.exists());
    unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()? };
    for setup in [SetupStatus::New, SetupStatus::Existing] {
        let start = Instant::now();
        let mut state = LauncherState::load_for_window(root.join("fixture"));
        let loaded = start.elapsed();
        assert_eq!(state.config.setup, SetupStatus::New);
        state.config.setup = setup;
        let mut handle = HWND::default();
        with_window(w!("PegasusHiddenStartupTest"), state, |hwnd, data| {
            let prepared = start.elapsed();
            handle = hwnd;
            assert!(!unsafe { IsWindowVisible(hwnd) }.as_bool());
            let mut rc = RECT::default();
            unsafe { GetClientRect(hwnd, &mut rc)? };
            let mut app = data.app.borrow_mut();
            let frame = app.first_frame.as_ref().context("first frame missing")?;
            let size = unsafe { frame.GetPixelSize() };
            assert_eq!(
                (size.width as i32, size.height as i32),
                (rc.right, rc.bottom)
            );
            assert_eq!(app.dpi, unsafe { GetDpiForWindow(hwnd) }.max(96) as f32);
            assert_eq!(app.state.setup.visible(), setup == SetupStatus::New);
            if setup == SetupStatus::New {
                assert!(
                    app.hits
                        .iter()
                        .any(|h| h.enabled && matches!(h.action, ActionId::Setup(_)))
                );
            } else {
                assert!(app.state.play_home());
                assert!(
                    app.hits
                        .iter()
                        .any(|h| h.enabled && h.action == ActionId::SelectTab(Tab::Play))
                );
            }
            app.on_resize(size.width, size.height);
            assert!(app.first_frame.is_some());
            assert!(!data.paint_or_preserve(rc)); // No previous presentation to keep.
            drop(app);
            data.flush_deferred();
            let submit = Instant::now();
            assert!(data.paint_or_preserve(rc));
            let submitted = submit.elapsed();
            let mut app = data.app.borrow_mut();
            assert!(app.first_frame.is_none() && !app.hits.is_empty());
            assert_eq!(app.clock.interval, 0);
            assert!(!unsafe { IsWindowVisible(hwnd) }.as_bool());
            eprintln!(
                "{setup:?} {}x{} state={loaded:.2?} hidden ready (incl state)={prepared:.2?} submit={submitted:.2?}",
                size.width, size.height
            );
            app.starting = false;
            let count = app.hits.len();
            app.motion.hover = Some(0);
            app.motion.down = Some(0);
            app.pressed = Some(app.hits[0].action.clone());
            let old = app.rt.clone();
            let factory = std::thread::spawn(warm_factory).join().unwrap()?;
            app.tx
                .send(WorkerEvent::GraphicsReady(Some(factory.clone())))
                .unwrap();
            // Simulate nested dispatch inside the file chooser's mutable borrow.
            assert!(data.paint_or_preserve(rc));
            unsafe { wnd_proc(hwnd, WM_APP_WORKER, WPARAM(0), LPARAM(0)) };
            assert!(data.workers.get() && data.repaint.get());
            drop(app);
            let then = Instant::now();
            data.flush_deferred();
            eprintln!("Hardware target switch {:.2?}", then.elapsed());
            assert!(!data.workers.get() && !data.repaint.get());
            let mut app = data.app.borrow_mut();
            assert_eq!(app.d2d, factory, "hardware-only target creation failed");
            let required = D2D1_RENDER_TARGET_PROPERTIES {
                r#type: D2D1_RENDER_TARGET_TYPE_HARDWARE,
                ..Default::default()
            };
            assert!(unsafe { app.rt.as_ref().unwrap().IsSupported(&required) }.as_bool());
            assert_ne!(app.rt, old);
            assert_eq!(app.hits.len(), count);
            assert_eq!(app.motion.hover, Some(0));
            assert_eq!(app.motion.down, Some(0));
            assert_eq!(app.pressed.as_ref(), Some(&app.hits[0].action));
            assert!(app.render(rc));
            // The native chooser may pump several size and DPI messages before returning.
            for (dpi, w) in [(120, 1000), (144, 1100)] {
                unsafe {
                    wnd_proc(hwnd, WM_DPICHANGED, WPARAM(dpi), LPARAM(0));
                    wnd_proc(hwnd, WM_SIZE, WPARAM(0), LPARAM((700 << 16) | w));
                }
            }
            assert!(data.paint_or_preserve(rc));
            assert_eq!(data.size.get(), Some((1100, 700)));
            assert!(app.rt.is_some());
            drop(app);
            data.flush_deferred();
            assert_eq!(data.app.borrow().dpi, 144.0);
            assert!(data.dpi.get().is_none() && data.size.get().is_none());
            assert!(!data.repaint.get());
            assert!(!unsafe { IsWindowVisible(hwnd) }.as_bool());
            Ok(())
        })?;
        assert!(!unsafe { IsWindow(Some(handle)) }.as_bool());
        assert!(!root.exists());
    }
    unsafe { CoUninitialize() };
    Ok(())
}
