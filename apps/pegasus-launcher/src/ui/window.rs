//! Pure Win32 + Direct2D interactive window host with DWM dark Obsidian frame, PerMonitorV2 DPI
//! scaling, responsive layout, keyboard/mouse navigation, and non-blocking worker threads.

mod pacing;
mod preparation;
mod startup;
mod welcome;

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use pegasus_hyperion::PgtxCodec;
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, LUID, RECT, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_SIZE_U, D2D1_ALPHA_MODE_IGNORE, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR, D2D1_FACTORY_TYPE_SINGLE_THREADED,
    D2D1_FEATURE_LEVEL_DEFAULT, D2D1_HWND_RENDER_TARGET_PROPERTIES,
    D2D1_PRESENT_OPTIONS_RETAIN_CONTENTS, D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE,
    D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1_RENDER_TARGET_USAGE_NONE,
    D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE, D2D1_WINDOW_STATE_OCCLUDED, D2D1CreateFactory, ID2D1Bitmap,
    ID2D1Factory, ID2D1HwndRenderTarget, ID2D1RenderTarget, ID2D1SolidColorBrush,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{BeginPaint, EndPaint, HDC, InvalidateRect, PAINTSTRUCT};
use windows::Win32::System::Com::{COINIT_APARTMENTTHREADED, CoInitializeEx};
use windows::Win32::UI::HiDpi::{AdjustWindowRectExForDpi, GetDpiForWindow};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent, VK_1, VK_2, VK_3, VK_4, VK_5, VK_6, VK_7, VK_DOWN,
    VK_END, VK_ESCAPE, VK_HOME, VK_NEXT, VK_PRIOR, VK_RETURN, VK_SPACE, VK_TAB, VK_UP,
};
use windows::Win32::UI::WindowsAndMessaging::{
    DefWindowProcW, FindWindowW, GWLP_USERDATA, GetClientRect, GetForegroundWindow,
    GetWindowLongPtrW, IDC_ARROW, IDC_HAND, IsIconic, IsWindowVisible, LoadCursorW, MINMAXINFO,
    PostMessageW, PostQuitMessage, SPI_GETCLIENTAREAANIMATION, SW_RESTORE, SetCursor,
    SetForegroundWindow, SetWindowLongPtrW, ShowWindow, SystemParametersInfoW, WINDOW_EX_STYLE,
    WM_ACTIVATE, WM_ACTIVATEAPP, WM_APP, WM_CANCELMODE, WM_CLOSE, WM_DESTROY, WM_DISPLAYCHANGE,
    WM_DPICHANGED, WM_ERASEBKGND, WM_EXITSIZEMOVE, WM_GETMINMAXINFO, WM_KEYDOWN, WM_LBUTTONDOWN,
    WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_NCDESTROY, WM_PAINT, WM_SETCURSOR,
    WM_SETTINGCHANGE, WM_SHOWWINDOW, WM_SIZE, WS_OVERLAPPEDWINDOW,
};
use windows_core::{Interface, PCWSTR, w};

use crate::crash_doctor::{self, DoctorAction};
use crate::diagnostics;
use crate::hardware::{GpuVendor, HardwareProfile};
use crate::health::{self, HealthAction};
use crate::hyperion::{
    self, BakeControl, BakeEventKind, BakeProgressFrame, BakeSessionHandle, DiskSpaceEstimate,
    HyperionPackStatus, PackBadge,
};
use crate::runtime::{self, format_bytes, settings_ini_path};
use crate::saves_mods;
use crate::settings_io::{self, FrameGenPreset, Provider, QuickEdit};
use crate::shaders::prepare::{Control, Outcome, Progress};
use crate::shaders::{self, PrewarmProgress, ShaderCacheStats};
use crate::theme;
use crate::ui::motion::{Motion, STRIP_MS};
use crate::ui::render::{draw_launcher, fg_rates, generator_request, stored_xess_fg};
use crate::ui::widgets::{DrawCtx, TextStyles, create_dwrite_factory, load_embedded_logo_bitmap};
use crate::ui::{ActionId, HitBox, LauncherState, Tab, ToastTone};
use crate::updater::dlss_packs::Pack;
use crate::updater::{self, DownloadApplyResult, ReleaseInfo, RollbackSnapshot};

pub const WINDOW_CLASS_NAME: PCWSTR = w!("PegasusVILauncherWndClass_v2");
const WM_APP_WORKER: u32 = WM_APP + 1;
const WM_MOUSELEAVE: u32 = 0x02A3;

/// Non-blocking messages sent from background worker threads back to the UI HWND.
enum WorkerEvent {
    GraphicsReady(Option<ID2D1Factory>),
    RebarReady(LUID, Option<bool>),
    Preparing(Progress),
    Prepared(Outcome),
    GameExited,
    WorkerFailed,
    PrewarmProgress(PrewarmProgress),
    PrewarmDone(Result<PrewarmProgress, String>),
    ShaderStatsReady(ShaderCacheStats),
    HyperionProgress(BakeProgressFrame),
    HyperionBakeDone {
        exit_code: Option<i32>,
        status: Box<HyperionPackStatus>,
        error: Option<String>,
    },
    HyperionVerifyDone {
        frame: Option<BakeProgressFrame>,
        status: Box<HyperionPackStatus>,
        error: Option<String>,
    },
    HyperionClearDone {
        result: Result<(usize, u64), String>,
        status: Box<HyperionPackStatus>,
    },
    HyperionStatusReady(Box<HyperionPackStatus>),
    LearningDone(bool, Result<(), String>),
    GeometryReady(Box<hyperion::HyperionPiecesStatus>, PgtxCodec),
    DirectStorageProgress {
        status: String,
        progress: f32,
    },
    DirectStorageDone {
        result: Result<DownloadApplyResult, String>,
        status: Box<HyperionPackStatus>,
        health: Box<health::HealthReport>,
    },
    HealthRescanDone {
        hw: Box<HardwareProfile>,
        health: Box<health::HealthReport>,
    },
    SaveBackupDone(Result<Option<(PathBuf, usize)>, String>),
    Setup(welcome::Event),
    UpdateCheckDone(Result<Vec<ReleaseInfo>, String>),
    UpdateProgress {
        status: String,
        progress: f32,
    },
    UpdateApplyDone {
        kind: &'static str,
        result: Result<DownloadApplyResult, String>,
    },
    SnapshotCreated(Result<RollbackSnapshot, String>),
    SnapshotRestored(Result<(String, usize), String>),
}

struct WindowApp {
    hwnd: HWND,
    dpi: f32,
    d2d: ID2D1Factory,
    styles: TextStyles,
    rt: Option<ID2D1HwndRenderTarget>,
    brush: Option<ID2D1SolidColorBrush>,
    logo: Option<ID2D1Bitmap>,
    first_frame: Option<ID2D1Bitmap>,
    starting: bool,

    state: LauncherState,
    // Resolve numeric aliases when settings change, never during WM_PAINT.
    generator_request: Provider,
    hits: Vec<HitBox>,
    strip_hits: Vec<HitBox>,
    retrying_paint: bool,
    motion: Motion,
    clock: pacing::FrameClock,
    animations_enabled: bool,
    pointer: Option<(i32, i32)>,

    tx: mpsc::Sender<WorkerEvent>,
    rx: mpsc::Receiver<WorkerEvent>,
    prewarm_cancel: Arc<AtomicBool>,
    prepare_tx: Option<mpsc::Sender<Control>>,
    prepare_inputs: Option<preparation::Inputs>,
    hyperion_ctrl_tx: Option<mpsc::Sender<BakeControl>>,
    ds_cancel: Arc<AtomicBool>,
    pressed: Option<ActionId>,
    update_cancel: Arc<AtomicBool>,
}

fn fg_rate_warning(
    generator: Provider,
    vendor: GpuVendor,
    files: health::XessFiles,
    rate: FrameGenPreset,
) -> Option<&'static str> {
    if fg_rates(generator, vendor, files).contains(&rate) {
        None
    } else if !files.fg_files() {
        Some(files.fg_hint())
    } else {
        Some("Select an offered XeSS FG rate. The runtime sets the final limit.")
    }
}

fn bake_prompt_key(vk: u16, repeat: bool, hits: &[HitBox]) -> Option<ActionId> {
    if repeat {
        return None;
    }
    if vk == VK_ESCAPE.0 {
        return Some(ActionId::CancelNativeRenderBake);
    }
    (vk == VK_RETURN.0
        && hits
            .iter()
            .any(|h| h.enabled && h.action == ActionId::ConfirmNativeRenderBake))
    .then_some(ActionId::ConfirmNativeRenderBake)
}

fn clear_input(hits: &mut Vec<HitBox>, pressed: &mut Option<ActionId>, motion: &mut Motion) {
    hits.clear();
    reset_press(pressed, motion);
}

fn reset_press(pressed: &mut Option<ActionId>, motion: &mut Motion) {
    *pressed = None;
    motion.hover = None;
    motion.down = None;
}

// draw_tabs publishes the fixed header first. More clicks can arrive before WM_PAINT.
fn clear_page_input(hits: &mut Vec<HitBox>, pressed: &mut Option<ActionId>, motion: &mut Motion) {
    let count = Tab::ALL.len();
    let valid = hits.get(..count).is_some_and(|nav| {
        nav.iter().zip(Tab::ALL).all(|(hit, tab)| {
            hit.enabled
                && hit.action == ActionId::SelectTab(tab)
                && hit.rect.top == theme::TOPBAR_H
                && hit.rect.bottom == super::render::HEADER_H
                && hit.rect.left < hit.rect.right
        })
    });
    hits.truncate(if valid { count } else { 0 });
    reset_press(pressed, motion);
}

// A release must match both the slot and the action that received the press.
fn button_action(
    hits: &[HitBox],
    pressed: &mut Option<ActionId>,
    motion: &mut Motion,
    down: bool,
) -> Option<ActionId> {
    let slot = motion.hover;
    let hit = slot
        .and_then(|i| hits.get(i))
        .filter(|h| h.enabled)
        .map(|h| h.action.clone());
    if down {
        *pressed = hit;
        motion.down = slot;
        return None;
    }
    let previous = pressed.take();
    if motion.down.take() != slot || previous != hit {
        return None;
    }
    hit
}

fn client_animations_enabled() -> bool {
    let mut enabled = windows_core::BOOL(1);
    // SAFETY: SPI_GETCLIENTAREAANIMATION writes a single BOOL. Keep the
    // default if the system doesn't implement the setting.
    unsafe {
        SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            Some((&raw mut enabled).cast()),
            Default::default(),
        )
        .is_err()
            || enabled.as_bool()
    }
}

impl WindowApp {
    fn new(hwnd: HWND, mut state: LauncherState) -> Result<Self> {
        let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96) as f32;
        let d2d: ID2D1Factory =
            unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }
                .context("D2D1CreateFactory")?;
        let dwrite = create_dwrite_factory()?;
        let styles = TextStyles::new(&dwrite)?;
        let (tx, rx) = mpsc::channel();
        state.refresh_display_title();
        if state.config.setup == crate::first_run::SetupStatus::New {
            state.open_setup();
        }
        let mut motion = Motion::default();
        motion.begin(&state, Instant::now());

        Ok(Self {
            hwnd,
            dpi,
            d2d,
            styles,
            rt: None,
            brush: None,
            logo: None,
            first_frame: None,
            starting: true,
            generator_request: generator_request(&state),
            state,
            hits: Vec::with_capacity(64),
            strip_hits: Vec::with_capacity(Tab::ALL.len()),
            retrying_paint: false,
            motion,
            clock: pacing::FrameClock::new(pacing::refresh_rate(hwnd)),
            animations_enabled: client_animations_enabled(),
            pointer: None,
            tx,
            rx,
            prewarm_cancel: Arc::new(AtomicBool::new(false)),
            prepare_tx: None,
            prepare_inputs: None,
            hyperion_ctrl_tx: None,
            ds_cancel: Arc::new(AtomicBool::new(false)),
            pressed: None,
            update_cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    fn ensure_target(&mut self) -> Result<()> {
        if self.rt.is_some() {
            return Ok(());
        }
        self.install_target(self.d2d.clone(), D2D1_RENDER_TARGET_TYPE_DEFAULT)
    }

    fn install_target(
        &mut self,
        factory: ID2D1Factory,
        kind: D2D1_RENDER_TARGET_TYPE,
    ) -> Result<()> {
        let mut rc = RECT::default();
        unsafe { GetClientRect(self.hwnd, &mut rc)? };
        let w = (rc.right - rc.left).max(1) as u32;
        let h = (rc.bottom - rc.top).max(1) as u32;

        let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: kind,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_IGNORE,
            },
            dpiX: self.dpi,
            dpiY: self.dpi,
            usage: D2D1_RENDER_TARGET_USAGE_NONE,
            minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
        };
        let hwnd_props = D2D1_HWND_RENDER_TARGET_PROPERTIES {
            hwnd: self.hwnd,
            pixelSize: D2D_SIZE_U {
                width: w,
                height: h,
            },
            presentOptions: D2D1_PRESENT_OPTIONS_RETAIN_CONTENTS,
        };
        // SAFETY: Valid `self.hwnd` and D2D factory.
        unsafe {
            let target = factory.CreateHwndRenderTarget(&rt_props, &hwnd_props)?;
            target.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
            let base: ID2D1RenderTarget = target.cast()?;
            let brush = base.CreateSolidColorBrush(&theme::TEXT_PRIMARY, None)?;
            let logo = load_embedded_logo_bitmap(&base);
            // Swap only after all required resources exist. Hit slots, in-flight presses
            // and motion stay valid. Only geometry belongs to the previous factory.
            self.first_frame = None;
            self.motion.skyline = None;
            self.d2d = factory;
            self.rt = Some(target);
            self.brush = Some(brush);
            self.logo = logo;
        }
        Ok(())
    }

    fn discard_target(&mut self) {
        self.stop_animation();
        clear_input(&mut self.hits, &mut self.pressed, &mut self.motion);
        self.motion.skyline = None;
        self.first_frame = None;
        self.logo = None;
        self.brush = None;
        self.rt = None;
    }

    fn invalidate(&self) {
        // SAFETY: Standard Win32 client invalidation.
        unsafe {
            let _ = InvalidateRect(Some(self.hwnd), None, false);
        }
    }

    fn can_animate(&self) -> bool {
        // SAFETY: Read-only queries on this window's UI thread.
        self.animations_enabled
            && !self.state.closing
            && unsafe {
                GetForegroundWindow() == self.hwnd
                    && IsWindowVisible(self.hwnd).as_bool()
                    && !IsIconic(self.hwnd).as_bool()
            }
    }

    fn stop_animation(&mut self) {
        self.motion.pause();
        self.clock.stop();
    }

    fn request_frame(&mut self) -> bool {
        // SAFETY: Query the previous presentation before requesting another.
        let covered = self.rt.as_ref().is_some_and(|rt| unsafe {
            rt.CheckWindowState().contains(D2D1_WINDOW_STATE_OCCLUDED)
        });
        if covered || !self.can_animate() {
            self.stop_animation();
            return false;
        }
        if self.clock.interval == STRIP_MS {
            // SAFETY: Only the retained navigation band needs another glow sample.
            let width = self
                .rt
                .as_ref()
                .map_or(0, |rt| unsafe { rt.GetPixelSize().width });
            let strip = self.strip_rect(width as i32);
            unsafe {
                let _ = InvalidateRect(Some(self.hwnd), Some(&strip), false);
            }
        } else {
            self.invalidate();
        }
        true
    }

    fn strip_rect(&self, width: i32) -> RECT {
        let scale = self.dpi / 96.0;
        RECT {
            left: 0,
            right: width,
            top: (theme::TOPBAR_H * scale).floor() as i32,
            bottom: (super::render::HEADER_H * scale).ceil() as i32,
        }
    }

    fn render(&mut self, dirty: RECT) -> bool {
        let start = Instant::now();
        if self.try_render(dirty, None).is_err() {
            self.discard_target();
            // Retry once from a fresh target. A persistent failure must not spin WM_PAINT.
            if !self.retrying_paint {
                self.retrying_paint = true;
                self.invalidate();
            }
            return false;
        }
        self.retrying_paint = false;
        self.clock.painted(start, self.motion.interval_ms());
        self.update_hover();
        true
    }

    fn try_render(&mut self, dirty: RECT, offscreen: Option<&ID2D1RenderTarget>) -> Result<()> {
        self.ensure_target()?;
        let rt_hwnd = self.rt.as_ref().context("Missing render target")?;
        let brush = self.brush.as_ref().context("Missing D2D brush")?;
        let rt_base = offscreen.unwrap_or(rt_hwnd);

        let size = unsafe { rt_base.GetSize() };
        let w = size.width.max(640.0);
        let h = size.height.max(480.0);

        let now = Instant::now();
        // A scheduled frame already passed the foreground/visibility gate.
        let animate = self.clock.interval != 0 || self.can_animate();
        self.motion.live_frame(&self.state, now, animate);
        if let Some(frame) = self.first_frame.take() {
            // Same pixel size, DPI and resource domain as the window. Present exactly once.
            unsafe {
                rt_base.BeginDraw();
                rt_base.DrawBitmap(
                    &frame,
                    None,
                    1.0,
                    D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR,
                    None,
                );
                rt_base.EndDraw(None, None)?;
            }
            return Ok(());
        }
        let strip = self.strip_rect(dirty.right);
        let strip_only = self.clock.interval == STRIP_MS
            && dirty.top == strip.top
            && dirty.bottom == strip.bottom
            && !self.hits.is_empty()
            && !self.state.has_modal()
            && self.state.picker.is_none();
        // Only a successful full presentation can publish hits or enable strip-only paints.
        self.strip_hits.clear();
        unsafe { rt_base.BeginDraw() };
        // Repaint in this same frame if a resize or data refresh shortened a scrolled page.
        for _ in 0..2 {
            self.motion.begin(&self.state, now);
            if strip_only {
                // The retained target keeps all other pixels. Do not rebuild
                // settings, menu geometry, or the live pointer hit list.
                let mut ctx = DrawCtx {
                    factory: &self.d2d,
                    rt: rt_base,
                    text: &self.styles,
                    brush,
                    logo: self.logo.as_ref(),
                    motion: &mut self.motion,
                    state: &self.state,
                    hits: &mut self.strip_hits,
                    popup: None,
                };
                super::render::draw_tabs(&mut ctx, &self.state, w);
                break;
            }
            let max_scroll = draw_launcher(
                &self.d2d,
                rt_base,
                &self.styles,
                brush,
                self.logo.as_ref(),
                &self.state,
                self.generator_request,
                w,
                h,
                &mut self.hits,
                &mut self.motion,
            );
            if self.state.has_modal() {
                break;
            }
            let idx = self.state.active_tab.index();
            self.state.max_scroll_y[idx] = max_scroll;
            if self.state.scroll_y[idx] <= max_scroll {
                break;
            }
            self.state.scroll_y[idx] = max_scroll;
        }

        unsafe { rt_base.EndDraw(None, None)? };
        Ok(())
    }

    fn on_resize(&mut self, phys_w: u32, phys_h: u32) {
        if let Some(frame) = &self.first_frame {
            let size = unsafe { frame.GetPixelSize() };
            if (size.width, size.height) == (phys_w, phys_h) {
                return;
            }
            self.first_frame = None;
        }
        self.dismiss_picker();
        clear_input(&mut self.hits, &mut self.pressed, &mut self.motion);
        if phys_w == 0 || phys_h == 0 {
            self.stop_animation();
            return;
        }
        if let Some(rt) = &self.rt {
            let sz = D2D_SIZE_U {
                width: phys_w,
                height: phys_h,
            };
            if unsafe { rt.Resize(&sz) }.is_err() {
                self.discard_target();
            }
        }
        self.invalidate();
    }

    fn update_hover(&mut self) {
        let next = self
            .pointer
            .and_then(|point| HitBox::pick(&self.hits, point, self.dpi));
        if next != self.motion.hover {
            self.motion.hover = next;
            if !self.clock.request_hover() {
                self.invalidate();
            }
        }
    }

    fn on_mouse_move(&mut self, x_px: i32, y_px: i32) {
        if self.pointer.is_none() {
            let mut track = TRACKMOUSEEVENT {
                cbSize: size_of::<TRACKMOUSEEVENT>() as u32,
                dwFlags: TME_LEAVE,
                hwndTrack: self.hwnd,
                ..Default::default()
            };
            // SAFETY: track is initialized for this window and copied by USER32.
            unsafe {
                let _ = TrackMouseEvent(&mut track);
            }
        }
        self.pointer = Some((x_px, y_px));
        self.update_hover();
    }

    fn cancel_pointer(&mut self) {
        self.pointer = None;
        self.pressed = None;
        self.motion.down = None;
        self.update_hover();
    }

    fn dismiss_picker(&mut self) {
        if self.state.picker.take().is_some() {
            self.hits.clear();
            self.cancel_pointer();
            self.invalidate();
        }
    }

    // Only popup entries are enabled while a picker is open.
    fn picker_key(&mut self, vk: u16) -> bool {
        let Some((_, focus)) = self.state.picker.as_mut() else {
            return false;
        };
        let mut items = self.hits.iter().filter(|h| h.enabled);
        let count = items.clone().count();
        if vk == VK_ESCAPE.0 {
            self.dismiss_picker();
        } else if vk == VK_RETURN.0 || vk == VK_SPACE.0 {
            if let Some(hit) = items.nth(*focus) {
                self.handle_action(hit.action.clone());
            }
        } else if count > 0 && (vk == VK_UP.0 || vk == VK_DOWN.0) {
            *focus = (*focus + if vk == VK_UP.0 { count - 1 } else { 1 }) % count;
            self.invalidate();
        } else if count > 0 && (vk == VK_HOME.0 || vk == VK_END.0) {
            *focus = if vk == VK_HOME.0 { 0 } else { count - 1 };
            self.invalidate();
        } else if vk == VK_TAB.0
            || (VK_1.0..=VK_7.0).contains(&vk)
            || vk == VK_NEXT.0
            || vk == VK_PRIOR.0
        {
            self.dismiss_picker();
            return false;
        }
        true
    }

    fn page_changed(&mut self) {
        if self.state.has_modal() || self.state.picker.is_some() || self.state.closing {
            clear_input(&mut self.hits, &mut self.pressed, &mut self.motion);
        } else {
            clear_page_input(&mut self.hits, &mut self.pressed, &mut self.motion);
        }
        self.invalidate();
    }

    fn scroll(&mut self, delta: f32) {
        self.dismiss_picker();
        let before = self.state.current_scroll();
        self.state.scroll_by(delta);
        if self.state.current_scroll() != before {
            self.motion.scroll_input(&self.state, delta, Instant::now());
            self.page_changed();
        }
    }

    fn on_button(&mut self, x_px: i32, y_px: i32, down: bool) {
        self.on_mouse_move(x_px, y_px);
        let slot = self.motion.hover;
        if down && slot.is_none() && self.state.picker.is_some() {
            self.dismiss_picker();
            return;
        }
        let action = button_action(&self.hits, &mut self.pressed, &mut self.motion, down);
        self.invalidate();
        if let (Some(action), Some(i)) = (action, slot) {
            self.motion.tap(i, Instant::now());
            self.handle_action(action);
        }
    }

    fn persist_quick_setting(&mut self, edit: QuickEdit, label: &str) {
        let ini = settings_ini_path(&self.state.runtime_root);
        // A file could disappear after a scan. Never advertise the previous scan as runtime support.
        let files = health::XessFiles::inspect(&self.state.runtime_root);
        self.state.health.xess = files;
        let blocked = match edit {
            QuickEdit::Upscaler(Provider::Xess) if !files.sr => Some("XeSS SR needs libxess.dll"),
            QuickEdit::Generator(Provider::Xess) if !files.fg_files() => Some(files.fg_hint()),
            QuickEdit::FrameGen(rate) if rate != FrameGenPreset::Off => {
                // Reject a stale hit if the provider or adapter changed after layout.
                let shown = self.generator_request;
                let vendor = self.state.hardware.gpu_vendor;
                let generator = if shown == Provider::Xess || stored_xess_fg(&ini) {
                    Provider::Xess
                } else {
                    shown
                };
                fg_rate_warning(generator, vendor, files, rate)
            }
            _ => None,
        };
        if let Some(reason) = blocked {
            self.state.set_toast(ToastTone::Warning, reason);
            return;
        }
        match settings_io::save_quick_setting(&ini, edit) {
            Ok(res) => {
                let cleared = res.cleared_overrides;
                let active_profile = res.settings.console_profile;
                self.state.invalidate_preparation();
                self.state.quick_settings = res.settings;
                self.generator_request = generator_request(&self.state);
                let toast = match edit {
                    QuickEdit::Console(profile) => {
                        if cleared > 0 {
                            let noun = if cleared == 1 {
                                "override"
                            } else {
                                "overrides"
                            };
                            format!(
                                "Applied {} defaults and cleared {cleared} visual {noun}",
                                profile.label()
                            )
                        } else {
                            format!("Using {} preset defaults", profile.label())
                        }
                    }
                    QuickEdit::RestoreConsoleParity => {
                        if cleared > 0 {
                            let noun = if cleared == 1 {
                                "override"
                            } else {
                                "overrides"
                            };
                            format!(
                                "Restored {} defaults and cleared {cleared} visual {noun}",
                                active_profile.label()
                            )
                        } else {
                            format!("Using {} preset defaults", active_profile.label())
                        }
                    }
                    _ => format!("Saved {label} to settings.ini"),
                };
                self.state.set_toast(ToastTone::Success, toast);
            }
            Err(e) => self
                .state
                .set_toast(ToastTone::Error, format!("Failed saving settings.ini: {e}")),
        }
    }

    fn handle_action(&mut self, action: ActionId) {
        // Dispatch shares the renderer's gate. This includes Enter, tab shortcuts,
        // nested health/doctor actions and hits from the previous frame.
        if !self.state.allows(&action) {
            if matches!(
                action,
                ActionId::LaunchGame | ActionId::PrepareGame | ActionId::ConfirmNativeRenderBake
            ) {
                self.state.refresh_display_title();
                self.invalidate();
            }
            return;
        }
        self.dismiss_picker();
        if action.requires_idle_runtime() && shaders::cache_in_use(&self.state.runtime_root) {
            self.state.invalidate_preparation();
            self.state.set_toast(
                ToastTone::Warning,
                "Close the other game or preparation session first.",
            );
            self.invalidate();
            return;
        }
        if !matches!(action, ActionId::ClearShaderCache) {
            self.state.confirm_clear_cache = false;
        }
        if !matches!(action, ActionId::HyperionClearPacks) {
            self.state.hyperion.confirm_clear = false;
        }

        match action {
            ActionId::EasySetup => {
                self.state.open_setup();
                self.reset_setup_input();
            }
            ActionId::Setup(a) => self.handle_setup(a),
            ActionId::SelectTab(tab) => {
                self.state.select_tab(tab, None);
                self.page_changed();
            }
            ActionId::PreparationDetails | ActionId::ViewTexturePacks => {
                let y = if action == ActionId::ViewTexturePacks {
                    super::render::HYPERION_CARD_SCROLL_Y
                } else {
                    0.0
                };
                self.state.select_tab(Tab::Shaders, Some(y));
                self.page_changed();
            }
            ActionId::OpenPicker(first, index) => {
                self.state.picker = Some((*first, index));
                self.hits.clear();
                self.cancel_pointer();
                self.invalidate();
            }
            ActionId::ClosePicker => {}
            ActionId::QuickOptions(page) => {
                self.state.show_play(Some(page));
                self.page_changed();
            }
            ActionId::LaunchGame => {
                self.refresh_settings();
                let _ = self.state.config.save(&self.state.runtime_root);
                match runtime::launch_game(
                    &self.state.runtime_root,
                    &self.state.config,
                    &self.state.quick_settings,
                ) {
                    Ok(child) => {
                        let pid = child.id();
                        self.state.invalidate_preparation();
                        self.track_game(child);
                        self.state.set_toast(
                            ToastTone::Success,
                            format!(
                                "Launched PegasusVI v{} (PID {pid}) · {}",
                                pegasus_core::VERSION,
                                self.state.quick_settings.console_profile.label()
                            ),
                        );
                    }
                    Err(e) => {
                        self.state
                            .set_toast(ToastTone::Error, format!("Launch failed: {e}"));
                    }
                }
                self.invalidate();
            }
            ActionId::LocateGame => {
                if let Some(chosen) =
                    runtime::pick_path_dialog(self.hwnd, false, "Select game_scarlett_master.exe")
                {
                    let dir = if chosen.is_file() {
                        chosen.parent().map(PathBuf::from).unwrap_or(chosen)
                    } else {
                        chosen
                    };
                    if dir.join("game_scarlett_master.exe").is_file() {
                        self.state.invalidate_preparation();
                        self.state.config.game_dir = Some(dir);
                        self.state.refresh_display_title();
                        let saved = self.state.config.save(&self.state.runtime_root).is_ok();
                        self.state.health = health::run_health_checks(
                            &self.state.runtime_root,
                            &self.state.config,
                            &self.state.hardware,
                        );
                        self.state.refresh_hyperion_status();
                        if saved {
                            self.state
                                .set_toast(ToastTone::Success, "Game location saved.");
                        } else {
                            self.state.set_toast(ToastTone::Warning, "Game located for this session. Check launcher folder permissions to save it.");
                        }
                    } else {
                        self.state.set_toast(
                            ToastTone::Warning,
                            "game_scarlett_master.exe was not found in the selected path.",
                        );
                    }
                    self.invalidate();
                }
            }
            ActionId::OpenRuntimeFolder => {
                let _ = runtime::open_in_explorer(&self.state.runtime_root);
            }
            ActionId::OpenSettingsIni => {
                self.state.invalidate_preparation();
                let p = settings_ini_path(&self.state.runtime_root);
                if p.is_file() {
                    let _ = runtime::open_in_explorer(&p);
                } else {
                    let _ =
                        runtime::open_in_explorer(p.parent().unwrap_or(&self.state.runtime_root));
                }
            }
            ActionId::SetConsoleProfile(profile) => {
                self.persist_quick_setting(QuickEdit::Console(profile), profile.label());
                self.invalidate();
            }
            ActionId::RestoreConsoleParity => {
                self.persist_quick_setting(QuickEdit::RestoreConsoleParity, "preset defaults");
                self.invalidate();
            }
            ActionId::SetUpscaler(provider) => {
                self.persist_quick_setting(
                    QuickEdit::Upscaler(provider),
                    &format!("upscaler {}", provider.label()),
                );
                self.invalidate();
            }
            ActionId::SetScale(token) => {
                self.persist_quick_setting(QuickEdit::Scale(token), &format!("scale {token}"));
                self.invalidate();
            }
            ActionId::SetGenerator(provider) => {
                self.persist_quick_setting(
                    QuickEdit::Generator(provider),
                    &format!("frame generator {}", provider.label()),
                );
                self.invalidate();
            }
            ActionId::SetFrameGen(fg) => {
                self.persist_quick_setting(
                    QuickEdit::FrameGen(fg),
                    &format!("Frame Gen {}", fg.label()),
                );
                self.invalidate();
            }
            ActionId::ToggleHighVramResident => {
                if self.state.hardware.vram_tier.allows_high_vram_resident() {
                    let on = !self.state.quick_settings.high_vram_resident;
                    self.persist_quick_setting(
                        QuickEdit::Resident(on),
                        if on {
                            "High-VRAM Resident ON"
                        } else {
                            "High-VRAM Resident OFF"
                        },
                    );
                } else {
                    self.state.set_toast(
                        ToastTone::Warning,
                        "Keeping textures in memory requires at least 20 GiB of video memory.",
                    );
                }
                self.invalidate();
            }
            ActionId::SetSolariusGi(mode) => {
                self.persist_quick_setting(
                    QuickEdit::SolariusGi(mode),
                    &format!("Solarius GI {}", mode.label()),
                );
                self.invalidate();
            }
            ActionId::ToggleVisualSentinel => {
                let on = !self.state.quick_settings.visual_sentinel;
                self.persist_quick_setting(
                    QuickEdit::VisualSentinel(on),
                    if on {
                        "Augur Sentinel ON"
                    } else {
                        "Augur Sentinel OFF"
                    },
                );
                self.invalidate();
            }
            ActionId::ToggleInquisitorMode => {
                let on = !self.state.quick_settings.inquisitor_mode;
                self.persist_quick_setting(
                    QuickEdit::InquisitorMode(on),
                    if on {
                        "Inquisitor Root-Cause Watchdog ON"
                    } else {
                        "Inquisitor Root-Cause Watchdog OFF"
                    },
                );
                self.invalidate();
            }
            ActionId::ToggleInquisitorPause => {
                let on = !self.state.quick_settings.inquisitor_pause;
                self.persist_quick_setting(
                    QuickEdit::InquisitorPause(on),
                    if on {
                        "Pause-on-Anomaly Deep Autopsy ON"
                    } else {
                        "Pause-on-Anomaly Deep Autopsy OFF"
                    },
                );
                self.invalidate();
            }
            ActionId::SetInquisitorSensitivity(sens) => {
                self.persist_quick_setting(
                    QuickEdit::InquisitorSensitivity(sens),
                    &format!("Inquisitor sensitivity {}", sens.as_ini()),
                );
                self.invalidate();
            }
            ActionId::ResetAllDiagnostics => {
                match self.state.reset_all_diagnostics() {
                    Ok(()) => {
                        self.generator_request = generator_request(&self.state);
                        self.state.set_toast(
                            ToastTone::Success,
                            "All diagnostics reset to OFF (0.00 ms / 0 B VRAM overhead).",
                        );
                    }
                    Err(e) => {
                        self.state.set_toast(
                            ToastTone::Error,
                            format!("Failed resetting diagnostics: {e}"),
                        );
                    }
                }
                self.invalidate();
            }
            ActionId::RefreshDiagnostics => {
                self.state.refresh_diagnostics();
                let d = &self.state.diagnostics;
                let msg = if let Some(sess) = &d.session_name {
                    format!(
                        "Diagnostics refreshed: {sess} ({} incident(s), {} F10 snapshot(s)).",
                        d.incident_count, d.diag_snapshot_count
                    )
                } else {
                    format!(
                        "Diagnostics refreshed: 0 dossiers, {} F10 snapshot(s) in captures\\.",
                        d.diag_snapshot_count
                    )
                };
                self.state.set_toast(ToastTone::Info, msg);
                self.invalidate();
            }
            ActionId::OpenCapturesFolder => {
                let _ = runtime::open_in_explorer(&self.state.runtime_root.join("captures"));
            }
            ActionId::OpenLatestVerdict => {
                if let Some(path) = self.state.diagnostics.verdict_file.clone() {
                    match runtime::open_existing_file(&path) {
                        Ok(()) => {}
                        Err(e) => {
                            self.state.refresh_diagnostics();
                            self.state.set_toast(
                                ToastTone::Warning,
                                format!("Could not open verdict file: {e}"),
                            );
                            self.invalidate();
                        }
                    }
                }
            }
            ActionId::CopyLatestVerdict => {
                let text = diagnostics::build_clipboard_verdict(
                    &self.state.diagnostics,
                    &self.state.runtime_root,
                    self.state.config.game_dir.as_deref(),
                    &self.state.hardware,
                    &self.state.quick_settings,
                    self.state.config.d3d12_debug,
                );
                match runtime::copy_text_to_clipboard(&text) {
                    Ok(()) => self.state.set_toast(
                        ToastTone::Success,
                        "Copied privacy-scrubbed latest autopsy verdict to clipboard!",
                    ),
                    Err(e) => self
                        .state
                        .set_toast(ToastTone::Error, format!("Clipboard copy failed: {e}")),
                }
                self.invalidate();
            }
            ActionId::SetHudMode(mode) => {
                self.persist_quick_setting(
                    QuickEdit::Hud(mode),
                    &format!("F2 HUD {}", mode.label()),
                );
                self.invalidate();
            }
            ActionId::SetMenuTransparency(value) => {
                self.persist_quick_setting(
                    QuickEdit::MenuTransparency(value),
                    &format!("Menu transparency {value}%"),
                );
                self.invalidate();
            }
            ActionId::SetHudTransparency(value) => {
                self.persist_quick_setting(
                    QuickEdit::HudTransparency(value),
                    &format!("Stats HUD transparency {value}%"),
                );
                self.invalidate();
            }
            ActionId::ToggleSkipIntro => {
                self.state.invalidate_preparation();
                self.state.config.skip_intro = !self.state.config.skip_intro;
                let _ = self.state.config.save(&self.state.runtime_root);
                self.state.set_toast(
                    ToastTone::Info,
                    format!(
                        "Skip Intro (-skipToIIS) {}",
                        if self.state.config.skip_intro {
                            "ON"
                        } else {
                            "OFF"
                        }
                    ),
                );
                self.invalidate();
            }
            ActionId::ToggleD3d12Debug => {
                self.state.invalidate_preparation();
                self.state.config.d3d12_debug = !self.state.config.d3d12_debug;
                let _ = self.state.config.save(&self.state.runtime_root);
                self.state.set_toast(
                    ToastTone::Info,
                    format!(
                        "D3D12 Debug Layer {}",
                        if self.state.config.d3d12_debug {
                            "ON"
                        } else {
                            "OFF"
                        }
                    ),
                );
                self.invalidate();
            }
            ActionId::RescanHealth => {
                self.spawn_health_rescan();
            }
            ActionId::RunHealthAction(act) => match act {
                HealthAction::LocateGame => self.handle_action(ActionId::LocateGame),
                HealthAction::OpenUpdates => {
                    self.state.active_tab = Tab::Updates;
                    self.invalidate();
                }
                HealthAction::InstallDlssSrFg => {
                    self.state.active_tab = Tab::Updates;
                    self.handle_action(ActionId::InstallDlssSrFg);
                }
                HealthAction::InstallDlssRr => {
                    self.state.active_tab = Tab::Updates;
                    self.handle_action(ActionId::InstallDlssRr);
                }
                HealthAction::InstallAmdFsr => {
                    self.state.active_tab = Tab::Updates;
                    self.handle_action(ActionId::InstallAmdFsr);
                }
                HealthAction::InstallIntelXess => {
                    self.state.active_tab = Tab::Updates;
                    self.handle_action(ActionId::InstallIntelXess);
                }
                HealthAction::ApplyNvShaderHeap => {
                    self.state.invalidate_preparation();
                    match runtime::apply_nvidia_shader_heap_elevated(&self.state.runtime_root) {
                        Ok(()) => {
                            self.state.set_toast(
                                ToastTone::Success,
                                "Launched elevated `pegasus.exe nv-profile --mb 2048`. Click Re-Scan PC once done.",
                            );
                        }
                        Err(e) => {
                            self.state.set_toast(
                                ToastTone::Error,
                                format!("NVIDIA profile fix failed: {e}"),
                            );
                        }
                    }
                    self.invalidate();
                }
                HealthAction::OpenRuntimeFolder => {
                    let _ = runtime::open_in_explorer(&self.state.runtime_root.join("bin"));
                }
            },
            ActionId::PrepareGame => self.start_prepare(),
            ActionId::PrepareControl(control) => self.control_prepare(control),
            ActionId::StartPrewarm => {
                self.state.invalidate_preparation();
                self.spawn_prewarm();
            }
            ActionId::CancelPrewarm => {
                self.prewarm_cancel.store(true, Ordering::Relaxed);
                self.state
                    .set_toast(ToastTone::Warning, "Cancelling shader pre-warmer...");
                self.invalidate();
            }
            ActionId::RefreshShaderStats => {
                self.spawn_shader_stats_refresh();
            }
            ActionId::ClearShaderCache => {
                if !self.state.confirm_clear_cache {
                    self.state.confirm_clear_cache = true;
                    self.state.set_toast(
                        ToastTone::Warning,
                        "Click 'Confirm Clear Cache?' again to delete compiled pipeline & shader caches.",
                    );
                } else {
                    self.state.confirm_clear_cache = false;
                    self.state.invalidate_preparation();
                    match shaders::clear_shader_cache(&self.state.runtime_root) {
                        Ok(freed) => {
                            self.state.shaders =
                                shaders::inspect_shader_cache(&self.state.runtime_root);
                            self.state.set_toast(
                                ToastTone::Success,
                                format!("Cleared shader cache ({} freed).", format_bytes(freed)),
                            );
                        }
                        Err(e) => {
                            self.state
                                .set_toast(ToastTone::Error, format!("Clear cache failed: {e}"));
                        }
                    }
                }
                self.invalidate();
            }
            ActionId::OpenCacheFolder => {
                let _ = runtime::open_in_explorer(&self.state.shaders.cache_dir);
            }
            ActionId::HyperionSetLearning(enabled) => self.spawn_learning(enabled),
            ActionId::HyperionStartBake => {
                self.spawn_hyperion_bake(true);
            }
            ActionId::PromptNativeRenderBake => {
                if self.state.prompt_native_render_bake() {
                    self.reset_setup_input();
                } else {
                    self.invalidate();
                }
            }
            ActionId::CancelNativeRenderBake => {
                if self.state.cancel_native_render_bake() {
                    self.reset_setup_input();
                }
            }
            ActionId::ConfirmNativeRenderBake => {
                if self.state.confirm_native_render_bake() {
                    self.reset_setup_input();
                    self.spawn_hyperion_bake(true);
                }
            }
            ActionId::HyperionPauseResume => {
                if self.state.hyperion.running {
                    let next_paused = !self.state.hyperion.paused;
                    let cmd = if next_paused {
                        BakeControl::Pause
                    } else {
                        BakeControl::Resume
                    };
                    if self
                        .hyperion_ctrl_tx
                        .as_ref()
                        .is_some_and(|tx| tx.send(cmd).is_ok())
                    {
                        self.state.hyperion.paused = next_paused;
                        let msg = if next_paused {
                            "Pausing texture pack build after current work finishes…"
                        } else {
                            "Resuming texture pack build…"
                        };
                        self.state.hyperion.status_line = msg.to_owned();
                        self.state.set_toast(ToastTone::Info, msg);
                    }
                    self.invalidate();
                }
            }
            ActionId::HyperionCancel => {
                self.cancel_hyperion_jobs();
                if self.state.hyperion.installing_ds {
                    self.state.set_toast(
                        ToastTone::Warning,
                        "Cancelling DirectStorage 1.4.0 download…",
                    );
                } else {
                    self.state.set_toast(
                        ToastTone::Warning,
                        "Cancelling texture pack job (completed packs stay saved)…",
                    );
                }
                self.invalidate();
            }
            ActionId::HyperionVerify => {
                self.spawn_hyperion_verify();
            }
            ActionId::HyperionRefresh => {
                self.spawn_hyperion_refresh();
            }
            ActionId::HyperionClearPacks => {
                if !self.state.hyperion.confirm_clear {
                    self.state.hyperion.confirm_clear = true;
                    self.state.set_toast(
                        ToastTone::Warning,
                        "Click 'Confirm Clear Packs?' again to remove baked .pgtx texture packs.",
                    );
                    self.invalidate();
                } else {
                    self.state.hyperion.confirm_clear = false;
                    self.spawn_hyperion_clear();
                }
            }
            ActionId::HyperionOpenFolder => {
                let _ = runtime::open_in_explorer(&self.state.hyperion.status.packs_dir);
            }
            ActionId::HyperionPickFolder => {
                if let Some(dir) = runtime::pick_path_dialog(
                    self.hwnd,
                    true,
                    "Choose folder for Hyperion native PC texture packs (.pgtx)",
                ) {
                    self.state.config.hyperion_packs_dir = Some(dir.clone());
                    let saved = self.state.config.save(&self.state.runtime_root).is_ok();
                    self.state.refresh_hyperion_status();
                    if saved {
                        self.state.set_toast(
                            ToastTone::Success,
                            format!("Texture pack folder saved: {}", dir.display()),
                        );
                    } else {
                        self.state.set_toast(
                            ToastTone::Warning,
                            "Pack folder set for this session. Check launcher folder permissions to persist.",
                        );
                    }
                    self.invalidate();
                }
            }
            ActionId::HyperionResetFolder => {
                self.state.config.hyperion_packs_dir = None;
                let _ = self.state.config.save(&self.state.runtime_root);
                self.state.refresh_hyperion_status();
                self.state.set_toast(
                    ToastTone::Info,
                    "Reset texture pack folder to default cache\\hyperion\\packs.",
                );
                self.invalidate();
            }
            ActionId::HyperionSetCodec(codec) => {
                self.state.hyperion.selected_codec = codec;
                self.state.hyperion.status.reestimate_disk(codec);
                self.state.set_toast(
                    ToastTone::Info,
                    format!(
                        "Hyperion pack format set to {} (est. {} remaining).",
                        codec.as_str(),
                        DiskSpaceEstimate::format_bytes(
                            self.state
                                .hyperion
                                .status
                                .effective_required_bytes(self.state.hyperion.bake_mode)
                        )
                    ),
                );
                self.invalidate();
            }
            ActionId::HyperionSetScope(scope) => {
                self.state.hyperion.selected_scope = scope;
                self.state.refresh_hyperion_status();
                self.state.set_toast(
                    ToastTone::Info,
                    format!(
                        "Hyperion scope: {} ({} archives · est. {} remaining).",
                        scope.as_str(),
                        self.state.hyperion.status.total_archives,
                        DiskSpaceEstimate::format_bytes(
                            self.state
                                .hyperion
                                .status
                                .effective_required_bytes(self.state.hyperion.bake_mode)
                        )
                    ),
                );
                self.invalidate();
            }
            ActionId::HyperionSetBakeMode(mode) => {
                if let Some(prompt) = self.state.hyperion.native_bake_prompt.as_mut() {
                    prompt.set_bake_mode(mode);
                } else {
                    self.state.hyperion.bake_mode = mode;
                    let needed = self.state.hyperion.status.effective_required_bytes(mode);
                    self.state.set_toast(
                        ToastTone::Info,
                        format!(
                            "Hyperion bake mode: {} (est. {} remaining).",
                            mode.label(),
                            DiskSpaceEstimate::format_bytes(needed)
                        ),
                    );
                }
                self.invalidate();
            }
            ActionId::HyperionInstallDirectStorage => {
                self.spawn_directstorage_install();
            }
            ActionId::BackupCurrentSaves => {
                self.spawn_save_backup();
            }
            ActionId::PickAndMigrateSaves => {
                if let Some(src) = runtime::pick_path_dialog(
                    self.hwnd,
                    true,
                    "Choose a previous PegasusVI build or saves folder to review",
                ) {
                    self.preview_saves(src);
                }
            }
            ActionId::MigrateDetectedSource(idx) => {
                if let Some(src) = self.state.saves.detected_sources.get(idx).cloned() {
                    self.preview_saves(src);
                }
            }
            ActionId::OpenSavesFolder => {
                let _ = runtime::open_in_explorer(&saves_mods::saves_dir(&self.state.runtime_root));
            }
            ActionId::RefreshModsSaves => {
                self.state.saves = saves_mods::inspect_saves(&self.state.runtime_root);
                self.state.mods = saves_mods::scan_mods(&self.state.runtime_root);
                self.state
                    .set_toast(ToastTone::Info, "Refreshed saves and mods inventory.");
                self.invalidate();
            }
            ActionId::OpenModsFolder => {
                let _ = runtime::open_in_explorer(&saves_mods::mods_enabled_dir(
                    &self.state.runtime_root,
                ));
            }
            ActionId::ToggleMod(idx) => {
                self.state.invalidate_preparation();
                if let Some(m) = self.state.mods.get(idx).cloned() {
                    match saves_mods::toggle_mod(&self.state.runtime_root, &m.name, m.enabled) {
                        Ok(now_on) => {
                            self.state.mods = saves_mods::scan_mods(&self.state.runtime_root);
                            self.state.set_toast(
                                ToastTone::Success,
                                format!(
                                    "{} '{}' (moved cleanly to {})",
                                    if now_on { "Enabled" } else { "Disabled" },
                                    m.display_name,
                                    if now_on { "mods\\" } else { "mods_disabled\\" }
                                ),
                            );
                        }
                        Err(e) => {
                            self.state
                                .set_toast(ToastTone::Error, format!("Mod toggle failed: {e}"));
                        }
                    }
                    self.invalidate();
                }
            }
            ActionId::RescanCrashLogs => {
                self.state.doctor = crash_doctor::analyze_runtime_logs_for_vendor(
                    &self.state.runtime_root,
                    self.state.config.game_dir.as_deref(),
                    Some(self.state.hardware.gpu_vendor),
                );
                self.state.set_toast(
                    ToastTone::Info,
                    format!(
                        "Crash help checked {} log file(s).",
                        self.state.doctor.inspected_logs.len()
                    ),
                );
                self.invalidate();
            }
            ActionId::ClearCrashHistory => {
                match crash_doctor::clear_crash_history(&self.state.runtime_root) {
                    Ok(res) => {
                        self.state.doctor = crash_doctor::analyze_runtime_logs_for_vendor(
                            &self.state.runtime_root,
                            self.state.config.game_dir.as_deref(),
                            Some(self.state.hardware.gpu_vendor),
                        );
                        if res.cleared_files.is_empty() {
                            self.state
                                .set_toast(ToastTone::Info, "Crash history is already clean.");
                        } else {
                            self.state.set_toast(
                                ToastTone::Success,
                                format!(
                                    "Cleared {} crash log(s) and refreshed Crash help.",
                                    res.cleared_files.len()
                                ),
                            );
                        }
                    }
                    Err(e) => {
                        self.state.set_toast(
                            ToastTone::Error,
                            format!("Could not clear crash history: {e}"),
                        );
                    }
                }
                self.invalidate();
            }
            ActionId::CopySafeReport => {
                let report = crash_doctor::build_safe_diagnostic_report(
                    &self.state.runtime_root,
                    self.state.config.game_dir.as_deref(),
                    &self.state.hardware,
                    &self.state.quick_settings,
                    &self.state.health,
                    &self.state.doctor,
                );
                match runtime::copy_text_to_clipboard(&report) {
                    Ok(()) => self.state.set_toast(
                        ToastTone::Success,
                        "Copied privacy-scrubbed diagnostic report to clipboard!",
                    ),
                    Err(e) => self
                        .state
                        .set_toast(ToastTone::Error, format!("Clipboard copy failed: {e}")),
                }
                self.invalidate();
            }
            ActionId::OpenLogsFolder => {
                let _ = runtime::open_in_explorer(&self.state.runtime_root.join("logs"));
            }
            ActionId::RunDoctorAction(act) => match act {
                DoctorAction::ApplyNvShaderHeap => {
                    self.handle_action(ActionId::RunHealthAction(HealthAction::ApplyNvShaderHeap));
                }
                DoctorAction::ClearShaderCache => {
                    self.state.active_tab = Tab::Shaders;
                    self.state.set_toast(
                        ToastTone::Info,
                        "Use Clear Shader Cache, then Prepare Game.",
                    );
                    self.invalidate();
                }
                DoctorAction::DisableHighVramResident => {
                    self.persist_quick_setting(
                        QuickEdit::Resident(false),
                        "High-VRAM Resident OFF",
                    );
                    self.invalidate();
                }
                DoctorAction::OpenHealthTab => {
                    self.state.active_tab = Tab::Health;
                    self.invalidate();
                }
                DoctorAction::OpenSavesFolder => {
                    self.handle_action(ActionId::OpenSavesFolder);
                }
            },
            ActionId::CheckUpdates => {
                self.spawn_update_check(None);
            }
            ActionId::InstallLatestRelease => {
                if let Some((asset, sums)) = self.state.latest_release().and_then(|r| {
                    r.core_zip_asset()
                        .cloned()
                        .map(|a| (a, r.checksums_asset().cloned()))
                }) {
                    let dest = self.state.runtime_root.clone();
                    self.spawn_asset_download("Core Update", asset, sums, dest, true, true);
                }
            }
            ActionId::InstallDlssSrFg => self.install_optional_pack(Pack::SrFg),
            ActionId::InstallDlssRr => self.install_optional_pack(Pack::Rr),
            ActionId::InstallDlssNr => self.install_optional_pack(Pack::Nr),
            ActionId::InstallAmdFsr => self.install_optional_pack(Pack::AmdFsr),
            ActionId::InstallIntelXess => self.install_optional_pack(Pack::IntelXess),
            ActionId::CancelUpdateJob => {
                self.update_cancel.store(true, Ordering::Relaxed);
                self.state
                    .set_toast(ToastTone::Warning, "Cancelling active download...");
                self.invalidate();
            }
            ActionId::CreateRollbackSnapshot => {
                self.state.snapshot_busy = true;
                let root = self.state.runtime_root.clone();
                let tx = self.tx.clone();
                let hwnd_raw = self.hwnd.0 as usize;
                self.state.busy_label = Some("Creating snapshot...".to_owned());
                self.state.set_toast(
                    ToastTone::Info,
                    "Snapshotting current runtime to rollback\\...",
                );
                self.spawn_background("launcher-snapshot", move || {
                    let res = updater::create_rollback_snapshot(&root, pegasus_core::VERSION)
                        .map_err(|e| e.to_string());
                    let _ = tx.send(WorkerEvent::SnapshotCreated(res));
                    unsafe {
                        let _ = PostMessageW(
                            Some(HWND(hwnd_raw as *mut _)),
                            WM_APP_WORKER,
                            WPARAM(0),
                            LPARAM(0),
                        );
                    }
                });
                self.invalidate();
            }
            ActionId::RestoreSnapshot(idx) => {
                if let Some(snap) = self.state.updates.snapshots.get(idx).cloned() {
                    self.state.snapshot_busy = true;
                    self.state.invalidate_preparation();
                    let root = self.state.runtime_root.clone();
                    let tx = self.tx.clone();
                    let hwnd_raw = self.hwnd.0 as usize;
                    let id = snap.id.clone();
                    self.state.busy_label = Some("Rolling back...".to_owned());
                    self.state.set_toast(
                        ToastTone::Info,
                        format!("Restoring rollback snapshot {id}..."),
                    );
                    self.spawn_background("launcher-rollback", move || {
                        let res = updater::restore_rollback_snapshot(&root, &id)
                            .map(|n| (id, n))
                            .map_err(|e| e.to_string());
                        let _ = tx.send(WorkerEvent::SnapshotRestored(res));
                        unsafe {
                            let _ = PostMessageW(
                                Some(HWND(hwnd_raw as *mut _)),
                                WM_APP_WORKER,
                                WPARAM(0),
                                LPARAM(0),
                            );
                        }
                    });
                    self.invalidate();
                }
            }
            ActionId::OpenRollbackFolder => {
                let _ =
                    runtime::open_in_explorer(&updater::rollback_root(&self.state.runtime_root));
            }
        }
    }

    // Only one background operation can own the UI at a time. A thread
    // creation failure must not permanently disable input or block closing.
    fn spawn_background(&mut self, name: &str, work: impl FnOnce() + Send + 'static) {
        let tx = self.tx.clone();
        let hwnd = self.hwnd.0 as usize;
        let started = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).is_err() {
                    preparation::notify(hwnd, &tx, WorkerEvent::WorkerFailed);
                }
            });
        if started.is_err() {
            self.worker_failed();
            self.invalidate();
        }
    }

    fn worker_failed(&mut self) {
        self.state.busy_label = None;
        self.state.snapshot_busy = false;
        self.state.prewarm.running = false;
        self.hyperion_ctrl_tx = None;
        self.state.hyperion.running = false;
        self.state.hyperion.verifying = false;
        self.state.hyperion.paused = false;
        self.state.hyperion.installing_ds = false;
        self.state.updates.checking = false;
        self.state.updates.downloading = false;
        self.state.set_toast(
            ToastTone::Error,
            "Background task failed. Check the installation and retry.",
        );
    }

    fn cancel_hyperion_jobs(&mut self) {
        if self.state.hyperion.installing_ds {
            self.ds_cancel.store(true, Ordering::Relaxed);
        }
        if let Some(tx) = self.hyperion_ctrl_tx.as_ref() {
            let _ = tx.send(BakeControl::Cancel);
        }
    }

    fn spawn_learning(&mut self, enabled: bool) {
        let root = self.state.runtime_root.clone();
        let tx = self.tx.clone();
        let hwnd = self.hwnd.0 as usize;
        self.state.busy_label = Some("Updating geometry learning…".into());
        self.spawn_background("launcher-learning", move || {
            let result = hyperion::set_learning(&root, enabled).map_err(|e| e.to_string());
            preparation::notify(hwnd, &tx, WorkerEvent::LearningDone(enabled, result));
        });
    }

    fn spawn_hyperion_bake(&mut self, resume: bool) {
        if self.state.hyperion.is_busy() {
            return;
        }
        if self.state.hyperion.bake_mode.include_pieces()
            && self.state.hyperion.status.can_offer_learning()
        {
            self.spawn_learning(true);
            return;
        }
        let Some(game_dir) = self.state.config.game_dir.clone() else {
            self.state.set_toast(
                ToastTone::Warning,
                "Locate game_scarlett_master.exe first before baking texture packs.",
            );
            self.invalidate();
            return;
        };
        let root = self.state.runtime_root.clone();
        let packs_dir = self.state.hyperion.status.packs_dir.clone();
        let packs_override = self
            .state
            .config
            .configured_hyperion_packs_dir()
            .map(PathBuf::from);
        let codec = self.state.hyperion.selected_codec;
        let scope = self.state.hyperion.selected_scope;
        let level = self.state.hyperion.selected_level;
        let (ctrl_tx, ctrl_rx) = mpsc::channel::<BakeControl>();
        let tx = self.tx.clone();
        let hwnd = self.hwnd.0 as usize;

        self.hyperion_ctrl_tx = Some(ctrl_tx);
        self.state.hyperion.running = true;
        self.state.hyperion.paused = false;
        self.state.hyperion.last_frame = None;
        self.state.hyperion.status_line =
            format!("Starting {} bake ({})…", codec.as_str(), scope.as_str());
        self.state.set_toast(
            ToastTone::Info,
            "Building optional PC texture packs · Browse any tab or pause anytime.",
        );

        let include_pieces = self.state.hyperion.bake_mode.include_pieces();
        let pieces_dir = self.state.hyperion.status.pieces.pieces_dir.clone();

        self.spawn_background("launcher-hyperion-bake", move || {
            let mut handle = match BakeSessionHandle::spawn_with_pieces(
                &root,
                &game_dir,
                &packs_dir,
                codec,
                scope,
                level,
                resume,
                include_pieces,
                Some(&pieces_dir),
            ) {
                Ok(h) => h,
                Err(e) => {
                    let status = hyperion::scan_pack_status(
                        &root,
                        Some(&game_dir),
                        packs_override.as_deref(),
                        codec,
                        scope,
                    );
                    preparation::notify(
                        hwnd,
                        &tx,
                        WorkerEvent::HyperionBakeDone {
                            exit_code: None,
                            status: Box::new(status),
                            error: Some(e.to_string()),
                        },
                    );
                    return;
                }
            };

            while handle.is_running() {
                while let Ok(ctrl) = ctrl_rx.try_recv() {
                    let _ = handle.send_control(ctrl);
                }
                for frame in handle.drain_progress() {
                    preparation::notify(hwnd, &tx, WorkerEvent::HyperionProgress(frame));
                }
                std::thread::sleep(Duration::from_millis(40));
            }
            for frame in handle.drain_progress() {
                preparation::notify(hwnd, &tx, WorkerEvent::HyperionProgress(frame));
            }
            let wait_res = handle.wait();
            let status = hyperion::scan_pack_status(
                &root,
                Some(&game_dir),
                packs_override.as_deref(),
                codec,
                scope,
            );
            let (exit_code, error) = match wait_res {
                Ok(code) => (code, None),
                Err(e) => (None, Some(e.to_string())),
            };
            preparation::notify(
                hwnd,
                &tx,
                WorkerEvent::HyperionBakeDone {
                    exit_code,
                    status: Box::new(status),
                    error,
                },
            );
        });
        self.invalidate();
    }

    fn spawn_hyperion_verify(&mut self) {
        if self.state.hyperion.is_busy() {
            return;
        }
        let Some(game_dir) = self.state.config.game_dir.clone() else {
            self.state.set_toast(
                ToastTone::Warning,
                "Locate game_scarlett_master.exe first before verifying texture packs.",
            );
            self.invalidate();
            return;
        };
        let root = self.state.runtime_root.clone();
        let packs_dir = self.state.hyperion.status.packs_dir.clone();
        let packs_override = self
            .state
            .config
            .configured_hyperion_packs_dir()
            .map(PathBuf::from);
        let codec = self.state.hyperion.selected_codec;
        let scope = self.state.hyperion.selected_scope;
        let (ctrl_tx, ctrl_rx) = mpsc::channel::<BakeControl>();
        let tx = self.tx.clone();
        let hwnd = self.hwnd.0 as usize;

        self.hyperion_ctrl_tx = Some(ctrl_tx);
        self.state.hyperion.verifying = true;
        self.state.hyperion.status_line = "Verifying .pgtx pack headers & digests…".to_owned();
        self.state
            .set_toast(ToastTone::Info, "Verifying optional PC texture packs…");

        let include_pieces = self.state.hyperion.bake_mode.include_pieces()
            || self.state.hyperion.status.pieces.pack_count > 0;
        let pieces_dir = self.state.hyperion.status.pieces.pieces_dir.clone();

        self.spawn_background("launcher-hyperion-verify", move || {
            let mut handle = match BakeSessionHandle::spawn_verify_with_pieces(
                &root,
                &game_dir,
                &packs_dir,
                scope,
                include_pieces,
                Some(&pieces_dir),
            ) {
                Ok(h) => h,
                Err(e) => {
                    let status = hyperion::scan_pack_status(
                        &root,
                        Some(&game_dir),
                        packs_override.as_deref(),
                        codec,
                        scope,
                    );
                    preparation::notify(
                        hwnd,
                        &tx,
                        WorkerEvent::HyperionVerifyDone {
                            frame: None,
                            status: Box::new(status),
                            error: Some(e.to_string()),
                        },
                    );
                    return;
                }
            };

            let mut checked_frame: Option<BakeProgressFrame> = None;
            let mut pieces_frame: Option<BakeProgressFrame> = None;
            let mut error_frame: Option<BakeProgressFrame> = None;
            let mut record_frame = |frame: &BakeProgressFrame| match frame.event {
                BakeEventKind::Checked => checked_frame = Some(frame.clone()),
                BakeEventKind::PiecesVerified => pieces_frame = Some(frame.clone()),
                BakeEventKind::Error => error_frame = Some(frame.clone()),
                _ => {}
            };
            while handle.is_running() {
                if let Ok(BakeControl::Cancel) = ctrl_rx.try_recv() {
                    drop(handle);
                    let status = hyperion::scan_pack_status(
                        &root,
                        Some(&game_dir),
                        packs_override.as_deref(),
                        codec,
                        scope,
                    );
                    preparation::notify(
                        hwnd,
                        &tx,
                        WorkerEvent::HyperionVerifyDone {
                            frame: None,
                            status: Box::new(status),
                            error: Some("Verification cancelled.".to_owned()),
                        },
                    );
                    return;
                }
                for frame in handle.drain_progress() {
                    record_frame(&frame);
                    preparation::notify(hwnd, &tx, WorkerEvent::HyperionProgress(frame));
                }
                std::thread::sleep(Duration::from_millis(40));
            }
            for frame in handle.drain_progress() {
                record_frame(&frame);
                preparation::notify(hwnd, &tx, WorkerEvent::HyperionProgress(frame));
            }
            let wait_res = handle.wait();
            let terminal_frame = if let Some(err_f) = error_frame {
                Some(err_f)
            } else if let Some(mut checked) = checked_frame {
                if let Some(ref pf) = pieces_frame {
                    checked.merge_pieces_verify(pf);
                }
                Some(checked)
            } else {
                pieces_frame
            };
            let verify_error = match wait_res {
                Ok(Some(0)) => None,
                Ok(_) if terminal_frame.is_some() => None,
                Ok(Some(code)) => Some(format!(
                    "Pack verification exited unexpectedly with code {code}."
                )),
                Ok(None) => {
                    Some("Pack verification exited unexpectedly without a status code.".into())
                }
                Err(err) if terminal_frame.is_none() => {
                    Some(format!("Pack verification failed to complete: {err}"))
                }
                Err(_) => None,
            };
            let status = hyperion::scan_pack_status(
                &root,
                Some(&game_dir),
                packs_override.as_deref(),
                codec,
                scope,
            );
            preparation::notify(
                hwnd,
                &tx,
                WorkerEvent::HyperionVerifyDone {
                    frame: terminal_frame,
                    status: Box::new(status),
                    error: verify_error,
                },
            );
        });
        self.invalidate();
    }

    fn spawn_hyperion_clear(&mut self) {
        let root = self.state.runtime_root.clone();
        let game_dir = self.state.config.game_dir.clone();
        let packs_dir = self.state.hyperion.status.packs_dir.clone();
        let pieces_dir = self.state.hyperion.status.pieces.pieces_dir.clone();
        let packs_override = self
            .state
            .config
            .configured_hyperion_packs_dir()
            .map(PathBuf::from);
        let codec = self.state.hyperion.selected_codec;
        let scope = self.state.hyperion.selected_scope;
        let tx = self.tx.clone();
        let hwnd = self.hwnd.0 as usize;

        self.state.busy_label = Some("Clearing Hyperion packs…".to_owned());
        self.state.hyperion.status_line =
            "Clearing baked .pgtx texture & .pgpc geometry packs…".to_owned();
        self.spawn_background("launcher-hyperion-clean", move || {
            let result = hyperion::clear_packs_with_pieces(&root, &packs_dir, &pieces_dir)
                .map_err(|e| e.to_string());
            let status = hyperion::scan_pack_status(
                &root,
                game_dir.as_deref(),
                packs_override.as_deref(),
                codec,
                scope,
            );
            preparation::notify(
                hwnd,
                &tx,
                WorkerEvent::HyperionClearDone {
                    result,
                    status: Box::new(status),
                },
            );
        });
        self.invalidate();
    }

    fn spawn_hyperion_refresh(&mut self) {
        let root = self.state.runtime_root.clone();
        let game_dir = self.state.config.game_dir.clone();
        let packs_override = self
            .state
            .config
            .configured_hyperion_packs_dir()
            .map(PathBuf::from);
        let codec = self.state.hyperion.selected_codec;
        let scope = self.state.hyperion.selected_scope;
        let tx = self.tx.clone();
        let hwnd = self.hwnd.0 as usize;

        self.spawn_background("launcher-hyperion-scan", move || {
            let status = hyperion::scan_pack_status(
                &root,
                game_dir.as_deref(),
                packs_override.as_deref(),
                codec,
                scope,
            );
            preparation::notify(
                hwnd,
                &tx,
                WorkerEvent::HyperionStatusReady(Box::new(status)),
            );
        });
        self.invalidate();
    }

    fn spawn_directstorage_install(&mut self) {
        if self.state.hyperion.is_busy() {
            return;
        }
        self.ds_cancel.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.ds_cancel);
        let root = self.state.runtime_root.clone();
        let cfg = self.state.config.clone();
        let hw = self.state.hardware.clone();
        let codec = self.state.hyperion.selected_codec;
        let scope = self.state.hyperion.selected_scope;
        let tx = self.tx.clone();
        let hwnd = self.hwnd.0 as usize;

        self.state.hyperion.installing_ds = true;
        self.state.hyperion.ds_progress = 0.02;
        self.state.hyperion.status_line =
            "Downloading official Microsoft DirectStorage 1.4.0 (NuGet)…".to_owned();
        self.state.set_toast(
            ToastTone::Info,
            "Installing official Microsoft DirectStorage 1.4.0 (SHA-256 verified)…",
        );

        self.spawn_background("launcher-ds-install", move || {
            let tx_p = tx.clone();
            let result = updater::install_directstorage_1_4(&root, &cancel, |status, progress| {
                preparation::notify(
                    hwnd,
                    &tx_p,
                    WorkerEvent::DirectStorageProgress {
                        status: status.to_owned(),
                        progress,
                    },
                );
            })
            .map_err(|e| e.to_string());
            let status = hyperion::scan_pack_status(
                &root,
                cfg.game_dir.as_deref(),
                cfg.configured_hyperion_packs_dir(),
                codec,
                scope,
            );
            let health = health::run_health_checks(&root, &cfg, &hw);
            preparation::notify(
                hwnd,
                &tx,
                WorkerEvent::DirectStorageDone {
                    result,
                    status: Box::new(status),
                    health: Box::new(health),
                },
            );
        });
        self.invalidate();
    }

    fn spawn_health_rescan(&mut self) {
        self.state.hardware.pending_rebar = None;
        let root = self.state.runtime_root.clone();
        let cfg = self.state.config.clone();
        let tx = self.tx.clone();
        let hwnd_raw = self.hwnd.0 as usize;
        self.state.busy_label = Some("Scanning hardware...".to_owned());
        self.state.set_toast(
            ToastTone::Info,
            "Probing GPU, ReBAR, CPUID & runtime DLLs...",
        );
        self.spawn_background("launcher-health", move || {
            let hw = HardwareProfile::probe(&root);
            let report = health::run_health_checks(&root, &cfg, &hw);
            let _ = tx.send(WorkerEvent::HealthRescanDone {
                hw: Box::new(hw),
                health: Box::new(report),
            });
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(hwnd_raw as *mut _)),
                    WM_APP_WORKER,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        });
        self.invalidate();
    }

    fn spawn_shader_stats_refresh(&mut self) {
        let root = self.state.runtime_root.clone();
        let tx = self.tx.clone();
        let hwnd_raw = self.hwnd.0 as usize;
        self.state.busy_label = Some("Scanning cache...".to_owned());
        self.spawn_background("launcher-shader-stats", move || {
            let stats = shaders::inspect_shader_cache(&root);
            let _ = tx.send(WorkerEvent::ShaderStatsReady(stats));
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(hwnd_raw as *mut _)),
                    WM_APP_WORKER,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        });
        self.invalidate();
    }

    fn spawn_prewarm(&mut self) {
        if self.state.prewarm.running {
            return;
        }
        self.prewarm_cancel.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.prewarm_cancel);
        let root = self.state.runtime_root.clone();
        let cfg = self.state.config.clone();
        let console = self.state.quick_settings.console_profile;
        let tx = self.tx.clone();
        let hwnd_raw = self.hwnd.0 as usize;

        self.state.prewarm = PrewarmProgress {
            running: true,
            phase: "Launching silent background pre-warmer...".to_owned(),
            ..Default::default()
        };
        self.state.busy_label = Some("Pre-warming shaders...".to_owned());
        self.state.set_toast(
            ToastTone::Info,
            "Legacy warm-up started the game in the background.",
        );

        self.spawn_background("launcher-prewarm", move || {
            let tx_prog = tx.clone();
            let res = shaders::run_offline_prewarm(&root, &cfg, console, cancel, |p| {
                let _ = tx_prog.send(WorkerEvent::PrewarmProgress(p.clone()));
                unsafe {
                    let _ = PostMessageW(
                        Some(HWND(hwnd_raw as *mut _)),
                        WM_APP_WORKER,
                        WPARAM(0),
                        LPARAM(0),
                    );
                }
            })
            .map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::PrewarmDone(res));
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(hwnd_raw as *mut _)),
                    WM_APP_WORKER,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        });
        self.invalidate();
    }

    fn spawn_save_backup(&mut self) {
        let root = self.state.runtime_root.clone();
        let tx = self.tx.clone();
        let hwnd_raw = self.hwnd.0 as usize;
        self.state.busy_label = Some("Backing up saves...".to_owned());
        self.spawn_background("launcher-save-bak", move || {
            let res = saves_mods::backup_current_saves(&root).map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::SaveBackupDone(res));
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(hwnd_raw as *mut _)),
                    WM_APP_WORKER,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        });
        self.invalidate();
    }

    fn install_optional_pack(&mut self, pack: Pack) {
        if let Some(asset) = self
            .state
            .latest_release()
            .and_then(|r| r.pack_asset(pack).cloned())
        {
            let dest = self.state.runtime_root.join("bin").join(pack.subdir());
            self.spawn_asset_download(pack.display_name(), asset, None, dest, false, true);
        } else {
            self.spawn_update_check(Some(pack));
        }
    }

    fn spawn_update_check(&mut self, auto_pack: Option<Pack>) {
        if self.state.updates.checking || self.state.updates.downloading {
            return;
        }
        self.update_cancel.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.update_cancel);
        let tx = self.tx.clone();
        let hwnd_raw = self.hwnd.0 as usize;
        let root = self.state.runtime_root.clone();

        self.state.updates.checking = true;
        self.state.updates.downloading = auto_pack.is_some();
        if auto_pack.is_some() {
            self.state.invalidate_preparation();
        }
        self.state.updates.last_error = None;
        self.state.updates.progress = 0.25;
        self.state.updates.status_line =
            "Querying https://git.gtahub.st/api/v1/repos/HellzYeahh/PegasusVI/releases ..."
                .to_owned();
        self.state.busy_label = Some("Checking GTAHub...".to_owned());
        self.state
            .set_toast(ToastTone::Info, "Checking GTAHub releases (on-demand)...");

        self.spawn_background("launcher-update-check", move || {
            let res = updater::fetch_gtahub_releases(&cancel);
            match (&res, auto_pack) {
                (Ok(releases), Some(pack)) => {
                    let rel = updater::select_latest_release(releases);
                    let asset = rel.and_then(|r| r.pack_asset(pack).cloned());
                    let _ = tx.send(WorkerEvent::UpdateCheckDone(Ok(releases.clone())));
                    if let Some(a) = asset {
                        let dest = root.join("bin").join(pack.subdir());
                        let tx_p = tx.clone();
                        let apply_res = updater::download_and_apply_asset_with_context(
                            &root,
                            &a,
                            Some(releases),
                            None,
                            &dest,
                            false,
                            true,
                            &cancel,
                            |st, pr| {
                                let _ = tx_p.send(WorkerEvent::UpdateProgress {
                                    status: st.to_owned(),
                                    progress: pr,
                                });
                                unsafe {
                                    let _ = PostMessageW(
                                        Some(HWND(hwnd_raw as *mut _)),
                                        WM_APP_WORKER,
                                        WPARAM(0),
                                        LPARAM(0),
                                    );
                                }
                            },
                        )
                        .map_err(|e| e.to_string());
                        let _ = tx.send(WorkerEvent::UpdateApplyDone {
                            kind: pack.display_name(),
                            result: apply_res,
                        });
                    } else {
                        let _ = tx.send(WorkerEvent::UpdateApplyDone {
                            kind: pack.display_name(),
                            result: Err(format!(
                                "No matching {} ZIP asset found in latest release.",
                                pack.display_name()
                            )),
                        });
                    }
                }
                _ => {
                    let _ = tx.send(WorkerEvent::UpdateCheckDone(res.map_err(|e| e.to_string())));
                }
            }
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(hwnd_raw as *mut _)),
                    WM_APP_WORKER,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        });
        self.invalidate();
    }

    fn spawn_asset_download(
        &mut self,
        kind: &'static str,
        asset: updater::ReleaseAsset,
        sums_asset: Option<updater::ReleaseAsset>,
        dest_root: PathBuf,
        create_snapshot: bool,
        strip_common_root: bool,
    ) {
        if self.state.updates.downloading {
            return;
        }
        self.update_cancel.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.update_cancel);
        let root = self.state.runtime_root.clone();
        let prefetched = self.state.updates.releases.clone();
        let tx = self.tx.clone();
        let hwnd_raw = self.hwnd.0 as usize;

        self.state.updates.downloading = true;
        self.state.invalidate_preparation();
        self.state.updates.last_error = None;
        self.state.updates.progress = 0.02;
        self.state.updates.status_line = format!("Starting {kind} download ({})...", asset.name);
        self.state.busy_label = Some(format!("Installing {kind}..."));

        self.spawn_background("launcher-download", move || {
            let tx_p = tx.clone();
            let prefetched_slice = (!prefetched.is_empty()).then_some(prefetched.as_slice());
            let res = updater::download_and_apply_asset_with_context(
                &root,
                &asset,
                prefetched_slice,
                sums_asset.as_ref(),
                &dest_root,
                create_snapshot,
                strip_common_root,
                &cancel,
                |status, progress| {
                    let _ = tx_p.send(WorkerEvent::UpdateProgress {
                        status: status.to_owned(),
                        progress,
                    });
                    unsafe {
                        let _ = PostMessageW(
                            Some(HWND(hwnd_raw as *mut _)),
                            WM_APP_WORKER,
                            WPARAM(0),
                            LPARAM(0),
                        );
                    }
                },
            )
            .map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::UpdateApplyDone { kind, result: res });
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(hwnd_raw as *mut _)),
                    WM_APP_WORKER,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        });
        self.invalidate();
    }

    fn drain_worker_events(&mut self) {
        let mut dirty = false;
        while let Ok(ev) = self.rx.try_recv() {
            // Background startup results must never dismiss a picker or own a UI job.
            if !matches!(
                ev,
                WorkerEvent::RebarReady(..)
                    | WorkerEvent::GraphicsReady(_)
                    | WorkerEvent::GeometryReady(..)
            ) {
                self.dismiss_picker();
            }
            dirty = true;
            match ev {
                WorkerEvent::GraphicsReady(factory) => {
                    if !self.state.closing {
                        self.use_normal_target(factory);
                    }
                }
                WorkerEvent::RebarReady(adapter, result) => {
                    if !self.state.closing && self.state.hardware.pending_rebar == Some(adapter) {
                        self.state.finish_rebar(result);
                    }
                }
                WorkerEvent::Preparing(p) => self.state.prepare.update(p),
                WorkerEvent::Prepared(outcome) => self.finish_prepare(outcome),
                WorkerEvent::GameExited => {
                    self.state.game_running = false;
                    self.state.invalidate_preparation();
                    self.refresh_settings();
                    self.state.refresh_diagnostics();
                    let pieces = &self.state.hyperion.status.pieces;
                    if pieces.learning_enabled
                        || pieces.pack_count > 0
                        || pieces.staged_capture_files > 0
                        || pieces.pieces_dir.is_dir()
                    {
                        let root = self.state.runtime_root.clone();
                        let game_dir = self.state.config.game_dir.clone();
                        let codec = self.state.hyperion.selected_codec;
                        let tx = self.tx.clone();
                        let hwnd = self.hwnd.0 as usize;
                        self.spawn_background("launcher-geometry-scan", move || {
                            let status = hyperion::scan_pieces_status_for_game(
                                &root,
                                game_dir.as_deref(),
                                codec,
                            );
                            preparation::notify(
                                hwnd,
                                &tx,
                                WorkerEvent::GeometryReady(Box::new(status), codec),
                            );
                        });
                    }
                    self.state.set_toast(
                        ToastTone::Info,
                        "Game closed. Settings & dossiers refreshed.",
                    );
                }
                WorkerEvent::WorkerFailed => self.worker_failed(),
                WorkerEvent::PrewarmProgress(mut p) => {
                    p.running = true; // retain exclusivity until the worker exits
                    self.state.prewarm = p;
                }
                WorkerEvent::PrewarmDone(res) => {
                    self.state.busy_label = None;
                    match res {
                        Ok(p) => {
                            let ok = p.completed_ok == Some(true);
                            self.state.prewarm = p;
                            self.state.shaders =
                                shaders::inspect_shader_cache(&self.state.runtime_root);
                            if ok {
                                self.state.set_toast(
                                    ToastTone::Success,
                                    "Offline shader pre-warm finished cleanly!",
                                );
                            } else {
                                self.state.set_toast(
                                    ToastTone::Warning,
                                    "Shader pre-warm stopped before completion.",
                                );
                            }
                        }
                        Err(e) => {
                            self.state.prewarm.running = false;
                            self.state
                                .set_toast(ToastTone::Error, format!("Pre-warm error: {e}"));
                        }
                    }
                }
                WorkerEvent::ShaderStatsReady(stats) => {
                    self.state.busy_label = None;
                    self.state.shaders = stats;
                    if self.state.prepare.outcome == Some(Outcome::Ready) {
                        self.refresh_settings();
                    } else if self.state.prepare.outcome.is_none() {
                        self.state
                            .set_toast(ToastTone::Info, "Shader cache stats updated.");
                    }
                }
                WorkerEvent::HyperionProgress(frame) => {
                    self.state.hyperion.record_progress(frame);
                }
                WorkerEvent::HyperionBakeDone {
                    exit_code,
                    status,
                    error,
                } => {
                    self.hyperion_ctrl_tx = None;
                    self.state.hyperion.running = false;
                    self.state.hyperion.paused = false;
                    self.state.hyperion.apply_completion_scan(*status);
                    let last_ev = self.state.hyperion.last_frame.as_ref().map(|f| f.event);
                    if let Some(err) = error {
                        self.state.hyperion.status_line = format!("Texture pack error · {err}");
                        self.state.set_toast(
                            ToastTone::Error,
                            format!("Texture pack bake failed: {err}"),
                        );
                    } else if last_ev == Some(BakeEventKind::Error) {
                        let msg = self
                            .state
                            .hyperion
                            .last_frame
                            .as_ref()
                            .map(|f| f.message.clone())
                            .unwrap_or_else(|| "bake error".to_owned());
                        self.state.set_toast(
                            ToastTone::Error,
                            format!("Texture pack bake failed: {msg}"),
                        );
                    } else if last_ev == Some(BakeEventKind::Cancelled) || exit_code == Some(4) {
                        self.state.hyperion.status_line =
                            "Cancelled · Finished packs saved, resume anytime".to_owned();
                        self.state.set_toast(
                            ToastTone::Info,
                            "Texture pack build cancelled — completed packs stay saved and ready.",
                        );
                    } else if exit_code == Some(0)
                        || (exit_code.is_none() && last_ev == Some(BakeEventKind::Complete))
                    {
                        let hs = &self.state.hyperion.status;
                        let line = hs.native_summary();
                        let tone = if hs.pieces.failed() || hs.badge != hyperion::PackBadge::Ready {
                            ToastTone::Warning
                        } else {
                            ToastTone::Success
                        };
                        self.state.hyperion.status_line = line.clone();
                        self.state.set_toast(tone, line);
                    } else {
                        self.state.hyperion.status_line = format!(
                            "Texture pack baker exited unexpectedly (code {:?})",
                            exit_code
                        );
                        self.state.set_toast(
                            ToastTone::Warning,
                            "Texture pack build stopped early. Click Resume Bake to continue.",
                        );
                    }
                }
                WorkerEvent::HyperionVerifyDone {
                    frame,
                    status,
                    error,
                } => {
                    self.hyperion_ctrl_tx = None;
                    self.state.hyperion.verifying = false;
                    if let Some(ref verified) = frame {
                        self.state.hyperion.observe_verification(verified);
                    }
                    self.state.hyperion.apply_completion_scan(*status);
                    if let Some(err) = error {
                        self.state.hyperion.status_line = format!("Verify stopped · {err}");
                        self.state.set_toast(ToastTone::Warning, err);
                    } else if let Some(f) = frame {
                        let tone = match f.event {
                            BakeEventKind::Checked
                                if f.check_ready == Some(true)
                                    && f.pieces_healthy != Some(false)
                                    && f.pieces_corrupt.unwrap_or(0) == 0 =>
                            {
                                ToastTone::Success
                            }
                            BakeEventKind::PiecesVerified
                                if f.pieces_healthy == Some(true)
                                    && f.pieces_corrupt.unwrap_or(0) == 0 =>
                            {
                                ToastTone::Success
                            }
                            BakeEventKind::Error => ToastTone::Error,
                            _ => ToastTone::Warning,
                        };
                        let hs = &self.state.hyperion.status;
                        let line = if tone == ToastTone::Success && hs.textures_ready() {
                            format!("Verified · {}", hs.native_summary())
                        } else {
                            f.status_line()
                        };
                        self.state.hyperion.status_line = line.clone();
                        self.state.hyperion.last_frame = Some(f);
                        self.state.set_toast(tone, line);
                    } else {
                        self.state.hyperion.status_line =
                            self.state.hyperion.status.native_summary();
                        self.state.set_toast(
                            ToastTone::Info,
                            format!(
                                "Verified texture packs: {}/{} ready.",
                                self.state.hyperion.status.ready_archives,
                                self.state.hyperion.status.total_archives
                            ),
                        );
                    }
                }
                WorkerEvent::HyperionClearDone { result, status } => {
                    self.state.busy_label = None;
                    self.state.hyperion.apply_scan(*status);
                    self.state.hyperion.last_frame = None;
                    match result {
                        Ok((removed, freed)) => {
                            self.state.hyperion.status_line =
                                self.state.hyperion.status.native_summary();
                            self.state.set_toast(
                                ToastTone::Success,
                                format!(
                                    "Cleared {removed} texture pack file(s) ({} freed). Zero-bake instant play active.",
                                    DiskSpaceEstimate::format_bytes(freed)
                                ),
                            );
                        }
                        Err(e) => {
                            self.state.hyperion.status_line = format!("Clear packs refused · {e}");
                            self.state
                                .set_toast(ToastTone::Error, format!("Clear packs failed: {e}"));
                        }
                    }
                }
                WorkerEvent::LearningDone(enabled, result) => {
                    self.state.busy_label = None;
                    if let Err(err) = result {
                        self.state.set_toast(ToastTone::Error, err);
                        continue;
                    }
                    let job = &mut self.state.hyperion;
                    let idle_summary = job.status_line == job.status.native_summary();
                    job.status.pieces.learning_enabled = enabled;
                    job.status.pieces.version = hyperion::next_scan_version();
                    if !enabled {
                        job.bake_mode = hyperion::HyperionBakeMode::TexturesOnly;
                    }
                    let summary = job.status.native_summary();
                    if idle_summary {
                        job.status_line = summary.clone();
                    }
                    let message = if !enabled {
                        "Learning off. Existing geometry packs stay available.".to_owned()
                    } else if job.status.textures_ready() {
                        summary
                    } else {
                        "Geometry learning on. Play to record eligible static geometry.".to_owned()
                    };
                    self.state.set_toast(ToastTone::Info, message);
                }
                WorkerEvent::GeometryReady(status, codec) => {
                    if !self.state.hyperion.is_busy()
                        && codec == self.state.hyperion.selected_codec
                        && status.version > self.state.hyperion.status.pieces.version
                    {
                        let idle_summary = self.state.hyperion.status_line
                            == self.state.hyperion.status.native_summary();
                        self.state.hyperion.status.pieces = *status;
                        if idle_summary {
                            self.state.hyperion.status_line =
                                self.state.hyperion.status.native_summary();
                        }
                    }
                }
                WorkerEvent::HyperionStatusReady(status) => {
                    self.state.hyperion.apply_scan(*status);
                    if !self.state.hyperion.is_busy() {
                        self.state.hyperion.status_line =
                            self.state.hyperion.status.native_summary();
                        self.state.set_toast(
                            ToastTone::Info,
                            format!(
                                "Texture pack status refreshed: {}/{} packs ready.",
                                self.state.hyperion.status.ready_archives,
                                self.state.hyperion.status.total_archives
                            ),
                        );
                    }
                }
                WorkerEvent::DirectStorageProgress { status, progress } => {
                    self.state.hyperion.ds_progress = progress;
                    self.state.hyperion.status_line = status;
                }
                WorkerEvent::DirectStorageDone {
                    result,
                    status,
                    health,
                } => {
                    self.state.hyperion.installing_ds = false;
                    self.state.health = *health;
                    self.state.health.refresh_rebar(&self.state.hardware);
                    self.state.hyperion.apply_scan(*status);
                    match result {
                        Ok(rep) => {
                            self.state.hyperion.ds_progress = 1.0;
                            if self.state.hyperion.selected_codec == PgtxCodec::Zlib
                                && self.state.hyperion.status.is_ds_1_4_ready()
                                && self.state.hyperion.status.badge == PackBadge::Absent
                            {
                                let rec = hyperion::default_native_bake_codec(
                                    &self.state.hyperion.status,
                                );
                                self.state.hyperion.selected_codec = rec;
                                self.state.hyperion.status.reestimate_disk(rec);
                            }
                            let msg = format!(
                                "DirectStorage 1.4.0 installed & SHA-256 verified ({} DLLs, {}…).",
                                rep.files_extracted,
                                &rep.sha256[..12.min(rep.sha256.len())]
                            );
                            self.state.hyperion.status_line = msg.clone();
                            self.state.set_toast(ToastTone::Success, msg);
                        }
                        Err(e) => {
                            self.state.hyperion.ds_progress = 0.0;
                            self.state.hyperion.status_line =
                                format!("DirectStorage 1.4.0 install failed · {e}");
                            self.state.set_toast(
                                ToastTone::Error,
                                format!("DirectStorage 1.4.0 install failed: {e}"),
                            );
                        }
                    }
                }
                WorkerEvent::HealthRescanDone { hw, health } => {
                    self.state.busy_label = None;
                    self.state.hardware = *hw;
                    self.state.refresh_display_title();
                    self.state.health = *health;
                    self.state.invalidate_preparation();
                    self.refresh_settings();
                    self.state.refresh_upscaler_flags();
                    self.state.refresh_hyperion_status();
                    self.state.set_toast(
                        ToastTone::Success,
                        format!(
                            "PC check complete · {} of {} checks passed.",
                            self.state.health.ok_count,
                            self.state.health.items.len()
                        ),
                    );
                }
                WorkerEvent::SaveBackupDone(res) => {
                    self.state.busy_label = None;
                    self.state.saves = saves_mods::inspect_saves(&self.state.runtime_root);
                    match res {
                        Ok(Some((dir, n))) => self.state.set_toast(
                            ToastTone::Success,
                            format!(
                                "Backed up {n} save files (SHA-256 verified) -> {}",
                                dir.file_name()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("backups")
                            ),
                        ),
                        Ok(None) => self
                            .state
                            .set_toast(ToastTone::Info, "No active save files to back up."),
                        Err(e) => self
                            .state
                            .set_toast(ToastTone::Error, format!("Save backup failed: {e}")),
                    }
                }
                WorkerEvent::Setup(event) => self.on_setup_event(event),
                WorkerEvent::UpdateCheckDone(res) => {
                    self.state.updates.checking = false;
                    if res.is_err() {
                        self.state.updates.downloading = false;
                    }
                    if !self.state.updates.downloading {
                        self.state.busy_label = None;
                    }
                    let now_disp = runtime::format_timestamp_display(std::time::SystemTime::now());
                    self.state.config.last_update_check = now_disp.clone();
                    let _ = self.state.config.save(&self.state.runtime_root);
                    self.state.updates.latest_checked_display = Some(now_disp);
                    match res {
                        Ok(releases) => {
                            self.state.updates.releases = releases;
                            self.state.updates.progress = 1.0;
                            self.state.updates.last_error = None;
                            if self.state.has_newer_release() {
                                let tag = self
                                    .state
                                    .latest_release()
                                    .map(|r| r.tag_name.clone())
                                    .unwrap_or_else(|| "newer".to_owned());
                                self.state.updates.status_line = format!(
                                    "New release {tag} available on GTAHub (SHA-256 ready)."
                                );
                                self.state.set_toast(
                                    ToastTone::Success,
                                    format!("Update {tag} found on GTAHub!"),
                                );
                            } else {
                                self.state.updates.status_line = format!(
                                    "You are running the latest PegasusVI v{}.",
                                    pegasus_core::VERSION
                                );
                                self.state.set_toast(
                                    ToastTone::Success,
                                    "Checked GTAHub — PegasusVI is up to date.",
                                );
                            }
                        }
                        Err(e) => {
                            self.state.updates.progress = 0.0;
                            self.state.updates.last_error =
                                Some(format!("GTAHub check failed: {e}"));
                            self.state
                                .set_toast(ToastTone::Error, format!("Update check failed: {e}"));
                        }
                    }
                }
                WorkerEvent::UpdateProgress { status, progress } => {
                    self.state.updates.downloading = true;
                    self.state.updates.status_line = status;
                    self.state.updates.progress = progress;
                }
                WorkerEvent::UpdateApplyDone { kind, result } => {
                    self.state.updates.downloading = false;
                    self.state.busy_label = None;
                    self.state.updates.snapshots =
                        updater::list_rollback_snapshots(&self.state.runtime_root);
                    self.state.refresh_upscaler_flags();
                    self.state.health = health::run_health_checks(
                        &self.state.runtime_root,
                        &self.state.config,
                        &self.state.hardware,
                    );
                    match result {
                        Ok(rep) => {
                            self.state.updates.progress = 1.0;
                            self.state.updates.last_error = None;
                            let snap_note = rep
                                .snapshot_id
                                .as_deref()
                                .map(|id| format!(", backup {id}"))
                                .unwrap_or_default();
                            let msg = format!(
                                "{kind} ({}) installed ({} files, SHA-256 {}...{snap_note}){}",
                                rep.asset_name,
                                rep.files_extracted,
                                &rep.sha256[..12.min(rep.sha256.len())],
                                if rep.self_updated {
                                    " — restart launcher to load updated UI"
                                } else {
                                    ""
                                }
                            );
                            self.state.updates.status_line = msg.clone();
                            self.state.set_toast(ToastTone::Success, msg);
                        }
                        Err(e) => {
                            self.state.updates.progress = 0.0;
                            self.state.updates.last_error = Some(e.clone());
                            self.state
                                .set_toast(ToastTone::Error, format!("{kind} failed: {e}"));
                        }
                    }
                }
                WorkerEvent::SnapshotCreated(res) => {
                    self.state.snapshot_busy = false;
                    self.state.busy_label = None;
                    self.state.updates.snapshots =
                        updater::list_rollback_snapshots(&self.state.runtime_root);
                    match res {
                        Ok(snap) => self.state.set_toast(
                            ToastTone::Success,
                            format!(
                                "Created rollback snapshot {} ({} files).",
                                snap.id, snap.file_count
                            ),
                        ),
                        Err(e) => self
                            .state
                            .set_toast(ToastTone::Error, format!("Snapshot failed: {e}")),
                    }
                }
                WorkerEvent::SnapshotRestored(res) => {
                    self.state.snapshot_busy = false;
                    self.state.busy_label = None;
                    match res {
                        Ok((id, n)) => self.state.set_toast(
                            ToastTone::Success,
                            format!(
                                "Restored snapshot {id} ({n} files). Restart launcher if updated."
                            ),
                        ),
                        Err(e) => self
                            .state
                            .set_toast(ToastTone::Error, format!("Rollback failed: {e}")),
                    }
                }
            }
        }
        if dirty {
            self.invalidate();
            if self.state.closing && !self.state.worker_active() {
                // The last terminal event is sent after the child is reaped.
                unsafe {
                    let _ = PostMessageW(Some(self.hwnd), WM_CLOSE, WPARAM(0), LPARAM(0));
                }
            }
        }
    }
}

/// Focuses an existing PegasusVI Launcher window if already running.
pub fn focus_existing_instance() {
    // SAFETY: Standard Win32 window lookup and foreground activation.
    unsafe {
        if let Ok(hwnd) = FindWindowW(WINDOW_CLASS_NAME, PCWSTR::null())
            && IsWindowVisible(hwnd).as_bool()
        {
            if IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_RESTORE);
            }
            let _ = SetForegroundWindow(hwnd);
        }
    }
}

/// Creates and runs the native Win32 + Direct2D Obsidian & Gold launcher window.
pub fn run_gui_window(runtime_root: PathBuf) -> Result<()> {
    startup::run(runtime_root)
}

// Native dialogs can dispatch messages while a command still borrows the app.
// Coalesce these requests until the outer callback returns, without posting a
// stream of retry messages into the dialog's nested message pump.
struct WindowData {
    app: RefCell<WindowApp>,
    presented: Cell<bool>,
    size: Cell<Option<(u32, u32)>>,
    dpi: Cell<Option<u32>>,
    repaint: Cell<bool>,
    workers: Cell<bool>,
}

impl WindowData {
    fn paint_or_preserve(&self, dirty: RECT) -> bool {
        if let Ok(mut app) = self.app.try_borrow_mut() {
            self.presented.set(app.render(dirty));
        } else {
            // A nested dialog still owns the app. Leave the last good pixels intact.
            self.repaint.set(true);
        }
        self.presented.get()
    }

    fn flush_deferred(&self) {
        if (self.repaint.get()
            || self.workers.get()
            || self.dpi.get().is_some()
            || self.size.get().is_some())
            && let Ok(mut app) = self.app.try_borrow_mut()
        {
            if let Some(dpi) = self.dpi.take() {
                app.dismiss_picker();
                app.dpi = dpi.max(96) as f32;
                app.clock.refresh_hz = pacing::refresh_rate(app.hwnd);
                app.discard_target();
                app.invalidate();
            }
            if let Some((w, h)) = self.size.take() {
                app.on_resize(w, h);
            }
            if self.workers.replace(false) {
                app.drain_worker_events();
            }
            if self.repaint.replace(false) {
                app.invalidate();
            }
        }
    }
}

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: The startup guard owns the box until after the last callback returns.
    if msg == WM_NCDESTROY {
        unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0) };
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *const WindowData;
    let data = unsafe { ptr.as_ref() };
    let result = unsafe { dispatch(hwnd, msg, wparam, lparam, data) };
    if let Some(data) = data
        && msg != WM_DESTROY
    {
        data.flush_deferred();
    }
    result
}

unsafe fn dispatch(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
    data: Option<&WindowData>,
) -> LRESULT {
    if msg == WM_GETMINMAXINFO {
        let mmi = lparam.0 as *mut MINMAXINFO;
        if !mmi.is_null() {
            let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96);
            let scale = dpi as f32 / 96.0;
            // The minimum layout is a client size in DIPs, excluding the window frame.
            let mut bounds = RECT {
                right: (960.0 * scale).round() as i32,
                bottom: (648.0 * scale).round() as i32,
                ..Default::default()
            };
            unsafe {
                if AdjustWindowRectExForDpi(
                    &mut bounds,
                    WS_OVERLAPPEDWINDOW,
                    false,
                    WINDOW_EX_STYLE(0),
                    dpi,
                )
                .is_ok()
                {
                    (*mmi).ptMinTrackSize.x = bounds.right - bounds.left;
                    (*mmi).ptMinTrackSize.y = bounds.bottom - bounds.top;
                } else {
                    (*mmi).ptMinTrackSize.x = (theme::MIN_WIDTH as f32 * scale).round() as i32;
                    (*mmi).ptMinTrackSize.y = (theme::MIN_HEIGHT as f32 * scale).round() as i32;
                }
                if let Some(work) = startup::work_area(hwnd) {
                    let min = &mut (*mmi).ptMinTrackSize;
                    min.x = min.x.min(work.right - work.left);
                    min.y = min.y.min(work.bottom - work.top);
                }
            }
        }
        return LRESULT(0);
    }

    if msg == WM_ERASEBKGND {
        if let Some(data) = data
            && data.app.try_borrow().is_err()
        {
            data.repaint.set(true);
        }
        if data.is_none_or(|data| !data.presented.get()) {
            let mut client = RECT::default();
            if unsafe { GetClientRect(hwnd, &mut client) }.is_ok() {
                startup::fill_dark(HDC(wparam.0 as _), &client);
            }
        }
        return LRESULT(1);
    }

    if let Some(data) = data {
        let cell = &data.app;
        match msg {
            WM_DISPLAYCHANGE | WM_EXITSIZEMOVE => {
                if let Ok(mut app) = cell.try_borrow_mut() {
                    app.clock.refresh_hz = pacing::refresh_rate(hwnd);
                    app.invalidate();
                }
            }
            WM_SHOWWINDOW | WM_ACTIVATE | WM_SETTINGCHANGE => {
                if let Ok(mut app) = cell.try_borrow_mut() {
                    if msg == WM_SETTINGCHANGE {
                        app.animations_enabled = client_animations_enabled();
                        app.invalidate();
                    }
                    if !app.animations_enabled
                        || (msg != WM_SETTINGCHANGE && wparam.0 & 0xffff == 0)
                    {
                        app.dismiss_picker();
                        app.stop_animation();
                    } else {
                        app.invalidate();
                    }
                }
            }
            WM_MOUSELEAVE | WM_CANCELMODE => {
                if let Ok(mut app) = cell.try_borrow_mut() {
                    if msg == WM_CANCELMODE {
                        app.dismiss_picker();
                    }
                    app.cancel_pointer();
                }
                if msg == WM_MOUSELEAVE {
                    return LRESULT(0);
                }
            }
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                unsafe { BeginPaint(hwnd, &mut ps) };
                if ps.rcPaint.right > ps.rcPaint.left
                    && ps.rcPaint.bottom > ps.rcPaint.top
                    && !unsafe { IsIconic(hwnd) }.as_bool()
                    && !data.paint_or_preserve(ps.rcPaint)
                {
                    startup::fill_dark(ps.hdc, &ps.rcPaint);
                }
                unsafe {
                    let _ = EndPaint(hwnd, &ps);
                }
                return LRESULT(0);
            }
            WM_SIZE => {
                let w = (lparam.0 & 0xFFFF) as u32;
                let h = ((lparam.0 >> 16) & 0xFFFF) as u32;
                data.size.set(Some((w, h)));
                return LRESULT(0);
            }
            WM_DPICHANGED => {
                let new_dpi = (wparam.0 & 0xFFFF) as u32;
                data.dpi.set(Some(new_dpi));
                data.flush_deferred();
                let suggested = lparam.0 as *const RECT;
                if !suggested.is_null() {
                    unsafe {
                        let r = *suggested;
                        let _ = windows::Win32::UI::WindowsAndMessaging::SetWindowPos(
                            hwnd,
                            None,
                            r.left,
                            r.top,
                            r.right - r.left,
                            r.bottom - r.top,
                            windows::Win32::UI::WindowsAndMessaging::SWP_NOZORDER
                                | windows::Win32::UI::WindowsAndMessaging::SWP_NOACTIVATE,
                        );
                    }
                }
                return LRESULT(0);
            }
            WM_MOUSEMOVE => {
                let x = (lparam.0 as i32) << 16 >> 16;
                let y = (lparam.0 as i32) >> 16;
                if let Ok(mut app) = cell.try_borrow_mut() {
                    app.on_mouse_move(x, y);
                }
                return LRESULT(0);
            }
            WM_SETCURSOR => {
                if (lparam.0 & 0xFFFF) == 1 {
                    let is_hand = cell
                        .try_borrow()
                        .map(|a| a.motion.hover.is_some())
                        .unwrap_or(false);
                    unsafe {
                        if let Ok(cur) =
                            LoadCursorW(None, if is_hand { IDC_HAND } else { IDC_ARROW })
                        {
                            SetCursor(Some(cur));
                        }
                    }
                    return LRESULT(1);
                }
            }
            WM_LBUTTONDOWN | WM_LBUTTONUP => {
                let x = (lparam.0 as i32) << 16 >> 16;
                let y = (lparam.0 as i32) >> 16;
                if let Ok(mut app) = cell.try_borrow_mut() {
                    app.on_button(x, y, msg == WM_LBUTTONDOWN);
                }
                return LRESULT(0);
            }
            WM_MOUSEWHEEL => {
                let wheel = ((wparam.0 >> 16) as u16) as i16;
                let delta = -(wheel as f32 / 120.0) * 56.0;
                if let Ok(mut app) = cell.try_borrow_mut()
                    && !app.state.has_modal()
                {
                    app.scroll(delta);
                }
                return LRESULT(0);
            }
            WM_KEYDOWN => {
                let vk = wparam.0 as u16;
                if let Ok(mut app) = cell.try_borrow_mut() {
                    if app.state.closing {
                        return LRESULT(0);
                    }
                    if app.state.hyperion.native_bake_prompt.is_some() {
                        if let Some(action) =
                            bake_prompt_key(vk, lparam.0 & (1 << 30) != 0, &app.hits)
                        {
                            app.handle_action(action);
                        }
                        return LRESULT(0);
                    }
                    if app.state.setup.visible() {
                        if lparam.0 & (1 << 30) == 0 {
                            app.setup_key(vk);
                        }
                        return LRESULT(0);
                    }
                    if app.state.picker.is_some()
                        && (lparam.0 & (1 << 30) != 0 || app.picker_key(vk))
                    {
                        return LRESULT(0);
                    }
                    match vk {
                        x if x == VK_HOME.0 => app.scroll(-f32::MAX),
                        x if x == VK_END.0 => app.scroll(f32::MAX),
                        x if x == VK_PRIOR.0 || x == VK_NEXT.0 => {
                            if let Some(rt) = &app.rt {
                                let height = unsafe { rt.GetSize() }.height;
                                let view = super::render::viewport(&app.state, height);
                                let step = (view.end - view.start - 56.0).max(56.0);
                                app.scroll(if x == VK_NEXT.0 { step } else { -step });
                            }
                        }
                        x if x == VK_1.0 => app.handle_action(ActionId::SelectTab(Tab::Play)),
                        x if x == VK_2.0 => app.handle_action(ActionId::SelectTab(Tab::Health)),
                        x if x == VK_3.0 => app.handle_action(ActionId::SelectTab(Tab::Shaders)),
                        x if x == VK_4.0 => app.handle_action(ActionId::SelectTab(Tab::ModsSaves)),
                        x if x == VK_5.0 => {
                            app.handle_action(ActionId::SelectTab(Tab::Diagnostics))
                        }
                        x if x == VK_6.0 => {
                            app.handle_action(ActionId::SelectTab(Tab::CrashDoctor))
                        }
                        x if x == VK_7.0 => app.handle_action(ActionId::SelectTab(Tab::Updates)),
                        x if x == VK_TAB.0 => {
                            let next =
                                Tab::ALL[(app.state.active_tab.index() + 1) % Tab::ALL.len()];
                            app.handle_action(ActionId::SelectTab(next));
                        }
                        x if x == VK_RETURN.0 && lparam.0 & (1 << 30) == 0 => {
                            if let Some(i) = app.state.launch_shortcut(&app.hits) {
                                app.motion.tap(i, Instant::now());
                                app.handle_action(ActionId::LaunchGame);
                            }
                        }
                        x if x == VK_ESCAPE.0
                            && app.state.active_tab == Tab::Play
                            && app.state.quick_page.is_some() =>
                        {
                            app.handle_action(ActionId::SelectTab(Tab::Play));
                        }
                        x if x == VK_ESCAPE.0 => {
                            let mut changed = false;
                            if app.state.confirm_clear_cache {
                                app.state.confirm_clear_cache = false;
                                changed = true;
                            }
                            if app.state.hyperion.confirm_clear {
                                app.state.hyperion.confirm_clear = false;
                                changed = true;
                            }
                            if changed {
                                app.invalidate();
                            }
                        }
                        _ => {}
                    }
                }
                return LRESULT(0);
            }
            WM_APP_WORKER => {
                data.workers.set(true);
                return LRESULT(0);
            }
            WM_ACTIVATEAPP if wparam.0 == 0 => {
                if let Ok(mut app) = cell.try_borrow_mut() {
                    app.dismiss_picker();
                    app.stop_animation();
                    app.cancel_pointer();
                }
            }
            WM_ACTIVATEAPP if wparam.0 != 0 => {
                // ShowWindow activates synchronously. Initial settings were just loaded.
                if let Ok(mut app) = cell.try_borrow_mut()
                    && !app.starting
                {
                    app.state.refresh_display_title();
                    if !app.state.worker_active() && !app.state.game_running {
                        app.refresh_settings();
                    }
                    app.invalidate();
                }
            }
            WM_CLOSE => {
                let Ok(mut app) = cell.try_borrow_mut() else {
                    return LRESULT(0);
                };
                app.stop_animation();
                if app.state.worker_active() {
                    // Do not destroy a window that owns a writer or child pipes.
                    // Cancellation is cooperative, including when paused.
                    app.state.closing = true;
                    app.control_prepare(Control::Cancel);
                    app.cancel_hyperion_jobs();
                    app.cancel_setup_download();
                    app.prewarm_cancel.store(true, Ordering::Relaxed);
                    app.update_cancel.store(true, Ordering::Relaxed);
                    app.invalidate();
                    return LRESULT(0);
                }
            }
            WM_DESTROY => {
                data.size.set(None);
                data.dpi.set(None);
                data.workers.set(false);
                data.repaint.set(false);
                if let Ok(mut app) = cell.try_borrow_mut() {
                    app.stop_animation();
                    app.control_prepare(Control::Cancel);
                    app.cancel_hyperion_jobs();
                    app.prewarm_cancel.store(true, Ordering::Relaxed);
                    app.update_cancel.store(true, Ordering::Relaxed);
                    let _ = app.state.config.save(&app.state.runtime_root);
                    app.discard_target();
                }
                unsafe { PostQuitMessage(0) };
                return LRESULT(0);
            }
            _ => {}
        }
    }

    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page_hits() -> Vec<HitBox> {
        use crate::ui::{render::HEADER_H, widgets::rect};
        let mut hits: Vec<_> = Tab::ALL
            .into_iter()
            .map(|tab| {
                let x = tab.index() as f32 * 160.0;
                HitBox {
                    rect: rect(x, theme::TOPBAR_H, x + 160.0, HEADER_H),
                    action: ActionId::SelectTab(tab),
                    enabled: true,
                }
            })
            .collect();
        hits.push(HitBox {
            rect: rect(0.0, HEADER_H, 160.0, HEADER_H + 100.0),
            action: ActionId::LaunchGame,
            enabled: true,
        });
        hits
    }

    #[test]
    fn two_tab_clicks_before_repaint_keep_only_navigation() {
        let mut hits = page_hits();
        let mut motion = Motion::default();
        let mut pressed = None;
        for tab in [Tab::Health, Tab::Shaders] {
            let point = (tab.index() as i32 * 160 + 80, theme::TOPBAR_H as i32 + 10);
            motion.hover = HitBox::pick(&hits, point, 96.0);
            assert_eq!(button_action(&hits, &mut pressed, &mut motion, true), None);
            assert_eq!(
                button_action(&hits, &mut pressed, &mut motion, false),
                Some(ActionId::SelectTab(tab))
            );
            clear_page_input(&mut hits, &mut pressed, &mut motion);
            assert_eq!(hits.len(), Tab::ALL.len());
            assert_eq!(
                HitBox::pick(
                    &hits,
                    (80, super::super::render::HEADER_H as i32 + 10),
                    96.0
                ),
                None
            );
            assert!(pressed.is_none() && motion.down.is_none() && motion.hover.is_none());
        }
    }

    #[test]
    fn scroll_cancels_pending_press_and_rejects_invalid_navigation() {
        let mut hits = page_hits();
        let mut motion = Motion::default();
        let mut pressed = None;
        motion.hover = Some(Tab::ALL.len());
        button_action(&hits, &mut pressed, &mut motion, true);
        clear_page_input(&mut hits, &mut pressed, &mut motion);
        assert!(pressed.is_none() && motion.down.is_none() && motion.hover.is_none());
        motion.hover = HitBox::pick(&hits, (80, theme::TOPBAR_H as i32 + 10), 96.0);
        assert_eq!(motion.hover, Some(0));
        assert_eq!(button_action(&hits, &mut pressed, &mut motion, false), None);
        hits[1].enabled = false;
        clear_page_input(&mut hits, &mut pressed, &mut motion);
        assert!(hits.is_empty());
        hits = page_hits();
        hits.swap(0, 1);
        clear_page_input(&mut hits, &mut pressed, &mut motion);
        assert!(hits.is_empty());
    }

    #[test]
    fn bake_enter_requires_a_fresh_press_and_a_visible_enabled_confirmation() {
        use ActionId::{CancelNativeRenderBake, ConfirmNativeRenderBake, PromptNativeRenderBake};
        let enter = |hits: &[HitBox]| bake_prompt_key(VK_RETURN.0, false, hits);
        assert_eq!(enter(&[]), None);
        assert_eq!(
            bake_prompt_key(VK_ESCAPE.0, false, &[]),
            Some(CancelNativeRenderBake)
        );
        let mut hits = vec![HitBox {
            rect: Default::default(),
            action: PromptNativeRenderBake,
            enabled: true,
        }];
        assert_eq!(enter(&hits), None);
        hits[0].action = ConfirmNativeRenderBake;
        hits[0].enabled = false;
        assert_eq!(enter(&hits), None);
        hits[0].enabled = true;
        assert_eq!(bake_prompt_key(VK_RETURN.0, true, &hits), None);
        assert_eq!(enter(&hits), Some(ConfirmNativeRenderBake));

        let mut pressed = Some(ConfirmNativeRenderBake);
        let mut motion = Motion::default();
        motion.hover = Some(0);
        motion.down = Some(0);
        clear_input(&mut hits, &mut pressed, &mut motion);
        assert!(hits.is_empty() && pressed.is_none());
        assert_eq!(enter(&hits), None);
        assert!(motion.hover.is_none() && motion.down.is_none());
    }

    #[test]
    fn stale_xess_rates_cannot_pass_the_save_guard() {
        use FrameGenPreset::{Off, X2, X3, X4, X5, X6};
        let files = health::XessFiles {
            fg: true,
            xell: true,
            sr: false,
        };
        let guard = |vendor, rate| fg_rate_warning(Provider::Xess, vendor, files, rate);
        for rate in [Off, X2] {
            assert!(guard(GpuVendor::Nvidia, rate).is_none());
        }
        assert!(guard(GpuVendor::Other(0), X3).is_some());
        assert!(guard(GpuVendor::Intel, X4).is_none());
        for rate in [X5, X6] {
            assert!(guard(GpuVendor::Intel, rate).is_some());
            assert!(fg_rate_warning(Provider::Dlss, GpuVendor::Intel, files, rate).is_none());
        }
        let missing = health::XessFiles { fg: false, ..files };
        assert!(fg_rate_warning(Provider::Xess, GpuVendor::Intel, missing, Off).is_none());
        assert!(
            fg_rate_warning(Provider::Xess, GpuVendor::Intel, missing, X2)
                .unwrap()
                .contains("libxess_fg.dll")
        );
    }
}
