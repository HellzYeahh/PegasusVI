//! Shared Direct2D rendering pipeline for all 7 PegasusVI Launcher tabs.
//!
//! Used identically by both the live Win32 `ID2D1HwndRenderTarget` and the zero-popup
//! `--render-preview` `CreateWicBitmapRenderTarget` PNG exporter.

use pegasus_hyperion::{BakeScope, CompressionLevel, PgtxCodec};
use windows::Win32::Graphics::Direct2D::Common::D2D_RECT_F;
use windows::Win32::Graphics::Direct2D::{
    D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, ID2D1Bitmap, ID2D1Factory, ID2D1RenderTarget,
    ID2D1SolidColorBrush,
};

use crate::crash_doctor::DiagnosisSeverity;
use crate::diagnostics::DossierKind;
use crate::hardware::{GpuVendor, VramTier};
use crate::health::{HealthStatus, XessFiles};
use crate::hyperion::{DiskSpaceEstimate, PackBadge};
use crate::runtime::format_bytes;
use crate::settings_io::{
    ConsoleProfile, FrameGenPreset, HudMode, InquisitorSensitivity, MENU_TRANSPARENCIES, Provider,
    SCALE_PRESETS,
};
use crate::shaders::CacheFreshness;
use crate::shaders::prepare::{Control, Outcome};
use crate::theme;
use crate::ui::motion::Motion;
use crate::ui::widgets::{DrawCtx, TextStyles, mix, rect, rect_wh};
use crate::ui::{ActionId, HitBox, LauncherState, NativeBakePrompt, Tab, ToastTone};
use crate::updater;
use crate::updater::dlss_packs::Pack;

/// Returns the scroll limit in DIPs. Layout and hit testing share a fixed viewport.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_launcher(
    factory: &ID2D1Factory,
    rt: &ID2D1RenderTarget,
    text: &TextStyles,
    brush: &ID2D1SolidColorBrush,
    logo: Option<&ID2D1Bitmap>,
    state: &LauncherState,
    generator: Provider,
    width: f32,
    height: f32,
    hits: &mut Vec<HitBox>,
    motion: &mut Motion,
) -> f32 {
    hits.clear();
    let mut ctx = DrawCtx {
        factory,
        rt,
        text,
        brush,
        logo,
        motion,
        state,
        hits,
    };

    // Background obsidian canvas
    ctx.fill_rect(rect_wh(0.0, 0.0, width, height), theme::BG_OBSIDIAN);

    // Modal surfaces own the entire hit list, including the keyboard launch shortcut.
    if let Some(prompt) = state.hyperion.native_bake_prompt.as_ref() {
        draw_native_bake_prompt(&mut ctx, state, prompt, width, height);
        ctx.fade_in(rect_wh(0.0, 0.0, width, height));
        ctx.motion.finish(ctx.hits.len());
        return 0.0;
    }

    if state.setup.visible() {
        super::setup::draw(&mut ctx, state, width, height);
        ctx.fade_in(rect_wh(0.0, 0.0, width, height));
        ctx.motion.finish(ctx.hits.len());
        return 0.0;
    }

    // 1. Left navigation sidebar (fixed)
    draw_sidebar(&mut ctx, state, height);

    // 2. Top status header bar (fixed, right of sidebar)
    draw_topbar(&mut ctx, state, width);

    // 3. Scrollable main content viewport (clipped cleanly between topbar and bottom toast bar)
    let vp_left = theme::SIDEBAR_W;
    let vp_top = theme::TOPBAR_H;
    let vp_right = width;
    let vp_bottom = (height - theme::TOAST_H).max(vp_top + 60.0);
    let vp_rect = rect(vp_left, vp_top, vp_right, vp_bottom);

    let scroll = state.current_scroll();
    let content_x = vp_left + theme::CONTENT_PAD;
    let content_w = (vp_right - vp_left - theme::CONTENT_PAD * 2.0).max(520.0);
    let content_top = vp_top + 18.0 - scroll;

    // SAFETY: Balanced `PushAxisAlignedClip` / `PopAxisAlignedClip` on active render target.
    unsafe {
        ctx.rt
            .PushAxisAlignedClip(&vp_rect, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
    }

    let first_content_hit = ctx.hits.len();
    let content_bottom = match state.active_tab {
        Tab::Play => draw_play_tab(
            &mut ctx,
            state,
            generator,
            content_x,
            content_top,
            content_w,
        ),
        Tab::Health => draw_health_tab(&mut ctx, state, content_x, content_top, content_w),
        Tab::Shaders => draw_shaders_tab(&mut ctx, state, content_x, content_top, content_w),
        Tab::ModsSaves => draw_mods_saves_tab(&mut ctx, state, content_x, content_top, content_w),
        Tab::Diagnostics => {
            draw_diagnostics_tab(&mut ctx, state, content_x, content_top, content_w)
        }
        Tab::CrashDoctor => {
            draw_crash_doctor_tab(&mut ctx, state, content_x, content_top, content_w)
        }
        Tab::Updates => draw_updates_tab(&mut ctx, state, content_x, content_top, content_w),
    };

    let total_content_h = (content_bottom - content_top) + 36.0;
    let visible_h = (vp_bottom - vp_top).max(1.0);
    let max_scroll = (total_content_h - visible_h).max(0.0);

    ctx.fade_in(vp_rect);
    // Subtle right-edge scroll thumb when content overflows vertically.
    if max_scroll > 4.0 {
        let track_x = vp_right - 9.0;
        let track_top = vp_top + 8.0;
        let track_h = (visible_h - 16.0).max(40.0);
        let thumb_h = ((visible_h / total_content_h) * track_h).clamp(28.0, track_h);
        let frac = (scroll / max_scroll).clamp(0.0, 1.0);
        let thumb_y = track_top + frac * (track_h - thumb_h);
        ctx.fill_rounded(
            rect_wh(track_x, thumb_y, 4.0, thumb_h),
            2.0,
            theme::BORDER_STRONG,
        );
    }

    // SAFETY: Matches `PushAxisAlignedClip` above.
    unsafe {
        ctx.rt.PopAxisAlignedClip();
    }

    // Clip exactly the hits registered inside the viewport. An item scrolled
    // completely behind the fixed header or footer must not accept clicks.
    for hit in &mut ctx.hits[first_content_hit..] {
        if hit.rect.bottom <= vp_top || hit.rect.top >= vp_bottom {
            hit.enabled = false;
        } else {
            hit.rect.top = hit.rect.top.max(vp_top);
            hit.rect.bottom = hit.rect.bottom.min(vp_bottom);
        }
    }

    // 4. Bottom status toast bar (fixed)
    draw_toast_bar(&mut ctx, state, width, height);
    ctx.motion.finish(ctx.hits.len());

    max_scroll
}

fn draw_sidebar(ctx: &mut DrawCtx<'_>, state: &LauncherState, height: f32) {
    let w = theme::SIDEBAR_W;
    ctx.fill_rect(rect_wh(0.0, 0.0, w, height), theme::BG_SIDEBAR);
    ctx.line(w - 0.5, 0.0, w - 0.5, height, theme::BORDER_SUBTLE, 1.0);

    // Brand Crest Header
    ctx.draw_logo(20.0, 22.0, 48.0);
    ctx.draw_text(
        "PEGASUS VI",
        rect_wh(80.0, 22.0, 146.0, 24.0),
        &ctx.text.brand,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        &format!("v{} · NATIVE", pegasus_core::VERSION),
        rect_wh(80.0, 46.0, 142.0, 20.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );

    ctx.line(20.0, 88.5, w - 20.0, 88.5, theme::BORDER_SUBTLE, 1.0);
    ctx.draw_text(
        "COMMAND DECK",
        rect_wh(20.0, 98.0, w - 40.0, 18.0),
        &ctx.text.section_hdr,
        theme::TEXT_MUTED,
    );

    // 7 Sidebar Navigation Items
    let nav_top = 120.0;
    let item_h = 40.0;
    let stride = 45.0;
    let mut y = nav_top;
    for tab in Tab::ALL {
        let r = rect_wh(14.0, y, w - 28.0, item_h);
        let active = state.active_tab == tab;
        let action = ActionId::SelectTab(tab);
        let (_, fx) = ctx.control(r, action, true, active);
        let bg = mix(theme::BG_SIDEBAR, theme::HOVER_BG, fx.hover);
        ctx.fill_rounded(
            r,
            6.0,
            mix(
                mix(bg, theme::GOLD_WASH, fx.selection),
                theme::GOLD_DIM,
                0.35 * fx.press,
            ),
        );
        let label_col = mix(
            theme::TEXT_SECONDARY,
            theme::TEXT_PRIMARY,
            fx.hover.max(fx.selection),
        );
        let icon_col = mix(label_col, theme::GOLD_BRIGHT, fx.selection);

        ctx.draw_tab_icon(tab, r.left + 24.0, r.top + item_h * 0.5, icon_col);
        ctx.draw_text(
            tab.nav_label(),
            rect_wh(r.left + 44.0, r.top, r.right - r.left - 68.0, item_h),
            &ctx.text.body_semi,
            label_col,
        );

        // Live semantic dot indicators per tab
        let dot_color = match tab {
            Tab::Health => {
                if state.health.missing_count > 0 {
                    Some(theme::CRIMSON)
                } else if state.health.warn_count > 0 {
                    Some(theme::AMBER)
                } else {
                    Some(theme::EMERALD)
                }
            }
            Tab::Shaders => match state.shaders.freshness {
                CacheFreshness::WarmAndFresh => Some(theme::EMERALD),
                CacheFreshness::StaleExeNewer => Some(theme::AMBER),
                CacheFreshness::ColdMissing => Some(theme::TEXT_MUTED),
            },
            Tab::Diagnostics => {
                if state.config.d3d12_debug {
                    Some(theme::CRIMSON)
                } else if state.quick_settings.inquisitor_mode {
                    Some(theme::GOLD_BRIGHT)
                } else if state.quick_settings.visual_sentinel
                    || state.quick_settings.inquisitor_pause
                {
                    Some(theme::AMBER)
                } else {
                    Some(theme::EMERALD)
                }
            }
            Tab::CrashDoctor => match state.doctor.primary.severity {
                DiagnosisSeverity::Critical => Some(theme::CRIMSON),
                DiagnosisSeverity::Historical | DiagnosisSeverity::Warning => Some(theme::AMBER),
                DiagnosisSeverity::Healthy => Some(theme::EMERALD),
            },
            Tab::Updates if state.has_newer_release() => Some(theme::GOLD_BRIGHT),
            _ => None,
        };
        if let Some(col) = dot_color {
            ctx.fill_circle(r.right - 14.0, r.top + item_h * 0.5, 4.0, col);
        }

        y += stride;
    }
    ctx.fill_rounded(
        rect_wh(14.0, nav_top + 7.0 + stride * ctx.motion.rail(), 3.0, 26.0),
        1.5,
        theme::GOLD_BRIGHT,
    );

    ctx.draw_button(
        rect_wh(14.0, y + 7.0, w - 28.0, 36.0),
        "Easy Setup",
        ActionId::EasySetup,
        state.can_open_setup(),
        false,
    );
    y += 43.0;

    // Bottom Hardware Identity Card inside Sidebar
    let foot_h = 98.0;
    let foot_r = rect_wh(
        14.0,
        (height - foot_h - 14.0).max(y + 14.0),
        w - 28.0,
        foot_h,
    );
    ctx.fill_rounded(foot_r, 8.0, theme::CARD_BG);
    ctx.stroke_rounded(foot_r, 8.0, theme::BORDER_SUBTLE, 1.0);

    let (tier_bg, tier_bd, tier_fg) = match state.hardware.vram_tier {
        VramTier::HighVramResident24G => (theme::GOLD_WASH, theme::GOLD_DIM, theme::GOLD_BRIGHT),
        VramTier::Standard => (theme::EMERALD_BG, theme::EMERALD_BORDER, theme::EMERALD),
        VramTier::LowVramSurvival8G => (theme::AMBER_BG, theme::AMBER_BORDER, theme::AMBER),
    };
    ctx.draw_pill(
        rect_wh(
            foot_r.left + 10.0,
            foot_r.top + 10.0,
            foot_r.right - foot_r.left - 20.0,
            21.0,
        ),
        state.hardware.vram_tier.badge_label(),
        tier_bg,
        tier_bd,
        tier_fg,
    );
    ctx.draw_text(
        &state.hardware.short_gpu_badge(),
        rect_wh(
            foot_r.left + 12.0,
            foot_r.top + 38.0,
            foot_r.right - foot_r.left - 24.0,
            18.0,
        ),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        &format!(
            "{}T · {:.0} GiB RAM · {}",
            state.hardware.cpu_threads,
            state.hardware.ram_gib(),
            if state.hardware.has_clzero {
                "CLZERO"
            } else {
                "Auto-Patch"
            }
        ),
        rect_wh(
            foot_r.left + 12.0,
            foot_r.top + 57.0,
            foot_r.right - foot_r.left - 24.0,
            16.0,
        ),
        &ctx.text.caption,
        theme::TEXT_SECONDARY,
    );
    ctx.draw_text(
        "Direct2D Native · Zero WebView2",
        rect_wh(
            foot_r.left + 12.0,
            foot_r.top + 74.0,
            foot_r.right - foot_r.left - 24.0,
            16.0,
        ),
        &ctx.text.caption,
        theme::TEXT_MUTED,
    );
}

fn draw_topbar(ctx: &mut DrawCtx<'_>, state: &LauncherState, width: f32) {
    let x0 = theme::SIDEBAR_W;
    let h = theme::TOPBAR_H;
    ctx.fill_rect(rect_wh(x0, 0.0, width - x0, h), theme::BG_TOPBAR);
    ctx.line(x0, h - 0.5, width, h - 0.5, theme::BORDER_SUBTLE, 1.0);

    // Quick Launch CTA on top-right
    let compact = width < 1170.0;
    let launch_w = if compact { 102.0 } else { 132.0 };
    let launch_r = rect_wh(width - 24.0 - launch_w, 15.0, launch_w, 38.0);
    let can_launch = state.config.title_exe().is_some() && !state.prewarm.running;
    if state.game_running {
        ctx.draw_button(launch_r, "Playing", ActionId::LaunchGame, false, false);
    } else if state.active_tab != Tab::Play && state.prefer_play() {
        ctx.draw_gold_button(launch_r, "PLAY", ActionId::LaunchGame, can_launch, true);
    } else {
        ctx.draw_button(launch_r, "Play", ActionId::LaunchGame, can_launch, false);
    }

    // Hardware badge pill left of Quick Launch
    let hw_text = format!(
        "{} · {}",
        state.hardware.short_gpu_badge(),
        match state.hardware.rebar_gpu_upload {
            Some(true) => "ReBAR ON",
            Some(false) => "ReBAR OFF",
            None => "DX12",
        }
    );
    let badge_w = if compact { 182.0 } else { 216.0 };
    let badge_r = rect_wh(launch_r.left - 12.0 - badge_w, 20.0, badge_w, 28.0);
    ctx.draw_pill(
        badge_r,
        &hw_text,
        theme::SLATE_PILL_BG,
        theme::SLATE_PILL_BORDER,
        theme::TEXT_PRIMARY,
    );

    // Left: Active Tab Title & Subtitle
    let title_w = (badge_r.left - (x0 + 24.0) - 16.0).max(200.0);
    let title_x = x0 + 24.0 + 10.0 * ctx.motion.remaining();
    ctx.draw_text(
        state.active_tab.header_title(),
        rect_wh(title_x, 12.0, title_w, 26.0),
        &ctx.text.page_title,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        state.active_tab.header_subtitle(),
        rect_wh(title_x, 40.0, title_w, 18.0),
        &ctx.text.caption,
        theme::TEXT_SECONDARY,
    );
}

fn draw_toast_bar(ctx: &mut DrawCtx<'_>, state: &LauncherState, width: f32, height: f32) {
    let x0 = theme::SIDEBAR_W;
    let y0 = height - theme::TOAST_H;
    ctx.fill_rect(rect_wh(x0, y0, width - x0, theme::TOAST_H), theme::BG_TOAST);
    ctx.line(x0, y0 + 0.5, width, y0 + 0.5, theme::BORDER_SUBTLE, 1.0);

    let dot_col = match state.toast_tone {
        ToastTone::Info => theme::GOLD,
        ToastTone::Success => theme::EMERALD,
        ToastTone::Warning => theme::AMBER,
        ToastTone::Error => theme::CRIMSON,
    };
    ctx.fill_circle(x0 + 26.0, y0 + theme::TOAST_H * 0.5, 4.5, dot_col);
    let status = if state.prepare.active() {
        Some(state.prepare_status())
    } else if state.hyperion.is_busy() {
        Some(state.hyperion.status_line.clone())
    } else {
        None
    };
    ctx.draw_text(
        status.as_deref().unwrap_or(&state.toast_text),
        rect_wh(x0 + 40.0, y0, width - x0 - 282.0, theme::TOAST_H),
        &ctx.text.caption,
        theme::TEXT_SECONDARY,
    );

    let right_note = state
        .busy_label
        .as_deref()
        .unwrap_or("Obsidian & Gold · Portable x86-64");
    ctx.draw_text(
        right_note,
        rect_wh(width - 240.0, y0, 218.0, theme::TOAST_H),
        &ctx.text.body_right,
        theme::TEXT_MUTED,
    );
}

// =================================================================================================
// TAB 1: PLAY & QUICK CONFIGURATION
// =================================================================================================
#[derive(Debug, Clone, Copy)]
struct ConsolePresetLayout {
    panel: D2D_RECT_F,
    title: D2D_RECT_F,
    pill: D2D_RECT_F,
    restore: Option<D2D_RECT_F>,
    selector: D2D_RECT_F,
    spec: D2D_RECT_F,
    detail: D2D_RECT_F,
}

fn console_preset_layout(card: D2D_RECT_F, y: f32, has_overrides: bool) -> ConsolePresetLayout {
    let panel = rect_wh(
        card.left + 16.0,
        y,
        (card.right - card.left - 32.0).max(200.0),
        CONSOLE_PRESET_BOX_H,
    );
    let ix = panel.left + 10.0;
    let ir = panel.right - 10.0;
    let iw = (ir - ix).max(180.0);
    let header_y = panel.top + 8.0;
    let (pill, restore) = if has_overrides {
        let btn_w = 86.0;
        let btn = rect_wh(ir - btn_w, header_y, btn_w, 22.0);
        let pill_w = 152.0;
        let p = rect_wh(btn.left - 6.0 - pill_w, header_y, pill_w, 22.0);
        (p, Some(btn))
    } else {
        let pill_w = 136.0;
        let p = rect_wh(ir - pill_w, header_y, pill_w, 22.0);
        (p, None)
    };
    let title = rect(
        ix,
        header_y,
        (pill.left - 8.0).max(ix + 80.0),
        header_y + 22.0,
    );
    let selector = rect_wh(ix, panel.top + 36.0, iw, 32.0);
    let single_line_spec = iw >= 500.0;
    let spec = rect_wh(
        ix,
        panel.top + 73.0,
        iw,
        if single_line_spec { 18.0 } else { 30.0 },
    );
    let detail = rect_wh(
        ix,
        panel.top + if single_line_spec { 96.0 } else { 104.0 },
        iw,
        16.0,
    );
    ConsolePresetLayout {
        panel,
        title,
        pill,
        restore,
        selector,
        spec,
        detail,
    }
}

fn console_profile_items(selected: ConsoleProfile) -> [(&'static str, ActionId, bool); 3] {
    ConsoleProfile::ALL.map(|p| (p.label(), ActionId::SetConsoleProfile(p), p == selected))
}

const PLAY_HERO_HEIGHT: f32 = 146.0;
const PLAY_SECTION_GAP: f32 = 14.0;
const QUICK_HEIGHT: f32 = 456.0;
const CONSOLE_PRESET_BOX_H: f32 = 124.0;
const PROVIDER_HEIGHT: f32 = 96.0;
const PRESET_LABEL_WIDTH: f32 = 70.0;
pub(super) const HYPERION_CARD_SCROLL_Y: f32 = 480.0;

/// Computes responsive horizontal button rects for the 4 inline Play hero buttons so they
/// always fit strictly inside `max_w` with zero overlap across `960..1920` viewports.
fn play_hero_action_rects(x: f32, y: f32, max_w: f32) -> [D2D_RECT_F; 4] {
    const IDEAL: [f32; 4] = [118.0, 128.0, 118.0, 148.0];
    const SUM_IDEAL: f32 = 512.0;
    let gap = if max_w >= 540.0 { 8.0 } else { 6.0 };
    let total_gaps = gap * 3.0;
    let avail = (max_w - total_gaps).max(160.0);
    let widths = if avail >= SUM_IDEAL {
        IDEAL
    } else {
        let scale = avail / SUM_IDEAL;
        let w0 = (IDEAL[0] * scale).floor();
        let w1 = (IDEAL[1] * scale).floor();
        let w2 = (IDEAL[2] * scale).floor();
        let w3 = (avail - w0 - w1 - w2).max(40.0);
        [w0, w1, w2, w3]
    };

    let mut cur_x = x;
    std::array::from_fn(|i| {
        let r = rect_wh(cur_x, y, widths[i], 26.0);
        cur_x += widths[i] + gap;
        r
    })
}

fn draw_native_bake_prompt(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    prompt: &NativeBakePrompt,
    width: f32,
    height: f32,
) {
    let w = (width - 48.0).min(680.0);
    let h = (height - 40.0).min(474.0);
    let x = ((width - w) / 2.0).round();
    let y = ((height - h) / 2.0).round();
    let left = x + 28.0;
    let right = x + w - 28.0;
    let iw = (right - left).max(260.0);
    let bottom = y + h - 24.0;

    ctx.draw_card(rect_wh(x, y, w, h), true);

    let heading_x = left + 64.0 + 10.0 * ctx.motion.remaining();
    ctx.draw_logo(left, y + 20.0, 48.0);
    ctx.draw_text(
        "PROJECT HYPERION",
        rect_wh(heading_x, y + 18.0, 190.0, 18.0),
        &ctx.text.section_hdr,
        theme::GOLD_BRIGHT,
    );
    ctx.draw_text(
        "Native Render Bake",
        rect_wh(
            heading_x,
            y + 36.0,
            (right - 146.0 - heading_x).max(160.0),
            30.0,
        ),
        &ctx.text.page_title,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_pill(
        rect_wh(right - 134.0, y + 31.0, 134.0, 25.0),
        "CONFIRM BAKE",
        theme::GOLD_WASH,
        theme::GOLD_DIM,
        theme::GOLD_BRIGHT,
    );

    ctx.line(left, y + 79.5, right, y + 79.5, theme::BORDER_SUBTLE, 1.0);

    ctx.draw_text(
        "You are about to start Native Render Bake. This converts retail Xbox texture archives into native PC format using recommended default settings.",
        rect_wh(left, y + 92.0, iw, 40.0),
        &ctx.text.body_wrap,
        theme::TEXT_PRIMARY,
    );

    // Summary inset card (4 rows)
    let box_y = y + 140.0;
    let row_h = 44.0;
    let box_h = row_h * 4.0 + 12.0;
    let summary_r = rect_wh(left, box_y, iw, box_h);
    ctx.fill_rounded(summary_r, 8.0, theme::CARD_INSET);
    ctx.stroke_rounded(summary_r, 8.0, theme::BORDER_SUBTLE, 1.0);

    let size_text = if prompt.total_archives == 0 {
        "0 B (no texture archives found in game folder)".to_owned()
    } else if prompt.remaining_archives == 0 {
        format!(
            "0 B additional (all {} packs already built — will verify)",
            prompt.total_archives
        )
    } else {
        format!(
            "{} ({} of {} packs remaining)",
            DiskSpaceEstimate::format_bytes(prompt.estimated_bytes),
            prompt.remaining_archives,
            prompt.total_archives
        )
    };
    let size_col = if prompt.total_archives > 0 && prompt.remaining_archives == 0 {
        theme::EMERALD
    } else {
        theme::GOLD_BRIGHT
    };

    let (disk_text, disk_col) = match prompt.available_disk_bytes {
        Some(avail) if prompt.sufficient_space => (
            format!("{} free", DiskSpaceEstimate::format_bytes(avail)),
            theme::EMERALD,
        ),
        Some(avail) => (
            format!(
                "{} free — Low disk space warning",
                DiskSpaceEstimate::format_bytes(avail)
            ),
            theme::CRIMSON,
        ),
        None => ("Unable to query free space".to_owned(), theme::AMBER),
    };

    let scope_lbl = match prompt.scope {
        BakeScope::All => "All Packs",
        BakeScope::CityCore => "City Core",
        BakeScope::HotDriving => "Hot Driving",
    };
    let codec_lbl = match prompt.codec {
        PgtxCodec::Zstd if prompt.dstorage_gpu => "DirectStorage 1.4.0 GPU Zstd",
        PgtxCodec::Zstd => "Zstd",
        PgtxCodec::GDeflate if prompt.dstorage_gpu => "DirectStorage GPU GDeflate",
        PgtxCodec::GDeflate => "GDeflate",
        PgtxCodec::Zlib => "Zlib (No DLL)",
        PgtxCodec::Uncompressed => "Raw DMA",
    };
    let level_lbl = match prompt.level {
        CompressionLevel::Fastest => "Fastest",
        CompressionLevel::Default => "Default",
        CompressionLevel::BestRatio => "Best Ratio",
    };
    let settings_text = format!("{scope_lbl} · {codec_lbl} · {level_lbl}");

    let label_x = left + 16.0;
    let label_w = 170.0;
    let val_x = label_x + label_w + 10.0;
    let val_w = (right - 16.0 - val_x).max(160.0);
    let displayed_dir = state.displayed_native_bake_packs_dir(prompt);
    let folder_text = super::setup::path_label(&displayed_dir, val_w);

    let summary_rows = [
        ("ESTIMATED BAKE SIZE", size_text, size_col, false),
        ("AVAILABLE DISK SPACE", disk_text, disk_col, false),
        (
            "DEFAULT SETTINGS",
            settings_text,
            theme::TEXT_PRIMARY,
            false,
        ),
        ("OUTPUT FOLDER", folder_text, theme::TEXT_SECONDARY, true),
    ];

    for (i, (label, val, col, is_mono)) in summary_rows.into_iter().enumerate() {
        let ry = box_y + 6.0 + i as f32 * row_h;
        if i > 0 {
            ctx.line(left + 14.0, ry, right - 14.0, ry, theme::BORDER_SUBTLE, 1.0);
        }
        ctx.draw_text(
            label,
            rect_wh(label_x, ry, label_w, row_h),
            &ctx.text.section_hdr,
            theme::GOLD,
        );
        ctx.draw_text(
            &val,
            rect_wh(val_x, ry, val_w, row_h),
            if is_mono {
                &ctx.text.mono_line
            } else {
                &ctx.text.body_semi
            },
            col,
        );
    }

    // Reassuring note (or low-space warning + reassuring note)
    let note_y = summary_r.bottom + 14.0;
    let (dot_col, note_text, note_col) = if !prompt.sufficient_space {
        (
            theme::AMBER,
            "Low disk space detected on the target drive — you may want to free space or change Pack Folder in Shaders. Original game files are never modified; pause or cancel anytime.",
            theme::AMBER,
        )
    } else {
        (
            theme::EMERALD,
            "Original game files are never modified. You can pause or cancel anytime and resume later.",
            theme::TEXT_SECONDARY,
        )
    };
    ctx.fill_circle(left + 6.0, note_y + 10.0, 4.0, dot_col);
    ctx.draw_text(
        note_text,
        rect(left + 20.0, note_y, right, bottom - 56.0),
        &ctx.text.body_wrap,
        note_col,
    );

    // Bottom divider & action buttons
    ctx.line(
        left,
        bottom - 52.5,
        right,
        bottom - 52.5,
        theme::BORDER_SUBTLE,
        1.0,
    );
    let button_y = bottom - 40.0;
    let cancel_r = rect_wh(left, button_y, 136.0, 40.0);
    let continue_r = rect_wh(right - 180.0, button_y, 180.0, 40.0);
    ctx.draw_button(
        cancel_r,
        "Cancel",
        ActionId::CancelNativeRenderBake,
        true,
        false,
    );
    ctx.draw_text(
        "Enter to continue · Esc to cancel",
        rect(
            cancel_r.right + 12.0,
            button_y,
            continue_r.left - 12.0,
            bottom,
        ),
        &ctx.text.caption_center,
        theme::TEXT_MUTED,
    );
    let can_confirm = !state.game_running && state.config.title_exe().is_some();
    ctx.draw_gold_button(
        continue_r,
        "Continue",
        ActionId::ConfirmNativeRenderBake,
        can_confirm,
        false,
    );
}

const DIAG_HERO_H: f32 = 84.0;
const DIAG_MID_H: f32 = 280.0;
const DIAG_DOSSIER_H: f32 = 200.0;
const DIAG_FOOTER_H: f32 = 44.0;
type Segment = (&'static str, ActionId, bool);

fn provider_items(selected: Provider, generator: bool, files: XessFiles) -> Vec<Segment> {
    let include_xess = if generator {
        files.fg_files()
    } else {
        files.sr
    };
    [
        Provider::Auto,
        Provider::Dlss,
        Provider::Fsr,
        Provider::Xess,
        Provider::Off,
    ]
    .into_iter()
    .filter(|&p| (p != Provider::Xess || include_xess) && (p != Provider::Off || !generator))
    .map(|p| {
        let action = if generator {
            ActionId::SetGenerator(p)
        } else {
            ActionId::SetUpscaler(p)
        };
        (p.label(), action, selected == p)
    })
    .collect()
}

// The launcher's shared token parser classifies numeric IDs as Custom.
// Disambiguate ID 3 for rate controls without replacing the user's INI token.
fn ini_requests_xess_fg(src: &str) -> bool {
    crate::settings_io::LosslessIni::parse(src)
        .get("frame_generator")
        .is_some_and(|v| v.eq_ignore_ascii_case("xess") || v.parse::<f64>() == Ok(3.0))
}

pub(super) fn stored_xess_fg(ini: &std::path::Path) -> bool {
    std::fs::read_to_string(ini).is_ok_and(|src| ini_requests_xess_fg(&src))
}

pub(super) fn generator_request(state: &LauncherState) -> Provider {
    let selected = state.quick_settings.frame_generator;
    if selected == Provider::Custom
        && stored_xess_fg(&crate::runtime::settings_ini_path(&state.runtime_root))
    {
        Provider::Xess
    } else {
        selected
    }
}

// This is a ceiling for requests, never a capability probe. The runner
// checks the actual adapter and the SDK can report a lower limit.
pub(super) fn fg_rates(
    generator: Provider,
    vendor: GpuVendor,
    files: XessFiles,
) -> &'static [FrameGenPreset] {
    use FrameGenPreset::{Off, X2, X3, X4};
    match generator {
        Provider::Xess if !files.fg_files() => &[Off],
        Provider::Xess if vendor == GpuVendor::Intel => &[Off, X2, X3, X4],
        Provider::Xess => &[Off, X2],
        _ => &FrameGenPreset::ALL,
    }
}

fn fg_rate_items(rates: &[FrameGenPreset], saved: FrameGenPreset) -> Vec<Segment> {
    rates
        .iter()
        .map(|&rate| (rate.label(), ActionId::SetFrameGen(rate), rate == saved))
        .collect()
}

// Provider and scale/multiplier are independent settings. Keep space for the file hint
// even if the saved request is currently absent from the selectable providers.
fn draw_provider_rows(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    generator_request: Provider,
    x: f32,
    y: f32,
    w: f32,
) {
    let qs = &state.quick_settings;
    let files = state.health.xess;
    let rates = fg_rates(generator_request, state.hardware.gpu_vendor, files);
    let sr_hint = if files.sr {
        "XeSS SR file found"
    } else {
        "XeSS SR needs libxess.dll"
    };
    for (generator, title, selected, hint, missing) in [
        (false, "Upscaler", qs.upscaler, sr_hint, !files.sr),
        (
            true,
            "Frame generator",
            generator_request,
            files.fg_hint(),
            !files.fg_files(),
        ),
    ] {
        let top = if generator { y + PROVIDER_HEIGHT } else { y };
        let unavailable = selected == Provider::Xess && missing;
        ctx.draw_text(
            title,
            rect_wh(x, top, 120.0, 19.0),
            &ctx.text.body_semi,
            theme::TEXT_PRIMARY,
        );
        let note = match selected {
            Provider::Xess if generator && !missing => format!(
                "Saved {} · up to {} · runtime sets limit",
                qs.frame_gen.label(),
                rates.last().unwrap().label()
            ),
            Provider::Xess => format!("Saved · {hint}"),
            Provider::Custom => "Custom value saved in settings.ini".to_owned(),
            _ => hint.to_owned(),
        };
        ctx.draw_text(
            &note,
            rect_wh(x + 120.0, top, w - 120.0, 19.0),
            &ctx.text.body_right,
            if unavailable || (generator && !rates.contains(&qs.frame_gen)) {
                theme::AMBER
            } else {
                theme::TEXT_SECONDARY
            },
        );
        ctx.draw_segmented(
            rect_wh(x, top + 19.0, w, 30.0),
            &provider_items(selected, generator, files),
        );

        let preset_y = top + 54.0;
        ctx.draw_text(
            if generator { "FG rate" } else { "Quality" },
            rect_wh(x, preset_y, PRESET_LABEL_WIDTH, 30.0),
            &ctx.text.caption,
            theme::TEXT_SECONDARY,
        );
        let presets = rect_wh(
            x + PRESET_LABEL_WIDTH,
            preset_y,
            w - PRESET_LABEL_WIDTH,
            30.0,
        );
        if generator && unavailable {
            // Still allow turning off an unavailable saved request.
            ctx.draw_segmented(
                rect_wh(presets.left, preset_y, 64.0, 30.0),
                &fg_rate_items(rates, qs.frame_gen),
            );
            ctx.draw_text(
                &format!("Saved {} · XeSS FG needs both files", qs.frame_gen.label()),
                rect(
                    presets.left + 76.0,
                    preset_y,
                    presets.right,
                    preset_y + 30.0,
                ),
                &ctx.text.caption,
                theme::AMBER,
            );
        } else if generator {
            ctx.draw_segmented(presets, &fg_rate_items(rates, qs.frame_gen));
        } else {
            let modes = SCALE_PRESETS.map(|(token, name)| {
                let label = if token == "native" && selected == Provider::Dlss {
                    "DLAA"
                } else {
                    name
                };
                (
                    label,
                    ActionId::SetScale(token),
                    qs.upscaler_mode == Some(token),
                )
            });
            ctx.draw_segmented(presets, &modes);
        }
    }
}

fn prepare_controls(ctx: &mut DrawCtx<'_>, state: &LauncherState, x: f32, y: f32, width: f32) {
    if state.prepare.active() {
        let half = (width - 8.0) * 0.5;
        let (label, command) = if state.prepare.progress.is_some_and(|p| p.paused) {
            ("Resume", Control::Resume)
        } else {
            ("Pause", Control::Pause)
        };
        ctx.draw_button(
            rect_wh(x, y, half, 38.0),
            label,
            ActionId::PrepareControl(command),
            true,
            false,
        );
        ctx.draw_button(
            rect_wh(x + half + 8.0, y, half, 38.0),
            "Cancel",
            ActionId::PrepareControl(Control::Cancel),
            true,
            true,
        );
    } else {
        ctx.draw_gold_button(
            rect_wh(x, y, width, 38.0),
            "PREPARE GAME",
            ActionId::PrepareGame,
            state.config.title_exe().is_some(),
            false,
        );
    }
}

fn draw_play_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    generator_request: Provider,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    // Hero Launch Card
    let hero_h = PLAY_HERO_HEIGHT;
    let hero_r = rect_wh(x, y, w, hero_h);
    ctx.draw_card(hero_r, true);

    let cta_w = if w < 740.0 { 216.0 } else { 248.0 };
    let cta_x = hero_r.right - 22.0 - cta_w;
    let left_w = (cta_x - (hero_r.left + 22.0) - 20.0).max(260.0);

    ctx.draw_text(
        "GRAND THEFT AUTO VI · XBOX SERIES PC RUNTIME",
        rect_wh(hero_r.left + 22.0, hero_r.top + 12.0, left_w, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    ctx.draw_text(
        &format!("PegasusVI v{} Flagship Edition", pegasus_core::VERSION),
        rect_wh(hero_r.left + 22.0, hero_r.top + 30.0, left_w, 24.0),
        &ctx.text.page_title,
        theme::TEXT_PRIMARY,
    );

    let title_str = match state
        .displayed_game_dir()
        .filter(|_| state.config.title_exe().is_some())
    {
        Some(dir) => format!("Title: {}", dir.join("game_scarlett_master.exe").display()),
        None => "Title binary not located yet — click Locate Game to pick game_scarlett_master.exe"
            .to_owned(),
    };
    let title_col = if state.config.title_exe().is_some() {
        theme::TEXT_SECONDARY
    } else {
        theme::AMBER
    };
    ctx.draw_text(
        &title_str,
        rect_wh(hero_r.left + 22.0, hero_r.top + 56.0, left_w, 18.0),
        &ctx.text.caption,
        title_col,
    );

    // Hero inline action buttons (all 4 adapt cleanly inside `left_w` across 960..1920)
    let hero_btns = play_hero_action_rects(hero_r.left + 22.0, hero_r.top + 78.0, left_w);
    ctx.draw_button(
        hero_btns[0],
        "Locate Game...",
        ActionId::LocateGame,
        true,
        false,
    );
    ctx.draw_button(
        hero_btns[1],
        "Open Runtime Dir",
        ActionId::OpenRuntimeFolder,
        true,
        false,
    );
    ctx.draw_button(
        hero_btns[2],
        "Edit settings.ini",
        ActionId::OpenSettingsIni,
        true,
        false,
    );
    ctx.draw_accent_button(
        hero_btns[3],
        "Native Render Bake",
        ActionId::PromptNativeRenderBake,
        true,
    );

    let play = state.prefer_play();
    let cta = rect_wh(cta_x, hero_r.top + 20.0, cta_w, 38.0);
    if play {
        ctx.draw_gold_button(cta, "PLAY", ActionId::LaunchGame, true, true);
    } else if state.game_running {
        ctx.draw_button(cta, "Playing", ActionId::LaunchGame, false, false);
    } else {
        prepare_controls(ctx, state, cta_x, cta.top, cta_w);
    }
    ctx.draw_text(
        &state.prepare_status(),
        rect_wh(hero_r.left + 22.0, hero_r.top + 112.0, w - 44.0, 20.0),
        &ctx.text.body_semi,
        match state.prepare.outcome {
            _ if play => theme::EMERALD,
            Some(Outcome::Partial(_)) => theme::AMBER,
            Some(Outcome::Failed(_)) => theme::CRIMSON,
            _ => theme::GOLD_BRIGHT,
        },
    );
    if state.prepare.active()
        && let Some(fraction) = state.prepare.progress.and_then(|p| p.fraction())
    {
        ctx.draw_progress_bar(rect_wh(cta_x, hero_r.top + 94.0, cta_w, 6.0), fraction);
    }
    let qs = &state.quick_settings;
    let summary_sub = format!(
        "{} · {} · FG {} {}{}",
        qs.console_profile.short_label(),
        qs.upscaler.label(),
        generator_request.label(),
        qs.frame_gen.label(),
        if generator_request == Provider::Xess {
            " saved"
        } else {
            ""
        },
    );
    ctx.draw_text(
        &summary_sub,
        rect_wh(cta_x, hero_r.top + 68.0, cta_w, 18.0),
        &ctx.text.caption_center,
        theme::TEXT_SECONDARY,
    );

    y += hero_h + PLAY_SECTION_GAP;

    // Two-column layout below hero
    let col_gap = 18.0;
    let left_col_w = ((w - col_gap) * 0.59).round();
    let right_col_w = w - col_gap - left_col_w;
    let right_x = x + left_col_w + col_gap;

    // LEFT COLUMN: Pre-Launch Quick Settings (losslessly synced to settings.ini)
    let qs_h = QUICK_HEIGHT;
    let qs_r = rect_wh(x, y, left_col_w, qs_h);
    ctx.draw_card(qs_r, false);

    ctx.draw_text(
        "PRE-LAUNCH QUICK SETTINGS",
        rect_wh(qs_r.left + 20.0, qs_r.top + 13.0, left_col_w - 170.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    ctx.draw_pill(
        rect_wh(qs_r.right - 144.0, qs_r.top + 10.0, 128.0, 22.0),
        "LOSSLESS INI SYNC",
        theme::EMERALD_BG,
        theme::EMERALD_BORDER,
        theme::EMERALD,
    );

    let mut ry = qs_r.top + 42.0;
    let ctrl_w = (left_col_w - 40.0).max(200.0);

    // 1. First-Class 1:1 Console Preset Switcher (Xbox Series S | Xbox Series X | PS5 Pro)
    let profile = qs.console_profile;
    let override_count = qs.fidelity_override_count();
    let preset = console_preset_layout(qs_r, ry, override_count > 0);
    ctx.fill_rounded(preset.panel, 8.0, theme::CARD_ELEVATED);
    ctx.stroke_rounded(
        preset.panel,
        8.0,
        if override_count > 0 {
            theme::AMBER_BORDER
        } else {
            theme::GOLD_DIM
        },
        1.0,
    );
    let title_text = if preset.title.right - preset.title.left >= 190.0 {
        format!("Console Preset · {}", profile.preset_hash())
    } else {
        "Console Preset".to_owned()
    };
    ctx.draw_text(
        &title_text,
        preset.title,
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    if let Some(restore_rect) = preset.restore {
        let pill_text = if override_count == 1 {
            "CUSTOM (+1 OVERRIDE)".to_owned()
        } else {
            format!("CUSTOM (+{override_count} OVERRIDES)")
        };
        ctx.draw_pill(
            preset.pill,
            &pill_text,
            theme::AMBER_BG,
            theme::AMBER_BORDER,
            theme::AMBER,
        );
        ctx.draw_button(
            restore_rect,
            "Restore 1:1",
            ActionId::RestoreConsoleParity,
            true,
            false,
        );
    } else {
        ctx.draw_pill(
            preset.pill,
            "1:1 CONSOLE PARITY",
            theme::EMERALD_BG,
            theme::EMERALD_BORDER,
            theme::EMERALD,
        );
    }
    ctx.draw_segmented(preset.selector, &console_profile_items(profile));
    ctx.draw_text(
        profile.spec_summary(),
        preset.spec,
        &ctx.text.caption_wrap,
        theme::TEXT_SECONDARY,
    );
    if override_count > 0 {
        ctx.draw_text(
            &format!("Overrides: {}", qs.parity.overrides_summary(4)),
            preset.detail,
            &ctx.text.caption,
            theme::AMBER,
        );
    } else {
        ctx.draw_text(
            "1:1 stock console visuals · Upscaler, frame gen, HUD & HDR preserved on switch",
            preset.detail,
            &ctx.text.caption,
            theme::TEXT_MUTED,
        );
    }
    ry = preset.panel.bottom + 14.0;

    draw_provider_rows(ctx, state, generator_request, qs_r.left + 20.0, ry, ctrl_w);
    ry += 2.0 * PROVIDER_HEIGHT - 4.0;
    ctx.line(
        qs_r.left + 20.0,
        ry,
        qs_r.right - 20.0,
        ry,
        theme::BORDER_SUBTLE,
        1.0,
    );
    ry += 14.0;

    // 4. High-VRAM Resident Mode (24 GB+) — locked with padlock on < 20 GiB GPUs
    let resident_allowed = state.hardware.vram_tier.allows_high_vram_resident();
    ctx.draw_text(
        "High-VRAM Resident Mode (24 GB+)",
        rect_wh(qs_r.left + 20.0, ry, ctrl_w - 86.0, 19.0),
        &ctx.text.body_semi,
        if resident_allowed {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_SECONDARY
        },
    );
    let res_sub = if resident_allowed {
        "Keeps mip caches, shadows & ReBAR staging hot in VRAM"
    } else {
        "Locked: requires >= 20 GiB VRAM (auto-guarded on this GPU)"
    };
    ctx.draw_text(
        res_sub,
        rect_wh(qs_r.left + 20.0, ry + 19.0, ctrl_w - 86.0, 16.0),
        &ctx.text.caption,
        if resident_allowed {
            theme::TEXT_MUTED
        } else {
            theme::AMBER
        },
    );
    ctx.draw_toggle(
        qs_r.right - 68.0,
        ry + 18.0,
        resident_allowed && state.quick_settings.high_vram_resident,
        ActionId::ToggleHighVramResident,
        resident_allowed,
    );

    // RIGHT COLUMN: Hardware Telemetry & Readiness + Launch & Overlay Preferences
    let hw_h = 222.0;
    let hw_r = rect_wh(right_x, y, right_col_w, hw_h);
    ctx.draw_card(hw_r, false);

    ctx.draw_text(
        "SYSTEM READINESS",
        rect_wh(hw_r.left + 18.0, hw_r.top + 10.0, right_col_w - 36.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );

    let mut hy = hw_r.top + 30.0;
    let row_w = right_col_w - 36.0;
    let draw_kv = |ctx: &DrawCtx<'_>, yy: f32, k: &str, v: &str, vcol| {
        ctx.draw_text(
            k,
            rect_wh(hw_r.left + 18.0, yy, 112.0, 17.0),
            &ctx.text.caption,
            theme::TEXT_MUTED,
        );
        ctx.draw_text(
            v,
            rect_wh(hw_r.left + 130.0, yy, row_w - 112.0, 17.0),
            &ctx.text.body_right,
            vcol,
        );
    };

    draw_kv(
        ctx,
        hy,
        "Graphics Card",
        &state.hardware.gpu_name,
        theme::TEXT_PRIMARY,
    );
    hy += 19.0;
    draw_kv(
        ctx,
        hy,
        "Dedicated VRAM",
        &format!(
            "{:.1} GiB ({})",
            state.hardware.vram_gib(),
            match state.hardware.rebar_gpu_upload {
                Some(true) => "ReBAR ON",
                Some(false) => "ReBAR OFF",
                None => "DX12",
            }
        ),
        theme::GOLD_BRIGHT,
    );
    hy += 19.0;
    draw_kv(
        ctx,
        hy,
        "Processor",
        &format!(
            "{}T · {}",
            state.hardware.cpu_threads,
            if state.hardware.has_clzero {
                "CLZERO Native"
            } else {
                "CLZERO Patched"
            }
        ),
        theme::TEXT_PRIMARY,
    );
    hy += 19.0;
    draw_kv(
        ctx,
        hy,
        "RAM / Free Disk",
        &format!(
            "{:.0} GiB RAM · {:.0} GiB Free",
            state.hardware.ram_gib(),
            state.hardware.disk_free_gib()
        ),
        theme::TEXT_SECONDARY,
    );
    hy += 19.0;
    let (sh_txt, sh_col) = match state.shaders.freshness {
        _ if state.prepare.active() => ("In progress".to_owned(), theme::GOLD_BRIGHT),
        _ if play && state.prepare.outcome == Some(Outcome::Ready) => {
            ("Prepared".to_owned(), theme::EMERALD)
        }
        CacheFreshness::WarmAndFresh => (
            format!(
                "Warm ({} pipelines)",
                format_thousands(state.shaders.manifest_entries)
            ),
            theme::EMERALD,
        ),
        CacheFreshness::StaleExeNewer => ("Stale · Prepare again".to_owned(), theme::AMBER),
        CacheFreshness::ColdMissing => ("Cold · Prepare Game".to_owned(), theme::AMBER),
    };
    draw_kv(ctx, hy, "Shader Cache", &sh_txt, sh_col);
    hy += 19.0;

    // Compact clickable single-line Texture Packs (Project Hyperion) indicator -> opens Tab::Shaders
    let (tp_txt, tp_col) = if state.hyperion.running {
        if let Some(ref f) = state.hyperion.last_frame
            && f.archives_total > 0
        {
            (
                format!(
                    "{} · {}/{}",
                    if state.hyperion.paused {
                        "Paused"
                    } else {
                        "Baking"
                    },
                    f.archives_done,
                    f.archives_total
                ),
                theme::GOLD_BRIGHT,
            )
        } else {
            ("Baking packs…".to_owned(), theme::GOLD_BRIGHT)
        }
    } else if state.hyperion.installing_ds {
        ("Installing DS 1.4.0…".to_owned(), theme::GOLD_BRIGHT)
    } else {
        let hs = &state.hyperion.status;
        match hs.badge {
            PackBadge::Absent => ("Optional · Instant Play".to_owned(), theme::TEXT_SECONDARY),
            PackBadge::Ready => (
                format!("Ready · {}/{} packs", hs.ready_archives, hs.total_archives),
                theme::EMERALD,
            ),
            PackBadge::Partial => (
                format!("Partial · {}/{}", hs.ready_archives, hs.total_archives),
                theme::GOLD_BRIGHT,
            ),
            PackBadge::Stale => (
                format!("Stale · {}/{} packs", hs.ready_archives, hs.total_archives),
                theme::AMBER,
            ),
            PackBadge::Corrupt => (
                format!("Rebuild · {} corrupt", hs.corrupt_archives),
                theme::CRIMSON,
            ),
        }
    };
    let tp_row = rect_wh(hw_r.left + 12.0, hy - 1.0, row_w + 12.0, 19.0);
    let (_, tp_fx) = ctx.control(tp_row, ActionId::SelectTab(Tab::Shaders), true, false);
    if tp_fx.hover > 0.0 || tp_fx.press > 0.0 {
        ctx.fill_rounded(
            tp_row,
            4.0,
            mix(
                mix(theme::CARD_BG, theme::HOVER_BG, tp_fx.hover),
                theme::GOLD_WASH,
                tp_fx.press * 0.5,
            ),
        );
    }
    ctx.draw_text(
        "Texture Packs",
        rect_wh(hw_r.left + 18.0, hy, 112.0, 17.0),
        &ctx.text.caption,
        mix(theme::TEXT_MUTED, theme::GOLD_BRIGHT, tp_fx.hover),
    );
    ctx.draw_text(
        &tp_txt,
        rect_wh(hw_r.left + 130.0, hy, row_w - 112.0, 17.0),
        &ctx.text.body_right,
        tp_col,
    );
    hy += 21.0;

    let health_col = if state.health.missing_count > 0 {
        theme::CRIMSON
    } else if state.health.warn_count > 0 {
        theme::AMBER
    } else {
        theme::EMERALD
    };
    draw_kv(
        ctx,
        hy,
        "PC Health",
        &format!(
            "{}/{} OK · {} Warn · {} Missing",
            state.health.ok_count,
            state.health.items.len(),
            state.health.warn_count,
            state.health.missing_count
        ),
        health_col,
    );

    let btn_y = hw_r.bottom - 38.0;
    let half_w = (row_w - 10.0) * 0.5;
    ctx.draw_button(
        rect_wh(hw_r.left + 18.0, btn_y, half_w, 28.0),
        "Open PC Health",
        ActionId::SelectTab(Tab::Health),
        true,
        false,
    );
    ctx.draw_button(
        rect_wh(hw_r.left + 18.0 + half_w + 10.0, btn_y, half_w, 28.0),
        "Preparation details",
        ActionId::SelectTab(Tab::Shaders),
        true,
        false,
    );

    // Launch & Overlay UI Preferences Card (bottom-right) — all diagnostic/debug controls live in Diagnostics tab
    let opt_y = y + hw_h + 14.0;
    let opt_h = qs_h - hw_h - 14.0;
    let opt_r = rect_wh(right_x, opt_y, right_col_w, opt_h);
    ctx.draw_card(opt_r, false);

    ctx.draw_text(
        "LAUNCH & OVERLAY UI",
        rect_wh(opt_r.left + 18.0, opt_r.top + 13.0, row_w, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );

    let f1_y = opt_r.top + 38.0;
    ctx.draw_text(
        "Skip Intro Movies (-skipToIIS)",
        rect_wh(opt_r.left + 18.0, f1_y, row_w - 64.0, 18.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        "Go straight to the loading screen",
        rect_wh(opt_r.left + 18.0, f1_y + 18.0, row_w - 64.0, 16.0),
        &ctx.text.caption,
        theme::TEXT_MUTED,
    );
    ctx.draw_toggle(
        opt_r.right - 66.0,
        f1_y + 16.0,
        state.config.skip_intro,
        ActionId::ToggleSkipIntro,
        true,
    );

    let menu_x = opt_r.left + 18.0;
    let menu_y = opt_r.top + 96.0;
    ctx.line(
        menu_x,
        menu_y - 10.5,
        opt_r.right - 18.0,
        menu_y - 10.5,
        theme::BORDER_SUBTLE,
        1.0,
    );
    ctx.draw_text(
        "Menu Transparency",
        rect_wh(menu_x, menu_y, row_w, 18.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    let labels = MENU_TRANSPARENCIES.map(|v| format!("{v}%"));
    let menu_items = std::array::from_fn::<_, { MENU_TRANSPARENCIES.len() }, _>(|i| {
        let value = MENU_TRANSPARENCIES[i];
        (
            labels[i].as_str(),
            ActionId::SetMenuTransparency(value),
            qs.menu_transparency == value,
        )
    });
    ctx.draw_segmented(rect_wh(menu_x, menu_y + 20.0, row_w, 28.0), &menu_items);

    let hud_y = opt_r.top + 158.0;
    ctx.draw_text(
        "Stats HUD Transparency",
        rect_wh(menu_x, hud_y, row_w, 18.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    let hud_items = std::array::from_fn::<_, { MENU_TRANSPARENCIES.len() }, _>(|i| {
        let value = MENU_TRANSPARENCIES[i];
        (
            labels[i].as_str(),
            ActionId::SetHudTransparency(value),
            qs.hud_transparency == value,
        )
    });
    ctx.draw_segmented(rect_wh(menu_x, hud_y + 20.0, row_w, 28.0), &hud_items);

    y + qs_h
}

// =================================================================================================
// TAB 2: PC HEALTH & 1-CLICK AUTO-FIX
// =================================================================================================
fn draw_health_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    // Summary Banner
    let sum_h = 76.0;
    let sum_r = rect_wh(x, y, w, sum_h);
    ctx.draw_card(sum_r, true);
    let status_w = 276.0
        + if state.health.warn_count > 0 {
            82.0
        } else {
            0.0
        }
        + if state.health.missing_count > 0 {
            92.0
        } else {
            0.0
        };

    ctx.draw_text(
        &format!(
            "System Health: {} / {} Checks Healthy",
            state.health.ok_count,
            state.health.items.len()
        ),
        rect_wh(sum_r.left + 22.0, sum_r.top + 13.0, w - status_w, 26.0),
        if w - status_w < 370.0 {
            &ctx.text.card_title
        } else {
            &ctx.text.page_title
        },
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        &format!(
            "GPU: {} ({:.1} GiB) · CPU: {}",
            state.hardware.gpu_name,
            state.hardware.vram_gib(),
            state.hardware.cpu_brand
        ),
        rect_wh(sum_r.left + 22.0, sum_r.top + 44.0, w - 196.0, 18.0),
        &ctx.text.caption,
        theme::TEXT_SECONDARY,
    );

    // Status pills & Re-Scan button on right
    let rescan_r = rect_wh(sum_r.right - 156.0, sum_r.top + 20.0, 136.0, 36.0);
    ctx.draw_button(rescan_r, "Re-Scan PC", ActionId::RescanHealth, true, false);

    let mut px = rescan_r.left - 12.0;
    if state.health.missing_count > 0 {
        px -= 92.0;
        ctx.draw_pill(
            rect_wh(px, sum_r.top + 14.0, 86.0, 24.0),
            &format!("{} MISSING", state.health.missing_count),
            theme::CRIMSON_BG,
            theme::CRIMSON_BORDER,
            theme::CRIMSON,
        );
    }
    if state.health.warn_count > 0 {
        px -= 82.0;
        ctx.draw_pill(
            rect_wh(px, sum_r.top + 14.0, 76.0, 24.0),
            &format!("{} WARN", state.health.warn_count),
            theme::AMBER_BG,
            theme::AMBER_BORDER,
            theme::AMBER,
        );
    }
    px -= 74.0;
    ctx.draw_pill(
        rect_wh(px, sum_r.top + 14.0, 68.0, 24.0),
        &format!("{} OK", state.health.ok_count),
        theme::EMERALD_BG,
        theme::EMERALD_BORDER,
        theme::EMERALD,
    );

    y += sum_h + 12.0;

    // Keep the multi-vendor upscaler file inventory separate from the seven scored checks.
    let dlss = state.health.dlss;
    let fsr = state.health.fsr;
    let xess = state.health.xess;
    ctx.draw_card(rect_wh(x, y, w, 46.0), false);
    ctx.draw_text(
        "Upscaler libraries",
        rect_wh(x + 16.0, y, 138.0, 46.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    let dlss_summary = if dlss.core_bundled_ready() && dlss.nr {
        ("bin\\dlss\\ · SR+FG+RR+NR", theme::EMERALD)
    } else if dlss.core_bundled_ready() {
        ("bin\\dlss\\ · SR+FG+RR ready", theme::EMERALD)
    } else if dlss.sr_fg_ready() {
        ("bin\\dlss\\ · SR+FG ready", theme::TEXT_PRIMARY)
    } else if state.hardware.gpu_vendor == GpuVendor::Nvidia {
        ("bin\\dlss\\ · missing", theme::AMBER)
    } else {
        ("bin\\dlss\\ · optional", theme::TEXT_SECONDARY)
    };
    let fsr_summary = if fsr.complete() {
        ("bin\\fsr\\ · FSR 3.1/4 + FG", theme::EMERALD)
    } else if fsr.any_present() {
        ("bin\\fsr\\ · incomplete", theme::AMBER)
    } else {
        ("bin\\fsr\\ · not installed", theme::TEXT_SECONDARY)
    };
    let xess_summary = if xess.complete() {
        ("bin\\xess\\ · SR + FG + XeLL", theme::EMERALD)
    } else if xess.sr && !xess.fg_files() {
        ("bin\\xess\\ · SR only", theme::TEXT_PRIMARY)
    } else if xess.any_present() {
        ("bin\\xess\\ · incomplete", theme::AMBER)
    } else {
        ("bin\\xess\\ · not installed", theme::TEXT_SECONDARY)
    };
    let column = (w - 168.0) / 3.0;
    for (index, (text, color)) in [dlss_summary, fsr_summary, xess_summary]
        .into_iter()
        .enumerate()
    {
        ctx.draw_text(
            text,
            rect_wh(x + 158.0 + index as f32 * column, y, column, 46.0),
            &ctx.text.caption,
            color,
        );
    }
    y += 54.0;

    let checks_h = state.health.items.len() as f32 * 74.0;
    if checks_h > 0.0 {
        ctx.draw_card(rect_wh(x, y, w, checks_h), false);
    }
    for (index, item) in state.health.items.iter().enumerate() {
        let card_h = 66.0;
        let cr = rect_wh(x, y + 4.0, w, card_h);
        if index > 0 {
            ctx.line(
                x + 16.0,
                y + 0.5,
                x + w - 16.0,
                y + 0.5,
                theme::BORDER_SUBTLE,
                1.0,
            );
        }

        let (pbg, pbd, pfg) = match item.status {
            HealthStatus::Ok => (theme::EMERALD_BG, theme::EMERALD_BORDER, theme::EMERALD),
            HealthStatus::Warn => (theme::AMBER_BG, theme::AMBER_BORDER, theme::AMBER),
            HealthStatus::Missing => (theme::CRIMSON_BG, theme::CRIMSON_BORDER, theme::CRIMSON),
            HealthStatus::Optional => (
                theme::SLATE_PILL_BG,
                theme::SLATE_PILL_BORDER,
                theme::TEXT_SECONDARY,
            ),
        };
        ctx.draw_pill(
            rect_wh(cr.left + 16.0, cr.top + 21.0, 82.0, 24.0),
            item.status.pill_label(),
            pbg,
            pbd,
            pfg,
        );

        let action_reserve = if item.action.is_some() { 164.0 } else { 20.0 };
        let text_x = cr.left + 114.0;
        let text_w = (cr.right - text_x - action_reserve).max(200.0);

        ctx.draw_text(
            &item.title,
            rect_wh(text_x, cr.top + 8.0, text_w, 19.0),
            &ctx.text.body_semi,
            theme::TEXT_PRIMARY,
        );
        ctx.draw_text(
            &item.summary,
            rect_wh(text_x, cr.top + 27.0, text_w, 17.0),
            &ctx.text.caption,
            if item.status == HealthStatus::Missing {
                theme::CRIMSON
            } else if item.status == HealthStatus::Warn {
                theme::AMBER
            } else {
                theme::TEXT_SECONDARY
            },
        );
        ctx.draw_text(
            &item.detail,
            rect_wh(text_x, cr.top + 44.0, text_w, 16.0),
            &ctx.text.caption,
            theme::TEXT_MUTED,
        );

        if let Some(act) = item.action {
            let br = rect_wh(cr.right - 150.0, cr.top + 17.0, 134.0, 32.0);
            if matches!(item.status, HealthStatus::Missing | HealthStatus::Warn) {
                ctx.draw_gold_button(
                    br,
                    act.button_label(),
                    ActionId::RunHealthAction(act),
                    true,
                    false,
                );
            } else {
                ctx.draw_button(
                    br,
                    act.button_label(),
                    ActionId::RunHealthAction(act),
                    true,
                    false,
                );
            }
        }

        y += card_h + 8.0;
    }

    y
}

// =================================================================================================
// TAB 3: PREPARE GAME
// =================================================================================================
fn draw_shaders_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    // Cache Overview Card with 3 metric tiles
    let ov_h = 152.0;
    let ov_r = rect_wh(x, y, w, ov_h);
    ctx.draw_card(ov_r, true);

    ctx.draw_text(
        "WARM MANIFEST & PIPELINE CACHE STATUS",
        rect_wh(ov_r.left + 20.0, ov_r.top + 16.0, 340.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );

    let (fbg, fbd, ffg) = match state.shaders.freshness {
        CacheFreshness::WarmAndFresh => (theme::EMERALD_BG, theme::EMERALD_BORDER, theme::EMERALD),
        CacheFreshness::StaleExeNewer => (theme::AMBER_BG, theme::AMBER_BORDER, theme::AMBER),
        CacheFreshness::ColdMissing => (
            theme::SLATE_PILL_BG,
            theme::SLATE_PILL_BORDER,
            theme::TEXT_SECONDARY,
        ),
    };
    ctx.draw_pill(
        rect_wh(ov_r.right - 232.0, ov_r.top + 13.0, 212.0, 24.0),
        state.shaders.freshness.label(),
        fbg,
        fbd,
        ffg,
    );

    let tile_gap = 14.0;
    let tile_w = (w - 40.0 - tile_gap * 2.0) / 3.0;
    let tile_y = ov_r.top + 48.0;
    let tile_h = 84.0;

    let tiles = [
        (
            "WARM MANIFEST PIPELINES",
            if state.shaders.manifest_entries > 0 {
                format_thousands(state.shaders.manifest_entries)
            } else {
                "0 (Cold)".to_owned()
            },
            "warm-manifest-pegasus-v1.bin".to_owned(),
            theme::GOLD_BRIGHT,
        ),
        (
            "ON-DISK SHADER CACHE",
            format_bytes(state.shaders.cache_total_bytes),
            match state.shaders.cache_file_count {
                1 => "1 cached file".to_owned(),
                count => format!("{} cached files", format_thousands(count)),
            },
            theme::TEXT_PRIMARY,
        ),
        (
            "LAST WARMED",
            state
                .shaders
                .manifest_updated
                .clone()
                .unwrap_or_else(|| "Never".to_owned()),
            match state.shaders.freshness {
                CacheFreshness::WarmAndFresh => "Matches current pegasus.exe",
                CacheFreshness::StaleExeNewer => "pegasus.exe is newer than manifest",
                CacheFreshness::ColdMissing => "No saved pipeline manifest",
            }
            .to_owned(),
            theme::TEXT_PRIMARY,
        ),
    ];

    for (i, (label, val, sub, val_col)) in tiles.iter().enumerate() {
        let tr = rect_wh(
            ov_r.left + 20.0 + i as f32 * (tile_w + tile_gap),
            tile_y,
            tile_w,
            tile_h,
        );
        ctx.fill_rounded(tr, 8.0, theme::CARD_INSET);
        ctx.stroke_rounded(tr, 8.0, theme::BORDER_SUBTLE, 1.0);
        ctx.draw_text(
            label,
            rect_wh(tr.left + 14.0, tr.top + 10.0, tile_w - 28.0, 14.0),
            &ctx.text.section_hdr,
            theme::TEXT_MUTED,
        );
        ctx.draw_text(
            val,
            rect_wh(tr.left + 14.0, tr.top + 28.0, tile_w - 28.0, 28.0),
            &ctx.text.metric_val,
            *val_col,
        );
        ctx.draw_text(
            sub,
            rect_wh(tr.left + 14.0, tr.top + 59.0, tile_w - 28.0, 16.0),
            &ctx.text.caption,
            theme::TEXT_SECONDARY,
        );
    }

    y += ov_h + 18.0;

    let pw_h = 304.0;
    let pw_r = rect_wh(x, y, w, pw_h);
    ctx.draw_card(pw_r, false);
    let left = x + 20.0;
    let width = w - 40.0;
    ctx.draw_text(
        "PREPARE GAME",
        rect_wh(left, y + 18.0, width, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    ctx.draw_text(
        "Translate installed shaders and build known pipelines without starting the game. Running again reuses valid cache entries. New scenes may still compile pipelines.",
        rect_wh(left, y + 40.0, width, 38.0),
        &ctx.text.body_wrap,
        theme::TEXT_SECONDARY,
    );
    let progress = rect_wh(left, y + 86.0, width, 94.0);
    ctx.fill_rounded(progress, 8.0, theme::CARD_INSET);
    ctx.stroke_rounded(progress, 8.0, theme::BORDER_SUBTLE, 1.0);

    let (status, fraction, detail) = if state.prewarm.running {
        (
            "Legacy warm-up · Game running in background".to_owned(),
            Some(state.prewarm.fraction()),
            format!(
                "{} / {} pipelines",
                state.prewarm.compiled, state.prewarm.total
            ),
        )
    } else {
        let current = state.prepare.progress;
        let detail = if state.prepare.outcome.is_some() {
            current.map(|p| p.counts()).unwrap_or_default()
        } else if state.game_running {
            "Close the game to prepare shaders.".into()
        } else if state.config.title_exe().is_none() {
            "Choose Locate Game on the Play tab first.".into()
        } else if state.prepare.active() {
            "Pause and cancel take effect after the current work finishes.".into()
        } else {
            "Keep your existing cache. You can pause or cancel at any time.".into()
        };
        (
            state.prepare_status(),
            current.and_then(|p| p.fraction()),
            detail,
        )
    };
    ctx.draw_text(
        &status,
        rect_wh(left + 16.0, y + 98.0, width - 110.0, 20.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    if let Some(fraction) = fraction {
        ctx.draw_text(
            &format!("{:.0}%", (fraction * 100.0).floor()),
            rect_wh(progress.right - 92.0, y + 98.0, 76.0, 20.0),
            &ctx.text.body_right,
            theme::GOLD_BRIGHT,
        );
    }
    ctx.draw_progress_bar(
        rect_wh(left + 16.0, y + 128.0, width - 32.0, 12.0),
        fraction.unwrap_or_default(),
    );
    ctx.draw_text(
        &detail,
        rect_wh(left + 16.0, y + 150.0, width - 32.0, 18.0),
        &ctx.text.caption,
        theme::TEXT_SECONDARY,
    );

    let by = y + 196.0;
    prepare_controls(ctx, state, left, by, 220.0);
    ctx.draw_button(
        rect_wh(left + 232.0, by, 126.0, 38.0),
        "Refresh Stats",
        ActionId::RefreshShaderStats,
        !state.prewarm.running,
        false,
    );
    ctx.draw_button(
        rect_wh(left + 370.0, by, 140.0, 38.0),
        "Open Cache",
        ActionId::OpenCacheFolder,
        true,
        false,
    );
    ctx.draw_button(
        rect_wh(progress.right - 184.0, by, 184.0, 38.0),
        if state.confirm_clear_cache {
            "Confirm Clear Cache?"
        } else {
            "Clear Shader Cache"
        },
        ActionId::ClearShaderCache,
        !state.prewarm.running,
        true,
    );

    // Legacy compatibility is opt-in only. A failed preparation never calls Play.
    let (label, action) = if state.prewarm.running {
        ("Cancel legacy warm-up", ActionId::CancelPrewarm)
    } else {
        ("Legacy warm-up", ActionId::StartPrewarm)
    };
    ctx.draw_button(
        rect_wh(left, by + 54.0, 220.0, 32.0),
        label,
        action,
        state.prewarm.running || state.config.title_exe().is_some(),
        state.prewarm.running,
    );
    ctx.draw_text(
        "Legacy mode starts the game in the background.",
        rect_wh(left + 232.0, by + 54.0, width - 232.0, 32.0),
        &ctx.text.caption,
        theme::TEXT_SECONDARY,
    );

    y += pw_h + 18.0;

    draw_hyperion_card(ctx, state, x, y, w)
}

const HYPERION_CARD_H: f32 = 442.0;

fn draw_hyperion_card(ctx: &mut DrawCtx<'_>, state: &LauncherState, x: f32, y: f32, w: f32) -> f32 {
    let hyp = &state.hyperion;
    let hs = &hyp.status;
    let hr = rect_wh(x, y, w, HYPERION_CARD_H);
    ctx.draw_card(hr, true);

    let left = x + 20.0;
    let iw = w - 40.0;
    let right = x + w - 20.0;

    // Header + Status Pill
    ctx.draw_text(
        "NATIVE PC TEXTURE PACKS  /  PROJECT HYPERION",
        rect_wh(left, y + 15.0, iw - 230.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    let (pbg, pbd, pfg) = match hs.badge {
        PackBadge::Absent => (
            theme::SLATE_PILL_BG,
            theme::SLATE_PILL_BORDER,
            theme::TEXT_SECONDARY,
        ),
        PackBadge::Partial => (theme::GOLD_WASH, theme::GOLD_DIM, theme::GOLD_BRIGHT),
        PackBadge::Ready => (theme::EMERALD_BG, theme::EMERALD_BORDER, theme::EMERALD),
        PackBadge::Stale => (theme::AMBER_BG, theme::AMBER_BORDER, theme::AMBER),
        PackBadge::Corrupt => (theme::CRIMSON_BG, theme::CRIMSON_BORDER, theme::CRIMSON),
    };
    ctx.draw_pill(
        rect_wh(right - 216.0, y + 12.0, 216.0, 24.0),
        hs.badge.label(),
        pbg,
        pbd,
        pfg,
    );

    ctx.draw_text(
        "Optional pre-detiled PC texture packs for faster GPU streaming. Zero-bake instant play stays default; pause or resume anytime.",
        rect_wh(left, y + 37.0, iw, 18.0),
        &ctx.text.caption,
        theme::TEXT_SECONDARY,
    );

    // 3 Inset Metric Tiles (mirroring Shader Cache overview)
    let tile_gap = 14.0;
    let tile_w = (iw - tile_gap * 2.0) / 3.0;
    let tile_y = y + 62.0;
    let tile_h = 84.0;

    let tile1_val = if hs.total_archives > 0 {
        format!("{} / {}", hs.ready_archives, hs.total_archives)
    } else {
        "0 (Optional)".to_owned()
    };
    let tile1_sub = if hs.total_entries > 0 {
        format!("{} mips indexed", format_thousands(hs.total_entries))
    } else {
        "Zero-bake instant play".to_owned()
    };
    let tile1_col = if hs.badge == PackBadge::Ready {
        theme::EMERALD
    } else if hs.badge == PackBadge::Corrupt {
        theme::CRIMSON
    } else {
        theme::GOLD_BRIGHT
    };

    let tile2_val = if hs.disk.existing_pack_bytes > 0 {
        DiskSpaceEstimate::format_bytes(hs.disk.existing_pack_bytes)
    } else if hs.disk.estimated_required_bytes > 0 {
        format!(
            "~{} req",
            DiskSpaceEstimate::format_bytes(hs.disk.estimated_required_bytes)
        )
    } else {
        "0 B used".to_owned()
    };
    let free_str = hs
        .disk
        .available_disk_bytes
        .map(DiskSpaceEstimate::format_bytes)
        .unwrap_or_else(|| "Unknown".to_owned());
    let tile2_sub = if !hs.disk.sufficient_space {
        format!(
            "Need ~{} · only {} free!",
            DiskSpaceEstimate::format_bytes(hs.disk.estimated_required_bytes),
            free_str
        )
    } else if hs.disk.estimated_required_bytes > 0 {
        format!(
            "Need ~{} · {} free",
            DiskSpaceEstimate::format_bytes(hs.disk.estimated_required_bytes),
            free_str
        )
    } else {
        format!("{free_str} free on target drive")
    };
    let tile2_col = if !hs.disk.sufficient_space {
        theme::CRIMSON
    } else {
        theme::TEXT_PRIMARY
    };

    let (tile3_val, tile3_sub, tile3_col) = if hs.is_ds_1_4_ready() {
        let sub = if hs.dstorage_probed && hs.ds_gdeflate_ready && hs.ds_zstd_ready {
            "GDeflate + Zstd GPU decode ready"
        } else {
            "DS 1.4.0 GPU DMA ready (bin\\)"
        };
        (
            "DS 1.4.0 GPU DMA".to_owned(),
            sub.to_owned(),
            theme::EMERALD,
        )
    } else if hs.dstorage_ready && hs.dstorage_probed && hs.ds_gdeflate_ready && !hs.ds_zstd_ready {
        (
            "DS Legacy GPU".to_owned(),
            "GDeflate ready · update to DS 1.4.0".to_owned(),
            theme::AMBER,
        )
    } else {
        (
            "Async + ReBAR".to_owned(),
            "Install DS 1.4.0 for GPU decode".to_owned(),
            theme::GOLD_BRIGHT,
        )
    };

    let tiles = [
        (
            "BAKED PACKS",
            tile1_val,
            tile1_sub,
            tile1_col,
            theme::TEXT_SECONDARY,
        ),
        (
            "PACK STORAGE & FREE SPACE",
            tile2_val,
            tile2_sub,
            tile2_col,
            if !hs.disk.sufficient_space {
                theme::AMBER
            } else {
                theme::TEXT_SECONDARY
            },
        ),
        (
            "GPU STREAMING ENGINE",
            tile3_val,
            tile3_sub,
            tile3_col,
            theme::TEXT_SECONDARY,
        ),
    ];

    for (i, (label, val, sub, val_col, sub_col)) in tiles.iter().enumerate() {
        let tr = rect_wh(
            left + i as f32 * (tile_w + tile_gap),
            tile_y,
            tile_w,
            tile_h,
        );
        ctx.fill_rounded(tr, 8.0, theme::CARD_INSET);
        ctx.stroke_rounded(tr, 8.0, theme::BORDER_SUBTLE, 1.0);
        ctx.draw_text(
            label,
            rect_wh(tr.left + 14.0, tr.top + 10.0, tile_w - 28.0, 14.0),
            &ctx.text.section_hdr,
            theme::TEXT_MUTED,
        );
        ctx.draw_text(
            val,
            rect_wh(tr.left + 14.0, tr.top + 28.0, tile_w - 28.0, 28.0),
            &ctx.text.metric_val,
            *val_col,
        );
        ctx.draw_text(
            sub,
            rect_wh(tr.left + 14.0, tr.top + 59.0, tile_w - 28.0, 16.0),
            &ctx.text.caption,
            *sub_col,
        );
    }

    // Row 1: Format (Codec) selector
    let row1_y = y + 158.0;
    let label_w = 82.0;
    let ctrl_x = left + label_w + 4.0;
    let ctrl_w = iw - label_w - 4.0;
    ctx.draw_text(
        "Format",
        rect_wh(left, row1_y, label_w, 30.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    let compact_codec = ctrl_w < 740.0;
    let codec_items = [
        (
            if compact_codec {
                "GDeflate (GPU)"
            } else {
                "GDeflate (GPU ~61G)"
            },
            ActionId::HyperionSetCodec(PgtxCodec::GDeflate),
            hyp.selected_codec == PgtxCodec::GDeflate,
        ),
        (
            if compact_codec {
                "Zstd (GPU)"
            } else {
                "Zstd (GPU ~55G)"
            },
            ActionId::HyperionSetCodec(PgtxCodec::Zstd),
            hyp.selected_codec == PgtxCodec::Zstd,
        ),
        (
            if compact_codec {
                "Zlib (No DLL)"
            } else {
                "Zlib (~62G, No DLL)"
            },
            ActionId::HyperionSetCodec(PgtxCodec::Zlib),
            hyp.selected_codec == PgtxCodec::Zlib,
        ),
        (
            if compact_codec {
                "Raw DMA"
            } else {
                "Raw (~155G)"
            },
            ActionId::HyperionSetCodec(PgtxCodec::Uncompressed),
            hyp.selected_codec == PgtxCodec::Uncompressed,
        ),
    ];
    ctx.draw_segmented(rect_wh(ctrl_x, row1_y, ctrl_w, 30.0), &codec_items);

    // Row 2: Scope selector
    let row2_y = y + 196.0;
    ctx.draw_text(
        "Scope",
        rect_wh(left, row2_y, label_w, 30.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    let scope_items = [
        (
            "All 57 Packs",
            ActionId::HyperionSetScope(BakeScope::All),
            hyp.selected_scope == BakeScope::All,
        ),
        (
            "City Core (47)",
            ActionId::HyperionSetScope(BakeScope::CityCore),
            hyp.selected_scope == BakeScope::CityCore,
        ),
        (
            "Hot Driving",
            ActionId::HyperionSetScope(BakeScope::HotDriving),
            hyp.selected_scope == BakeScope::HotDriving,
        ),
    ];
    ctx.draw_segmented(rect_wh(ctrl_x, row2_y, ctrl_w, 30.0), &scope_items);

    // Row 3: Pack Folder readout + Change Folder / Default / Open Folder buttons
    let row3_y = y + 234.0;
    ctx.draw_text(
        "Pack Folder",
        rect_wh(left, row3_y, label_w, 32.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    let open_w = 96.0;
    let def_w = 72.0;
    let pick_w = 112.0;
    let open_x = right - open_w;
    let def_x = open_x - 8.0 - def_w;
    let pick_x = def_x - 8.0 - pick_w;
    let path_w = (pick_x - ctrl_x - 10.0).max(160.0);
    let path_r = rect_wh(ctrl_x, row3_y, path_w, 32.0);
    ctx.fill_rounded(path_r, 6.0, theme::CARD_INSET);
    ctx.stroke_rounded(path_r, 6.0, theme::BORDER_SUBTLE, 1.0);
    let displayed_dir = state.displayed_hyperion_packs_dir();
    let dir_label = if state.config.configured_hyperion_packs_dir().is_some() {
        format!("Custom: {}", displayed_dir.display())
    } else {
        displayed_dir.display().to_string()
    };
    ctx.draw_text(
        &dir_label,
        rect_wh(path_r.left + 10.0, path_r.top, path_w - 20.0, 32.0),
        &ctx.text.mono_line,
        theme::TEXT_SECONDARY,
    );
    ctx.draw_button(
        rect_wh(pick_x, row3_y, pick_w, 32.0),
        "Change Folder",
        ActionId::HyperionPickFolder,
        !hyp.is_busy(),
        false,
    );
    ctx.draw_button(
        rect_wh(def_x, row3_y, def_w, 32.0),
        "Default",
        ActionId::HyperionResetFolder,
        state.config.configured_hyperion_packs_dir().is_some() && !hyp.is_busy(),
        false,
    );
    ctx.draw_button(
        rect_wh(open_x, row3_y, open_w, 32.0),
        "Open Folder",
        ActionId::HyperionOpenFolder,
        true,
        false,
    );

    // Progress inset box
    let prog_y = y + 276.0;
    let prog_r = rect_wh(left, prog_y, iw, 94.0);
    ctx.fill_rounded(prog_r, 8.0, theme::CARD_INSET);
    ctx.stroke_rounded(prog_r, 8.0, theme::BORDER_SUBTLE, 1.0);

    let (bar_fraction, detail_text, detail_col) = if hyp.installing_ds {
        (
            Some(hyp.ds_progress.clamp(0.0, 1.0)),
            "Downloading official Microsoft DirectStorage 1.4.0 NuGet & verifying SHA-256 checksums.".to_owned(),
            theme::GOLD_BRIGHT,
        )
    } else if hyp.running {
        (
            hyp.last_frame.as_ref().and_then(|f| f.fraction()),
            "Pause and cancel finish the active pack cleanly. Completed packs stay usable immediately.".to_owned(),
            theme::TEXT_SECONDARY,
        )
    } else if hyp.verifying {
        (
            None,
            "Verifying .pgtx headers, entry tables, and source archive digests…".to_owned(),
            theme::GOLD_BRIGHT,
        )
    } else if !hs.disk.sufficient_space {
        (
            None,
            "Not enough free space on target drive. Pick another folder, choose Zstd/City Core, or free disk space.".to_owned(),
            theme::AMBER,
        )
    } else if hyp.selected_codec_needs_dstorage() && !hyp.selected_codec_supported() {
        let hint = if hs.dstorage_ready && hs.dstorage_probed && !hs.ds_zstd_ready {
            "Installed dstorage.dll does not expose Zstd — click 'Install DirectStorage 1.4.0' or choose GDeflate / Zlib."
        } else {
            "GDeflate & Zstd require DirectStorage 1.4.0 — click 'Install DirectStorage 1.4.0' or switch to Zlib (No DLL)."
        };
        (None, hint.to_owned(), theme::AMBER)
    } else if state.game_running {
        (
            None,
            "Close the running game before building or clearing texture packs.".to_owned(),
            theme::TEXT_SECONDARY,
        )
    } else if state.config.title_exe().is_none() {
        (
            None,
            "Locate game_scarlett_master.exe on the Play tab first to scan and bake texture packs."
                .to_owned(),
            theme::AMBER,
        )
    } else {
        let frac = if hs.total_archives > 0 && hs.ready_archives > 0 {
            Some((hs.ready_archives as f32 / hs.total_archives as f32).clamp(0.0, 1.0))
        } else {
            None
        };
        let scope_name = match hyp.selected_scope {
            BakeScope::All => "All packs",
            BakeScope::CityCore => "City Core",
            BakeScope::HotDriving => "Hot Driving",
        };
        let detail = if hs.disk.estimated_required_bytes > 0 {
            format!(
                "Format: {} · Scope: {} · Est. {} remaining · Play anytime with zero or partial packs.",
                hyp.selected_codec.as_str(),
                scope_name,
                DiskSpaceEstimate::format_bytes(hs.disk.estimated_required_bytes)
            )
        } else if hs.badge == PackBadge::Ready {
            format!(
                "Format: {} · Scope: {} · All selected packs up to date · Play anytime.",
                hyp.selected_codec.as_str(),
                scope_name,
            )
        } else {
            format!(
                "Format: {} · Scope: {} · Optional — zero-bake instant play stays active.",
                hyp.selected_codec.as_str(),
                scope_name,
            )
        };
        (frac, detail, theme::TEXT_SECONDARY)
    };

    ctx.draw_text(
        &hyp.status_line,
        rect_wh(left + 16.0, prog_y + 12.0, iw - 110.0, 20.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    if let Some(frac) = bar_fraction {
        ctx.draw_text(
            &format!("{:.0}%", (frac * 100.0).floor()),
            rect_wh(right - 92.0, prog_y + 12.0, 76.0, 20.0),
            &ctx.text.body_right,
            theme::GOLD_BRIGHT,
        );
    }
    ctx.draw_progress_bar(
        rect_wh(left + 16.0, prog_y + 42.0, iw - 32.0, 12.0),
        bar_fraction.unwrap_or(0.0),
    );
    ctx.draw_text(
        &detail_text,
        rect_wh(left + 16.0, prog_y + 64.0, iw - 32.0, 18.0),
        &ctx.text.caption,
        detail_col,
    );

    // Action Button Row
    let by = y + 384.0;
    let cta_w = 186.0;
    if hyp.running {
        let half = (cta_w - 8.0) * 0.5;
        ctx.draw_button(
            rect_wh(left, by, half, 38.0),
            if hyp.paused { "Resume" } else { "Pause" },
            ActionId::HyperionPauseResume,
            true,
            false,
        );
        ctx.draw_button(
            rect_wh(left + half + 8.0, by, half, 38.0),
            "Cancel",
            ActionId::HyperionCancel,
            true,
            true,
        );
    } else if hyp.verifying {
        ctx.draw_button(
            rect_wh(left, by, 98.0, 38.0),
            "Verifying…",
            ActionId::HyperionStartBake,
            false,
            false,
        );
        ctx.draw_button(
            rect_wh(left + 106.0, by, 80.0, 38.0),
            "Cancel",
            ActionId::HyperionCancel,
            true,
            true,
        );
    } else {
        let cta_label = match hs.badge {
            PackBadge::Absent => "BAKE TEXTURE PACKS",
            PackBadge::Partial | PackBadge::Stale | PackBadge::Corrupt | PackBadge::Ready => {
                "RESUME BAKE"
            }
        };
        let can_bake = state.config.title_exe().is_some()
            && hs.disk.sufficient_space
            && hyp.selected_codec_supported()
            && !hyp.installing_ds;
        ctx.draw_gold_button(
            rect_wh(left, by, cta_w, 38.0),
            cta_label,
            ActionId::HyperionStartBake,
            can_bake,
            false,
        );
    }

    let ds_x = left + cta_w + 8.0;
    let ds_w = 186.0;
    if hyp.installing_ds {
        ctx.draw_button(
            rect_wh(ds_x, by, ds_w, 38.0),
            "Cancel DS Install",
            ActionId::HyperionCancel,
            true,
            true,
        );
    } else if hs.is_ds_1_4_ready() {
        ctx.draw_pill(
            rect_wh(ds_x, by + 4.0, ds_w, 30.0),
            "DS 1.4.0 INSTALLED",
            theme::EMERALD_BG,
            theme::EMERALD_BORDER,
            theme::EMERALD,
        );
    } else {
        ctx.draw_accent_button(
            rect_wh(ds_x, by, ds_w, 38.0),
            "Install DirectStorage 1.4.0",
            ActionId::HyperionInstallDirectStorage,
            !hyp.is_busy(),
        );
    }

    let verify_x = ds_x + ds_w + 8.0;
    let verify_w = 74.0;
    ctx.draw_button(
        rect_wh(verify_x, by, verify_w, 38.0),
        "Verify",
        ActionId::HyperionVerify,
        state.config.title_exe().is_some() && !hyp.is_busy(),
        false,
    );

    let refresh_x = verify_x + verify_w + 8.0;
    let refresh_w = 78.0;
    ctx.draw_button(
        rect_wh(refresh_x, by, refresh_w, 38.0),
        "Refresh",
        ActionId::HyperionRefresh,
        true,
        false,
    );

    let clear_w = 164.0;
    ctx.draw_button(
        rect_wh(right - clear_w, by, clear_w, 38.0),
        if hyp.confirm_clear {
            "Confirm Clear Packs?"
        } else {
            "Clear Packs"
        },
        ActionId::HyperionClearPacks,
        hyp.can_clear() && !hyp.is_busy(),
        true,
    );

    y + HYPERION_CARD_H
}

// =================================================================================================
// TAB 4: MODS & SAVES
// =================================================================================================
fn draw_mods_saves_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    // Save Migrator Card
    let detected_count = state.saves.detected_sources.len().min(2);
    let save_h = 196.0 + (detected_count as f32 * 40.0);
    let sr = rect_wh(x, y, w, save_h);
    ctx.draw_card(sr, true);

    ctx.draw_text(
        "SAVE IMPORT  /  PREVIEW & VERIFIED BACKUP",
        rect_wh(sr.left + 20.0, sr.top + 16.0, w - 180.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    ctx.draw_pill(
        rect_wh(sr.right - 172.0, sr.top + 13.0, 152.0, 22.0),
        "AUTO-BACKUP FIRST",
        theme::EMERALD_BG,
        theme::EMERALD_BORDER,
        theme::EMERALD,
    );

    let stats_line = format!(
        "Active Saves: {} files ({}) · Backups in backups\\: {} · Last modified: {}",
        state.saves.file_count,
        format_bytes(state.saves.total_bytes),
        state.saves.backup_count,
        state
            .saves
            .last_modified
            .as_deref()
            .unwrap_or("No saves yet")
    );
    ctx.draw_text(
        &stats_line,
        rect_wh(sr.left + 20.0, sr.top + 42.0, w - 40.0, 20.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        "Before importing any save folder, PegasusVI Launcher always snapshots your current data\\7952987A\\saves\\ into backups\\saves_<timestamp>\\ and verifies every copied file's SHA-256 hash.",
        rect_wh(sr.left + 20.0, sr.top + 66.0, w - 40.0, 34.0),
        &ctx.text.caption_wrap,
        theme::TEXT_SECONDARY,
    );

    let btn_y = sr.top + 112.0;
    ctx.draw_gold_button(
        rect_wh(sr.left + 20.0, btn_y, 252.0, 36.0),
        "CHOOSE OLD BUILD OR SAVES",
        ActionId::PickAndMigrateSaves,
        state.can_open_setup(),
        false,
    );
    ctx.draw_button(
        rect_wh(sr.left + 284.0, btn_y, 178.0, 36.0),
        "Backup Current Saves",
        ActionId::BackupCurrentSaves,
        state.saves.file_count > 0,
        false,
    );
    ctx.draw_button(
        rect_wh(sr.left + 474.0, btn_y, 158.0, 36.0),
        "Open Saves Folder",
        ActionId::OpenSavesFolder,
        true,
        false,
    );

    // Optional detected candidate save directories
    let mut dy = btn_y + 48.0;
    if detected_count > 0 {
        for (idx, path) in state.saves.detected_sources.iter().take(2).enumerate() {
            let row = rect_wh(sr.left + 20.0, dy, w - 40.0, 32.0);
            ctx.fill_rounded(row, 6.0, theme::CARD_INSET);
            ctx.stroke_rounded(row, 6.0, theme::BORDER_SUBTLE, 1.0);
            ctx.draw_text(
                &format!("Detected source: {}", path.display()),
                rect_wh(row.left + 12.0, row.top, row.right - row.left - 134.0, 32.0),
                &ctx.text.caption,
                theme::TEXT_SECONDARY,
            );
            ctx.draw_button(
                rect_wh(row.right - 114.0, row.top + 4.0, 106.0, 24.0),
                "Review import",
                ActionId::MigrateDetectedSource(idx),
                state.can_open_setup(),
                false,
            );
            dy += 40.0;
        }
    } else {
        ctx.draw_text(
            &format!("Active folder: {}", state.saves.saves_dir.display()),
            rect_wh(sr.left + 20.0, dy, w - 40.0, 18.0),
            &ctx.text.mono_line,
            theme::TEXT_MUTED,
        );
    }

    y += save_h + 18.0;

    // Non-Destructive Mod Manager Card
    let enabled_n = state.mods.iter().filter(|m| m.enabled).count();
    let disabled_n = state.mods.len().saturating_sub(enabled_n);
    let mod_rows = state.mods.len().max(1);
    let mods_h = 82.0 + mod_rows as f32 * 56.0;
    let mr = rect_wh(x, y, w, mods_h);
    ctx.draw_card(mr, false);

    ctx.draw_text(
        "NON-DESTRUCTIVE MOD MANAGER (mods\\ <-> mods_disabled\\)",
        rect_wh(mr.left + 20.0, mr.top + 18.0, w - 320.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    ctx.draw_text(
        &format!("{enabled_n} enabled · {disabled_n} disabled · Disabling safely moves mods without deleting"),
        rect_wh(mr.left + 20.0, mr.top + 38.0, w - 320.0, 18.0),
        &ctx.text.caption,
        theme::TEXT_SECONDARY,
    );
    ctx.draw_button(
        rect_wh(mr.right - 290.0, mr.top + 18.0, 114.0, 32.0),
        "Refresh",
        ActionId::RefreshModsSaves,
        true,
        false,
    );
    ctx.draw_button(
        rect_wh(mr.right - 166.0, mr.top + 18.0, 146.0, 32.0),
        "Open Mods Folder",
        ActionId::OpenModsFolder,
        true,
        false,
    );

    let mut my = mr.top + 72.0;
    if state.mods.is_empty() {
        let er = rect_wh(mr.left + 20.0, my, w - 40.0, 56.0);
        ctx.fill_rounded(er, 8.0, theme::CARD_INSET);
        ctx.stroke_rounded(er, 8.0, theme::BORDER_SUBTLE, 1.0);
        ctx.draw_text(
            "No mods installed in mods\\ or mods_disabled\\ yet.",
            rect_wh(er.left + 16.0, er.top + 8.0, w - 72.0, 20.0),
            &ctx.text.body_semi,
            theme::TEXT_PRIMARY,
        );
        ctx.draw_text(
            "Drop .asi, .dll, .rpf archives, or mod folders into mods\\ and click Refresh to toggle them cleanly.",
            rect_wh(er.left + 16.0, er.top + 28.0, w - 72.0, 18.0),
            &ctx.text.caption,
            theme::TEXT_MUTED,
        );
    } else {
        for (idx, item) in state.mods.iter().enumerate() {
            let row = rect_wh(mr.left + 20.0, my, w - 40.0, 48.0);
            ctx.fill_rounded(row, 8.0, theme::CARD_INSET);
            ctx.stroke_rounded(row, 8.0, theme::BORDER_SUBTLE, 1.0);

            let (tbg, tbd, tfg) = if item.enabled {
                (theme::GOLD_WASH, theme::GOLD_DIM, theme::GOLD_BRIGHT)
            } else {
                (
                    theme::SLATE_PILL_BG,
                    theme::SLATE_PILL_BORDER,
                    theme::TEXT_MUTED,
                )
            };
            ctx.draw_pill(
                rect_wh(row.left + 12.0, row.top + 13.0, 68.0, 22.0),
                &item.kind_tag,
                tbg,
                tbd,
                tfg,
            );

            ctx.draw_text(
                &item.display_name,
                rect_wh(
                    row.left + 92.0,
                    row.top + 6.0,
                    row.right - row.left - 240.0,
                    20.0,
                ),
                &ctx.text.body_semi,
                if item.enabled {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_SECONDARY
                },
            );
            let status_note = if item.enabled {
                if item.builtin_trainer {
                    "Built-in · F5 / RB+Left · Active in mods\\"
                } else {
                    "Active in mods\\"
                }
            } else if item.disabled_in_place {
                "Disabled (.disabled in mods\\)"
            } else {
                "Parked in mods_disabled\\"
            };
            ctx.draw_text(
                &format!(
                    "{} · {} file(s) · {status_note}",
                    format_bytes(item.total_bytes),
                    item.file_count,
                ),
                rect_wh(
                    row.left + 92.0,
                    row.top + 25.0,
                    row.right - row.left - 240.0,
                    16.0,
                ),
                &ctx.text.caption,
                theme::TEXT_MUTED,
            );

            ctx.draw_toggle(
                row.right - 64.0,
                row.top + 24.0,
                item.enabled,
                ActionId::ToggleMod(idx),
                true,
            );
            my += 56.0;
        }
    }

    y + mods_h
}

// =================================================================================================
// TAB 5: DIAGNOSTICS, WATCHDOG & FORENSIC TELEMETRY
// =================================================================================================
fn draw_diagnostics_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let qs = &state.quick_settings;
    let d3d_dbg = state.config.d3d12_debug;
    let any_armed = state.any_diagnostic_armed();

    // 1. Hero Banner / Overhead Status Strip
    let hr = rect_wh(x, y, w, DIAG_HERO_H);
    ctx.draw_card(hr, true);

    let (accent, pill_text, pbg, pbd, pfg) = if d3d_dbg {
        (
            theme::CRIMSON,
            "D3D12 DEBUG ARMED · SEVERE COST",
            theme::CRIMSON_BG,
            theme::CRIMSON_BORDER,
            theme::CRIMSON,
        )
    } else if qs.inquisitor_mode {
        (
            theme::GOLD_BRIGHT,
            "INQUISITOR ARMED · OPT-IN OVERHEAD",
            theme::GOLD_WASH,
            theme::GOLD_DIM,
            theme::GOLD_BRIGHT,
        )
    } else if qs.visual_sentinel || qs.inquisitor_pause {
        (
            theme::AMBER,
            "SENTINEL ARMED · OPT-IN OVERHEAD",
            theme::AMBER_BG,
            theme::AMBER_BORDER,
            theme::AMBER,
        )
    } else if qs.hud_mode != HudMode::Off {
        (
            theme::GOLD,
            "F2 HUD ACTIVE · LOW OVERHEAD",
            theme::GOLD_WASH,
            theme::GOLD_DIM,
            theme::GOLD_BRIGHT,
        )
    } else {
        (
            theme::EMERALD,
            "ALL OFF · 0.00 ms / 0 B VRAM",
            theme::EMERALD_BG,
            theme::EMERALD_BORDER,
            theme::EMERALD,
        )
    };

    ctx.fill_rounded(
        rect_wh(hr.left + 1.0, hr.top + 10.0, 4.0, DIAG_HERO_H - 20.0),
        2.0,
        accent,
    );

    let right_ctrl_w = 248.0;
    let right_ctrl_x = hr.right - 18.0 - right_ctrl_w;
    let left_text_x = hr.left + 20.0;
    let left_text_w = (right_ctrl_x - left_text_x - 14.0).max(200.0);

    ctx.draw_text(
        "DIAGNOSTICS & FORENSIC TELEMETRY COMMAND DECK",
        rect_wh(left_text_x, hr.top + 11.0, left_text_w, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );

    let mut active_tags: Vec<&str> = Vec::new();
    if qs.inquisitor_mode {
        active_tags.push("Inquisitor Watchdog");
    }
    if qs.inquisitor_pause {
        active_tags.push("Pause-on-Anomaly");
    }
    if qs.visual_sentinel {
        active_tags.push("Augur Sentinel");
    }
    if d3d_dbg {
        active_tags.push("D3D12 Debug");
    }
    if qs.hud_mode != HudMode::Off {
        active_tags.push("F2 Telemetry HUD");
    }

    let hero_title = if active_tags.is_empty() {
        "Zero-Overhead Default Mode (All Diagnostics Off)".to_owned()
    } else {
        format!("Armed: {}", active_tags.join(" · "))
    };
    ctx.draw_text(
        &hero_title,
        rect_wh(left_text_x, hr.top + 30.0, left_text_w, 22.0),
        &ctx.text.card_title,
        theme::TEXT_PRIMARY,
    );
    let hero_sub = if any_armed {
        "Opt-in developer/triage hooks active · Synced losslessly with settings.ini [overlay] & PEGASUS_INQUISITOR=1"
    } else {
        "Every watchdog, visual tracer, debug layer, and HUD is OFF by default for maximum FPS."
    };
    ctx.draw_text(
        hero_sub,
        rect_wh(left_text_x, hr.top + 55.0, left_text_w, 18.0),
        &ctx.text.caption,
        theme::TEXT_SECONDARY,
    );

    ctx.draw_pill(
        rect_wh(right_ctrl_x, hr.top + 12.0, right_ctrl_w, 22.0),
        pill_text,
        pbg,
        pbd,
        pfg,
    );
    ctx.draw_button(
        rect_wh(right_ctrl_x, hr.top + 42.0, right_ctrl_w, 30.0),
        "Reset All to Off (Zero Overhead)",
        ActionId::ResetAllDiagnostics,
        any_armed,
        false,
    );

    y += DIAG_HERO_H + 14.0;

    // 2. Two-column Control Row: Card 1 (Inquisitor Autopsy Harness) + Card 2 (Visual & Engine Diagnostics)
    let col_gap = 16.0;
    let left_w = ((w - col_gap) * 0.54).round();
    let right_w = w - col_gap - left_w;
    let right_x = x + left_w + col_gap;

    // CARD 1 (Left): Inquisitor Autopsy Harness
    let c1 = rect_wh(x, y, left_w, DIAG_MID_H);
    ctx.draw_card(c1, qs.inquisitor_mode);

    let c1_x = c1.left + 18.0;
    let c1_w = left_w - 36.0;
    ctx.draw_text(
        "INQUISITOR AUTOPSY HARNESS",
        rect_wh(c1_x, c1.top + 12.0, c1_w - 124.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    ctx.draw_pill(
        rect_wh(c1.right - 134.0, c1.top + 10.0, 116.0, 20.0),
        if qs.inquisitor_mode {
            "WATCHDOG ARMED"
        } else {
            "OPT-IN · OFF"
        },
        if qs.inquisitor_mode {
            theme::GOLD_WASH
        } else {
            theme::SLATE_PILL_BG
        },
        if qs.inquisitor_mode {
            theme::GOLD_DIM
        } else {
            theme::SLATE_PILL_BORDER
        },
        if qs.inquisitor_mode {
            theme::GOLD_BRIGHT
        } else {
            theme::TEXT_SECONDARY
        },
    );

    // Master toggle: Inquisitor Root-Cause Watchdog
    let r1_y = c1.top + 38.0;
    ctx.draw_text(
        "Inquisitor Root-Cause Watchdog",
        rect_wh(c1_x, r1_y, c1_w - 64.0, 18.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        "2 ms live watchdog · mid-stall stack & lock-owner trace · missed shaders/PSOs · bottleneck verdict · zero clean-frame noise",
        rect_wh(c1_x, r1_y + 19.0, c1_w - 64.0, 32.0),
        &ctx.text.caption_wrap,
        theme::TEXT_SECONDARY,
    );
    ctx.draw_toggle(
        c1.right - 66.0,
        r1_y + 20.0,
        qs.inquisitor_mode,
        ActionId::ToggleInquisitorMode,
        true,
    );

    ctx.line(
        c1_x,
        c1.top + 95.5,
        c1.right - 18.0,
        c1.top + 95.5,
        theme::BORDER_SUBTLE,
        1.0,
    );

    // Sub-toggle: Pause-on-Anomaly Deep Autopsy
    let r2_y = c1.top + 103.0;
    ctx.draw_text(
        "Pause-on-Anomaly Deep Autopsy",
        rect_wh(c1_x, r2_y, c1_w - 64.0, 18.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    let pause_sub = if qs.inquisitor_pause && !qs.inquisitor_mode {
        "Armed in settings.ini — turn Inquisitor Watchdog ON above to capture GPU passes, targets & stacks with auto-resume guard"
    } else {
        "Briefly pauses on verified anomalies to grab full GPU pass timings, targets & call stacks (auto-resumes safely)"
    };
    ctx.draw_text(
        pause_sub,
        rect_wh(c1_x, r2_y + 19.0, c1_w - 64.0, 32.0),
        &ctx.text.caption_wrap,
        if qs.inquisitor_pause && !qs.inquisitor_mode {
            theme::AMBER
        } else {
            theme::TEXT_SECONDARY
        },
    );
    ctx.draw_toggle(
        c1.right - 66.0,
        r2_y + 20.0,
        qs.inquisitor_pause,
        ActionId::ToggleInquisitorPause,
        true,
    );

    ctx.line(
        c1_x,
        c1.top + 160.5,
        c1.right - 18.0,
        c1.top + 160.5,
        theme::BORDER_SUBTLE,
        1.0,
    );

    // Segmented selector: Hitch Sensitivity
    let r3_y = c1.top + 168.0;
    ctx.draw_text(
        "Hitch Sensitivity",
        rect_wh(c1_x, r3_y, 132.0, 18.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        qs.inquisitor_sensitivity.threshold_hint(),
        rect_wh(c1_x + 132.0, r3_y, c1_w - 132.0, 18.0),
        &ctx.text.body_right,
        if qs.inquisitor_mode {
            theme::GOLD_BRIGHT
        } else {
            theme::TEXT_SECONDARY
        },
    );
    let use_full_sens = c1_w >= 415.0;
    let sens_items: [(&str, ActionId, bool); 3] = InquisitorSensitivity::ALL.map(|s| {
        (
            if use_full_sens {
                s.label()
            } else {
                s.compact_label()
            },
            ActionId::SetInquisitorSensitivity(s),
            qs.inquisitor_sensitivity == s,
        )
    });
    ctx.draw_segmented(rect_wh(c1_x, r3_y + 21.0, c1_w, 30.0), &sens_items);

    // Honest opt-in overhead note box
    let note_r = rect_wh(c1_x, c1.top + 227.0, c1_w, 40.0);
    ctx.fill_rounded(note_r, 6.0, theme::CARD_INSET);
    ctx.stroke_rounded(note_r, 6.0, theme::BORDER_SUBTLE, 1.0);
    ctx.draw_text(
        "Opt-in developer/triage mode — uses extra CPU/GPU while active; clean frames are discarded automatically. CLI override: PEGASUS_INQUISITOR=1",
        rect(
            note_r.left + 10.0,
            note_r.top + 4.0,
            note_r.right - 10.0,
            note_r.bottom - 2.0,
        ),
        &ctx.text.caption_wrap,
        theme::TEXT_MUTED,
    );

    // CARD 2 (Right): Visual & Engine Diagnostics
    let c2 = rect_wh(right_x, y, right_w, DIAG_MID_H);
    ctx.draw_card(c2, false);

    let c2_x = c2.left + 18.0;
    let c2_w = right_w - 36.0;
    ctx.draw_text(
        "VISUAL & ENGINE DIAGNOSTICS",
        rect_wh(c2_x, c2.top + 12.0, c2_w, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );

    // Augur Sentinel toggle
    let s1_y = c2.top + 38.0;
    ctx.draw_text(
        "Augur Sentinel (Visual Anomaly Tracer)",
        rect_wh(c2_x, s1_y, c2_w - 64.0, 18.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    let sentinel_sub = if qs.inquisitor_mode {
        "Coordinated automatically while Inquisitor is ON · Traces flicker, exposure flashes, shadow drops & pop-ins"
    } else {
        "Traces flicker, exposure flashes, shadow drops & pop-ins · Coordinated automatically when Inquisitor is ON"
    };
    ctx.draw_text(
        sentinel_sub,
        rect_wh(c2_x, s1_y + 19.0, c2_w - 64.0, 36.0),
        &ctx.text.caption_wrap,
        if qs.inquisitor_mode {
            theme::GOLD_BRIGHT
        } else {
            theme::TEXT_SECONDARY
        },
    );
    ctx.draw_toggle(
        c2.right - 66.0,
        s1_y + 20.0,
        qs.visual_sentinel,
        ActionId::ToggleVisualSentinel,
        true,
    );

    ctx.line(
        c2_x,
        c2.top + 101.5,
        c2.right - 18.0,
        c2.top + 101.5,
        theme::BORDER_SUBTLE,
        1.0,
    );

    // D3D12 Debug Layer toggle + severe perf cost warning badge
    let s2_y = c2.top + 109.0;
    let warn_pill_w = 88.0;
    let warn_pill_x = c2.right - 66.0 - 10.0 - warn_pill_w;
    ctx.draw_text(
        "D3D12 Debug Layer",
        rect(
            c2_x,
            s2_y,
            (warn_pill_x - 6.0).max(c2_x + 110.0),
            s2_y + 18.0,
        ),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_pill(
        rect_wh(warn_pill_x, s2_y, warn_pill_w, 18.0),
        "SEVERE COST",
        if d3d_dbg {
            theme::CRIMSON_BG
        } else {
            theme::AMBER_BG
        },
        if d3d_dbg {
            theme::CRIMSON_BORDER
        } else {
            theme::AMBER_BORDER
        },
        if d3d_dbg {
            theme::CRIMSON
        } else {
            theme::AMBER
        },
    );
    ctx.draw_text(
        "Developers only · Full D3D12 GPU/API validation (PEGASUS_D3D12_DEBUG=1) with severe FPS & CPU cost",
        rect_wh(c2_x, s2_y + 21.0, c2_w - 64.0, 36.0),
        &ctx.text.caption_wrap,
        if d3d_dbg {
            theme::CRIMSON
        } else {
            theme::TEXT_SECONDARY
        },
    );
    ctx.draw_toggle(
        c2.right - 66.0,
        s2_y + 22.0,
        d3d_dbg,
        ActionId::ToggleD3d12Debug,
        true,
    );

    ctx.line(
        c2_x,
        c2.top + 178.5,
        c2.right - 18.0,
        c2.top + 178.5,
        theme::BORDER_SUBTLE,
        1.0,
    );

    // F2 Performance Telemetry HUD segmented selector
    let s3_y = c2.top + 191.0;
    ctx.draw_text(
        "F2 Performance Telemetry HUD",
        rect_wh(c2_x, s3_y, c2_w, 18.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        "In-game frametime, FPS & GPU pacing overlay (Off by default)",
        rect_wh(c2_x, s3_y + 19.0, c2_w, 16.0),
        &ctx.text.caption,
        theme::TEXT_MUTED,
    );
    let hud_items: Vec<(&str, ActionId, bool)> = HudMode::ALL
        .iter()
        .map(|&m| (m.label(), ActionId::SetHudMode(m), qs.hud_mode == m))
        .collect();
    ctx.draw_segmented(rect_wh(c2_x, s3_y + 40.0, c2_w, 32.0), &hud_items);

    y += DIAG_MID_H + 14.0;

    // 3. Card 3: Latest Autopsy Dossier & Quick Actions (live captures\ scanner)
    let dr = rect_wh(x, y, w, DIAG_DOSSIER_H);
    ctx.draw_card(dr, false);

    let d = &state.diagnostics;
    let snap_pill_w = 132.0;
    let kind_pill_w = 148.0;
    let snap_pill_x = dr.right - 18.0 - snap_pill_w;
    let kind_pill_x = snap_pill_x - 8.0 - kind_pill_w;

    ctx.draw_text(
        "LATEST AUTOPSY DOSSIER & CAPTURES (captures\\)",
        rect(
            dr.left + 18.0,
            dr.top + 13.0,
            (kind_pill_x - 10.0).max(dr.left + 200.0),
            dr.top + 29.0,
        ),
        &ctx.text.section_hdr,
        theme::GOLD,
    );

    let (kbg, kbd, kfg) = match d.kind {
        DossierKind::Inquisitor => (theme::GOLD_WASH, theme::GOLD_DIM, theme::GOLD_BRIGHT),
        DossierKind::Sentinel => (theme::AMBER_BG, theme::AMBER_BORDER, theme::AMBER),
        DossierKind::None => (
            theme::SLATE_PILL_BG,
            theme::SLATE_PILL_BORDER,
            theme::TEXT_SECONDARY,
        ),
    };
    ctx.draw_pill(
        rect_wh(kind_pill_x, dr.top + 11.0, kind_pill_w, 22.0),
        d.kind.pill_label(),
        kbg,
        kbd,
        kfg,
    );
    ctx.draw_pill(
        rect_wh(snap_pill_x, dr.top + 11.0, snap_pill_w, 22.0),
        &format!("{} F10 SNAPSHOTS", d.diag_snapshot_count),
        theme::SLATE_PILL_BG,
        theme::SLATE_PILL_BORDER,
        theme::TEXT_PRIMARY,
    );

    let inset = rect_wh(dr.left + 18.0, dr.top + 42.0, w - 36.0, 96.0);
    ctx.fill_rounded(inset, 8.0, theme::CARD_INSET);
    ctx.stroke_rounded(inset, 8.0, theme::BORDER_SUBTLE, 1.0);

    let sess_headline = match d.kind {
        DossierKind::Inquisitor => format!(
            "Session: {}  ·  {} incident(s)  ·  {} unique culprit(s)",
            d.session_name.as_deref().unwrap_or("inquisitor"),
            d.incident_count,
            d.unique_culprits
        ),
        DossierKind::Sentinel => format!(
            "Session: {}  ·  {} anomaly(s)  ·  {} unique source(s)",
            d.session_name.as_deref().unwrap_or("sentinel"),
            d.incident_count,
            d.unique_culprits
        ),
        DossierKind::None => "No Inquisitor or Sentinel dossiers recorded yet.".to_owned(),
    };
    let tally = format!(
        "{} Inquisitor · {} Sentinel · {} diag_*",
        d.inquisitor_sessions, d.sentinel_sessions, d.diag_snapshot_count
    );
    ctx.draw_text(
        &sess_headline,
        rect_wh(
            inset.left + 14.0,
            inset.top + 8.0,
            (inset.right - inset.left - 242.0).max(200.0),
            20.0,
        ),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        &tally,
        rect_wh(inset.right - 224.0, inset.top + 8.0, 210.0, 20.0),
        &ctx.text.body_right,
        theme::TEXT_MUTED,
    );

    ctx.line(
        inset.left + 14.0,
        inset.top + 32.5,
        inset.right - 14.0,
        inset.top + 32.5,
        theme::BORDER_SUBTLE,
        1.0,
    );

    let verdict_col = match d.kind {
        DossierKind::None => theme::TEXT_SECONDARY,
        _ if d.incident_count == 0 => theme::EMERALD,
        DossierKind::Inquisitor => theme::GOLD_BRIGHT,
        DossierKind::Sentinel => theme::AMBER,
    };
    ctx.draw_text(
        &d.top_verdict,
        rect_wh(
            inset.left + 14.0,
            inset.top + 38.0,
            inset.right - inset.left - 28.0,
            20.0,
        ),
        &ctx.text.mono_line,
        verdict_col,
    );
    ctx.draw_text(
        &d.detail_line,
        rect_wh(
            inset.left + 14.0,
            inset.top + 61.0,
            inset.right - inset.left - 28.0,
            28.0,
        ),
        &ctx.text.caption_wrap,
        theme::TEXT_SECONDARY,
    );

    let btn_y = dr.top + 150.0;
    ctx.draw_button(
        rect_wh(dr.left + 18.0, btn_y, 168.0, 34.0),
        "Open Captures Folder",
        ActionId::OpenCapturesFolder,
        true,
        false,
    );
    ctx.draw_button(
        rect_wh(dr.left + 196.0, btn_y, 162.0, 34.0),
        "Open Latest Verdict",
        ActionId::OpenLatestVerdict,
        d.verdict_file.is_some(),
        false,
    );
    ctx.draw_gold_button(
        rect_wh(dr.left + 368.0, btn_y, 178.0, 34.0),
        "COPY LATEST VERDICT",
        ActionId::CopyLatestVerdict,
        d.has_dossier(),
        false,
    );
    ctx.draw_button(
        rect_wh(dr.right - 18.0 - 108.0, btn_y, 108.0, 34.0),
        "Refresh",
        ActionId::RefreshDiagnostics,
        true,
        false,
    );

    y += DIAG_DOSSIER_H + 12.0;

    // 4. Compact In-Game Forensic Hotkeys Footer Strip
    let fr = rect_wh(x, y, w, DIAG_FOOTER_H);
    ctx.draw_card(fr, false);
    ctx.draw_text(
        "IN-GAME HOTKEYS",
        rect_wh(fr.left + 18.0, fr.top, 124.0, DIAG_FOOTER_H),
        &ctx.text.section_hdr,
        theme::GOLD,
    );

    let hotkeys: [(&str, f32, &str, f32); 4] = [
        ("F2", 34.0, "Toggle HUD", 0.20),
        ("Shift+F2", 62.0, "Cycle HUD Style", 0.24),
        ("F10", 38.0, "Black-Box Snapshot", 0.25),
        ("Shift+F10", 68.0, "Snapshot + Anomaly Marker", 0.31),
    ];
    let mut hx = fr.left + 148.0;
    let total_hk_w = (fr.right - 18.0 - hx).max(320.0);
    for (key, pill_w, desc, share) in hotkeys {
        let slot_w = (total_hk_w * share).floor();
        ctx.draw_pill(
            rect_wh(hx, fr.top + 11.0, pill_w, 22.0),
            key,
            theme::CARD_INSET,
            theme::BORDER_STRONG,
            theme::GOLD_BRIGHT,
        );
        ctx.draw_text(
            desc,
            rect_wh(
                hx + pill_w + 7.0,
                fr.top,
                (slot_w - pill_w - 11.0).max(40.0),
                DIAG_FOOTER_H,
            ),
            &ctx.text.caption,
            theme::TEXT_SECONDARY,
        );
        hx += slot_w;
    }

    y + DIAG_FOOTER_H
}

// =================================================================================================
// TAB 6: PLAIN-ENGLISH CRASH DOCTOR
// =================================================================================================
fn draw_crash_doctor_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let diag = &state.doctor.primary;
    let (accent, pbg, pbd, pfg) = match diag.severity {
        DiagnosisSeverity::Healthy => (
            theme::EMERALD,
            theme::EMERALD_BG,
            theme::EMERALD_BORDER,
            theme::EMERALD,
        ),
        DiagnosisSeverity::Historical | DiagnosisSeverity::Warning => (
            theme::AMBER,
            theme::AMBER_BG,
            theme::AMBER_BORDER,
            theme::AMBER,
        ),
        DiagnosisSeverity::Critical => (
            theme::CRIMSON,
            theme::CRIMSON_BG,
            theme::CRIMSON_BORDER,
            theme::CRIMSON,
        ),
    };

    // Primary Diagnosis Hero Card
    let hero_h = 228.0;
    let hr = rect_wh(x, y, w, hero_h);
    ctx.draw_card(hr, false);
    ctx.fill_rounded(
        rect_wh(hr.left + 1.0, hr.top + 10.0, 4.0, hero_h - 20.0),
        2.0,
        accent,
    );

    let sev_w = match diag.severity {
        DiagnosisSeverity::Historical => 332.0,
        _ => 108.0,
    };
    let right_limit = if diag.action.is_some() {
        hr.right - 234.0
    } else {
        hr.right - 22.0
    };
    let tag_x = hr.left + 22.0 + sev_w + 8.0;
    let tag_w = (right_limit - tag_x).clamp(120.0, 232.0);
    ctx.draw_pill(
        rect_wh(hr.left + 22.0, hr.top + 16.0, sev_w, 22.0),
        diag.severity.label(),
        pbg,
        pbd,
        pfg,
    );
    ctx.draw_pill(
        rect_wh(tag_x, hr.top + 16.0, tag_w, 22.0),
        &diag.code_tag,
        theme::SLATE_PILL_BG,
        theme::SLATE_PILL_BORDER,
        theme::TEXT_PRIMARY,
    );

    if let Some(act) = diag.action {
        ctx.draw_gold_button(
            rect_wh(hr.right - 224.0, hr.top + 14.0, 204.0, 34.0),
            act.button_label(),
            ActionId::RunDoctorAction(act),
            true,
            false,
        );
    }

    ctx.draw_text(
        &diag.title,
        rect_wh(hr.left + 22.0, hr.top + 48.0, w - 44.0, 26.0),
        &ctx.text.page_title,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        &diag.plain_english,
        rect_wh(hr.left + 22.0, hr.top + 80.0, w - 44.0, 38.0),
        &ctx.text.body_wrap,
        theme::TEXT_SECONDARY,
    );
    ctx.draw_text(
        &format!("Recommended Action: {}", diag.recommendation),
        rect_wh(hr.left + 22.0, hr.top + 124.0, w - 44.0, 36.0),
        &ctx.text.body_wrap,
        theme::GOLD_BRIGHT,
    );

    let ev_box = rect_wh(hr.left + 22.0, hr.top + 168.0, w - 44.0, 40.0);
    ctx.fill_rounded(ev_box, 6.0, theme::CARD_INSET);
    ctx.stroke_rounded(ev_box, 6.0, theme::BORDER_SUBTLE, 1.0);
    let ev_text = if diag.evidence.is_empty() {
        format!("Source: {}", diag.source_file)
    } else {
        format!("[{}] {}", diag.source_file, diag.evidence)
    };
    ctx.draw_text(
        &ev_text,
        rect_wh(
            ev_box.left + 12.0,
            ev_box.top,
            ev_box.right - ev_box.left - 24.0,
            40.0,
        ),
        &ctx.text.mono_line,
        theme::TEXT_SECONDARY,
    );

    y += hero_h + 14.0;

    // Toolbar Row: Copy Safe Report, Re-Scan, Clear Crash History, Open Logs, Minidump badge
    let tb_h = 56.0;
    let tb_r = rect_wh(x, y, w, tb_h);
    ctx.draw_card(tb_r, false);

    let compact_tb = w < 900.0;
    let copy_w = if compact_tb { 206.0 } else { 244.0 };
    let pill_w = if compact_tb { 166.0 } else { 198.0 };
    let gap = 8.0;
    let copy_x = tb_r.left + 14.0;
    ctx.draw_gold_button(
        rect_wh(copy_x, tb_r.top + 10.0, copy_w, 36.0),
        if compact_tb {
            "COPY SAFE REPORT"
        } else {
            "COPY SAFE DIAGNOSTIC REPORT"
        },
        ActionId::CopySafeReport,
        true,
        false,
    );

    let tools_left = copy_x + copy_w + gap;
    let tools_right = tb_r.right - 14.0 - pill_w - gap;
    let tools_avail = (tools_right - tools_left).max(240.0);
    let clear_w = ((tools_avail - 2.0 * gap) * 0.38).clamp(112.0, 152.0);
    let side_w = ((tools_avail - 2.0 * gap - clear_w) * 0.5).clamp(84.0, 138.0);

    let rescan_x = tools_left;
    let clear_x = rescan_x + side_w + gap;
    let open_x = clear_x + clear_w + gap;

    ctx.draw_button(
        rect_wh(rescan_x, tb_r.top + 10.0, side_w, 36.0),
        "Re-Scan Logs",
        ActionId::RescanCrashLogs,
        true,
        false,
    );
    ctx.draw_button(
        rect_wh(clear_x, tb_r.top + 10.0, clear_w, 36.0),
        "Clear Crash History",
        ActionId::ClearCrashHistory,
        true,
        false,
    );
    ctx.draw_button(
        rect_wh(open_x, tb_r.top + 10.0, side_w, 36.0),
        "Open Logs Folder",
        ActionId::OpenLogsFolder,
        true,
        false,
    );

    ctx.draw_pill(
        rect_wh(tb_r.right - 14.0 - pill_w, tb_r.top + 16.0, pill_w, 24.0),
        &if compact_tb {
            format!("SCRUBBED · {} .DMP", state.doctor.dmp_count)
        } else {
            format!("PRIVACY SCRUBBED · {} .DMP", state.doctor.dmp_count)
        },
        theme::EMERALD_BG,
        theme::EMERALD_BORDER,
        theme::EMERALD,
    );

    y += tb_h + 14.0;

    // Additional Advisories (if present)
    for extra in state.doctor.additional.iter().take(2) {
        let er = rect_wh(x, y, w, 66.0);
        ctx.draw_card(er, false);
        ctx.draw_pill(
            rect_wh(er.left + 16.0, er.top + 22.0, 204.0, 22.0),
            &extra.code_tag,
            theme::AMBER_BG,
            theme::AMBER_BORDER,
            theme::AMBER,
        );
        let btn_res = if extra.action.is_some() { 196.0 } else { 20.0 };
        ctx.draw_text(
            &extra.title,
            rect_wh(er.left + 232.0, er.top + 11.0, w - 232.0 - btn_res, 20.0),
            &ctx.text.body_semi,
            theme::TEXT_PRIMARY,
        );
        ctx.draw_text(
            &extra.recommendation,
            rect_wh(er.left + 232.0, er.top + 33.0, w - 232.0 - btn_res, 18.0),
            &ctx.text.caption,
            theme::TEXT_SECONDARY,
        );
        if let Some(act) = extra.action {
            ctx.draw_button(
                rect_wh(er.right - 186.0, er.top + 17.0, 170.0, 32.0),
                act.button_label(),
                ActionId::RunDoctorAction(act),
                true,
                false,
            );
        }
        y += 76.0;
    }

    // Sanitized Log Tail Preview Card
    let log_h = 204.0;
    let lr = rect_wh(x, y, w, log_h);
    ctx.draw_card(lr, false);
    ctx.draw_text(
        "RECENT LOG EXCERPT (AUTO-SCRUBBED OF USERNAMES & LOCAL PATHS)",
        rect_wh(lr.left + 18.0, lr.top + 14.0, w - 36.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    let term_r = rect_wh(lr.left + 16.0, lr.top + 38.0, w - 32.0, log_h - 52.0);
    ctx.fill_rounded(term_r, 6.0, theme::CARD_INSET);
    ctx.stroke_rounded(term_r, 6.0, theme::BORDER_SUBTLE, 1.0);
    let excerpt = if state.doctor.raw_tail_sanitized.trim().is_empty() {
        "No runtime or crash log files found yet. Launch PegasusVI once to generate logs\\play.log."
    } else {
        state.doctor.raw_tail_sanitized.as_str()
    };
    ctx.draw_text(
        excerpt,
        rect(
            term_r.left + 12.0,
            term_r.top + 10.0,
            term_r.right - 12.0,
            term_r.bottom - 10.0,
        ),
        &ctx.text.mono_wrap,
        theme::TEXT_SECONDARY,
    );

    y + log_h
}

// =================================================================================================
// TAB 6: GTAHUB AUTO-UPDATER, DLSS PACKS & ATOMIC ROLLBACK
// =================================================================================================
fn draw_updates_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    // Release Control Hero Card
    let top_h = 198.0;
    let tr = rect_wh(x, y, w, top_h);
    ctx.draw_card(tr, true);

    ctx.draw_text(
        "GTAHUB OFFICIAL RELEASE CHANNEL (ON-DEMAND ONLY)",
        rect_wh(tr.left + 20.0, tr.top + 16.0, w - 250.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    ctx.draw_pill(
        rect_wh(tr.right - 224.0, tr.top + 13.0, 204.0, 22.0),
        "ZERO BACKGROUND TELEMETRY",
        theme::EMERALD_BG,
        theme::EMERALD_BORDER,
        theme::EMERALD,
    );

    let latest_txt = match state.latest_release() {
        Some(r) if updater::is_newer_version(&r.tag_name, pegasus_core::VERSION) => {
            let date = r.published_at.get(..10).unwrap_or("");
            format!(
                "Installed: v{}  ->  Update Available: {} ({}{})",
                pegasus_core::VERSION,
                r.tag_name,
                r.title,
                if date.is_empty() {
                    String::new()
                } else {
                    format!(", {date}")
                }
            )
        }
        Some(r) => format!(
            "Installed: v{}  ·  Up to date (Latest on GTAHub: {})",
            pegasus_core::VERSION,
            r.tag_name
        ),
        None => format!(
            "Installed: v{}  ·  Endpoint: git.gtahub.st/HellzYeahh/PegasusVI",
            pegasus_core::VERSION
        ),
    };
    ctx.draw_text(
        &latest_txt,
        rect_wh(tr.left + 20.0, tr.top + 42.0, w - 40.0, 24.0),
        &ctx.text.card_title,
        theme::TEXT_PRIMARY,
    );

    let status_text = state
        .updates
        .last_error
        .as_deref()
        .unwrap_or(state.updates.status_line.as_str());
    let status_col = if state.updates.last_error.is_some() {
        theme::CRIMSON
    } else {
        theme::TEXT_SECONDARY
    };
    ctx.draw_text(
        status_text,
        rect_wh(tr.left + 20.0, tr.top + 70.0, w - 40.0, 20.0),
        &ctx.text.caption,
        status_col,
    );

    // Progress Bar
    ctx.draw_progress_bar(
        rect_wh(tr.left + 20.0, tr.top + 102.0, w - 40.0, 12.0),
        state.updates.progress,
    );

    // Action Buttons
    let by = tr.top + 134.0;
    let busy = state.updates.checking || state.updates.downloading;
    ctx.draw_gold_button(
        rect_wh(tr.left + 20.0, by, 204.0, 38.0),
        if state.updates.checking {
            "CHECKING GTAHUB..."
        } else {
            "CHECK FOR UPDATES"
        },
        ActionId::CheckUpdates,
        !busy,
        false,
    );

    let has_update_asset = state
        .latest_release()
        .is_some_and(|r| r.core_zip_asset().is_some())
        && state.has_newer_release();
    ctx.draw_button(
        rect_wh(tr.left + 236.0, by, 212.0, 38.0),
        "Install Verified Update",
        ActionId::InstallLatestRelease,
        !busy && has_update_asset,
        false,
    );

    if busy {
        ctx.draw_button(
            rect_wh(tr.left + 460.0, by, 130.0, 38.0),
            "Cancel",
            ActionId::CancelUpdateJob,
            true,
            true,
        );
    } else if let Some(last) = &state.updates.latest_checked_display {
        ctx.draw_text(
            &format!("Last checked: {last}"),
            rect_wh(tr.left + 464.0, by, w - 484.0, 38.0),
            &ctx.text.caption,
            theme::TEXT_MUTED,
        );
    }

    y += top_h + 18.0;

    // Two-column lower section: Left = Multi-Vendor Optional Upscaler Packs, Right = Atomic Rollback
    let gap = 18.0;
    let col_w = ((w - gap) * 0.5).round();
    let right_x = x + col_w + gap;
    let lower_h = 458.0;

    // LEFT: Multi-Vendor Optional Upscaler Packs (AMD FSR, Intel XeSS, NVIDIA DLSS SR+FG / RR / NR)
    let lr = rect_wh(x, y, col_w, lower_h);
    ctx.draw_card(lr, false);
    ctx.draw_text(
        "OPTIONAL UPSCALER PACKS (SHA-256 VERIFIED)",
        rect_wh(lr.left + 18.0, lr.top + 16.0, col_w - 36.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );

    let ordered_packs: [Pack; 5] = match state.hardware.gpu_vendor {
        GpuVendor::Amd => [
            Pack::AmdFsr,
            Pack::IntelXess,
            Pack::SrFg,
            Pack::Rr,
            Pack::Nr,
        ],
        GpuVendor::Intel | GpuVendor::Other(_) => [
            Pack::IntelXess,
            Pack::AmdFsr,
            Pack::SrFg,
            Pack::Rr,
            Pack::Nr,
        ],
        GpuVendor::Nvidia => [
            Pack::SrFg,
            Pack::Rr,
            Pack::Nr,
            Pack::AmdFsr,
            Pack::IntelXess,
        ],
    };

    let release_checked = state.latest_release();
    for (idx, pack) in ordered_packs.into_iter().enumerate() {
        let row = rect_wh(
            lr.left + 18.0,
            lr.top + 42.0 + idx as f32 * 82.0,
            col_w - 36.0,
            74.0,
        );
        ctx.fill_rounded(row, 8.0, theme::CARD_INSET);
        ctx.stroke_rounded(row, 8.0, theme::BORDER_SUBTLE, 1.0);

        let (title, subtitle, installed, recommended, action, install_lbl, update_lbl) = match pack
        {
            Pack::AmdFsr => (
                "AMD FSR 3.1/4 + FG",
                "bin\\fsr\\ · FidelityFX DX12 SDK",
                state.updates.has_amd_fsr,
                state.hardware.gpu_vendor == GpuVendor::Amd,
                ActionId::InstallAmdFsr,
                "Install FSR",
                "Update FSR",
            ),
            Pack::IntelXess => (
                "Intel XeSS 3.0.2 + FG",
                "bin\\xess\\ · XeSS SR + FG + XeLL",
                state.updates.has_intel_xess,
                matches!(
                    state.hardware.gpu_vendor,
                    GpuVendor::Intel | GpuVendor::Other(_)
                ),
                ActionId::InstallIntelXess,
                "Install XeSS",
                "Update XeSS",
            ),
            Pack::SrFg => (
                "NVIDIA DLSS SR + FG",
                "bin\\dlss\\ · nvngx_dlss + dlssg",
                state.updates.has_dlss_srfg,
                state.hardware.gpu_vendor == GpuVendor::Nvidia,
                ActionId::InstallDlssSrFg,
                "Install SR+FG",
                "Update SR+FG",
            ),
            Pack::Rr => (
                "NVIDIA DLSS Ray Recon.",
                "bin\\dlss\\ · nvngx_dlssd.dll",
                state.updates.has_dlss_rr,
                false,
                ActionId::InstallDlssRr,
                "Install RR",
                "Update RR",
            ),
            Pack::Nr => (
                "NVIDIA DLSS 5 Neural",
                "bin\\dlss\\ · nvngx_dlssnr.dll",
                state.updates.has_dlss_nr,
                false,
                ActionId::InstallDlssNr,
                "Install NR",
                "Update NR",
            ),
        };

        let remote_asset = release_checked.and_then(|r| r.pack_asset(pack));
        let unavailable_in_release = release_checked.is_some() && remote_asset.is_none();

        let (pill_label, pbg, pbd, pfg) = if installed {
            (
                "INSTALLED",
                theme::EMERALD_BG,
                theme::EMERALD_BORDER,
                theme::EMERALD,
            )
        } else if unavailable_in_release {
            (
                "NOT PUBLISHED",
                theme::SLATE_PILL_BG,
                theme::SLATE_PILL_BORDER,
                theme::TEXT_MUTED,
            )
        } else if recommended {
            (
                "RECOMMENDED",
                theme::GOLD_WASH,
                theme::GOLD_DIM,
                theme::GOLD_BRIGHT,
            )
        } else {
            (
                "OPTIONAL",
                theme::SLATE_PILL_BG,
                theme::SLATE_PILL_BORDER,
                theme::TEXT_SECONDARY,
            )
        };

        let pill_w = 102.0;
        ctx.draw_text(
            title,
            rect_wh(
                row.left + 12.0,
                row.top + 8.0,
                row.right - row.left - pill_w - 30.0,
                20.0,
            ),
            &ctx.text.body_semi,
            theme::TEXT_PRIMARY,
        );
        ctx.draw_pill(
            rect_wh(row.right - pill_w - 12.0, row.top + 8.0, pill_w, 20.0),
            pill_label,
            pbg,
            pbd,
            pfg,
        );

        let sub_text = if let Some(asset) = remote_asset {
            format!("{subtitle} · {}", format_bytes(asset.size))
        } else {
            subtitle.to_owned()
        };
        let btn_w = 118.0;
        ctx.draw_text(
            &sub_text,
            rect_wh(
                row.left + 12.0,
                row.top + 41.0,
                row.right - row.left - btn_w - 32.0,
                20.0,
            ),
            &ctx.text.caption,
            theme::TEXT_MUTED,
        );
        let btn_label = if unavailable_in_release {
            "Unavailable"
        } else if installed {
            update_lbl
        } else {
            install_lbl
        };
        ctx.draw_button(
            rect_wh(row.right - btn_w - 12.0, row.top + 37.0, btn_w, 28.0),
            btn_label,
            action,
            !busy && !unavailable_in_release,
            false,
        );
    }

    // RIGHT: Atomic Rollback Snapshots
    let rr = rect_wh(right_x, y, col_w, lower_h);
    ctx.draw_card(rr, false);
    ctx.draw_text(
        "ATOMIC ROLLBACK SNAPSHOTS (rollback\\)",
        rect_wh(rr.left + 18.0, rr.top + 16.0, col_w - 36.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    ctx.draw_text(
        "Every core update automatically snapshots bin\\, shaders\\, locales\\ & launcher before applying. Restore any snapshot in one click.",
        rect_wh(rr.left + 18.0, rr.top + 38.0, col_w - 36.0, 36.0),
        &ctx.text.caption_wrap,
        theme::TEXT_SECONDARY,
    );

    ctx.draw_button(
        rect_wh(rr.left + 18.0, rr.top + 82.0, 178.0, 32.0),
        "Create Snapshot Now",
        ActionId::CreateRollbackSnapshot,
        !busy,
        false,
    );
    ctx.draw_button(
        rect_wh(rr.left + 206.0, rr.top + 82.0, 150.0, 32.0),
        "Open Rollback Dir",
        ActionId::OpenRollbackFolder,
        true,
        false,
    );

    let mut sy = rr.top + 128.0;
    if state.updates.snapshots.is_empty() {
        let emp = rect_wh(rr.left + 18.0, sy, col_w - 36.0, 74.0);
        ctx.fill_rounded(emp, 8.0, theme::CARD_INSET);
        ctx.stroke_rounded(emp, 8.0, theme::BORDER_SUBTLE, 1.0);
        ctx.draw_text(
            "No rollback snapshots saved yet.",
            rect_wh(emp.left + 14.0, emp.top + 14.0, col_w - 64.0, 20.0),
            &ctx.text.body_semi,
            theme::TEXT_PRIMARY,
        );
        ctx.draw_text(
            &format!(
                "Click 'Create Snapshot Now' to preserve your current v{} runtime, or apply an update to create one automatically.",
                pegasus_core::VERSION
            ),
            rect_wh(emp.left + 14.0, emp.top + 36.0, col_w - 64.0, 32.0),
            &ctx.text.caption_wrap,
            theme::TEXT_MUTED,
        );
    } else {
        for (idx, snap) in state.updates.snapshots.iter().take(5).enumerate() {
            let row = rect_wh(rr.left + 18.0, sy, col_w - 36.0, 52.0);
            ctx.fill_rounded(row, 8.0, theme::CARD_INSET);
            ctx.stroke_rounded(row, 8.0, theme::BORDER_SUBTLE, 1.0);
            ctx.draw_text(
                &snap.id,
                rect_wh(
                    row.left + 12.0,
                    row.top + 7.0,
                    row.right - row.left - 122.0,
                    20.0,
                ),
                &ctx.text.body_semi,
                theme::TEXT_PRIMARY,
            );
            ctx.draw_text(
                &format!(
                    "{} files · {} · {}",
                    snap.file_count,
                    format_bytes(snap.total_bytes),
                    snap.created_display
                ),
                rect_wh(
                    row.left + 12.0,
                    row.top + 27.0,
                    row.right - row.left - 122.0,
                    16.0,
                ),
                &ctx.text.caption,
                theme::TEXT_MUTED,
            );
            ctx.draw_button(
                rect_wh(row.right - 102.0, row.top + 11.0, 90.0, 30.0),
                "Rollback",
                ActionId::RestoreSnapshot(idx),
                !busy,
                false,
            );
            sy += 60.0;
        }
    }

    y += lower_h + 18.0;

    // Full-width Release Notes Preview Card
    let notes_h = 152.0;
    let nr = rect_wh(x, y, w, notes_h);
    ctx.draw_card(nr, false);
    ctx.draw_text(
        "RELEASE NOTES PREVIEW",
        rect_wh(nr.left + 18.0, nr.top + 14.0, w - 36.0, 16.0),
        &ctx.text.section_hdr,
        theme::GOLD,
    );
    let cl_box = rect_wh(nr.left + 18.0, nr.top + 38.0, w - 36.0, notes_h - 54.0);
    ctx.fill_rounded(cl_box, 6.0, theme::CARD_INSET);
    ctx.stroke_rounded(cl_box, 6.0, theme::BORDER_SUBTLE, 1.0);
    let notes = state
        .latest_release()
        .map(|r| r.body.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(
            "Click 'Check for Updates' above to fetch the latest GTAHub release notes, download links, and SHA-256 checksums.",
        );
    ctx.draw_text(
        notes,
        rect(
            cl_box.left + 12.0,
            cl_box.top + 10.0,
            cl_box.right - 12.0,
            cl_box.bottom - 10.0,
        ),
        &ctx.text.caption_wrap,
        theme::TEXT_SECONDARY,
    );

    y + notes_h
}

pub(super) fn format_thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_guard_recognizes_the_last_explicit_xess_generator_only() {
        assert!(ini_requests_xess_fg("frame_generator = 3 ; keep\n"));
        assert!(ini_requests_xess_fg(
            "frame_generator = dlss\nFRAME_GENERATOR = XeSs"
        ));
        assert!(!ini_requests_xess_fg(
            "frame_generator = 3\nframe_generator = auto"
        ));
        assert!(!ini_requests_xess_fg(
            "upscaler = xess\nframe_generator = future"
        ));
        assert!(!ini_requests_xess_fg("frame_generator = 3.00001"));
    }

    #[test]
    fn xess_rate_buttons_are_requests_limited_by_files_and_adapter_hint() {
        use FrameGenPreset::{Off, X2, X3, X4, X6};
        let files = XessFiles {
            sr: false,
            fg: true,
            xell: true,
        };
        for vendor in [GpuVendor::Nvidia, GpuVendor::Amd, GpuVendor::Other(0)] {
            let rates = fg_rates(Provider::Xess, vendor, files);
            assert_eq!(rates, &[Off, X2]);
            let items = fg_rate_items(rates, X3);
            assert!(items.iter().all(|item| !item.2));
            assert_eq!(items[1].1, ActionId::SetFrameGen(X2));
        }
        let intel = fg_rates(Provider::Xess, GpuVendor::Intel, files);
        assert_eq!(intel, &[Off, X2, X3, X4]);
        assert!(fg_rate_items(intel, X4)[3].2);
        assert!(fg_rate_items(intel, X6).iter().all(|item| !item.2));
        let missing = XessFiles {
            xell: false,
            ..files
        };
        assert_eq!(fg_rates(Provider::Xess, GpuVendor::Intel, missing), &[Off]);
        for generator in [
            Provider::Auto,
            Provider::Dlss,
            Provider::Fsr,
            Provider::Custom,
        ] {
            let rates = fg_rates(generator, GpuVendor::Nvidia, missing);
            assert_eq!(rates, &FrameGenPreset::ALL);
            assert!(fg_rate_items(rates, X6)[5].2);
        }
    }

    #[test]
    fn provider_rows_offer_only_requests_with_matching_xess_files() {
        for mask in 0u8..8 {
            let files = XessFiles {
                sr: mask & 1 != 0,
                fg: mask & 2 != 0,
                xell: mask & 4 != 0,
            };
            for (generator, expected, action) in [
                (false, files.sr, ActionId::SetUpscaler(Provider::Xess)),
                (
                    true,
                    files.fg && files.xell,
                    ActionId::SetGenerator(Provider::Xess),
                ),
            ] {
                let items = provider_items(Provider::Xess, generator, files);
                assert_eq!(items.iter().any(|item| item.1 == action), expected);
                assert_eq!(
                    items.iter().filter(|item| item.2).count(),
                    usize::from(expected)
                );
                assert_eq!(items.iter().any(|item| item.0 == "Off"), !generator);
                assert!(
                    items
                        .iter()
                        .take(3)
                        .map(|item| item.0)
                        .eq(["Auto", "DLSS", "FSR"])
                );
            }
        }
    }

    #[test]
    fn display_rows_fit_at_minimum_width_and_health_fits_default_viewport() {
        let available = theme::MIN_WIDTH as f32 - theme::SIDEBAR_W - 2.0 * theme::CONTENT_PAD;
        let width = ((available - 18.0) * 0.59).round() - 40.0;
        let inner = width - PRESET_LABEL_WIDTH - 6.0;
        assert!(inner / SCALE_PRESETS.len() as f32 >= 56.0);
        assert!(inner / FrameGenPreset::ALL.len() as f32 >= 56.0);
        // Header (42) + preset card (124) + gap (14) + 2 providers (188 + 14) + resident (44) <= QUICK_HEIGHT.
        let quick_used =
            42.0 + CONSOLE_PRESET_BOX_H + 14.0 + (2.0 * PROVIDER_HEIGHT - 4.0) + 14.0 + 44.0;
        assert!(quick_used + 10.0 <= QUICK_HEIGHT);
        let viewport = theme::DEFAULT_HEIGHT - theme::TOPBAR_H - theme::TOAST_H;
        assert!(36.0 + PLAY_HERO_HEIGHT + PLAY_SECTION_GAP + QUICK_HEIGHT <= viewport);
        assert!(36.0 + 88.0 + 54.0 + 7.0 * 74.0 <= viewport);
        // Diagnostics tab fits completely inside the default 1280x800 viewport with zero scroll.
        let diag_total =
            36.0 + DIAG_HERO_H + 14.0 + DIAG_MID_H + 14.0 + DIAG_DOSSIER_H + 12.0 + DIAG_FOOTER_H;
        assert!(
            diag_total <= viewport,
            "Diagnostics tab height {diag_total} exceeds default viewport {viewport}"
        );
    }

    #[test]
    fn console_pills_match_labels_actions_and_selection() {
        use ConsoleProfile::*;
        let expected = [
            ("Xbox Series S", SeriesS),
            ("Xbox Series X", SeriesX),
            ("PS5 Pro", Ps5Pro),
        ];
        for selected in [SeriesS, SeriesX, Ps5Pro] {
            let items = console_profile_items(selected);
            for ((label, action, active), (name, profile)) in items.into_iter().zip(expected) {
                assert_eq!(label, name);
                assert_eq!(action, ActionId::SetConsoleProfile(profile));
                assert_eq!(active, profile == selected);
            }
        }
    }

    #[test]
    fn console_profile_fits_three_pills_at_supported_widths() {
        let x = theme::SIDEBAR_W + theme::CONTENT_PAD;
        for window in [
            theme::MIN_WIDTH as f32,
            theme::DEFAULT_WIDTH,
            1360.0,
            1920.0,
        ] {
            let content = window - theme::SIDEBAR_W - 2.0 * theme::CONTENT_PAD;
            let card = rect_wh(x, 100.0, ((content - 18.0) * 0.59).round(), QUICK_HEIGHT);
            let y = card.top + 40.0;
            for has_overrides in [false, true] {
                let layout = console_preset_layout(card, y, has_overrides);
                assert!(layout.panel.left >= card.left + 16.0);
                assert!(layout.panel.right <= card.right - 16.0);
                assert!(layout.title.right <= layout.pill.left - 8.0);
                assert!(layout.title.right - layout.title.left >= 140.0);
                if let Some(btn) = layout.restore {
                    assert!(layout.pill.right <= btn.left - 6.0);
                    assert!(btn.right <= layout.panel.right - 10.0);
                } else {
                    assert!(layout.pill.right <= layout.panel.right - 10.0);
                }
                assert!(layout.title.bottom < layout.selector.top);
                assert!(layout.selector.bottom < layout.spec.top);
                assert!(layout.spec.bottom < layout.detail.top);
                assert!(layout.detail.bottom <= layout.panel.bottom);
                // draw_segmented insets both sides by 3 DIPs before splitting the hit areas.
                let count = ConsoleProfile::ALL.len() as f32;
                let pill_w = (layout.selector.right - layout.selector.left - 6.0) / count;
                assert!(
                    pill_w >= 130.0,
                    "window={window} pill_w={pill_w} too narrow for Xbox Series S"
                );
            }
        }
    }

    #[test]
    fn play_hero_four_buttons_fit_strictly_inside_left_w_across_all_widths() {
        for window in [960.0f32, 1056.0, 1080.0, 1280.0, 1440.0, 1920.0] {
            let w = (window - theme::SIDEBAR_W - 2.0 * theme::CONTENT_PAD).max(520.0);
            let cta_w = if w < 740.0 { 216.0 } else { 248.0 };
            let hero_left = theme::SIDEBAR_W + theme::CONTENT_PAD;
            let cta_x = hero_left + w - 22.0 - cta_w;
            let left_w = (cta_x - (hero_left + 22.0) - 20.0).max(260.0);
            let rects = play_hero_action_rects(hero_left + 22.0, 150.0, left_w);
            assert!(rects[0].left >= hero_left + 22.0);
            assert!(
                rects[3].right <= hero_left + 22.0 + left_w + 0.01,
                "window={window} right={} > limit={}",
                rects[3].right,
                hero_left + 22.0 + left_w
            );
            assert!(rects[3].right <= cta_x - 19.99);
            for i in 0..3 {
                assert!(
                    rects[i].right + 5.99 <= rects[i + 1].left,
                    "window={window} buttons {i} and {} overlap or lack gap",
                    i + 1
                );
            }
        }
    }
}
