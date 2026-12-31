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
use crate::hyperion::{DiskSpaceEstimate, HyperionBakeMode, PackBadge};
use crate::runtime::format_bytes;
use crate::settings_io::{
    ConsoleProfile, FrameGenPreset, HudMode, InquisitorSensitivity, MENU_TRANSPARENCIES, Provider,
    SCALE_PRESETS, SolariusGiMode,
};
use crate::shaders::CacheFreshness;
use crate::shaders::prepare::{Control, Outcome};
use crate::theme;
use crate::ui::motion::Motion;
use crate::ui::widgets::{DrawCtx, TextStyles, mix, rect, rect_wh};
use crate::ui::{ActionId, HitBox, LauncherState, NativeBakePrompt, QuickPage, Tab, ToastTone};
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
        popup: None,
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

    draw_header(&mut ctx, state, width);
    if !state.play_home() {
        draw_sheet(&mut ctx, state, width, height);
    }
    let view = viewport(state, height);
    let vp_top = view.start;
    let vp_bottom = view.end;
    let vp_rect = rect(0.0, vp_top, width, vp_bottom);
    let scroll = ctx.motion.scroll_y;
    let content_x = theme::CONTENT_PAD;
    let content_w = width - theme::CONTENT_PAD * 2.0;
    let content_top = vp_top - scroll;

    // SAFETY: Balanced `PushAxisAlignedClip` / `PopAxisAlignedClip` on active render target.
    unsafe {
        ctx.rt
            .PushAxisAlignedClip(&vp_rect, D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
    }

    let first_content_hit = ctx.hits.len();
    let content_bottom = match state.active_tab {
        Tab::Play if state.play_home() => {
            draw_play_tab(&mut ctx, state, generator, vp_rect);
            content_top
        }
        Tab::Play => draw_options(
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

    let total_content_h = (content_bottom - content_top) + 16.0;
    let visible_h = (vp_bottom - vp_top).max(1.0);
    let max_scroll = (total_content_h - visible_h).max(0.0);

    // Subtle right-edge scroll thumb when content overflows vertically.
    if max_scroll > 4.0 {
        let track_x = width - 9.0;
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
    draw_popup(&mut ctx, height);
    ctx.motion.finish(ctx.hits.len());

    max_scroll
}

const NAV_H: f32 = 46.0;
pub(super) const HEADER_H: f32 = theme::TOPBAR_H + NAV_H;
const SHEET_HEADER_H: f32 = 132.0;
const FOOTER_H: f32 = theme::TOAST_H + 12.0;

pub(super) fn viewport(state: &LauncherState, height: f32) -> std::ops::Range<f32> {
    let top = if state.play_home() {
        HEADER_H
    } else {
        HEADER_H + SHEET_HEADER_H
    };
    top..height - FOOTER_H
}

fn draw_sheet(ctx: &mut DrawCtx<'_>, state: &LauncherState, width: f32, height: f32) {
    let panel = rect(0.5, HEADER_H + 0.5, width - 0.5, height - FOOTER_H - 0.5);
    ctx.fill_rounded(panel, 11.0, theme::CARD_BG);
    ctx.stroke_rounded(panel, 11.0, theme::BORDER_SUBTLE, 1.0);
    let x = theme::CONTENT_PAD;
    let back = rect_wh(x, HEADER_H + 16.0, 118.0, 36.0);
    let (_, fx) = ctx.control(back, ActionId::SelectTab(Tab::Play), true, false);
    let ink = mix(theme::GOLD_BRIGHT, theme::TEXT_PRIMARY, fx.hover);
    let cy = back.top + 18.0;
    ctx.line(x + 2.0, cy, x + 13.0, cy, ink, 1.3);
    for dy in [-4.0, 4.0] {
        ctx.line(x + 2.0, cy, x + 6.0, cy + dy, ink, 1.3);
    }
    ctx.draw_text(
        "Back to Play",
        rect(x + 22.0, back.top, back.right, back.bottom),
        &ctx.text.body_semi,
        ink,
    );
    let (title, help) = if state.active_tab == Tab::Play
        && let Some(page) = state.quick_page
    {
        (page.label(), page.hint())
    } else {
        (
            state.active_tab.nav_label(),
            state.active_tab.header_subtitle(),
        )
    };
    let hint = if state.worker_active() && state.active_tab == Tab::Play {
        "Settings unlock when the current task finishes. Follow its progress below."
    } else if state.game_running && state.active_tab == Tab::Play {
        "Close the game to change settings."
    } else {
        help
    };
    // The page moves under a fixed back link and control column.
    let glide = ctx.motion.glide();
    ctx.draw_text(
        title,
        rect_wh(x + 16.0 * glide, HEADER_H + 58.0, width - 2.0 * x, 34.0),
        &ctx.text.sheet_title,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        hint,
        rect_wh(x + 13.0 * glide, HEADER_H + 95.0, width - 2.0 * x, 24.0),
        &ctx.text.body_semi,
        theme::TEXT_SECONDARY,
    );
}

fn setting_row(
    ctx: &DrawCtx<'_>,
    x: f32,
    y: f32,
    w: f32,
    label: &str,
    help: &str,
    control_width: f32,
) -> D2D_RECT_F {
    let r = rect_wh(x + w - control_width, y + 12.0, control_width, 34.0);
    // Translate the copy and rule together, preserving line breaks and hit geometry.
    let dx = 12.0 * ctx.motion.glide();
    let x = x + dx;
    ctx.line(x, y + 0.5, x + w, y + 0.5, theme::BORDER_SUBTLE, 1.0);
    ctx.draw_text(
        label,
        rect(x, y + 8.0, r.left - 18.0 + dx, y + 28.0),
        &ctx.text.body_semi,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        help,
        rect(x, y + 27.0, r.left - 18.0 + dx, y + 58.0),
        &ctx.text.caption_wrap,
        theme::TEXT_SECONDARY,
    );
    r
}

// Defer the single open list until all rows are painted, outside the scroll clip.
pub(super) struct Popup {
    anchor: D2D_RECT_F,
    items: Vec<(String, ActionId, bool)>,
}

fn picker(ctx: &mut DrawCtx<'_>, r: D2D_RECT_F, items: &[(&str, ActionId, bool)]) {
    let Some((_, key, _)) = items.first() else {
        return;
    };
    let index = items.iter().position(|item| item.2);
    let action = ActionId::OpenPicker(Box::new(key.clone()), index.unwrap_or(0));
    let open = ctx.state.picker.as_ref().is_some_and(|(id, _)| id == key);
    let (enabled, fx) = ctx.control(r, action, items.len() > 1 || index.is_none(), open);
    let ink = if enabled {
        theme::GOLD_BRIGHT
    } else {
        theme::TEXT_MUTED
    };
    ctx.fill_rounded(r, 7.0, mix(theme::CARD_ELEVATED, theme::HOVER_BG, fx.hover));
    ctx.stroke_rounded(
        r,
        7.0,
        mix(
            theme::BORDER_STRONG,
            theme::GOLD,
            fx.hover.max(fx.selection),
        ),
        1.0,
    );
    let value = index.map_or("Custom", |i| items[i].0);
    ctx.draw_text(
        value,
        rect(r.left + 14.0, r.top, r.right - 26.0, r.bottom),
        &ctx.text.body_semi,
        ink,
    );
    let (x, y) = (r.right - 14.0, (r.top + r.bottom) * 0.5);
    let d = 2.0 - 4.0 * fx.selection;
    let caret = mix(ink, theme::TEXT_PRIMARY, 0.7 * (1.0 - d.abs() * 0.5));
    ctx.line(x - 4.0, y - d, x, y + d, caret, 1.5);
    ctx.line(x, y + d, x + 4.0, y - d, caret, 1.5);
    if open && enabled {
        ctx.popup = Some(Popup {
            anchor: r,
            items: items
                .iter()
                .map(|(label, action, selected)| ((*label).to_owned(), action.clone(), *selected))
                .collect(),
        });
    }
}

fn popup_bounds(anchor: D2D_RECT_F, count: usize, height: f32) -> D2D_RECT_F {
    let h = 8.0 + count as f32 * 32.0;
    let top = if anchor.bottom + h + 10.0 <= height {
        anchor.bottom + 4.0
    } else {
        anchor.top - h - 4.0
    };
    rect_wh(
        anchor.left,
        top.clamp(6.0, (height - h - 6.0).max(6.0)),
        anchor.right - anchor.left,
        h,
    )
}

fn draw_popup(ctx: &mut DrawCtx<'_>, height: f32) {
    let Some((_, focus)) = &ctx.state.picker else {
        return;
    };
    // Keep the hit slots stable while the list owns pointer and keyboard input.
    for hit in ctx.hits.iter_mut() {
        hit.enabled = false;
    }
    let Some(popup) = ctx.popup.take() else {
        return;
    };
    let bounds = popup_bounds(popup.anchor, popup.items.len(), height);
    // Keep every option clickable from the first frame. The labels emerge from the anchor.
    let opening = ctx.motion.menu_remaining();
    let dy = if bounds.top >= popup.anchor.bottom {
        -4.0
    } else {
        4.0
    } * opening;
    ctx.fill_rounded(bounds, 8.0, theme::CARD_ELEVATED);
    ctx.stroke_rounded(bounds, 8.0, theme::GOLD_DIM, 1.0);
    for (i, (label, action, selected)) in popup.items.into_iter().enumerate() {
        let r = rect_wh(
            bounds.left + 4.0,
            bounds.top + 4.0 + i as f32 * 32.0,
            bounds.right - bounds.left - 8.0,
            32.0,
        );
        let action = if selected {
            ActionId::ClosePicker
        } else {
            action
        };
        let (enabled, fx) = ctx.control(r, action, true, selected);
        let bg = if selected {
            theme::GOLD_WASH
        } else {
            theme::CARD_ELEVATED
        };
        ctx.fill_rounded(r, 4.0, mix(bg, theme::BORDER_STRONG, fx.hover));
        if i == *focus {
            ctx.stroke_rounded(r, 4.0, theme::GOLD, 1.0);
        }
        let ink = if !enabled {
            theme::TEXT_MUTED
        } else if selected {
            theme::GOLD_BRIGHT
        } else {
            theme::TEXT_PRIMARY
        };
        if selected {
            ctx.fill_circle(r.right - 12.0, r.top + 16.0 + dy, 3.0, ink);
        }
        ctx.draw_text(
            &label,
            rect(r.left + 10.0, r.top + dy, r.right - 20.0, r.bottom + dy),
            &ctx.text.body_semi,
            mix(ink, bg, opening * 0.18),
        );
    }
}

fn nav_rect(width: f32, index: f32) -> D2D_RECT_F {
    let stride = width / Tab::ALL.len() as f32;
    rect(
        (stride * index).round(),
        theme::TOPBAR_H,
        (stride * (index + 1.0)).round(),
        HEADER_H,
    )
}

// Interpolate between the actual pixel-aligned slot edges. Only the resting
// bounds are integral, so slow frames near the destination retain subpixel motion.
fn rail_rect(width: f32, (left, right): (f32, f32)) -> D2D_RECT_F {
    let edge = |index: f32| {
        let base = index.floor();
        let slot = nav_rect(width, base);
        slot.left + (slot.right - slot.left) * (index - base)
    };
    rect(edge(left), theme::TOPBAR_H, edge(right + 1.0), HEADER_H)
}

fn tab_glow(r: D2D_RECT_F, breath: f32) -> (D2D_RECT_F, D2D_RECT_F) {
    let line = rect(
        r.left + 15.0,
        r.bottom - 3.0,
        r.right - 15.0,
        r.bottom - 1.0,
    );
    let limit = r.bottom - (r.bottom - r.top) * 0.35;
    let top = (line.top - 12.0 - breath).max(limit);
    (rect(line.left, top, line.right, line.top), line)
}

pub(super) fn draw_tabs(ctx: &mut DrawCtx<'_>, state: &LauncherState, width: f32) {
    ctx.fill_rect(
        rect(0.0, theme::TOPBAR_H, width, HEADER_H),
        theme::BG_SIDEBAR,
    );
    ctx.line(
        0.0,
        HEADER_H - 0.5,
        width,
        HEADER_H - 0.5,
        theme::BORDER_SUBTLE,
        1.0,
    );
    // Keep the seven tab slots first for keyboard, hover and animation continuity.
    for tab in Tab::ALL {
        let r = nav_rect(width, tab.index() as f32);
        let (_, fx) = ctx.control(r, ActionId::SelectTab(tab), true, state.active_tab == tab);
        let cy = (r.top + r.bottom) * 0.5;
        let cx = (r.left + r.right) * 0.5;
        let label_w = ctx.text.tab_widths[tab.index()];
        let tx = cx + 11.0 - label_w * 0.5;
        let col = mix(
            mix(theme::TEXT_SECONDARY, theme::TEXT_PRIMARY, fx.hover),
            theme::GOLD_BRIGHT,
            fx.selection * fx.selection * (3.0 - 2.0 * fx.selection),
        );
        if fx.hover > 0.0 || fx.press > 0.0 {
            let bg = mix(theme::BG_SIDEBAR, theme::HOVER_BG, fx.hover);
            ctx.fill_rounded(
                rect(r.left + 4.0, r.top + 4.0, r.right - 4.0, r.bottom - 6.0),
                7.0,
                mix(bg, theme::GOLD_WASH, fx.press),
            );
        }
        ctx.draw_tab_icon(tab, tx - 15.0, cy, col);
        ctx.draw_text(
            tab.nav_label(),
            rect(tx, r.top, r.right, r.bottom),
            &ctx.text.body_semi,
            col,
        );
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

        if let Some(color) = dot_color {
            ctx.fill_circle(
                (tx + label_w + 9.0).min(r.right - 5.0),
                cy - 5.0,
                2.5,
                color,
            );
        }
    }
    let breath = ctx.motion.breath();
    let edges = ctx.motion.rail_edges();
    let (glow, line) = tab_glow(rail_rect(width, edges), breath);
    let mut gold = theme::GOLD_BRIGHT;
    gold.a = 0.40 + 0.22 * breath;
    let mut clear = gold;
    clear.a = 0.0;
    ctx.fill_linear_gradient_rounded(glow, 0.0, clear, gold, true);
    let stretch = edges.1 - edges.0;
    if stretch > 0.001 {
        let bright = mix(theme::GOLD_BRIGHT, theme::TEXT_PRIMARY, stretch);
        let colors = if ctx.motion.glide() < 0.0 {
            (bright, theme::GOLD_BRIGHT)
        } else {
            (theme::GOLD_BRIGHT, bright)
        };
        ctx.fill_linear_gradient_rounded(line, 0.0, colors.0, colors.1, false);
    } else {
        ctx.fill_rect(line, theme::GOLD_BRIGHT);
    }
}

fn draw_header(ctx: &mut DrawCtx<'_>, state: &LauncherState, width: f32) {
    let h = theme::TOPBAR_H;
    ctx.fill_rect(rect_wh(0.0, 0.0, width, h), theme::BG_TOPBAR);
    ctx.line(0.0, h - 0.5, width, h - 0.5, theme::BORDER_SUBTLE, 1.0);
    draw_tabs(ctx, state, width);
    ctx.draw_logo(22.0, 14.0, 40.0);
    ctx.draw_text(
        "Pegasus",
        rect_wh(74.0, 13.0, 110.0, 23.0),
        &ctx.text.brand,
        theme::TEXT_PRIMARY,
    );
    ctx.draw_text(
        "VI",
        rect_wh(74.0 + ctx.text.brand_width, 13.0, 32.0, 23.0),
        &ctx.text.brand,
        theme::GOLD_BRIGHT,
    );
    ctx.draw_text(
        &format!("Launcher  ·  {}", pegasus_core::VERSION),
        rect_wh(74.0, 36.0, 148.0, 17.0),
        &ctx.text.caption,
        theme::TEXT_SECONDARY,
    );

    let setup = rect_wh(width - 140.0, 17.0, 118.0, 34.0);
    let can_setup = state.can_open_setup();
    ctx.draw_button(setup, "", ActionId::EasySetup, can_setup, false);
    let ink = if can_setup {
        theme::TEXT_PRIMARY
    } else {
        theme::TEXT_MUTED
    };
    ctx.draw_text(
        "Easy Setup",
        rect_wh(setup.left + 35.0, setup.top, 80.0, 34.0),
        &ctx.text.body_semi,
        ink,
    );
    let x = setup.left + 16.0;
    ctx.line(x, 40.0, x + 10.0, 30.0, ink, 2.2);
    for (sx, sy) in [(x + 1.0, 30.0), (x + 10.0, 38.0)] {
        ctx.line(sx - 2.0, sy, sx + 2.0, sy, ink, 1.0);
        ctx.line(sx, sy - 2.0, sx, sy + 2.0, ink, 1.0);
    }

    // Keep direct launch available while recommending preparation for a cold cache.
    let mut right = setup.left - 12.0;
    if state.play_home() && !state.prefer_play() && state.display_has_title() {
        let launch = rect_wh(right - 102.0, 17.0, 102.0, 34.0);
        ctx.draw_button(
            launch,
            if state.game_running {
                "Playing"
            } else {
                "Play"
            },
            ActionId::LaunchGame,
            true,
            false,
        );
        right = launch.left - 12.0;
    }
    ctx.draw_text(
        "Flagship Edition",
        rect_wh(right - theme::SIDEBAR_W, 0.0, theme::SIDEBAR_W, h),
        &ctx.text.body_right,
        theme::TEXT_SECONDARY,
    );
}

fn play_actions(width: f32, y: f32) -> [D2D_RECT_F; 3] {
    let mut x = width - 22.0 - 350.0;
    [100.0, 128.0, 110.0].map(|w| {
        let r = rect_wh(x, y + 7.0, w, 32.0);
        x += w + 6.0;
        r
    })
}

fn texture_summary(state: &LauncherState) -> String {
    let job = &state.hyperion;
    if job.running && !job.last_frame.as_ref().is_some_and(|f| f.is_terminal()) {
        // Cancellation is acknowledged by a toast before the final worker frame arrives.
        if matches!(state.toast_tone, ToastTone::Warning | ToastTone::Error) {
            return state.toast_text.clone();
        }
        if let Some(f) = &job.last_frame
            && f.archives_total > 0
            && f.paused == job.paused
        {
            let phase = if f.paused {
                "Texture preparation paused"
            } else {
                "Preparing texture packs"
            };
            return format!(
                "{phase} · {} of {}. Play is paused.",
                f.archives_done, f.archives_total
            );
        }
    }
    job.status_line.clone()
}

fn draw_toast_bar(ctx: &mut DrawCtx<'_>, state: &LauncherState, width: f32, height: f32) {
    let top = viewport(state, height).end;
    let cy = (top + height) * 0.5;
    ctx.fill_rect(rect(0.0, top, width, height), theme::BG_TOAST);
    ctx.line(0.0, top + 0.5, width, top + 0.5, theme::BORDER_SUBTLE, 1.0);
    let mut right = width - 22.0;
    if state.play_home() {
        let [locate, folder, edit] = play_actions(width, top);
        right = locate.left - 16.0;
        if !state.display_has_title() {
            ctx.draw_accent_button(locate, "Locate Game", ActionId::LocateGame, true);
        } else {
            ctx.draw_button(locate, "Locate Game", ActionId::LocateGame, true, false);
        }
        ctx.draw_button(
            folder,
            "Open app folder",
            ActionId::OpenRuntimeFolder,
            true,
            false,
        );
        ctx.draw_button(
            edit,
            "Edit settings.ini",
            ActionId::OpenSettingsIni,
            true,
            false,
        );
    } else {
        let folder = rect_wh(right - 132.0, top + 7.0, 132.0, 32.0);
        ctx.draw_button(
            folder,
            "Open app folder",
            ActionId::OpenRuntimeFolder,
            true,
            false,
        );
        right = folder.left - 12.0;
        if state.active_tab != Tab::Play {
            let launch = rect_wh(right - 98.0, top + 7.0, 98.0, 32.0);
            if state.prefer_play() {
                ctx.draw_gold_button(launch, "Play", ActionId::LaunchGame, true, true);
            } else {
                ctx.draw_button(
                    launch,
                    if state.game_running {
                        "Playing"
                    } else {
                        "Play"
                    },
                    ActionId::LaunchGame,
                    true,
                    false,
                );
            }
            right = launch.left - 12.0;
        }
    }
    let dot_col = match state.toast_tone {
        ToastTone::Info => theme::GOLD,
        ToastTone::Success => theme::EMERALD,
        ToastTone::Warning => theme::AMBER,
        ToastTone::Error => theme::CRIMSON,
    };
    let status = if state.prepare.active() {
        Some(state.prepare_status())
    } else if state.hyperion.is_busy() {
        Some(texture_summary(state))
    } else {
        state.busy_label.clone()
    };
    let hint = ctx
        .motion
        .hover
        .and_then(|slot| ctx.hits.get(slot))
        .filter(|h| h.enabled)
        .and_then(|h| match h.action {
            ActionId::QuickOptions(p) => Some(p.hint()),
            ActionId::PromptNativeRenderBake => {
                Some("Open bake options to build textures or learn static geometry during play.")
            }
            ActionId::OpenRuntimeFolder => Some("Open the PegasusVI folder in File Explorer."),
            ActionId::OpenSettingsIni => Some("Edit advanced game options in settings.ini."),
            ActionId::LocateGame => Some("Select game_scarlett_master.exe in your game folder."),
            ActionId::SelectTab(tab) => Some(tab.header_subtitle()),
            _ => None,
        });
    let hint = hint.filter(|_| !matches!(state.toast_tone, ToastTone::Error | ToastTone::Warning));
    let message = status.as_deref().or(hint).unwrap_or(&state.toast_text);
    ctx.fill_circle(22.0, cy, 3.5, dot_col);
    if message.chars().count() as f32 * 6.0 > right - 36.0 {
        ctx.draw_text(
            message,
            rect(36.0, top + 7.0, right, height - 3.0),
            &ctx.text.caption_wrap,
            theme::TEXT_SECONDARY,
        );
    } else {
        ctx.draw_text(
            message,
            rect(36.0, top, right, height),
            &ctx.text.caption,
            theme::TEXT_SECONDARY,
        );
    }
}

// =================================================================================================
// TAB 1: PLAY & QUICK CONFIGURATION
// =================================================================================================
fn console_profile_items(selected: ConsoleProfile) -> [(&'static str, ActionId, bool); 3] {
    // Keep the preset ID internal to the selector.
    ConsoleProfile::ALL.map(|p| {
        (
            p.label(),
            ActionId::SetConsoleProfile(p),
            p.preset_hash() == selected.preset_hash(),
        )
    })
}

pub(super) const HYPERION_CARD_SCROLL_Y: f32 = resources::BAKE_OFFSET;

// Keep in step with SESSION_LIMIT, INSTALLED_LIMIT and DISK_RESERVE in the runtime recorder.
const LEARNING_LIMITS: &str =
    "Up to 256 MiB uncompressed per session, 4 GiB installed. Keeps 8 GiB free.";

fn draw_native_bake_prompt(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    prompt: &NativeBakePrompt,
    width: f32,
    height: f32,
) {
    let w = (width - 48.0).min(680.0);
    let h = (height - 40.0).min(536.0);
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
        "Full Native Prepare",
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

    let intro_text = if prompt.bake_mode.include_pieces() {
        "Bake any staged captures. Learn eligible static geometry during play and save it in the runtime cache. Stop learning in Prepare Game."
    } else {
        "Build texture packs only. To record static geometry during play, choose Textures + Geometry. Existing learning settings stay unchanged."
    };
    ctx.draw_text(
        intro_text,
        rect_wh(left, y + 88.0, iw, 36.0),
        &ctx.text.body_wrap,
        theme::TEXT_PRIMARY,
    );

    // Opt-in Bake Mode segmented selector: Mode 1 (Default: Textures Only) vs Mode 2 (Opt-In: + Geometry Pieces)
    let mode_y = y + 130.0;
    let mode_h = 34.0;
    let mode_gap = 10.0;
    let mode_w = ((iw - mode_gap) * 0.5).floor();
    let tex_only_r = rect_wh(left, mode_y, mode_w, mode_h);
    let with_pieces_r = rect_wh(
        left + mode_w + mode_gap,
        mode_y,
        right - (left + mode_w + mode_gap),
        mode_h,
    );
    let tex_est_short = DiskSpaceEstimate::format_bytes(prompt.estimated_bytes);
    let tex_only_lbl = format!(
        "{} (~{tex_est_short})",
        HyperionBakeMode::TexturesOnly.label()
    );
    let with_pieces_lbl = HyperionBakeMode::TexturesAndPieces.label();

    if prompt.bake_mode == HyperionBakeMode::TexturesOnly {
        ctx.draw_accent_button(
            tex_only_r,
            &tex_only_lbl,
            ActionId::HyperionSetBakeMode(HyperionBakeMode::TexturesOnly),
            true,
        );
        ctx.draw_button(
            with_pieces_r,
            with_pieces_lbl,
            ActionId::HyperionSetBakeMode(HyperionBakeMode::TexturesAndPieces),
            true,
            false,
        );
    } else {
        ctx.draw_button(
            tex_only_r,
            &tex_only_lbl,
            ActionId::HyperionSetBakeMode(HyperionBakeMode::TexturesOnly),
            true,
            false,
        );
        ctx.draw_accent_button(
            with_pieces_r,
            with_pieces_lbl,
            ActionId::HyperionSetBakeMode(HyperionBakeMode::TexturesAndPieces),
            true,
        );
    }

    // Summary inset card (4 rows)
    let box_y = mode_y + mode_h + 12.0;
    let row_h = 44.0;
    let box_h = row_h * 4.0 + 12.0;
    let summary_r = rect_wh(left, box_y, iw, box_h);
    ctx.fill_rounded(summary_r, 8.0, theme::CARD_INSET);
    ctx.stroke_rounded(summary_r, 8.0, theme::BORDER_SUBTLE, 1.0);

    let total_est = prompt.total_estimated_bytes();
    let size_text = if prompt.bake_mode.include_pieces() {
        if prompt.pieces_staged_files == 0 && prompt.pieces_additional_bytes == 0 {
            format!(
                "{} now · {} geometry entries · Learning uses extra space",
                DiskSpaceEstimate::format_bytes(total_est),
                prompt.pieces_entry_count,
            )
        } else {
            format!(
                "{} ({} textures + {} geometry · {} .pgpc installed)",
                DiskSpaceEstimate::format_bytes(total_est),
                DiskSpaceEstimate::format_bytes(prompt.estimated_bytes),
                DiskSpaceEstimate::format_bytes(prompt.pieces_additional_bytes),
                prompt.pieces_pack_count,
            )
        }
    } else if prompt.total_archives == 0 {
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
    let size_col = if total_est == 0 && prompt.total_archives > 0 {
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
    let settings_text = if prompt.bake_mode.include_pieces() {
        format!("{scope_lbl} · {codec_lbl} · {level_lbl} · + Geometry (.pgpc)")
    } else {
        format!("{scope_lbl} · {codec_lbl} · {level_lbl}")
    };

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
        ("TEXTURE FOLDER", folder_text, theme::TEXT_SECONDARY, true),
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
            if prompt.bake_mode.include_pieces() {
                "Low disk space. Learning allows 256 MiB uncompressed per session, up to 4 GiB installed, and keeps 8 GiB free."
            } else {
                "Low disk space. Free space or change the pack folder in Prepare Game."
            },
            theme::AMBER,
        )
    } else if prompt.bake_mode.include_pieces() {
        (theme::EMERALD, LEARNING_LIMITS, theme::TEXT_SECONDARY)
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
    let can_confirm = state.display_allows(&ActionId::ConfirmNativeRenderBake);
    ctx.draw_gold_button(
        continue_r,
        if !prompt.bake_mode.include_pieces() {
            "Continue"
        } else if prompt.remaining_archives == 0 && prompt.pieces_staged_files == 0 {
            "Enable learning"
        } else {
            "Bake + learn"
        },
        ActionId::ConfirmNativeRenderBake,
        can_confirm,
        false,
    );
}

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

fn prepare_controls(ctx: &mut DrawCtx<'_>, state: &LauncherState, r: D2D_RECT_F) {
    let width = r.right - r.left;
    if state.prepare.active() {
        let half = (width - 8.0) * 0.5;
        let (label, command) = if state.prepare.progress.is_some_and(|p| p.paused) {
            ("Resume", Control::Resume)
        } else {
            ("Pause", Control::Pause)
        };
        ctx.draw_button(
            rect(r.left, r.top, r.left + half, r.bottom),
            label,
            ActionId::PrepareControl(command),
            true,
            false,
        );
        ctx.draw_button(
            rect(r.right - half, r.top, r.right, r.bottom),
            "Cancel",
            ActionId::PrepareControl(Control::Cancel),
            true,
            true,
        );
    } else {
        ctx.draw_gold_button(
            r,
            "Prepare Game",
            ActionId::PrepareGame,
            state.display_has_title(),
            false,
        );
    }
}

struct PlayLayout {
    sky: D2D_RECT_F,
    strip: D2D_RECT_F,
    cells: [D2D_RECT_F; 4],
    cta: D2D_RECT_F,
    native_cta: D2D_RECT_F,
    scale: f32,
    top: f32,
}

fn play_layout(area: D2D_RECT_F) -> PlayLayout {
    let w = area.right - area.left;
    let pad = (w * 0.02).clamp(20.0, 36.0).round();
    let strip_h = (w * 0.082).clamp(84.0, 104.0).round();
    let strip = rect(
        area.left + pad,
        area.bottom - 16.0 - strip_h,
        area.right - pad,
        area.bottom - 16.0,
    );
    let sky = rect(area.left, area.top, area.right, strip.top - 12.0);
    let height = sky.bottom - sky.top;
    let scale = (w / 1024.0).min(height / 334.0).clamp(0.75, 1.55);
    let top = (sky.top + (height - 296.0 * scale) * 0.45).max(sky.top + 8.0);
    let cta_x = area.left + (w * 0.032).round();
    let cta_w = 186.0 * scale;
    let cta_h = 50.0 * scale;
    let cta = rect_wh(cta_x, top + 178.0 * scale, cta_w, cta_h);
    let native_h = (cta_h * 0.5).clamp(24.0, 32.0).round();
    let native_gap = (8.0 * scale).clamp(6.0, 10.0).round();
    let native_cta = rect_wh(cta.left, cta.bottom + native_gap, cta_w, native_h);
    let edge = |i| strip.left + ((strip.right - strip.left) * i as f32 / 4.0).round();
    let cells = std::array::from_fn(|i| rect(edge(i), strip.top, edge(i + 1), strip.bottom));
    PlayLayout {
        sky,
        strip,
        cells,
        cta,
        native_cta,
        scale,
        top,
    }
}

fn generation_labels(
    upscaler: Provider,
    generator: Provider,
    rate: FrameGenPreset,
) -> (String, String) {
    if generator == Provider::Off || rate == FrameGenPreset::Off {
        return ("Frame generation off".into(), "Off".into());
    }
    let multiplier = rate.label().replace('x', "×");
    let value = format!("{} {multiplier}", generator.label());
    let summary = if generator == upscaler {
        format!("{multiplier} frame generation")
    } else {
        format!("{value} frame generation")
    };
    (summary, value)
}

fn draw_play_tab(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    generator: Provider,
    area: D2D_RECT_F,
) {
    let PlayLayout {
        sky: area,
        strip,
        cells,
        cta,
        native_cta,
        scale,
        top,
    } = play_layout(area);
    super::golden_sky::paint(ctx, area, ctx.motion.sky_seconds());

    let qs = &state.quick_settings;
    let (fg, value) = generation_labels(qs.upscaler, generator, qs.frame_gen);
    let preset = qs.console_profile.short_label();
    let custom = if qs.is_console_parity() {
        ""
    } else {
        " (custom)"
    };
    let summary = format!("{preset}{custom}  ·  {}  ·  {fg}", qs.upscaler.label());
    let x = cta.left;
    let title_x = x + 16.0 * ctx.motion.glide();
    let text_w = (area.right * 0.49 - x).max(340.0);
    ctx.draw_text(
        "P E G A S U S   V I     /     F L A G S H I P   E D I T I O N",
        rect_wh(title_x, top, text_w, 17.0),
        &ctx.text.section_hdr,
        theme::GOLD_BRIGHT,
    );
    ctx.draw_game_title(title_x, top + 24.0 * scale, scale);
    ctx.draw_text(
        &summary,
        rect_wh(title_x, top + 142.0 * scale, text_w, 22.0),
        &ctx.text.body_semi,
        theme::TEXT_SECONDARY,
    );

    let play = state.prefer_play();
    let missing = !state.display_has_title();
    let hs = &state.hyperion.status;
    if state.game_running || state.prewarm.running {
        ctx.draw_button(cta, "Playing", ActionId::LaunchGame, false, false);
    } else if state.prepare.active() || (!play && !missing) {
        prepare_controls(ctx, state, cta);
    } else {
        ctx.draw_gold_button(cta, "Play", ActionId::LaunchGame, !missing, true);
    }

    let native_enabled = !missing && state.display_allows(&ActionId::PromptNativeRenderBake);
    if hs.can_offer_learning() {
        // A quiet entry to the opt-in dialog. No automatic rebake.
        ctx.draw_button(
            native_cta,
            "Learn geometry…",
            ActionId::PromptNativeRenderBake,
            native_enabled,
            false,
        );
    } else {
        ctx.draw_native_prepare_button(
            native_cta,
            hs.native_label(),
            ActionId::PromptNativeRenderBake,
            native_enabled,
        );
    }

    let (status, col) = if state.hyperion.is_busy() {
        (
            "Texture pack job in progress · See Prepare game".to_owned(),
            theme::GOLD_BRIGHT,
        )
    } else if state.prepare.active() {
        if let Some(fraction) = state.prepare.progress.and_then(|p| p.fraction()) {
            ctx.draw_progress_bar(
                rect(
                    x,
                    native_cta.bottom + 4.0,
                    native_cta.right,
                    native_cta.bottom + 8.0,
                ),
                fraction,
            );
        }
        (state.prepare_status(), theme::GOLD_BRIGHT)
    } else if let Some(busy) = &state.busy_label {
        (busy.clone(), theme::GOLD_BRIGHT)
    } else if missing {
        (
            "Select Locate Game below to enable Play.".into(),
            theme::AMBER,
        )
    } else if play {
        let message = if hs.textures_ready() {
            let geometry = hs.pieces.summary();
            if state.prepare.outcome == Some(Outcome::Ready) && cta.right - x >= 230.0 {
                format!("Shaders ready · {geometry}")
            } else {
                geometry.to_owned()
            }
        } else if state.prepare.outcome == Some(Outcome::Ready) {
            "Shaders ready".to_owned()
        } else {
            "Shader cache found".to_owned()
        };
        (message, theme::TEXT_PRIMARY)
    } else {
        let color = match state.prepare.outcome {
            Some(Outcome::Partial(_)) => theme::AMBER,
            Some(Outcome::Failed(_)) => theme::CRIMSON,
            _ => theme::TEXT_SECONDARY,
        };
        let mut status = state.prepare_status();
        if hs.textures_ready() && !state.game_running && !state.prewarm.running {
            status.push_str(&format!(" · {}", hs.pieces.summary()));
        }
        (status, color)
    };
    let sy = native_cta.bottom + if state.prepare.active() { 11.0 } else { 4.0 };
    if play && state.display_allows(&ActionId::LaunchGame) {
        ctx.draw_text(
            &status,
            rect(x, sy, cta.right, sy + 18.0),
            &ctx.text.caption_center,
            col,
        );
    } else {
        ctx.draw_text(
            &status,
            rect_wh(x, sy, text_w, 34.0),
            &ctx.text.caption_wrap,
            col,
        );
    }

    ctx.draw_card(strip, false);
    let profile = format!("{preset}{custom}");
    let values = [
        profile.as_str(),
        qs.upscaler.label(),
        &value,
        QuickPage::All.label(),
    ];
    for ((page, cell), value) in QuickPage::ALL.into_iter().zip(cells).zip(values) {
        let (_, fx) = ctx.control(cell, ActionId::QuickOptions(page), true, false);
        if cell.left > strip.left {
            ctx.line(
                cell.left,
                cell.top + 10.0,
                cell.left,
                cell.bottom - 10.0,
                theme::BORDER_SUBTLE,
                1.0,
            );
        }
        let inner = rect(
            cell.left + 2.0,
            cell.top + 2.0,
            cell.right - 2.0,
            cell.bottom - 2.0,
        );
        let bg = mix(theme::CARD_BG, theme::HOVER_BG, fx.hover);
        ctx.fill_rounded(inner, 8.0, mix(bg, theme::GOLD_WASH, fx.press));
        let cy = (cell.top + cell.bottom) * 0.5;
        let label = if page == QuickPage::All {
            "Settings"
        } else {
            page.label()
        };
        let color = mix(theme::TEXT_PRIMARY, theme::GOLD_BRIGHT, fx.hover);
        ctx.draw_text(
            label,
            rect(cell.left + 20.0, cy - 22.0, cell.right - 32.0, cy - 3.0),
            &ctx.text.caption,
            theme::TEXT_SECONDARY,
        );
        ctx.draw_text(
            value,
            rect(cell.left + 20.0, cy, cell.right - 32.0, cy + 24.0),
            &ctx.text.card_title,
            color,
        );
        let arrow = cell.right - 23.0 + fx.hover * 2.0;
        let ink = mix(theme::TEXT_SECONDARY, theme::GOLD_BRIGHT, fx.hover);
        ctx.line(arrow, cy + 7.0, arrow + 4.0, cy + 11.0, ink, 1.4);
        ctx.line(arrow + 4.0, cy + 11.0, arrow, cy + 15.0, ink, 1.4);
    }
}

fn draw_options(
    ctx: &mut DrawCtx<'_>,
    state: &LauncherState,
    generator: Provider,
    x: f32,
    mut y: f32,
    w: f32,
) -> f32 {
    let qs = &state.quick_settings;
    let files = state.health.xess;
    let page = state.quick_page.unwrap_or(QuickPage::All);
    let show = |group| page == group || page == QuickPage::All;
    let mut row = |ctx: &DrawCtx<'_>, label: &str, help: &str| {
        let r = setting_row(ctx, x, y, w, label, help, 182.0);
        y += 58.0;
        r
    };

    if show(QuickPage::Graphics) {
        let profile = qs.console_profile;
        let r = row(ctx, "Graphics preset", profile.spec_summary());
        picker(ctx, r, &console_profile_items(profile));
        if qs.is_console_parity() {
            let r = row(
                ctx,
                "Preset defaults",
                "Changing presets keeps upscaling, frame generation, overlays and HDR.",
            );
            ctx.draw_text("No custom changes", r, &ctx.text.body_right, theme::EMERALD);
        } else {
            let r = row(
                ctx,
                "Custom graphics settings",
                &format!(
                    "Restore preset defaults to reset these changes · {}",
                    qs.parity.overrides_summary(4)
                ),
            );
            ctx.draw_button(
                r,
                "Restore preset defaults",
                ActionId::RestoreConsoleParity,
                true,
                false,
            );
        }
    }

    if show(QuickPage::Upscaling) {
        let help = if !files.sr && qs.upscaler == Provider::Xess {
            "XeSS is saved but unavailable. Install the Intel XeSS pack in Updates."
        } else {
            "Reconstruct a sharper image from a lower resolution. Auto lets the game choose."
        };
        let r = row(ctx, "Upscaling method", help);
        picker(ctx, r, &provider_items(qs.upscaler, false, files));
        let modes = SCALE_PRESETS.map(|(token, name)| {
            let label = match token {
                "native" if qs.upscaler == Provider::Dlss => "DLAA",
                "performance" => "Performance",
                "ultra performance" => "Ultra performance",
                _ => name,
            };
            (
                label,
                ActionId::SetScale(token),
                qs.upscaler_mode == Some(token),
            )
        });
        let r = row(
            ctx,
            "Image quality",
            "Choose Quality for detail or Performance for a higher frame rate.",
        );
        picker(ctx, r, &modes);
    }

    if show(QuickPage::FrameGeneration) {
        let rates = fg_rates(generator, state.hardware.gpu_vendor, files);
        let help = if generator == Provider::Xess {
            if files.fg_files() {
                format!(
                    "XeSS can request up to {}. Your graphics card may set a lower limit.",
                    rates.last().unwrap().label()
                )
            } else {
                format!(
                    "{} · Install Intel XeSS in Updates or choose another method.",
                    files.fg_hint()
                )
            }
        } else {
            "Choose how to create extra frames. This can differ from your upscaling method.".into()
        };
        let r = row(ctx, "Frame generation method", &help);
        picker(ctx, r, &provider_items(generator, true, files));
        let rate_help = if rates.contains(&qs.frame_gen) {
            "2× adds one frame between rendered frames. Choose Off to disable frame generation."
                .into()
        } else {
            format!(
                "The saved {} rate is unavailable. Choose a supported rate or turn it off.",
                qs.frame_gen.label()
            )
        };
        let r = row(ctx, "Frame multiplier", &rate_help);
        picker(ctx, r, &fg_rate_items(rates, qs.frame_gen));
    }

    if show(QuickPage::Graphics) {
        let allowed = state.hardware.vram_tier.allows_high_vram_resident();
        let help = if allowed {
            "Resident mode keeps textures and shadows ready for reuse on cards with extra video memory."
        } else {
            "Resident mode requires at least 20 GiB of video memory."
        };
        let r = row(ctx, "Keep textures in video memory", help);
        if allowed {
            let on = qs.high_vram_resident;
            picker(
                ctx,
                r,
                &[
                    ("Off", ActionId::ToggleHighVramResident, !on),
                    ("On", ActionId::ToggleHighVramResident, on),
                ],
            );
        } else {
            ctx.draw_button(
                r,
                "Unavailable",
                ActionId::ToggleHighVramResident,
                false,
                false,
            );
            ctx.draw_lock_icon(r.left + 22.0, r.top + 17.0, theme::AMBER);
        }

        let solarius_items = SolariusGiMode::ALL.map(|mode| {
            (
                mode.label(),
                ActionId::SetSolariusGi(mode),
                qs.solarius_gi == mode,
            )
        });
        let r = row(
            ctx,
            "Solarius RT Overdrive",
            "Opt-in multi-bounce ray-traced diffuse lighting (2-4 bounces). Off by default; needs RT.",
        );
        picker(ctx, r, &solarius_items);
    }

    if page != QuickPage::All {
        let r = row(
            ctx,
            "All options",
            "See every graphics setting, startup options and your PC details.",
        );
        ctx.draw_button(
            r,
            "All options",
            ActionId::QuickOptions(QuickPage::All),
            true,
            false,
        );
        return y;
    }

    let skip = state.config.skip_intro;
    let r = row(
        ctx,
        "Skip intro movies",
        "Go straight to the loading screen.",
    );
    picker(
        ctx,
        r,
        &[
            ("Off", ActionId::ToggleSkipIntro, !skip),
            ("On", ActionId::ToggleSkipIntro, skip),
        ],
    );
    let labels = MENU_TRANSPARENCIES.map(|value| format!("{value}%"));
    for (label, selected, action) in [
        (
            "In-game menu transparency",
            qs.menu_transparency,
            ActionId::SetMenuTransparency as fn(u8) -> ActionId,
        ),
        (
            "Performance overlay (HUD) transparency",
            qs.hud_transparency,
            ActionId::SetHudTransparency,
        ),
    ] {
        let items = std::array::from_fn::<_, { MENU_TRANSPARENCIES.len() }, _>(|i| {
            let value = MENU_TRANSPARENCIES[i];
            (labels[i].as_str(), action(value), selected == value)
        });
        let r = row(
            ctx,
            label,
            "Higher values let more of the game show through.",
        );
        picker(ctx, r, &items);
    }

    let location = state
        .displayed_game_dir()
        .map(|path| super::setup::path_label(&path.join("game_scarlett_master.exe"), w - 230.0));
    let r = row(
        ctx,
        "Game location",
        location
            .as_deref()
            .unwrap_or("Choose game_scarlett_master.exe to enable Play."),
    );
    ctx.draw_button(r, "Locate Game", ActionId::LocateGame, true, false);
    let r = row(
        ctx,
        "Advanced settings",
        "Changes above are saved automatically. Edit settings.ini for additional options.",
    );
    ctx.draw_button(
        r,
        "Edit settings.ini",
        ActionId::OpenSettingsIni,
        true,
        false,
    );
    let hw = &state.hardware;
    let rebar = match hw.rebar_gpu_upload {
        Some(true) => "ReBAR on",
        Some(false) => "ReBAR off",
        None => "DirectX 12",
    };
    let r = row(
        ctx,
        "Graphics card",
        &format!(
            "{} · {:.1} GiB of video memory · {rebar}",
            hw.gpu_name,
            hw.vram_gib()
        ),
    );
    let (bg, border, ink) = match hw.vram_tier {
        VramTier::HighVramResident24G => (theme::EMERALD_BG, theme::EMERALD_BORDER, theme::EMERALD),
        VramTier::Standard => (
            theme::SLATE_PILL_BG,
            theme::SLATE_PILL_BORDER,
            theme::TEXT_SECONDARY,
        ),
        VramTier::LowVramSurvival8G => (theme::AMBER_BG, theme::AMBER_BORDER, theme::AMBER),
    };
    ctx.draw_pill(
        rect(r.left, r.top + 5.0, r.right, r.bottom - 5.0),
        hw.vram_tier.badge_label(),
        bg,
        border,
        ink,
    );
    let cpu = if hw.has_clzero {
        "CLZERO supported"
    } else {
        "CLZERO compatibility fix"
    };
    let r = row(
        ctx,
        "Processor, memory and storage",
        &format!(
            "{} threads · {cpu} · {:.0} GiB RAM · {:.0} GiB free on disk",
            hw.cpu_threads,
            hw.ram_gib(),
            hw.disk_free_gib()
        ),
    );
    ctx.draw_text(
        "System details",
        r,
        &ctx.text.body_right,
        theme::TEXT_SECONDARY,
    );
    let health = &state.health;
    let r = row(
        ctx,
        "PC check results",
        &format!(
            "{} passed · {} warnings · {} missing",
            health.ok_count, health.warn_count, health.missing_count
        ),
    );
    ctx.draw_button(
        r,
        "View checks",
        ActionId::SelectTab(Tab::Health),
        true,
        false,
    );
    let shader_info = if state.hyperion.is_busy() && state.prepare.outcome == Some(Outcome::Ready) {
        "Shaders and pipelines ready".to_owned()
    } else if state.prepare.active() || state.prepare.outcome.is_some() {
        state.prepare_status()
    } else {
        format!(
            "{} saved pipelines · Cache is {}",
            format_thousands(state.shaders.manifest_entries),
            state.shaders.freshness.label().to_ascii_lowercase()
        )
    };
    let r = row(ctx, "Shader cache", &shader_info);
    ctx.draw_button(
        r,
        "Preparation details",
        ActionId::PreparationDetails,
        true,
        false,
    );
    let packs = &state.hyperion;
    let pack_summary = if packs.is_busy() {
        texture_summary(state)
    } else {
        packs.status.native_summary()
    };
    let r = row(ctx, "Optional texture packs", &pack_summary);
    ctx.draw_button(
        r,
        "View texture packs",
        ActionId::ViewTexturePacks,
        true,
        false,
    );
    y
}

mod resources;
mod support;
use resources::*;
use support::*;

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
    fn footer_tracks_bake_frames_without_recounting_resumed_packs_or_hiding_job_events() {
        use crate::hyperion::{BakeEventKind, parse_progress_line};
        let mut state =
            crate::ui::preview::tests::fixture(std::env::temp_dir().join("footer-fixture"));
        let mut f = parse_progress_line(
            r#"{
            "event":"progress","phase":"bake","archives_done":23,"archives_total":57,
            "textures_done":50,"textures_total":100,"bytes_written":1024,"skipped":8,
            "paused":false,"current_archive":"city_024.rpf","message":"Building"
        }"#,
        )
        .unwrap();
        state.hyperion.running = true;
        state.hyperion.status.ready_archives = 8;
        state.hyperion.status_line = f.status_line();
        state.hyperion.last_frame = Some(f.clone());
        assert_eq!(
            texture_summary(&state),
            "Preparing texture packs · 23 of 57. Play is paused."
        );
        assert_eq!(state.hyperion.status.ready_archives, 8);

        state.hyperion.paused = true;
        state.hyperion.status_line = "Pausing…".into();
        assert_eq!(texture_summary(&state), "Pausing…");
        f.event = BakeEventKind::Paused;
        f.paused = true;
        state.hyperion.status_line = f.status_line();
        state.hyperion.last_frame = Some(f.clone());
        assert_eq!(
            texture_summary(&state),
            "Texture preparation paused · 23 of 57. Play is paused."
        );
        state.set_toast(ToastTone::Warning, "Cancelling…");
        assert_eq!(texture_summary(&state), "Cancelling…");
        for event in [
            BakeEventKind::Cancelled,
            BakeEventKind::Error,
            BakeEventKind::Complete,
        ] {
            f.event = event;
            state.hyperion.status_line = f.status_line();
            state.hyperion.last_frame = Some(f.clone());
            assert_eq!(texture_summary(&state), f.status_line());
        }
        state.hyperion.running = false;
        state.hyperion.verifying = true;
        state.hyperion.status_line = "Verifying…".into();
        assert_eq!(texture_summary(&state), "Verifying…");
    }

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
    fn full_preset_description_fits_the_options_row() {
        use windows::Win32::Graphics::DirectWrite::DWRITE_TEXT_METRICS;
        let factory = super::super::widgets::create_dwrite_factory().unwrap();
        let styles = TextStyles::new(&factory).unwrap();
        for w in [960.0, 1080.0, 1280.0, 1920.0] {
            let width = w - 2.0 * theme::CONTENT_PAD - 182.0 - 18.0;
            for profile in ConsoleProfile::ALL {
                let text: Vec<_> = profile.spec_summary().encode_utf16().collect();
                let mut metrics = DWRITE_TEXT_METRICS::default();
                // SAFETY: Measure with the same DirectWrite style and width as the row,
                // leaving height unconstrained to detect clipping rather than hide it.
                unsafe {
                    factory
                        .CreateTextLayout(&text, &styles.caption_wrap, width, 256.0)
                        .unwrap()
                        .GetMetrics(&mut metrics)
                        .unwrap();
                }
                assert!(
                    metrics.height <= 31.0,
                    "{profile:?} at {w} needs {} DIPs",
                    metrics.height
                );
            }
        }
    }

    #[test]
    fn solarius_gi_row_and_labels_fit_graphics_page() {
        use windows::Win32::Graphics::DirectWrite::DWRITE_TEXT_METRICS;
        let factory = super::super::widgets::create_dwrite_factory().unwrap();
        let styles = TextStyles::new(&factory).unwrap();
        let help = "Opt-in multi-bounce ray-traced diffuse lighting (2-4 bounces). Off by default; needs RT.";
        for w in [960.0, 1080.0, 1280.0, 1920.0] {
            let width = w - 2.0 * theme::CONTENT_PAD - 182.0 - 18.0;
            let text: Vec<_> = help.encode_utf16().collect();
            let mut metrics = DWRITE_TEXT_METRICS::default();
            // SAFETY: Measure with the same DirectWrite style and width as `setting_row`.
            unsafe {
                factory
                    .CreateTextLayout(&text, &styles.caption_wrap, width, 256.0)
                    .unwrap()
                    .GetMetrics(&mut metrics)
                    .unwrap();
            }
            assert!(
                metrics.height <= 31.0,
                "Solarius help copy at {w} needs {} DIPs",
                metrics.height
            );
        }
        let picker_inner_w = 182.0 - 14.0 - 26.0;
        for mode in SolariusGiMode::ALL {
            let text: Vec<_> = mode.label().encode_utf16().collect();
            let mut metrics = DWRITE_TEXT_METRICS::default();
            // SAFETY: Measure picker label with the same DirectWrite style and unconstrained width.
            unsafe {
                factory
                    .CreateTextLayout(&text, &styles.body_semi, 512.0, 34.0)
                    .unwrap()
                    .GetMetrics(&mut metrics)
                    .unwrap();
            }
            assert!(
                metrics.widthIncludingTrailingWhitespace <= picker_inner_w,
                "Solarius picker label {:?} needs {} DIPs > {picker_inner_w}",
                mode.label(),
                metrics.widthIncludingTrailingWhitespace
            );
        }
    }

    #[test]
    fn rail_edges_move_independently_between_crisp_tab_bounds() {
        for width in [960.0, 1080.0, 1280.0, 1920.0] {
            for tab in Tab::ALL {
                let i = tab.index() as f32;
                assert_eq!(rail_rect(width, (i, i)), nav_rect(width, i));
            }
            let r = rail_rect(width, (0.125, 0.473));
            let next = rail_rect(width, (0.125, 0.474));
            assert_eq!(next.left, r.left);
            assert!(next.right > r.right && next.right - r.right < 1.0);
            let (glow, _) = tab_glow(r, 1.0);
            assert!(glow.top >= r.bottom - NAV_H * 0.35);
        }
    }

    #[test]
    fn glow_tracks_the_underline_within_the_bottom_35_percent() {
        for step in 0..=(Tab::ALL.len() - 1) * 2 {
            let r = nav_rect(1080.0, step as f32 * 0.5);
            for phase in [0.0, 0.5, 1.0] {
                let (glow, line) = tab_glow(r, phase);
                assert_eq!((line.left, line.right), (r.left + 15.0, r.right - 15.0));
                assert_eq!((glow.left, glow.right), (line.left, line.right));
                assert_eq!(line.bottom, r.bottom - 1.0);
                assert_eq!(line.bottom - line.top, 2.0);
                assert_eq!(glow.bottom, line.top);
                assert_eq!(glow.bottom - glow.top, 12.0 + phase);
                assert!(glow.top >= r.bottom - (r.bottom - r.top) * 0.35);
            }
        }
    }

    #[test]
    fn pickers_fit_above_and_below_at_all_supported_sizes() {
        for h in [648.0, 700.0, 800.0, 1080.0] {
            for w in [960.0, 1080.0, 1280.0, 1920.0] {
                for y in [
                    HEADER_H + SHEET_HEADER_H - 30.0,
                    h * 0.5,
                    h - FOOTER_H - 4.0,
                ] {
                    let anchor = rect_wh(w - 204.0, y, 182.0, 34.0);
                    for n in [2, 3, 6, MENU_TRANSPARENCIES.len()] {
                        let r = popup_bounds(anchor, n, h);
                        assert!(r.top > 0.0 && r.bottom < h && r.right < w);
                        assert!(r.top > anchor.bottom || r.bottom < anchor.top);
                    }
                }
            }
        }
    }

    #[test]
    fn play_layout_keeps_navigation_cells_and_actions_reachable() {
        for w in [960.0, 1024.0, 1056.0, 1280.0, 1440.0, 1920.0] {
            for h in [648.0, 700.0, 800.0, 1080.0] {
                let footer = h - theme::TOAST_H - 12.0;
                let layout = play_layout(rect(0.0, HEADER_H, w, footer));
                assert!(layout.top > HEADER_H);
                assert!(layout.native_cta.top > layout.cta.bottom);
                assert!(layout.native_cta.bottom + 20.0 <= layout.sky.bottom);
                let cta_h = layout.cta.bottom - layout.cta.top;
                let native_h = layout.native_cta.bottom - layout.native_cta.top;
                assert!(
                    native_h >= 24.0 && native_h <= (cta_h * 0.65).max(24.0),
                    "native_cta height {native_h} should stay ~50% of Play cta height {cta_h}"
                );
                assert!(layout.sky.bottom <= layout.strip.top && layout.strip.bottom < footer);
                let actions = play_actions(w, footer);
                assert!(actions[0].left >= 400.0 && actions[2].right <= w - 20.0);
                let mut hits = Vec::new();
                for tab in Tab::ALL {
                    hits.push(HitBox {
                        rect: nav_rect(w, tab.index() as f32),
                        action: ActionId::SelectTab(tab),
                        enabled: true,
                    });
                }
                for (page, cell) in QuickPage::ALL.into_iter().zip(layout.cells) {
                    hits.push(HitBox {
                        rect: cell,
                        action: ActionId::QuickOptions(page),
                        enabled: true,
                    });
                }
                for (r, action) in actions.into_iter().zip([
                    ActionId::LocateGame,
                    ActionId::OpenRuntimeFolder,
                    ActionId::OpenSettingsIni,
                ]) {
                    hits.push(HitBox {
                        rect: r,
                        action,
                        enabled: true,
                    });
                }
                hits.push(HitBox {
                    rect: layout.cta,
                    action: ActionId::LaunchGame,
                    enabled: true,
                });
                hits.push(HitBox {
                    rect: layout.native_cta,
                    action: ActionId::PromptNativeRenderBake,
                    enabled: true,
                });
                for (i, hit) in hits.iter().enumerate() {
                    let r = hit.rect;
                    assert!(r.left >= 0.0 && r.top >= 0.0 && r.right <= w && r.bottom <= h);
                    for dpi in [96.0, 120.0, 144.0] {
                        let center = |a: f32, b: f32| ((a + b) * dpi / 192.0_f32).round() as i32;
                        assert_eq!(
                            HitBox::pick(
                                &hits,
                                (center(r.left, r.right), center(r.top, r.bottom)),
                                dpi
                            ),
                            Some(i)
                        );
                    }
                    for other in &hits[..i] {
                        let p = other.rect;
                        assert!(
                            r.left >= p.right
                                || r.right <= p.left
                                || r.top >= p.bottom
                                || r.bottom <= p.top
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn summary_distinguishes_mixed_providers_and_disabled_generation() {
        use FrameGenPreset::{X2, X3};
        use Provider::*;
        assert_eq!(
            generation_labels(Dlss, Dlss, X2),
            ("2× frame generation".into(), "DLSS 2×".into())
        );
        assert_eq!(
            generation_labels(Dlss, Fsr, X3).0,
            "FSR 3× frame generation"
        );
        assert_eq!(generation_labels(Dlss, Xess, FrameGenPreset::Off).1, "Off");
        assert_eq!(generation_labels(Fsr, Off, X2).1, "Off");
    }
}
