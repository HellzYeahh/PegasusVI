//! The backbuffer compositor owns opacity. Paint opaque RGB and blend only
//! decorative motion within the panel, keeping the hit regions stationary.
use super::super::{
    draw::{self, lerp_rgb as mix},
    font::{
        self,
        FontRole::{self, *},
    },
};
use super::*;
use motion::Frame;

#[path = "crest.rs"]
mod crest;

const LAUNCHER_ICON: &[u8] = include_bytes!("../../../../../assets/pegasus.ico");

type Ink = [u8; 3];
const SECONDARY: Ink = [183, 193, 208];
const DIVIDER: Ink = [34, 39, 48];

fn px(n: i32, s: f32) -> i32 {
    (n as f32 * s).round() as i32
}

fn physical(r: Rect, s: f32) -> Rect {
    let x = px(r.x, s);
    let y = px(r.y, s);
    Rect::new(
        x,
        y,
        (px(r.right(), s) - x).max(1),
        (px(r.bottom(), s) - y).max(1),
    )
}

struct Canvas {
    pic: Bitmap,
    s: f32,
}

impl Canvas {
    fn fill(&mut self, r: Rect, radius: f32, color: Ink) {
        let p = &mut self.pic;
        draw::fill_rounded_rect(
            &mut p.texels,
            p.width,
            p.height,
            physical(r, self.s),
            radius * self.s,
            color,
            1.,
        );
    }
    fn edge(&mut self, r: Rect, color: Ink) {
        let p = &mut self.pic;
        draw::stroke_rounded_rect(
            &mut p.texels,
            p.width,
            p.height,
            physical(r, self.s),
            5. * self.s,
            self.s.max(1.),
            color,
            1.,
        );
    }
    fn centered_icon(&self, r: Rect) -> (f32, f32) {
        let r = physical(r, self.s);
        ((r.x * 2 + r.w) as f32 * 0.5, (r.y * 2 + r.h) as f32 * 0.5)
    }
    fn text(&mut self, r: Rect, role: FontRole, size: i32, text: &str, color: Ink, center: bool) {
        if text.is_empty() {
            return;
        }
        let r = physical(r, self.s);
        let mut size = px(size, self.s).max(9) as u32;
        let min = (size * 4 / 5).max(9);
        let mut run = font::rasterize_text(role, size, text);
        while size > min && run.width > r.w as u32 {
            size -= 1;
            run = font::rasterize_text(role, size, text);
        }
        let (orig_w, orig_h) = (run.width, run.height);
        let x = r.x
            + if center {
                ((r.w - orig_w as i32) / 2).max(0)
            } else {
                0
            };
        let y = r.y + (r.h - orig_h as i32) / 2;
        if r.w > 0 && run.width > r.w as u32 {
            let truncated = font::ellipsize(role, size, text, r.w as u32);
            run = font::rasterize_text(role, size, &truncated);
        }
        let p = &mut self.pic;
        font::blit_alpha(&mut p.texels, p.width, p.height, x, y, &run, color);
    }

    // Keep the preferred type size wherever possible. Two lines handle long
    // translated labels, explicit profile names and queued values.
    fn label(&mut self, r: Rect, role: FontRole, size: i32, text: &str, color: Ink, center: bool) {
        let r = physical(r, self.s);
        let mut size = px(size, self.s).max(10) as u32;
        let min = (size * 3 / 4).max(9);
        let mut single_run = font::rasterize_text(role, size, text);
        if single_run.width <= r.w as u32 {
            if text.is_empty() {
                return;
            }
            let x = if center {
                r.x + (r.w - single_run.width as i32) / 2
            } else {
                r.x
            };
            let y = r.y + (r.h - single_run.height as i32) / 2;
            let p = &mut self.pic;
            font::blit_alpha(&mut p.texels, p.width, p.height, x, y, &single_run, color);
            return;
        }
        let (lines, h) = loop {
            if single_run.width <= r.w as u32 {
                break (vec![text.to_owned()], single_run.height as i32);
            }
            let lines = font::wrap_text(role, size, text, r.w as u32);
            if (lines.len() <= 2 && single_run.height * 2 <= r.h as u32) || size <= min {
                break (lines, single_run.height as i32);
            }
            size -= 1;
            single_run = font::rasterize_text(role, size, text);
        };
        let mut y = r.y + (r.h - h * lines.len().min(2) as i32) / 2;
        let p = &mut self.pic;
        for line in lines.iter().take(2) {
            if line.is_empty() {
                y += h;
                continue;
            }
            let mut run = font::rasterize_text(role, size, line);
            let x = if center {
                r.x + (r.w - run.width as i32) / 2
            } else {
                r.x
            };
            if r.w > 0 && run.width > r.w as u32 {
                let truncated = font::ellipsize(role, size, line, r.w as u32);
                run = font::rasterize_text(role, size, &truncated);
            }
            font::blit_alpha(&mut p.texels, p.width, p.height, x, y, &run, color);
            y += h;
        }
    }

    fn header(&mut self, v: &MenuView, layout: &MenuLayout) {
        let header = layout.header;
        self.fill(header, 0., SURFACE_ELEVATED);
        let s = self.s;
        let p = &mut self.pic;
        draw::fill_gradient_bar(
            &mut p.texels,
            p.width,
            p.height,
            physical(Rect::new(0, 0, LOGICAL_W, 3), s),
            ACCENT_GOLD_DARK,
            ACCENT_GOLD_LIGHT,
            ACCENT_GOLD_DARK,
        );
        crest::draw(
            LAUNCHER_ICON,
            px(17, s),
            px(18, s),
            px(48, s),
            |x, y, rgb, alpha| {
                let i = y as usize * p.width as usize + x as usize;
                draw::blend_pixel(&mut p.texels[i], rgb, alpha);
            },
        );
        let title = &v.title;
        self.text(
            Rect::new(74, 8, 210, 36),
            UiBold,
            28,
            title,
            TEXT_PRIMARY,
            false,
        );
        let sub = v.subtitle.replace(title, "");
        self.text(
            Rect::new(75, 44, 210, 22),
            UiSemibold,
            16,
            sub.trim_matches([' ', '-']),
            ACCENT_GOLD,
            false,
        );
        self.text(
            Rect::new(286, 20, 70, 38),
            MonoRegular,
            14,
            &v.version_badge,
            SECONDARY,
            true,
        );
        let mode_btn = layout.view_mode_btn;
        let mode_bg = if v.view_mode_simple {
            if v.view_mode_hovered {
                mix(GOLD_WASH, ACCENT_GOLD_DARK, 0.35)
            } else {
                GOLD_WASH
            }
        } else if v.view_mode_hovered {
            SURFACE_HOVER
        } else {
            CARD_BG
        };
        self.fill(mode_btn, 5., mode_bg);
        self.edge(
            mode_btn,
            if v.view_mode_simple || v.view_mode_hovered {
                ACCENT_GOLD
            } else {
                BORDER_SUBTLE
            },
        );
        self.text(
            Rect::new(
                mode_btn.x + 6,
                mode_btn.y + 1,
                mode_btn.w - 12,
                mode_btn.h - 2,
            ),
            UiSemibold,
            14,
            if v.view_mode_label.is_empty() {
                if v.view_mode_simple {
                    "Simple"
                } else {
                    "Advanced"
                }
            } else {
                &v.view_mode_label
            },
            if v.view_mode_simple || v.view_mode_hovered {
                ACCENT_GOLD_LIGHT
            } else {
                TEXT_PRIMARY
            },
            true,
        );
        let close = layout.header_close;
        if v.close_hovered {
            self.fill(close, 5., SURFACE_HOVER);
        }
        let (x, y) = self.centered_icon(close);
        let p = &mut self.pic;
        draw::draw_close_x(
            &mut p.texels,
            p.width,
            p.height,
            x,
            y,
            17. * s,
            if v.close_hovered {
                ACCENT_GOLD
            } else {
                SECONDARY
            },
        );
        self.fill(
            Rect::new(0, header.bottom() - 1, LOGICAL_W, 1),
            0.,
            BORDER_SUBTLE,
        );
    }

    fn tabs(&mut self, v: &MenuView, layout: &MenuLayout, frame: Frame) {
        for (i, (&r, tab)) in layout.tabs.iter().zip(&v.tabs).enumerate() {
            let active = v.active_tab == i;
            let hover = v.hovered_tab == Some(i);
            let (bg, fg) = if active {
                (GOLD_WASH, ACCENT_GOLD_LIGHT)
            } else if hover {
                (SURFACE_HOVER, TEXT_PRIMARY)
            } else {
                (SURFACE_ELEVATED, SECONDARY)
            };
            self.fill(r, 4., bg);
            if active {
                let width = (r.w as f32 * (0.24 + 0.76 * frame.page)).round() as i32;
                let x = if frame.slide < 0 {
                    r.right() - width
                } else {
                    r.x
                };
                self.fill(Rect::new(x, r.bottom() - 3, width, 3), 0., ACCENT_GOLD);
            }
            self.text(
                Rect::new(r.x + 4, r.y - 1, r.w - 8, r.h),
                UiSemibold,
                18,
                tab,
                fg,
                true,
            );
        }
        let first = v
            .scroll_offset
            .min(v.total_rows.saturating_sub(VISIBLE_ROWS));
        let last = (first + layout.row_rects.len()).min(v.total_rows);
        let range = format!("{}–{} / {}", (first + 1).min(last), last, v.total_rows);
        self.text(tab_cell(5), MonoRegular, 15, &range, SECONDARY, true);
    }

    fn row(&mut self, slot: usize, row: &MenuRowView, layout: &MenuLayout, frame: Frame) {
        let r = layout.row_rects[slot];
        let c = layout.control_rects[slot];
        let feedback = if frame.row_slot == Some(slot) {
            frame.row
        } else {
            1.
        };
        let active = row.focused || row.hovered;
        let base = if row.focused {
            ROW_FOCUSED_BG
        } else {
            ROW_HOVER_BG
        };
        if active {
            self.fill(r, 4., mix(CARD_BG, base, 0.6 + 0.4 * feedback));
            if row.focused {
                self.fill(Rect::new(r.x, r.y + 7, 4, r.h - 14), 1., ACCENT_GOLD);
            }
        }
        self.fill(
            Rect::new(26, r.bottom() - 1, c.right() - 26, 1),
            0.,
            DIVIDER,
        );
        let x = r.x + 16 + frame.slide;
        let label = Rect::new(x, r.y + 3, c.x - x - 10, 34);
        let ink = if active {
            ACCENT_GOLD_LIGHT
        } else {
            TEXT_PRIMARY
        };
        self.label(
            label,
            UiSemibold,
            17,
            &row.label,
            mix(TEXT_MUTED, ink, 0.42 + frame.page * 0.58),
            false,
        );
        let (badge_fg, badge_bg) = match row.badge {
            BadgeKind::Live => (BADGE_LIVE_FG, BADGE_LIVE_BG),
            BadgeKind::ResetsFrame => (BADGE_RESET_FG, BADGE_RESET_BG),
            BadgeKind::Restart => (BADGE_RESTART_FG, BADGE_RESTART_BG),
            BadgeKind::Bind => (BADGE_BIND_FG, BADGE_BIND_BG),
        };
        let pill_text_w = font::measure_text(UiSemibold, 12, &row.badge_text).0 as i32;
        let pill_w = (pill_text_w + 22).clamp(48, (label.w).max(48));
        let pill_rect = Rect::new(x, r.y + 39, pill_w, 18);
        self.fill(pill_rect, 9., badge_bg);
        self.fill(Rect::new(x + 6, r.y + 45, 6, 6), 3., badge_fg);
        self.text(
            Rect::new(x + 16, r.y + 39, (pill_w - 20).max(16), 18),
            UiSemibold,
            12,
            &row.badge_text,
            mix(TEXT_PRIMARY, badge_fg, 0.72),
            false,
        );
        let edge = if active {
            ACCENT_GOLD_DARK
        } else {
            BORDER_SUBTLE
        };
        let color = mix(ACCENT_GOLD, TEXT_PRIMARY, feedback);
        match &row.control {
            ControlKind::Dropdown { value, open } => {
                self.fill(c, 5., if active { CARD_BG } else { SURFACE_ELEVATED });
                self.edge(c, if *open { ACCENT_GOLD } else { edge });
                self.label(
                    Rect::new(c.x + 12, c.y + 1, c.w - 46, c.h - 2),
                    UiSemibold,
                    16,
                    value,
                    color,
                    false,
                );
                let (x, y) = self.centered_icon(Rect::new(c.right() - 36, c.y, 36, c.h));
                let p = &mut self.pic;
                draw::draw_chevron(
                    &mut p.texels,
                    p.width,
                    p.height,
                    x,
                    y,
                    12. * self.s,
                    *open,
                    if active { ACCENT_GOLD } else { SECONDARY },
                );
            }
            ControlKind::Toggle { on, label } => {
                self.text(
                    Rect::new(c.right() - 164, c.y, 106, c.h),
                    UiSemibold,
                    17,
                    label,
                    if *on { ACCENT_GOLD } else { SECONDARY },
                    true,
                );
                let pill = Rect::new(c.right() - 54, c.y + 9, 50, 26);
                self.fill(pill, 13., if *on { TOGGLE_ON_BG } else { TOGGLE_OFF_BG });
                let inset = ((1. - feedback) * 6.).round() as i32;
                let x = if *on {
                    pill.right() - 22 - inset
                } else {
                    pill.x + 4 + inset
                };
                self.fill(
                    Rect::new(x, pill.y + 4, 18, 18),
                    9.,
                    if *on { TOGGLE_KNOB_ON } else { TOGGLE_KNOB_OFF },
                );
            }
            ControlKind::Keybind {
                value,
                capturing,
                unbound,
            } => {
                self.fill(
                    c,
                    5.,
                    if *capturing {
                        GOLD_WASH
                    } else {
                        SURFACE_ELEVATED
                    },
                );
                self.edge(c, if *capturing { ACCENT_GOLD } else { edge });
                let fg = if *capturing {
                    ACCENT_GOLD_LIGHT
                } else if *unbound {
                    SECONDARY
                } else {
                    color
                };
                self.label(
                    Rect::new(c.x + 8, c.y + 1, c.w - 16, c.h - 2),
                    UiSemibold,
                    17,
                    value,
                    fg,
                    true,
                );
            }
        }
    }

    fn popup(&mut self, dd: &DropdownPopupView, layout: &MenuLayout, frame: Frame) {
        let Some(r) = layout.dropdown_box else { return };
        let s = self.s;
        let p = &mut self.pic;
        draw::draw_drop_shadow(
            &mut p.texels,
            p.width,
            p.height,
            physical(r, s),
            5. * s,
            14. * s,
            px(4, s),
            0.7,
        );
        self.fill(r, 5., mix(SURFACE_HOVER, POPUP_BG, frame.popup));
        self.edge(r, mix(ACCENT_GOLD, ACCENT_GOLD_DARK, frame.popup));
        for &(idx, cell) in &layout.dropdown_items {
            let highlight = dd.highlighted_index == idx;
            let selected = dd.selected_index == idx;
            if highlight {
                self.fill(
                    cell,
                    3.,
                    mix(ACCENT_GOLD_DARK, POPUP_HOVER_BG, 0.6 + 0.4 * frame.choice),
                );
                let h = (cell.h as f32 * (0.3 + 0.7 * frame.choice * frame.popup)) as i32;
                self.fill(
                    Rect::new(cell.x, cell.y + (cell.h - h) / 2, 3, h),
                    0.,
                    ACCENT_GOLD,
                );
            }
            if selected {
                let (x, y) = self.centered_icon(Rect::new(cell.x, cell.y, 34, cell.h));
                let p = &mut self.pic;
                draw::draw_checkmark(&mut p.texels, p.width, p.height, x, y, 13. * s, ACCENT_GOLD);
            }
            let fg = if highlight || selected {
                ACCENT_GOLD_LIGHT
            } else {
                TEXT_PRIMARY
            };
            let dx = ((1. - frame.popup) * 6.).round() as i32;
            self.label(
                Rect::new(cell.x + 36 + dx, cell.y + 1, cell.w - 44 - dx, cell.h - 2),
                UiSemibold,
                17,
                &dd.items[idx],
                mix(TEXT_MUTED, fg, 0.45 + frame.popup * 0.55),
                false,
            );
        }
        if let Some(track) = layout.dropdown_scrollbar {
            let max = dd.items.len() - MAX_DROPDOWN_VISIBLE;
            let h = ((track.h as usize * MAX_DROPDOWN_VISIBLE / dd.items.len()) as i32).max(22);
            let y = track.y + ((track.h - h) as usize * dd.scroll_offset.min(max) / max) as i32;
            self.fill(track, 3., BORDER_SUBTLE);
            self.fill(Rect::new(track.x, y, track.w, h), 3., ACCENT_GOLD);
        }
    }
}

/// Fit information comes from the same wrapped lines the renderer uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FooterFit {
    pub description_lines: usize,
    pub description_fits: bool,
    pub effect_fits: bool,
    pub status_fits: bool,
    pub one_line: bool,
    pub hint_fits: bool,
}

impl FooterFit {
    pub fn whole(&self) -> bool {
        self.description_fits && self.effect_fits && self.status_fits && self.hint_fits
    }
}

struct Paragraph {
    lines: Vec<String>,
    runs: Vec<font::RasterRun>,
    role: FontRole,
    size: u32,
    ink: Ink,
    advance: i32,
}

impl Paragraph {
    fn new(text: &str, role: FontRole, size: u32, room: u32, ink: Ink) -> Self {
        let lines = font::wrap_text(role, size, text, room);
        Self::from_lines(lines, role, size, ink)
    }

    fn hints(text: &str, size: u32, room: u32) -> Self {
        // Catalogs separate complete shortcuts with three spaces. Break
        // between shortcuts and keep the two lines visually balanced.
        let groups: Vec<_> = text
            .split("   ")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let joined = groups.join(" · ");
        let width = |s: &str| font::measure_text(UiRegular, size, s).0;
        if width(&joined) > room {
            let best = (1..groups.len())
                .map(|i| {
                    let a = groups[..i].join(" · ");
                    let b = groups[i..].join(" · ");
                    (width(&a).max(width(&b)), a, b)
                })
                .min_by_key(|p| p.0);
            if let Some((max, a, b)) = best
                && max <= room
            {
                return Self::from_lines(vec![a, b], UiRegular, size, SECONDARY);
            }
        }
        Self::new(&joined, UiRegular, size, room, SECONDARY)
    }

    fn from_lines(lines: Vec<String>, role: FontRole, size: u32, ink: Ink) -> Self {
        let runs: Vec<font::RasterRun> = lines
            .iter()
            .map(|line| font::rasterize_text(role, size, line))
            .collect();
        let advance = runs
            .iter()
            .map(|run| run.height as i32 + 1)
            .max()
            .unwrap_or(0);
        Self {
            lines,
            runs,
            role,
            size,
            ink,
            advance,
        }
    }
    fn height(&self) -> i32 {
        self.advance * self.lines.len() as i32
    }
    fn paint(&self, pic: &mut Bitmap, area: Rect, mut y: i32) {
        let max_w = area.w as u32;
        for (line, cached_run) in self.lines.iter().zip(&self.runs) {
            if y + self.advance > area.bottom() {
                break;
            }
            if !line.is_empty() {
                if max_w > 0 && cached_run.width > max_w {
                    let truncated = font::ellipsize(self.role, self.size, line, max_w);
                    let run = font::rasterize_text(self.role, self.size, &truncated);
                    font::blit_alpha(
                        &mut pic.texels,
                        pic.width,
                        pic.height,
                        area.x,
                        y,
                        &run,
                        self.ink,
                    );
                } else {
                    font::blit_alpha(
                        &mut pic.texels,
                        pic.width,
                        pic.height,
                        area.x,
                        y,
                        cached_run,
                        self.ink,
                    );
                }
            }
            y += self.advance;
        }
    }
}

struct Footer {
    area: Rect,
    description: Paragraph,
    effect: Paragraph,
    status: Paragraph,
    hint: Paragraph,
    gap: i32,
    fit: FooterFit,
}

fn footer(v: &MenuView, layout: &MenuLayout, s: f32) -> Footer {
    let top = match layout.restart_banner_rect {
        Some(banner) => banner.bottom() + 8,
        None => layout.footer.y + 12,
    };
    let area = physical(
        Rect::new(24, top, LOGICAL_W - 48, layout.reset_btn.y - top - 10),
        s,
    );
    let room = area.w as u32;
    let gap = px(9, s);
    let status = v.footer_status.as_deref().unwrap_or_default();
    for size in (12..=17).rev() {
        let detail = px(size - 1, s).max(9) as u32;
        let desc = Paragraph::new(
            &v.footer_description,
            UiRegular,
            px(size, s).max(9) as u32,
            room,
            TEXT_PRIMARY,
        );
        let hint = Paragraph::hints(&v.footer_hint, px(size - 2, s).max(9) as u32, room);
        let effect_ink = if v.footer_effect_is_live {
            BADGE_LIVE_FG
        } else {
            ACCENT_GOLD
        };
        let status_ink = if v.footer_status_amber {
            BADGE_RESTART_FG
        } else {
            SECONDARY
        };
        let (first, second, fg1, fg2) = if v.footer_status_amber {
            (status, v.footer_effect.as_str(), status_ink, effect_ink)
        } else {
            (v.footer_effect.as_str(), status, effect_ink, status_ink)
        };
        let pair = format!("{first} · {second}");
        let together = !first.is_empty()
            && !second.is_empty()
            && font::measure_text(UiSemibold, detail, &pair).0 <= room;
        let a = Paragraph::new(
            if together { &pair } else { first },
            UiSemibold,
            detail,
            room,
            fg1,
        );
        let b = Paragraph::new(
            if together { "" } else { second },
            UiSemibold,
            detail,
            room,
            fg2,
        );
        let available = area.h - hint.height() - gap * 2;
        let end = desc.height() + a.height();
        let fit = FooterFit {
            description_lines: desc.lines.len(),
            description_fits: desc.height() <= available,
            effect_fits: end + if v.footer_status_amber { b.height() } else { 0 } <= available,
            status_fits: end + if v.footer_status_amber { 0 } else { b.height() } <= available,
            one_line: status.is_empty() || together,
            hint_fits: hint.height() <= area.h,
        };
        if fit.whole() || size == 12 {
            return Footer {
                area,
                description: desc,
                effect: a,
                status: b,
                hint,
                gap,
                fit,
            };
        }
    }
    unreachable!()
}

pub fn footer_fit(view: &MenuView, scale: f32) -> FooterFit {
    footer(view, &compute_layout(view), scale.clamp(0.1, 4.)).fit
}

impl Canvas {
    fn footer(&mut self, v: &MenuView, l: &MenuLayout) {
        self.fill(l.footer, 0., SURFACE_ELEVATED);
        self.fill(Rect::new(0, l.footer.y, LOGICAL_W, 1), 0., BORDER_SUBTLE);
        if let (Some(banner_r), Some(banner_text)) =
            (l.restart_banner_rect, v.restart_banner.as_deref())
        {
            self.fill(banner_r, 5., BANNER_BG);
            self.edge(banner_r, BANNER_BORDER);
            self.fill(
                Rect::new(banner_r.x + 1, banner_r.y + 3, 4, banner_r.h - 6),
                2.,
                BADGE_RESTART_FG,
            );
            self.text(
                Rect::new(
                    banner_r.x + 12,
                    banner_r.y + 1,
                    banner_r.w - 18,
                    banner_r.h - 2,
                ),
                UiSemibold,
                14,
                banner_text,
                BADGE_RESTART_FG,
                false,
            );
        }
        let f = footer(v, l, self.s);
        let mut a = f.area;
        let hint_y = a.bottom() - f.hint.height();
        f.hint.paint(&mut self.pic, a, hint_y);
        a.h -= f.hint.height() + f.gap;
        f.description.paint(&mut self.pic, a, a.y);
        let y = a.y + f.description.height() + f.gap;
        f.effect.paint(&mut self.pic, a, y);
        f.status.paint(&mut self.pic, a, y + f.effect.height());

        #[derive(Clone, Copy)]
        enum BtnTone {
            Normal,
            QueuedGold,
            Danger,
        }

        for (r, label, hover, tone) in [
            (
                l.reset_btn,
                &v.reset_label,
                v.reset_hovered,
                BtnTone::Normal,
            ),
            (
                l.export_btn,
                &v.export_label,
                v.export_hovered,
                BtnTone::Normal,
            ),
            (
                l.footer_close_btn,
                &v.close_label,
                v.footer_close_hovered,
                BtnTone::Normal,
            ),
            (
                l.restart_btn,
                &v.restart_label,
                v.restart_hovered,
                if v.restart_needed {
                    BtnTone::QueuedGold
                } else {
                    BtnTone::Normal
                },
            ),
            (l.exit_btn, &v.exit_label, v.exit_hovered, BtnTone::Danger),
        ] {
            let (bg, border, fg) = match tone {
                BtnTone::QueuedGold => (
                    if hover {
                        ACCENT_GOLD_LIGHT
                    } else {
                        ACCENT_GOLD
                    },
                    ACCENT_GOLD,
                    CARD_BG,
                ),
                BtnTone::Danger => (
                    if hover { DANGER_HOVER_BG } else { DANGER_BG },
                    if hover { DANGER_FG } else { DANGER_BORDER },
                    if hover { TEXT_PRIMARY } else { DANGER_FG },
                ),
                BtnTone::Normal => (
                    if hover { SURFACE_HOVER } else { CARD_BG },
                    if hover { ACCENT_GOLD } else { BORDER_SUBTLE },
                    if hover {
                        ACCENT_GOLD_LIGHT
                    } else {
                        TEXT_PRIMARY
                    },
                ),
            };
            self.fill(r, 5., bg);
            self.edge(r, border);
            self.label(
                Rect::new(r.x + 6, r.y + 1, r.w - 12, r.h - 2),
                UiSemibold,
                15,
                label,
                fg,
                true,
            );
        }
    }
}

pub(crate) fn raster_menu(view: &MenuView, scale: f32) -> Bitmap {
    render(view, scale, Frame::STILL)
}

pub(super) fn render(view: &MenuView, scale: f32, frame: Frame) -> Bitmap {
    let mut texels = Vec::new();
    let (width, height) = render_into(view, scale, frame, &mut texels);
    Bitmap {
        width,
        height,
        texels,
    }
}

pub(in super::super) fn render_into(
    view: &MenuView,
    scale: f32,
    frame: Frame,
    texels: &mut Vec<[u8; 3]>,
) -> (u32, u32) {
    let s = scale.clamp(0.1, 4.);
    let width = px(LOGICAL_W, s) as u32;
    let height = px(LOGICAL_H, s) as u32;
    let count = (width * height) as usize;
    texels.clear();
    texels.resize(count, CARD_BG);
    let pic = Bitmap {
        width,
        height,
        texels: std::mem::take(texels),
    };
    let mut canvas = Canvas { pic, s };
    let l = compute_layout(view);
    canvas.header(view, &l);
    canvas.tabs(view, &l, frame);
    for (i, row) in view.rows.iter().take(VISIBLE_ROWS).enumerate() {
        canvas.row(i, row, &l, frame);
    }
    if let (Some(track), Some(thumb)) = (l.scrollbar_track, l.scrollbar_thumb) {
        canvas.fill(
            Rect::new(track.x + 3, track.y, 2, track.h),
            1.,
            BORDER_SUBTLE,
        );
        canvas.fill(
            Rect::new(thumb.x + 2, thumb.y, 4, thumb.h),
            2.,
            ACCENT_GOLD_DARK,
        );
    }
    canvas.footer(view, &l);
    if let Some(dd) = &view.dropdown {
        canvas.popup(dd, &l, frame);
    }
    canvas.fill(Rect::new(LOGICAL_W - 1, 0, 1, LOGICAL_H), 0., BORDER_SUBTLE);
    *texels = canvas.pic.texels;
    (width, height)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_uses_the_launcher_crest_upright_with_its_translucent_gold_rim() {
        let menu = raster_menu(&MenuView::default(), 1.);
        let at = |x: usize, y: usize| menu.texels[(18 + y) * menu.width as usize + 17 + x];
        // Asymmetric landmarks in the launcher's 48 px frame catch row and channel swaps.
        assert_eq!(at(14, 34), [212, 165, 109]);
        assert_eq!(at(34, 14), [109, 100, 94]);
        assert_eq!(at(24, 0), mix(SURFACE_ELEVATED, [197, 139, 69], 22. / 255.));
        assert_eq!(at(0, 0), SURFACE_ELEVATED);
        assert_eq!(at(47, 47), SURFACE_ELEVATED);
    }

    #[test]
    fn native_and_fractional_crests_preserve_alpha_and_bounds() {
        for size in [32, 40, 42, 48, 53, 60, 64, 71, 96, 107] {
            let mut rim = false;
            let mut gold = 0;
            crest::draw(LAUNCHER_ICON, 17, 18, size, |x, y, [r, g, b], alpha| {
                assert!((17..17 + size).contains(&x) && (18..18 + size).contains(&y));
                assert!((0.0..=1.0).contains(&alpha));
                rim |= alpha > 0. && alpha < 1.;
                if r > 160 && r > g && g > b && alpha > 0.95 {
                    gold += 1;
                }
            });
            assert!(rim && gold > size, "missing gold or alpha at {size}px");
        }
        crest::draw(&LAUNCHER_ICON[..100], 0, 0, 48, |_, _, _, _| {
            panic!("truncated directory")
        });
    }

    #[test]
    fn cached_crest_matches_uncached_resample_bit_exact_for_exact_and_fractional_sizes() {
        for size in [32, 40, 42, 48, 53, 60, 64, 71, 96, 107] {
            let mut expected = Vec::new();
            crest::draw_uncached(LAUNCHER_ICON, 17, 18, size, |x, y, rgb, alpha| {
                expected.push((x, y, rgb, alpha.to_bits()));
            });
            assert!(!expected.is_empty(), "empty crest at {size}px");

            // Cold draw populates cache; warm draw reads cached pre-resampled texels.
            for pass in 0..2 {
                let mut got = Vec::new();
                crest::draw(LAUNCHER_ICON, 17, 18, size, |x, y, rgb, alpha| {
                    got.push((x, y, rgb, alpha.to_bits()));
                });
                assert_eq!(got, expected, "crest mismatch at {size}px pass={pass}");
            }
        }
    }
}
