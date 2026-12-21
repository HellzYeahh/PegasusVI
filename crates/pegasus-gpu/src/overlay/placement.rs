//! Pixel placement shared by the copy path, the blend viewport and input.
use super::{AnchorSlot, Rect};

#[derive(Clone, Copy, Debug)]
pub(super) enum Content {
    Card,
    Menu,
    Bitmap(u32, i32, i32),
}

impl Content {
    pub(super) fn panel(self) -> bool {
        matches!(self, Self::Menu | Self::Bitmap(4, ..))
    }

    pub(super) fn destination(
        self,
        anchor: AnchorSlot,
        output: [u32; 2],
        size: [u32; 2],
        margin: u32,
    ) -> Option<Rect> {
        let [w, h] = size;
        if w == 0 || h == 0 {
            return None;
        }
        let dx = i32::try_from(output[0].checked_sub(w)?).ok()?;
        let dy = i32::try_from(output[1].checked_sub(h)?).ok()?;
        let pad = margin as i32;
        if dx < pad || dy < pad {
            return None;
        }
        let (x, y) = match (anchor, self) {
            (AnchorSlot::Center, Self::Menu) => (0, dy / 2),
            (AnchorSlot::Center, _) => (dx / 2, dy / 2),
            (AnchorSlot::TopLeft, _) => (pad, pad),
            (AnchorSlot::TopCenter, _) => (dx / 2, pad),
            (AnchorSlot::BottomCenter, _) => (dx / 2, (dy - pad.max(20)).max(0)),
            (AnchorSlot::CustomMod, Self::Bitmap(mode, x, y)) => match mode {
                1 | 3 | 4 => (x, y),
                2 => (dx - x.max(0), y),
                _ => ((dx / 2).saturating_add(x), (dy / 2).saturating_add(y)),
            },
            (AnchorSlot::CustomMod, _) => return None,
        };
        Some(Rect::new(
            x.clamp(0, dx),
            y.clamp(0, dy),
            w as i32,
            h as i32,
        ))
    }
}

/// The host routes mouse input to F1 first. Never let a simultaneous F5
/// submission cover it, even for one poll. Generic bitmap modes are unaffected.
pub(super) fn yields_to_menu(content: Content, menu: Option<Rect>) -> bool {
    menu.is_some() && matches!(content, Content::Bitmap(4, ..))
}

/// Budget the larger free strip for the HUD raster worker. A nonzero F5
/// offset can leave more space on the left than on the right.
pub(super) fn hud_width(width: u32, menu: Option<Rect>) -> u32 {
    menu.map_or(width, |r| {
        (r.x as u32).max(width.saturating_sub(r.right() as u32))
    })
}

pub(super) fn card_scale(requested: f32, output: [u32; 2], logical: (i32, i32)) -> f32 {
    let margin = (super::uploader::CORNER_MARGIN * requested).ceil() as u32;
    let space = output.map(|n| n.saturating_sub(margin.max(32)) as f32);
    requested
        .min(space[0] / logical.0.max(1) as f32)
        .min(space[1] / logical.1.max(1) as f32)
        .clamp(0.65, 2.25)
}

/// Keep the usual corner whenever possible. Try a normal gutter first, then
/// allow a tight fit. Use only panels actually recorded on this output.
pub(super) fn clear_panels(hud: Rect, output: [u32; 2], panels: [Option<Rect>; 2]) -> Option<Rect> {
    let fits = |r: Rect| {
        r.right() <= output[0] as i32
            && r.bottom() <= output[1] as i32
            && panels.iter().flatten().all(|p| {
                r.x >= p.right() || r.y >= p.bottom() || r.right() <= p.x || r.bottom() <= p.y
            })
    };
    if fits(hud) {
        return Some(hud);
    }
    for gap in [hud.x, 0] {
        let mut xs = [gap; 3];
        let mut ys = [gap; 3];
        for (i, p) in panels.iter().flatten().enumerate() {
            xs[i + 1] = p.right() + gap;
            ys[i + 1] = p.bottom() + gap;
        }
        for y in ys {
            for x in xs {
                let candidate = Rect { x, y, ..hud };
                if fits(candidate) {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay::{menu_scale, menu_ui};

    #[test]
    fn scaled_menu_and_hud_fit_without_overlap() {
        for output @ [w, h] in [
            [1280, 720],
            [1920, 1080],
            [2560, 1440],
            [3440, 1440],
            [3840, 2160],
            [5120, 1440],
        ] {
            let s = menu_scale(w, h);
            let size =
                [menu_ui::LOGICAL_W, menu_ui::LOGICAL_H].map(|v| (v as f32 * s).round() as u32);
            let rect = Content::Menu
                .destination(AnchorSlot::Center, output, size, 0)
                .unwrap();
            assert_eq!((rect.x, rect.y, rect.bottom()), (0, 0, h as i32));
            let hud = Rect::new(16, 16, (400.0 * s) as i32, (540.0 * s) as i32);
            let moved = clear_panels(hud, output, [Some(rect), None]).unwrap();
            assert_eq!((moved.x, moved.y), (rect.right() + hud.x, hud.y));
            assert!(moved.right() <= w as i32 && moved.bottom() <= h as i32);
            assert_eq!(clear_panels(hud, output, [None, Some(rect)]), Some(moved));
            assert_eq!(clear_panels(hud, output, [None, None]), Some(hud));
        }
    }

    #[test]
    fn opt_in_offsets_clamping_and_legacy_anchors() {
        let origin = |c: Content, slot| {
            let r = c.destination(slot, [1920, 1080], [500, 980], 0).unwrap();
            (r.x, r.y)
        };
        assert_eq!(origin(Content::Menu, AnchorSlot::Center), (0, 50));
        assert_eq!(origin(Content::Card, AnchorSlot::Center), (710, 50));
        assert!(!Content::Card.panel());
        let custom = |m, x, y| origin(Content::Bitmap(m, x, y), AnchorSlot::CustomMod);
        for (mode, expected) in [
            (0, (724, 58)),
            (1, (14, 8)),
            (2, (1406, 8)),
            (3, (14, 8)),
            (4, (14, 8)),
            (42, (724, 58)),
        ] {
            assert_eq!(custom(mode, 14, 8), expected);
            assert_eq!(Content::Bitmap(mode, 14, 8).panel(), mode == 4);
        }
        assert_eq!(custom(4, -20, i32::MAX), (0, 100));
        assert_eq!(custom(0, i32::MAX, i32::MIN), (1420, 0));
        assert!(
            Content::Menu
                .destination(AnchorSlot::Center, [500, 720], [501, 720], 0)
                .is_none()
        );
    }

    #[test]
    fn both_panels_tight_fit_and_no_room() {
        let hud = Rect::new(16, 16, 400, 300);
        let panels = [
            Some(Rect::new(0, 0, 500, 720)),
            Some(Rect::new(460, 0, 420, 720)),
        ];
        assert_eq!(
            clear_panels(hud, [1280, 720], panels),
            Some(Rect::new(880, 0, 400, 300))
        );
        assert_eq!(clear_panels(hud, [1279, 720], panels), None);
        let short = Some(Rect::new(0, 0, 520, 350));
        assert_eq!(clear_panels(hud, [720, 720], [None, short]).unwrap().y, 366);
    }

    #[test]
    fn f1_takes_focus_only_over_mode_four() {
        let menu = Some(Rect::new(0, 0, 528, 1080));
        assert!(yields_to_menu(Content::Bitmap(4, 0, 0), menu));
        assert!(!yields_to_menu(Content::Bitmap(3, 0, 0), menu));
        assert!(!yields_to_menu(Content::Bitmap(4, 0, 0), None));
    }

    #[test]
    fn high_dpi_extended_and_simple_fg_stay_visible() {
        for (output, panel, logical) in [
            ([3840, 2160], Rect::new(0, 0, 1056, 2160), (374, 954)),
            ([1920, 1080], Rect::new(0, 0, 528, 1080), (792, 42)),
            ([1280, 720], Rect::new(0, 0, 352, 720), (792, 42)),
            ([1280, 720], Rect::new(0, 0, 433, 720), (792, 42)),
            ([1280, 720], Rect::new(847, 0, 433, 720), (792, 42)),
        ] {
            let budget = hud_width(output[0], Some(panel));
            let s = card_scale(2.25, [budget, output[1]], logical);
            let pad = (super::super::uploader::CORNER_MARGIN * s).round() as u32;
            let size = [logical.0, logical.1].map(|n| (n as f32 * s).round() as u32);
            let hud = Content::Card
                .destination(AnchorSlot::TopLeft, output, size, pad)
                .unwrap();
            let moved = clear_panels(hud, output, [Some(panel), None]).unwrap();
            println!("{output:?} {logical:?} @ {s:.3} {moved:?}");
            assert!(moved.x >= panel.right() || moved.right() <= panel.x);
            assert_eq!(moved.y, pad as i32);
            assert!(moved.bottom() <= output[1] as i32);
        }
    }
}
