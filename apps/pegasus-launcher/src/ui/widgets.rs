//! Reusable Obsidian & Gold Direct2D + DirectWrite resources, vector icons, and widgets.

use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D1_COLOR_F, D2D1_FIGURE_BEGIN_FILLED, D2D1_FIGURE_BEGIN_HOLLOW,
    D2D1_FIGURE_END_CLOSED, D2D1_FIGURE_END_OPEN, D2D1_GRADIENT_STOP,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_BITMAP_INTERPOLATION_MODE_LINEAR, D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_ELLIPSE,
    D2D1_EXTEND_MODE_CLAMP, D2D1_GAMMA_2_2, D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES,
    D2D1_ROUNDED_RECT, ID2D1Bitmap, ID2D1Factory, ID2D1RenderTarget, ID2D1SolidColorBrush,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_ITALIC,
    DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_BOLD, DWRITE_FONT_WEIGHT_REGULAR,
    DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_MEASURING_MODE_NATURAL, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_PARAGRAPH_ALIGNMENT_NEAR, DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_LEADING,
    DWRITE_TEXT_ALIGNMENT_TRAILING, DWRITE_TEXT_METRICS, DWRITE_TRIMMING,
    DWRITE_TRIMMING_GRANULARITY_CHARACTER, DWRITE_WORD_WRAPPING_NO_WRAP, DWRITE_WORD_WRAPPING_WRAP,
    DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat,
};
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_WICPixelFormat32bppPBGRA, IWICImagingFactory,
    WICBitmapDitherTypeNone, WICBitmapPaletteTypeCustom, WICDecodeMetadataCacheOnLoad,
};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows_core::{PCWSTR, w};
use windows_numerics::Vector2;

use super::motion::{Feedback, Motion};
use crate::theme;
use crate::ui::{ActionId, HitBox, LauncherState, Tab};

/// Embedded PegasusVI circular gold-bordered mosaic crest PNG.
pub const LOGO_PNG_BYTES: &[u8] = include_bytes!("../../../../assets/pegasus-logo.png");

pub struct TextStyles {
    pub brand: IDWriteTextFormat,
    pub brand_width: f32,
    pub tab_widths: [f32; Tab::ALL.len()],
    title: IDWriteTextFormat,
    numeral: IDWriteTextFormat,
    auto_width: f32,
    pub page_title: IDWriteTextFormat,
    pub sheet_title: IDWriteTextFormat,
    pub section_hdr: IDWriteTextFormat,
    pub card_title: IDWriteTextFormat,
    pub body_wrap: IDWriteTextFormat,
    pub body_semi: IDWriteTextFormat,
    pub body_center: IDWriteTextFormat,
    pub body_right: IDWriteTextFormat,
    pub caption: IDWriteTextFormat,
    pub caption_wrap: IDWriteTextFormat,
    pub caption_center: IDWriteTextFormat,
    pub badge_center: IDWriteTextFormat,
    pub cta_center: IDWriteTextFormat,
    pub mono_wrap: IDWriteTextFormat,
    pub mono_line: IDWriteTextFormat,
}

impl TextStyles {
    pub fn new(dwrite: &IDWriteFactory) -> Result<Self> {
        let format = |family: PCWSTR,
                      style,
                      weight,
                      size: f32,
                      align,
                      valign,
                      wrap: bool|
         -> Result<IDWriteTextFormat> {
            // SAFETY: Valid DirectWrite factory and font family wide string.
            unsafe {
                let fmt = dwrite.CreateTextFormat(
                    family,
                    None,
                    weight,
                    style,
                    DWRITE_FONT_STRETCH_NORMAL,
                    size,
                    w!("en-US"),
                )?;
                fmt.SetTextAlignment(align)?;
                fmt.SetParagraphAlignment(valign)?;
                fmt.SetWordWrapping(if wrap {
                    DWRITE_WORD_WRAPPING_WRAP
                } else {
                    DWRITE_WORD_WRAPPING_NO_WRAP
                })?;
                if !wrap {
                    let trim = DWRITE_TRIMMING {
                        granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
                        delimiter: 0,
                        delimiterCount: 0,
                    };
                    let ellipsis = dwrite.CreateEllipsisTrimmingSign(&fmt)?;
                    fmt.SetTrimming(&trim, &ellipsis)?;
                }
                Ok(fmt)
            }
        };

        let make = |family, weight, size, align, valign, wrap| {
            format(
                family,
                DWRITE_FONT_STYLE_NORMAL,
                weight,
                size,
                align,
                valign,
                wrap,
            )
        };
        let measure = |text: &str, font: &IDWriteTextFormat| -> Result<f32> {
            // SAFETY: The layout copies the UTF-16 input. Measure once per style set.
            unsafe {
                let layout = dwrite.CreateTextLayout(
                    &text.encode_utf16().collect::<Vec<_>>(),
                    font,
                    512.0,
                    96.0,
                )?;
                let mut metrics = DWRITE_TEXT_METRICS::default();
                layout.GetMetrics(&mut metrics)?;
                Ok(metrics.width)
            }
        };
        let brand = make(
            w!("Bahnschrift"),
            DWRITE_FONT_WEIGHT_BOLD,
            19.0,
            DWRITE_TEXT_ALIGNMENT_LEADING,
            DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
            false,
        )?;
        let serif = |style| {
            format(
                w!("Georgia"),
                style,
                DWRITE_FONT_WEIGHT_REGULAR,
                52.0,
                DWRITE_TEXT_ALIGNMENT_LEADING,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )
        };
        let title = serif(DWRITE_FONT_STYLE_NORMAL)?;
        let body_semi = make(
            w!("Segoe UI"),
            DWRITE_FONT_WEIGHT_SEMI_BOLD,
            13.0,
            DWRITE_TEXT_ALIGNMENT_LEADING,
            DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
            false,
        )?;
        let mut tab_widths = [0.0; Tab::ALL.len()];
        for tab in Tab::ALL {
            tab_widths[tab.index()] = measure(tab.nav_label(), &body_semi)?;
        }

        Ok(Self {
            brand_width: measure("Pegasus", &brand)?,
            brand,
            tab_widths,
            auto_width: measure("Auto", &title)?,
            title,
            numeral: serif(DWRITE_FONT_STYLE_ITALIC)?,
            body_semi,
            sheet_title: make(
                w!("Bahnschrift"),
                DWRITE_FONT_WEIGHT_BOLD,
                26.0,
                DWRITE_TEXT_ALIGNMENT_LEADING,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
            page_title: make(
                w!("Bahnschrift"),
                DWRITE_FONT_WEIGHT_SEMI_BOLD,
                22.0,
                DWRITE_TEXT_ALIGNMENT_LEADING,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
            section_hdr: make(
                w!("Segoe UI"),
                DWRITE_FONT_WEIGHT_BOLD,
                12.0,
                DWRITE_TEXT_ALIGNMENT_LEADING,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
            card_title: make(
                w!("Segoe UI"),
                DWRITE_FONT_WEIGHT_SEMI_BOLD,
                15.0,
                DWRITE_TEXT_ALIGNMENT_LEADING,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
            body_wrap: make(
                w!("Segoe UI"),
                DWRITE_FONT_WEIGHT_REGULAR,
                13.0,
                DWRITE_TEXT_ALIGNMENT_LEADING,
                DWRITE_PARAGRAPH_ALIGNMENT_NEAR,
                true,
            )?,
            body_center: make(
                w!("Segoe UI"),
                DWRITE_FONT_WEIGHT_SEMI_BOLD,
                12.5,
                DWRITE_TEXT_ALIGNMENT_CENTER,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
            body_right: make(
                w!("Segoe UI"),
                DWRITE_FONT_WEIGHT_SEMI_BOLD,
                12.5,
                DWRITE_TEXT_ALIGNMENT_TRAILING,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
            caption: make(
                w!("Segoe UI"),
                DWRITE_FONT_WEIGHT_REGULAR,
                12.0,
                DWRITE_TEXT_ALIGNMENT_LEADING,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
            caption_wrap: make(
                w!("Segoe UI"),
                DWRITE_FONT_WEIGHT_REGULAR,
                11.5,
                DWRITE_TEXT_ALIGNMENT_LEADING,
                DWRITE_PARAGRAPH_ALIGNMENT_NEAR,
                true,
            )?,
            caption_center: make(
                w!("Segoe UI"),
                DWRITE_FONT_WEIGHT_SEMI_BOLD,
                12.0,
                DWRITE_TEXT_ALIGNMENT_CENTER,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
            badge_center: make(
                w!("Segoe UI"),
                DWRITE_FONT_WEIGHT_BOLD,
                10.5,
                DWRITE_TEXT_ALIGNMENT_CENTER,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
            cta_center: make(
                w!("Bahnschrift"),
                DWRITE_FONT_WEIGHT_BOLD,
                15.5,
                DWRITE_TEXT_ALIGNMENT_CENTER,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
            mono_wrap: make(
                w!("Consolas"),
                DWRITE_FONT_WEIGHT_REGULAR,
                11.5,
                DWRITE_TEXT_ALIGNMENT_LEADING,
                DWRITE_PARAGRAPH_ALIGNMENT_NEAR,
                true,
            )?,
            mono_line: make(
                w!("Consolas"),
                DWRITE_FONT_WEIGHT_REGULAR,
                11.5,
                DWRITE_TEXT_ALIGNMENT_LEADING,
                DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
                false,
            )?,
        })
    }
}

pub fn create_dwrite_factory() -> Result<IDWriteFactory> {
    // SAFETY: Standard DirectWrite factory creation.
    unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).context("DWriteCreateFactory") }
}

/// Decodes the embedded PegasusVI PNG logo into a Direct2D `ID2D1Bitmap` via WIC.
pub fn load_embedded_logo_bitmap(rt: &ID2D1RenderTarget) -> Option<ID2D1Bitmap> {
    // SAFETY: COM & WIC decoding of static compile-time PNG bytes.
    unsafe {
        let wic: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).ok()?;
        let stream = wic.CreateStream().ok()?;
        stream.InitializeFromMemory(LOGO_PNG_BYTES).ok()?;
        let decoder = wic
            .CreateDecoderFromStream(&stream, std::ptr::null(), WICDecodeMetadataCacheOnLoad)
            .ok()?;
        let frame = decoder.GetFrame(0).ok()?;
        let converter = wic.CreateFormatConverter().ok()?;
        converter
            .Initialize(
                &frame,
                &GUID_WICPixelFormat32bppPBGRA,
                WICBitmapDitherTypeNone,
                None,
                0.0,
                WICBitmapPaletteTypeCustom,
            )
            .ok()?;
        rt.CreateBitmapFromWicBitmap(&converter, None).ok()
    }
}

pub struct DrawCtx<'a> {
    pub factory: &'a ID2D1Factory,
    pub rt: &'a ID2D1RenderTarget,
    pub text: &'a TextStyles,
    pub brush: &'a ID2D1SolidColorBrush,
    pub logo: Option<&'a ID2D1Bitmap>,
    pub(super) motion: &'a mut Motion,
    pub hits: &'a mut Vec<HitBox>,
    pub(super) popup: Option<super::render::Popup>,
    pub state: &'a LauncherState,
}

pub fn rect(left: f32, top: f32, right: f32, bottom: f32) -> D2D_RECT_F {
    D2D_RECT_F {
        left,
        top,
        right,
        bottom,
    }
}

pub fn rect_wh(x: f32, y: f32, w: f32, h: f32) -> D2D_RECT_F {
    D2D_RECT_F {
        left: x,
        top: y,
        right: x + w,
        bottom: y + h,
    }
}

pub fn pt(x: f32, y: f32) -> Vector2 {
    Vector2 { X: x, Y: y }
}

pub(super) fn mix(a: D2D1_COLOR_F, b: D2D1_COLOR_F, t: f32) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: a.r + (b.r - a.r) * t,
        g: a.g + (b.g - a.g) * t,
        b: a.b + (b.b - a.b) * t,
        a: a.a + (b.a - a.a) * t,
    }
}

impl<'a> DrawCtx<'a> {
    pub(super) fn control(
        &mut self,
        r: D2D_RECT_F,
        action: ActionId,
        enabled: bool,
        selected: bool,
    ) -> (bool, Feedback) {
        let enabled = enabled && self.state.display_allows(&action);
        let feedback = self
            .motion
            .feedback(self.hits.len(), &action, enabled, selected);
        self.hits.push(HitBox {
            rect: r,
            action,
            enabled,
        });
        (enabled, feedback)
    }

    pub(super) fn fade_in(&self, area: D2D_RECT_F) {
        let mut shade = theme::BG_OBSIDIAN;
        shade.a = self.motion.remaining() * 0.07;
        if shade.a > 0.0 {
            self.fill_rect(area, shade);
        }
    }

    pub fn set_color(&self, color: D2D1_COLOR_F) {
        // SAFETY: Valid solid brush on active render target.
        unsafe { self.brush.SetColor(&color) };
    }

    pub fn fill_rect(&self, r: D2D_RECT_F, color: D2D1_COLOR_F) {
        self.set_color(color);
        // SAFETY: Active D2D render target.
        unsafe { self.rt.FillRectangle(&r, self.brush) };
    }

    pub fn fill_rounded(&self, r: D2D_RECT_F, radius: f32, color: D2D1_COLOR_F) {
        self.set_color(color);
        let rr = D2D1_ROUNDED_RECT {
            rect: r,
            radiusX: radius,
            radiusY: radius,
        };
        // SAFETY: Active D2D render target.
        unsafe { self.rt.FillRoundedRectangle(&rr, self.brush) };
    }

    pub fn stroke_rounded(&self, r: D2D_RECT_F, radius: f32, color: D2D1_COLOR_F, width: f32) {
        self.set_color(color);
        let rr = D2D1_ROUNDED_RECT {
            rect: r,
            radiusX: radius,
            radiusY: radius,
        };
        // SAFETY: Active D2D render target.
        unsafe { self.rt.DrawRoundedRectangle(&rr, self.brush, width, None) };
    }

    pub fn line(&self, x0: f32, y0: f32, x1: f32, y1: f32, color: D2D1_COLOR_F, width: f32) {
        self.set_color(color);
        // SAFETY: Active D2D render target.
        unsafe {
            self.rt
                .DrawLine(pt(x0, y0), pt(x1, y1), self.brush, width, None)
        };
    }

    pub fn fill_circle(&self, cx: f32, cy: f32, radius: f32, color: D2D1_COLOR_F) {
        self.set_color(color);
        let e = D2D1_ELLIPSE {
            point: pt(cx, cy),
            radiusX: radius,
            radiusY: radius,
        };
        // SAFETY: Active D2D render target.
        unsafe { self.rt.FillEllipse(&e, self.brush) };
    }

    pub fn stroke_circle(&self, cx: f32, cy: f32, radius: f32, color: D2D1_COLOR_F, width: f32) {
        self.set_color(color);
        let e = D2D1_ELLIPSE {
            point: pt(cx, cy),
            radiusX: radius,
            radiusY: radius,
        };
        // SAFETY: Active D2D render target.
        unsafe { self.rt.DrawEllipse(&e, self.brush, width, None) };
    }

    pub fn draw_text(
        &self,
        text: &str,
        r: D2D_RECT_F,
        fmt: &IDWriteTextFormat,
        color: D2D1_COLOR_F,
    ) {
        if text.is_empty() {
            return;
        }
        // Most labels fit on the stack. UTF-8 byte length bounds UTF-16 unit count.
        let mut buffer = [0u16; 192];
        let long;
        let wide = if text.len() <= buffer.len() {
            let mut len = 0;
            for unit in text.encode_utf16() {
                buffer[len] = unit;
                len += 1;
            }
            &buffer[..len]
        } else {
            long = text.encode_utf16().collect::<Vec<_>>();
            long.as_slice()
        };
        self.set_color(color);
        // SAFETY: `wide` slice and COM pointers are valid during `DrawText`.
        unsafe {
            self.rt.DrawText(
                wide,
                fmt,
                &r,
                self.brush,
                D2D1_DRAW_TEXT_OPTIONS_CLIP,
                DWRITE_MEASURING_MODE_NATURAL,
            );
        }
    }

    pub fn draw_game_title(&self, x: f32, y: f32, scale: f32) {
        use windows_numerics::Matrix3x2;
        let transform = Matrix3x2 {
            M11: scale,
            M22: scale,
            M31: x,
            M32: y,
            ..Default::default()
        };
        let mut saved = Matrix3x2::default();
        // SAFETY: Scale just the wordmark, restoring the target before any controls.
        unsafe {
            self.rt.GetTransform(&mut saved);
            self.rt.SetTransform(&transform);
        }
        self.draw_text(
            "Grand Theft",
            rect_wh(0.0, -7.0, 350.0, 68.0),
            &self.text.title,
            theme::TEXT_PRIMARY,
        );
        self.draw_text(
            "Auto",
            rect_wh(0.0, 48.0, 180.0, 68.0),
            &self.text.title,
            theme::TEXT_PRIMARY,
        );
        self.draw_text(
            "VI",
            rect_wh(self.text.auto_width + 11.0, 48.0, 110.0, 68.0),
            &self.text.numeral,
            theme::GOLD_BRIGHT,
        );
        unsafe { self.rt.SetTransform(&saved) };
    }

    pub fn fill_linear_gradient_rounded(
        &self,
        r: D2D_RECT_F,
        radius: f32,
        c0: D2D1_COLOR_F,
        c1: D2D1_COLOR_F,
        vertical: bool,
    ) {
        let stops = [
            D2D1_GRADIENT_STOP {
                position: 0.0,
                color: c0,
            },
            D2D1_GRADIENT_STOP {
                position: 1.0,
                color: c1,
            },
        ];
        let end = if vertical {
            pt(r.left, r.bottom)
        } else {
            pt(r.right, r.top)
        };
        self.rounded_gradient(r, radius, &stops, pt(r.left, r.top), end, c0);
    }

    fn button_shine(&mut self, r: D2D_RECT_F, strength: f32) {
        let Some(t) = self.motion.shine(self.hits.len() - 1) else {
            return;
        };
        let half = ((r.right - r.left) * 0.14).clamp(15.0, 34.0);
        let y = (r.top + r.bottom) * 0.5;
        let x = (r.left - 2.0 * half) + t * (r.right - r.left + 4.0 * half);
        let stops = [
            (0.0, 0.0),
            (0.32, 0.18),
            (0.5, 1.0),
            (0.68, 0.18),
            (1.0, 0.0),
        ]
        .map(|(position, alpha)| D2D1_GRADIENT_STOP {
            position,
            color: D2D1_COLOR_F {
                r: 1.0,
                g: 0.97,
                b: 0.82,
                a: strength * alpha,
            },
        });
        // The angled brush fades to transparent at both ends. The inset rounded
        // geometry is the clip, so neither outline nor label can be washed out.
        self.rounded_gradient(
            rect(r.left + 1.0, r.top + 1.0, r.right - 1.0, r.bottom - 1.0),
            theme::BUTTON_RADIUS - 1.0,
            &stops,
            pt(x - half, y - half * 0.4),
            pt(x + half, y + half * 0.4),
            stops[0].color,
        );
    }

    fn rounded_gradient(
        &self,
        r: D2D_RECT_F,
        radius: f32,
        stops: &[D2D1_GRADIENT_STOP],
        start: Vector2,
        end: Vector2,
        fallback: D2D1_COLOR_F,
    ) {
        let props = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES {
            startPoint: start,
            endPoint: end,
        };
        // SAFETY: Standard D2D gradient brush scoped to this draw call.
        unsafe {
            if let Ok(coll) =
                self.rt
                    .CreateGradientStopCollection(stops, D2D1_GAMMA_2_2, D2D1_EXTEND_MODE_CLAMP)
                && let Ok(grad) = self.rt.CreateLinearGradientBrush(&props, None, &coll)
            {
                let rr = D2D1_ROUNDED_RECT {
                    rect: r,
                    radiusX: radius,
                    radiusY: radius,
                };
                self.rt.FillRoundedRectangle(&rr, &grad);
                return;
            }
        }
        self.fill_rounded(r, radius, fallback);
    }

    /// Draws the embedded circular Pegasus crest bitmap with a Forge Gold ring.
    pub fn draw_logo(&self, x: f32, y: f32, size: f32) {
        let dest = rect_wh(x, y, size, size);
        let cx = x + size * 0.5;
        let cy = y + size * 0.5;
        self.fill_circle(cx, cy, size * 0.5 + 1.0, theme::BG_OBSIDIAN);
        if let Some(bmp) = self.logo {
            // SAFETY: Valid bitmap created on this render target.
            unsafe {
                self.rt.DrawBitmap(
                    bmp,
                    Some(&dest),
                    1.0,
                    D2D1_BITMAP_INTERPOLATION_MODE_LINEAR,
                    None,
                );
            }
        } else {
            self.fill_circle(cx, cy, size * 0.48, theme::GOLD_WASH);
            self.draw_text("P6", dest, &self.text.brand, theme::GOLD_BRIGHT);
        }
        self.stroke_circle(cx, cy, size * 0.5 + 0.5, theme::GOLD, 1.5);
    }

    /// Elevated Obsidian card with subtle border and optional thin Forge Gold accent strip.
    pub fn draw_card(&self, r: D2D_RECT_F, gold_accent: bool) {
        self.fill_rounded(r, theme::CARD_RADIUS, theme::CARD_BG);
        self.stroke_rounded(r, theme::CARD_RADIUS, theme::BORDER_SUBTLE, 1.0);
        if gold_accent {
            self.fill_linear_gradient_rounded(
                rect_wh(r.left + 20.0, r.top, 72.0, 2.0),
                1.0,
                theme::GOLD,
                theme::GOLD_BRIGHT,
                false,
            );
        }
    }

    /// Status pill badge (`OK`, `WARN`, `MISSING`, `WARM & FRESH`, etc.).
    pub fn draw_pill(
        &self,
        r: D2D_RECT_F,
        label: &str,
        bg: D2D1_COLOR_F,
        border: D2D1_COLOR_F,
        fg: D2D1_COLOR_F,
    ) {
        let rad = 5.0;
        self.fill_rounded(r, rad, bg);
        self.stroke_rounded(r, rad, border, 1.0);
        self.draw_text(label, r, &self.text.badge_center, fg);
    }

    /// Primary luminous Forge Gold CTA button.
    pub fn draw_gold_button(
        &mut self,
        r: D2D_RECT_F,
        label: &str,
        action: ActionId,
        enabled: bool,
        with_play_icon: bool,
    ) {
        let (enabled, fx) = self.control(r, action, enabled, false);
        if !enabled {
            self.fill_rounded(r, theme::BUTTON_RADIUS, theme::CARD_ELEVATED);
            self.stroke_rounded(r, theme::BUTTON_RADIUS, theme::BORDER_SUBTLE, 1.0);
            self.draw_text(label, r, &self.text.cta_center, theme::TEXT_MUTED);
        } else {
            let c0 = mix(
                mix(theme::GOLD, theme::GOLD_BRIGHT, fx.hover),
                theme::GOLD_DIM,
                0.7 * fx.press,
            );
            let c1 = mix(
                mix(theme::GOLD_BRIGHT, theme::rgb(0xFF, 0xDB, 0x8A), fx.hover),
                theme::GOLD,
                fx.press,
            );
            self.fill_linear_gradient_rounded(r, theme::BUTTON_RADIUS, c0, c1, false);
            self.button_shine(r, 0.62);
            self.stroke_rounded(r, theme::BUTTON_RADIUS, theme::GOLD_BRIGHT, 1.0);

            if with_play_icon {
                let cy = (r.top + r.bottom) * 0.5;
                let ix = (r.left + r.right) * 0.5 - 25.0;
                self.draw_play_triangle(ix, cy, 6.5, theme::GOLD_TEXT_DARK);
                let text_r = rect(r.left + 16.0, r.top, r.right, r.bottom);
                self.draw_text(label, text_r, &self.text.cta_center, theme::GOLD_TEXT_DARK);
            } else {
                self.draw_text(label, r, &self.text.cta_center, theme::GOLD_TEXT_DARK);
            }
        }
    }

    /// Secondary Obsidian button (or danger crimson button).
    pub fn draw_button(
        &mut self,
        r: D2D_RECT_F,
        label: &str,
        action: ActionId,
        enabled: bool,
        danger: bool,
    ) {
        let (enabled, fx) = self.control(r, action, enabled, false);
        let (bg, border, fg) = if !enabled {
            (theme::CARD_INSET, theme::BORDER_SUBTLE, theme::TEXT_MUTED)
        } else if danger {
            (
                mix(
                    mix(theme::CRIMSON_BG, theme::rgb(0x45, 0x1A, 0x1F), fx.hover),
                    theme::CRIMSON_BORDER,
                    fx.press,
                ),
                mix(theme::CRIMSON_BORDER, theme::CRIMSON, fx.hover),
                mix(theme::CRIMSON, theme::TEXT_PRIMARY, fx.hover),
            )
        } else {
            (
                mix(
                    mix(theme::CARD_ELEVATED, theme::HOVER_BG, fx.hover),
                    theme::GOLD_WASH,
                    fx.press,
                ),
                mix(
                    mix(theme::BORDER_STRONG, theme::GOLD_DIM, fx.hover),
                    theme::GOLD_BRIGHT,
                    fx.press,
                ),
                theme::TEXT_PRIMARY,
            )
        };

        self.fill_rounded(r, theme::BUTTON_RADIUS, bg);
        self.stroke_rounded(r, theme::BUTTON_RADIUS, border, 1.0);
        self.draw_text(label, r, &self.text.body_center, fg);
    }

    /// Highlighted Forge Gold-accented secondary button (used for prominent optional installs
    /// such as 1-click DirectStorage 1.4.0 without competing with the solid-gold primary CTA).
    pub fn draw_accent_button(
        &mut self,
        r: D2D_RECT_F,
        label: &str,
        action: ActionId,
        enabled: bool,
    ) {
        let (enabled, fx) = self.control(r, action, enabled, false);
        let (bg, border, fg) = if !enabled {
            (theme::CARD_INSET, theme::BORDER_SUBTLE, theme::TEXT_MUTED)
        } else {
            (
                mix(
                    mix(theme::GOLD_WASH, theme::rgb(0x38, 0x2D, 0x18), fx.hover),
                    theme::GOLD_DIM,
                    fx.press * 0.65,
                ),
                mix(theme::GOLD, theme::GOLD_BRIGHT, fx.hover.max(fx.press)),
                mix(theme::GOLD_BRIGHT, theme::TEXT_PRIMARY, fx.hover * 0.4),
            )
        };
        self.fill_rounded(r, theme::BUTTON_RADIUS, bg);
        if enabled {
            self.button_shine(r, 0.28);
        }
        self.stroke_rounded(r, theme::BUTTON_RADIUS, border, 1.0);
        self.draw_text(label, r, &self.text.body_center, fg);
    }

    /// Compact 50%-scale companion CTA under `Play` (`Full Native Prepare`).
    /// Luminous Forge Gold when native textures/geometry still need setup;
    /// unclickable grayish-blue (zero gold) once full native preparation is complete
    /// or while the launcher is busy.
    pub fn draw_native_prepare_button(
        &mut self,
        r: D2D_RECT_F,
        label: &str,
        action: ActionId,
        enabled: bool,
    ) {
        let (enabled, fx) = self.control(r, action, enabled, false);
        if !enabled {
            self.fill_rounded(r, theme::BUTTON_RADIUS, theme::SLATE_BLUE_BG);
            self.stroke_rounded(r, theme::BUTTON_RADIUS, theme::SLATE_BLUE_BORDER, 1.0);
            self.draw_text(label, r, &self.text.caption_center, theme::SLATE_BLUE_TEXT);
        } else {
            let c0 = mix(
                mix(theme::GOLD, theme::GOLD_BRIGHT, fx.hover),
                theme::GOLD_DIM,
                0.7 * fx.press,
            );
            let c1 = mix(
                mix(theme::GOLD_BRIGHT, theme::rgb(0xFF, 0xDB, 0x8A), fx.hover),
                theme::GOLD,
                fx.press,
            );
            self.fill_linear_gradient_rounded(r, theme::BUTTON_RADIUS, c0, c1, false);
            self.button_shine(r, 0.50);
            self.stroke_rounded(r, theme::BUTTON_RADIUS, theme::GOLD_BRIGHT, 1.0);
            self.draw_text(label, r, &self.text.caption_center, theme::GOLD_TEXT_DARK);
        }
    }

    /// Obsidian & Gold smooth progress bar (`fraction` in `0.0..=1.0`).
    pub fn draw_progress_bar(&self, r: D2D_RECT_F, fraction: f32) {
        let h = r.bottom - r.top;
        let rad = h * 0.5;
        self.fill_rounded(r, rad, theme::CARD_INSET);
        self.stroke_rounded(r, rad, theme::BORDER_SUBTLE, 1.0);
        let f = fraction.clamp(0.0, 1.0);
        if f > 0.005 {
            let fill_w = ((r.right - r.left) * f).max(h);
            let fr = rect(
                r.left + 1.0,
                r.top + 1.0,
                (r.left + fill_w - 1.0).min(r.right - 1.0),
                r.bottom - 1.0,
            );
            self.fill_linear_gradient_rounded(fr, rad, theme::GOLD, theme::GOLD_BRIGHT, false);
        }
    }

    /// Crisp filled geometric triangle icon.
    pub fn draw_play_triangle(&self, cx: f32, cy: f32, r: f32, color: D2D1_COLOR_F) {
        // SAFETY: Valid D2D factory and path sink.
        unsafe {
            let Ok(geo) = self.factory.CreatePathGeometry() else {
                return;
            };
            let Ok(sink) = geo.Open() else { return };
            sink.BeginFigure(pt(cx - r * 0.65, cy - r * 0.9), D2D1_FIGURE_BEGIN_FILLED);
            sink.AddLine(pt(cx + r * 0.95, cy));
            sink.AddLine(pt(cx - r * 0.65, cy + r * 0.9));
            sink.EndFigure(D2D1_FIGURE_END_CLOSED);
            if sink.Close().is_ok() {
                self.set_color(color);
                self.rt.FillGeometry(&geo, self.brush, None);
            }
        }
    }

    /// Tiny vector padlock icon for VRAM-guarded settings.
    pub fn draw_lock_icon(&self, cx: f32, cy: f32, color: D2D1_COLOR_F) {
        let body = rect(cx - 4.5, cy - 1.0, cx + 4.5, cy + 5.5);
        self.fill_rounded(body, 1.5, color);
        self.stroke_circle(cx, cy - 2.5, 3.0, color, 1.4);
    }

    /// Custom crisp vector Direct2D icons for the 7 navigation tabs (zero emoji dependency!).
    pub fn draw_tab_icon(&self, tab: Tab, cx: f32, cy: f32, color: D2D1_COLOR_F) {
        match tab {
            Tab::Play => {
                self.draw_play_triangle(cx + 1.0, cy, 6.5, color);
            }
            Tab::Health => {
                // Shield / pulse frame
                unsafe {
                    if let Ok(geo) = self.factory.CreatePathGeometry()
                        && let Ok(sink) = geo.Open()
                    {
                        sink.BeginFigure(pt(cx, cy - 7.5), D2D1_FIGURE_BEGIN_HOLLOW);
                        sink.AddLine(pt(cx + 6.5, cy - 4.5));
                        sink.AddLine(pt(cx + 5.5, cy + 2.5));
                        sink.AddLine(pt(cx, cy + 7.5));
                        sink.AddLine(pt(cx - 5.5, cy + 2.5));
                        sink.AddLine(pt(cx - 6.5, cy - 4.5));
                        sink.EndFigure(D2D1_FIGURE_END_CLOSED);
                        if sink.Close().is_ok() {
                            self.set_color(color);
                            self.rt.DrawGeometry(&geo, self.brush, 1.5, None);
                        }
                    }
                }
                self.line(cx - 2.5, cy + 0.5, cx - 0.5, cy + 2.8, color, 1.5);
                self.line(cx - 0.5, cy + 2.8, cx + 3.2, cy - 2.2, color, 1.5);
            }
            Tab::Shaders => {
                // Stacked geometric diamond layers
                let draw_diamond = |dy: f32| unsafe {
                    if let Ok(geo) = self.factory.CreatePathGeometry()
                        && let Ok(sink) = geo.Open()
                    {
                        sink.BeginFigure(pt(cx, cy + dy - 4.0), D2D1_FIGURE_BEGIN_HOLLOW);
                        sink.AddLine(pt(cx + 7.0, cy + dy));
                        sink.AddLine(pt(cx, cy + dy + 4.0));
                        sink.AddLine(pt(cx - 7.0, cy + dy));
                        sink.EndFigure(D2D1_FIGURE_END_CLOSED);
                        if sink.Close().is_ok() {
                            self.set_color(color);
                            self.rt.DrawGeometry(&geo, self.brush, 1.4, None);
                        }
                    }
                };
                draw_diamond(-2.8);
                self.line(cx - 6.5, cy + 2.5, cx, cy + 6.3, color, 1.4);
                self.line(cx, cy + 6.3, cx + 6.5, cy + 2.5, color, 1.4);
            }
            Tab::ModsSaves => {
                // Clean folder outline
                let r = rect(cx - 7.0, cy - 4.5, cx + 7.0, cy + 6.0);
                self.stroke_rounded(r, 2.0, color, 1.5);
                self.line(cx - 6.5, cy - 4.5, cx - 1.5, cy - 7.0, color, 1.5);
                self.line(cx - 1.5, cy - 7.0, cx + 2.0, cy - 4.5, color, 1.5);
            }
            Tab::Diagnostics => {
                // Oscilloscope / auspex telemetry monitor with live waveform pulse
                let frame = rect(cx - 7.0, cy - 5.5, cx + 7.0, cy + 5.5);
                self.stroke_rounded(frame, 2.2, color, 1.4);
                unsafe {
                    if let Ok(geo) = self.factory.CreatePathGeometry()
                        && let Ok(sink) = geo.Open()
                    {
                        sink.BeginFigure(pt(cx - 5.2, cy + 0.5), D2D1_FIGURE_BEGIN_HOLLOW);
                        sink.AddLine(pt(cx - 2.6, cy + 0.5));
                        sink.AddLine(pt(cx - 1.1, cy - 3.2));
                        sink.AddLine(pt(cx + 1.1, cy + 3.4));
                        sink.AddLine(pt(cx + 2.6, cy + 0.5));
                        sink.AddLine(pt(cx + 5.2, cy + 0.5));
                        sink.EndFigure(D2D1_FIGURE_END_OPEN);
                        if sink.Close().is_ok() {
                            self.set_color(color);
                            self.rt.DrawGeometry(&geo, self.brush, 1.4, None);
                        }
                    }
                }
            }
            Tab::CrashDoctor => {
                // Medical cross inside rounded square
                let r = rect(cx - 6.5, cy - 6.5, cx + 6.5, cy + 6.5);
                self.stroke_rounded(r, 2.5, color, 1.5);
                self.line(cx, cy - 3.5, cx, cy + 3.5, color, 1.8);
                self.line(cx - 3.5, cy, cx + 3.5, cy, color, 1.8);
            }
            Tab::Updates => {
                // Download arrow into tray
                self.line(cx, cy - 6.5, cx, cy + 2.5, color, 1.6);
                self.line(cx - 3.5, cy - 0.8, cx, cy + 2.8, color, 1.6);
                self.line(cx + 3.5, cy - 0.8, cx, cy + 2.8, color, 1.6);
                unsafe {
                    if let Ok(geo) = self.factory.CreatePathGeometry()
                        && let Ok(sink) = geo.Open()
                    {
                        sink.BeginFigure(pt(cx - 6.5, cy + 3.0), D2D1_FIGURE_BEGIN_HOLLOW);
                        sink.AddLine(pt(cx - 6.5, cy + 6.5));
                        sink.AddLine(pt(cx + 6.5, cy + 6.5));
                        sink.AddLine(pt(cx + 6.5, cy + 3.0));
                        sink.EndFigure(D2D1_FIGURE_END_OPEN);
                        if sink.Close().is_ok() {
                            self.set_color(color);
                            self.rt.DrawGeometry(&geo, self.brush, 1.5, None);
                        }
                    }
                }
            }
        }
    }
}
