//! Signature PegasusVI Obsidian & Gold palette, spacing tokens, and Direct2D color helpers.

use windows::Win32::Graphics::Direct2D::Common::D2D1_COLOR_F;

pub const fn rgb(r: u8, g: u8, b: u8) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: r as f32 / 255.0,
        g: g as f32 / 255.0,
        b: b as f32 / 255.0,
        a: 1.0,
    }
}

// Surfaces
pub const BG_OBSIDIAN: D2D1_COLOR_F = rgb(0x0B, 0x0D, 0x12);
pub const BG_SIDEBAR: D2D1_COLOR_F = rgb(0x0E, 0x11, 0x18);
pub const BG_TOPBAR: D2D1_COLOR_F = rgb(0x0F, 0x13, 0x1B);
pub const BG_TOAST: D2D1_COLOR_F = rgb(0x0D, 0x10, 0x17);
pub const CARD_BG: D2D1_COLOR_F = rgb(0x13, 0x17, 0x22);
pub const CARD_ELEVATED: D2D1_COLOR_F = rgb(0x17, 0x1C, 0x29);
pub const CARD_INSET: D2D1_COLOR_F = rgb(0x0D, 0x10, 0x18);
pub const HOVER_BG: D2D1_COLOR_F = rgb(0x1A, 0x20, 0x30);
pub const BORDER_SUBTLE: D2D1_COLOR_F = rgb(0x25, 0x2C, 0x3D);
pub const BORDER_STRONG: D2D1_COLOR_F = rgb(0x33, 0x3D, 0x54);

// Forge Gold Accent
pub const GOLD: D2D1_COLOR_F = rgb(0xD9, 0xA4, 0x41);
pub const GOLD_BRIGHT: D2D1_COLOR_F = rgb(0xF2, 0xC5, 0x6B);
pub const GOLD_DIM: D2D1_COLOR_F = rgb(0x8C, 0x69, 0x26);
pub const GOLD_WASH: D2D1_COLOR_F = rgb(0x27, 0x20, 0x14);
pub const GOLD_TEXT_DARK: D2D1_COLOR_F = rgb(0x0B, 0x0D, 0x12);

// Semantic Status
pub const EMERALD: D2D1_COLOR_F = rgb(0x2E, 0xD4, 0x7A);
pub const EMERALD_BG: D2D1_COLOR_F = rgb(0x11, 0x29, 0x1E);
pub const EMERALD_BORDER: D2D1_COLOR_F = rgb(0x1F, 0x59, 0x3E);

pub const AMBER: D2D1_COLOR_F = rgb(0xF5, 0xA6, 0x23);
pub const AMBER_BG: D2D1_COLOR_F = rgb(0x2B, 0x21, 0x11);
pub const AMBER_BORDER: D2D1_COLOR_F = rgb(0x63, 0x49, 0x1E);

pub const CRIMSON: D2D1_COLOR_F = rgb(0xE5, 0x53, 0x4B);
pub const CRIMSON_BG: D2D1_COLOR_F = rgb(0x2D, 0x14, 0x18);
pub const CRIMSON_BORDER: D2D1_COLOR_F = rgb(0x69, 0x29, 0x2E);

pub const SLATE_PILL_BG: D2D1_COLOR_F = rgb(0x19, 0x20, 0x30);
pub const SLATE_PILL_BORDER: D2D1_COLOR_F = rgb(0x2E, 0x39, 0x50);

// Muted Grayish-Blue (completed / inactive Full Native Prepare button)
pub const SLATE_BLUE_BG: D2D1_COLOR_F = rgb(0x23, 0x30, 0x44);
pub const SLATE_BLUE_BORDER: D2D1_COLOR_F = rgb(0x3B, 0x4F, 0x6B);
pub const SLATE_BLUE_TEXT: D2D1_COLOR_F = rgb(0x94, 0xA8, 0xC4);

// Typography
pub const TEXT_PRIMARY: D2D1_COLOR_F = rgb(0xEC, 0xEF, 0xF4);
pub const TEXT_SECONDARY: D2D1_COLOR_F = rgb(0x9B, 0xA4, 0xB5);
pub const TEXT_MUTED: D2D1_COLOR_F = rgb(0x6B, 0x76, 0x8C);

// Layout dimensions (DIPs)
pub const DEFAULT_WIDTH: f32 = 1280.0;
pub const DEFAULT_HEIGHT: f32 = 800.0;
pub const MIN_WIDTH: i32 = 1080;
pub const MIN_HEIGHT: i32 = 700;
pub const SIDEBAR_W: f32 = 240.0;
pub const TOPBAR_H: f32 = 68.0;
pub const TOAST_H: f32 = 34.0;
pub const CONTENT_PAD: f32 = 24.0;
pub const CARD_RADIUS: f32 = 10.0;
pub const BUTTON_RADIUS: f32 = 7.0;

// Win32 COLORREF (0x00BBGGRR) for Windows 11 DWM caption & border matching `#0B0D12` / `#252C3D`.
pub const DWM_CAPTION_COLORREF: u32 = 0x0012_0D0B;
pub const DWM_BORDER_COLORREF: u32 = 0x003D_2C25;
pub const DWM_TEXT_COLORREF: u32 = 0x00F4_EFEC;
