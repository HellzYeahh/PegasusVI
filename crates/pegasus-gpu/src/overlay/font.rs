//! Anti-aliased TrueType font engine for PegasusVI overlays, powered by Windows GDI.
//!
//! - UI typography: `Bahnschrift` (geometric DIN sans-serif) -> `Segoe UI` -> `Arial` -> `DEFAULT_GUI_FONT`.
//! - Telemetry numerals: `Cascadia Mono` -> `Consolas` -> `Courier New` -> `DEFAULT_GUI_FONT`
//!   so live FPS / frame-time / VRAM readouts remain strictly tabular without horizontal jitter.
//! - CJK locales (`zh-CN` / `zh-TW`): `Microsoft YaHei UI` / `Microsoft JhengHei UI`.
//!
//! Text runs are rasterized at native output pixel heights onto a persistent reusable 32-bit
//! top-down DIB with ClearType subpixel filtering collapsed into smooth, gamma-shaped grayscale
//! alpha coverage and cached in memory.

use std::sync::Arc;

/// Logical font family and weight for overlay elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FontRole {
    UiRegular,
    UiSemibold,
    UiBold,
    MonoRegular,
    MonoSemibold,
    MonoBold,
}

/// A cached grayscale coverage bitmap for a rasterized text run.
#[derive(Debug, Clone)]
pub struct RasterRun {
    pub width: u32,
    pub height: u32,
    /// Row-major `width * height` alpha coverage values (`0..=255`).
    pub alpha: Arc<[u8]>,
}

/// Measures the rendered pixel dimensions `(width, height)` of `text` at `px_height`.
pub fn measure_text(role: FontRole, px_height: u32, text: &str) -> (u32, u32) {
    let run = rasterize_text(role, px_height, text);
    (run.width, run.height)
}

/// Rasterizes `text` using `role` at native pixel height `px_height`.
pub fn rasterize_text(role: FontRole, px_height: u32, text: &str) -> RasterRun {
    let px = px_height.clamp(8, 96);
    if text.is_empty() {
        return RasterRun {
            width: 0,
            height: px,
            alpha: Arc::from([]),
        };
    }
    #[cfg(windows)]
    {
        let traditional_cjk = pegasus_core::i18n::language() == "zh-TW";
        windows_gdi::rasterize(role, px, text, traditional_cjk)
    }
    #[cfg(not(windows))]
    {
        let _ = role;
        RasterRun {
            width: 0,
            height: px,
            alpha: Arc::from([]),
        }
    }
}

/// Returns the resolved Windows TrueType family name chosen for UI text.
pub fn active_ui_face() -> &'static str {
    #[cfg(windows)]
    {
        windows_gdi::ui_face_name()
    }
    #[cfg(not(windows))]
    {
        "none"
    }
}

/// Returns the resolved Windows TrueType family name chosen for tabular telemetry numerals.
pub fn active_mono_face() -> &'static str {
    #[cfg(windows)]
    {
        windows_gdi::mono_face_name()
    }
    #[cfg(not(windows))]
    {
        "none"
    }
}

/// Truncates `text` with `"..."` so its rendered width fits within `max_w` pixels.
pub fn ellipsize(role: FontRole, px_height: u32, text: &str, max_w: u32) -> String {
    if max_w == 0 || measure_text(role, px_height, text).0 <= max_w {
        return text.to_owned();
    }
    let ellipsis = "...";
    let ell_w = measure_text(role, px_height, ellipsis).0;
    if ell_w >= max_w {
        return String::new();
    }
    let chars: Vec<char> = text.chars().collect();
    let (mut lo_idx, mut hi_idx) = (0usize, chars.len());
    while lo_idx < hi_idx {
        let mid = (lo_idx + hi_idx).div_ceil(2);
        let cand: String = chars[..mid].iter().collect();
        let w = measure_text(role, px_height, &cand).0;
        if w + ell_w <= max_w {
            lo_idx = mid;
        } else {
            hi_idx = mid - 1;
        }
    }
    let mut out: String = chars[..lo_idx].iter().collect();
    while out.ends_with(' ') {
        out.pop();
    }
    out.push_str(ellipsis);
    out
}

/// A character of Chinese, Japanese or Korean text (or a full-width form).
fn wide(c: char) -> bool {
    pegasus_core::i18n::char_width(c) == 2
}

/// A closing mark of Chinese, Japanese or Korean text, which starts no line.
fn closes(c: char) -> bool {
    matches!(
        c,
        '，' | '。' | '、' | '；' | '：' | '！' | '？' | '）' | '」' | '』' | '》' | '”' | '’'
    )
}

/// Where the line `current` breaks when `ch` no longer fits it: the byte index from
/// which its end goes to the next line with `ch`. A break stands where a wide character
/// (or a space) is on one side of it, so a Latin part of the run (a file name, a number)
/// stays whole, and never before a closing mark.
fn break_before(current: &str, ch: char) -> usize {
    let mut at = current.len();
    let mut first = ch;
    while let Some(prev) = current[..at].chars().next_back() {
        if (wide(first) || wide(prev) || prev == ' ') && !closes(first) {
            break;
        }
        at -= prev.len_utf8();
        first = prev;
    }
    // Nothing would be left of the line: it breaks where it is full.
    if current[..at].trim_end().is_empty() {
        current.len()
    } else {
        at
    }
}

/// Wraps `text` into pixel-accurate lines no wider than `max_w` pixels.
pub fn wrap_text(role: FontRole, px_height: u32, text: &str, max_w: u32) -> Vec<String> {
    if text.is_empty() || max_w == 0 {
        return Vec::new();
    }
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();

    for token in text.split_whitespace() {
        let word = token;
        let candidate = if current.is_empty() {
            word.to_owned()
        } else {
            format!("{current} {word}")
        };
        if measure_text(role, px_height, &candidate).0 <= max_w {
            current = candidate;
            continue;
        }
        // A run of Chinese, Japanese or Korean text may break between any two of its
        // characters: it fills what is left of the line, where a word of Latin text
        // moves to the next line whole and would leave this one short.
        if word.chars().any(wide) {
            if !current.is_empty() {
                current.push(' ');
            }
            for ch in word.chars() {
                let mut next = current.clone();
                next.push(ch);
                if !current.trim_end().is_empty() && measure_text(role, px_height, &next).0 > max_w
                {
                    let tail = current.split_off(break_before(&current, ch));
                    lines.push(current.trim_end().to_owned());
                    current = tail;
                }
                current.push(ch);
            }
            continue;
        }
        if !current.is_empty() {
            lines.push(std::mem::take(&mut current));
        }
        if measure_text(role, px_height, word).0 <= max_w {
            current.push_str(word);
        } else {
            // Long CJK run or unbroken token: split cleanly on char boundaries.
            for ch in word.chars() {
                let mut next = current.clone();
                next.push(ch);
                if !current.is_empty() && measure_text(role, px_height, &next).0 > max_w {
                    lines.push(std::mem::take(&mut current));
                }
                current.push(ch);
            }
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

/// Alpha-composites `text` onto an RGB pixel buffer at `(x, y)` (top-left of text box).
/// When `max_w > 0`, text wider than `max_w` is truncated cleanly with `"..."`.
#[allow(clippy::too_many_arguments)]
pub fn draw_text(
    pixels: &mut [[u8; 3]],
    canvas_w: u32,
    canvas_h: u32,
    x: i32,
    y: i32,
    max_w: u32,
    role: FontRole,
    px_height: u32,
    text: &str,
    colour: [u8; 3],
) -> (u32, u32) {
    if text.is_empty() || canvas_w == 0 || canvas_h == 0 {
        return (0, px_height);
    }
    let fitted;
    let to_draw = if max_w > 0 && measure_text(role, px_height, text).0 > max_w {
        fitted = ellipsize(role, px_height, text, max_w);
        fitted.as_str()
    } else {
        text
    };
    let run = rasterize_text(role, px_height, to_draw);
    blit_alpha(pixels, canvas_w, canvas_h, x, y, &run, colour);
    (run.width, run.height)
}

/// Alpha-composites a pre-rasterized [`RasterRun`] onto an RGB canvas at `(x, y)`.
pub fn blit_alpha(
    pixels: &mut [[u8; 3]],
    canvas_w: u32,
    canvas_h: u32,
    x: i32,
    y: i32,
    run: &RasterRun,
    colour: [u8; 3],
) {
    if run.width == 0 || run.height == 0 {
        return;
    }
    let cw = canvas_w as i32;
    let ch = canvas_h as i32;
    let src_x0 = (-x).max(0) as u32;
    let src_y0 = (-y).max(0) as u32;
    let dst_x0 = x.max(0) as u32;
    let dst_y0 = y.max(0) as u32;
    let max_x = (x + run.width as i32).min(cw);
    let max_y = (y + run.height as i32).min(ch);
    if max_x <= dst_x0 as i32 || max_y <= dst_y0 as i32 {
        return;
    }
    let copy_w = (max_x as u32) - dst_x0;
    let copy_h = (max_y as u32) - dst_y0;
    let rw = run.width as usize;
    let cw_usize = canvas_w as usize;
    let [fr, fg, fb] = [
        u32::from(colour[0]),
        u32::from(colour[1]),
        u32::from(colour[2]),
    ];

    for row in 0..copy_h {
        let sy = (src_y0 + row) as usize;
        let dy = (dst_y0 + row) as usize;
        let src_row = &run.alpha[sy * rw + src_x0 as usize..sy * rw + (src_x0 + copy_w) as usize];
        let dst_row = &mut pixels
            [dy * cw_usize + dst_x0 as usize..dy * cw_usize + (dst_x0 + copy_w) as usize];
        for (dst, &a) in dst_row.iter_mut().zip(src_row.iter()) {
            if a == 0 {
                continue;
            }
            if a == 255 {
                *dst = colour;
                continue;
            }
            let alpha = u32::from(a);
            let inv = 255 - alpha;
            dst[0] = ((u32::from(dst[0]) * inv + fr * alpha + 127) / 255) as u8;
            dst[1] = ((u32::from(dst[1]) * inv + fg * alpha + 127) / 255) as u8;
            dst[2] = ((u32::from(dst[2]) * inv + fb * alpha + 127) / 255) as u8;
        }
    }
}

#[cfg(windows)]
mod windows_gdi {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex, OnceLock};

    use super::{FontRole, RasterRun};

    #[repr(C)]
    struct BitmapInfoHeader {
        size: u32,
        width: i32,
        height: i32,
        planes: u16,
        bit_count: u16,
        compression: u32,
        size_image: u32,
        x_pels_per_meter: i32,
        y_pels_per_meter: i32,
        clr_used: u32,
        clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        header: BitmapInfoHeader,
        colors: [u32; 1],
    }

    #[repr(C)]
    struct GdiSize {
        cx: i32,
        cy: i32,
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
        fn DeleteDC(hdc: *mut c_void) -> i32;
        fn CreateDIBSection(
            hdc: *mut c_void,
            info: *const BitmapInfo,
            usage: u32,
            bits: *mut *mut c_void,
            section: *mut c_void,
            offset: u32,
        ) -> *mut c_void;
        fn SelectObject(hdc: *mut c_void, object: *mut c_void) -> *mut c_void;
        fn DeleteObject(object: *mut c_void) -> i32;
        fn GetStockObject(i: i32) -> *mut c_void;
        #[allow(clippy::too_many_arguments)]
        fn CreateFontW(
            height: i32,
            width: i32,
            escapement: i32,
            orientation: i32,
            weight: i32,
            italic: u32,
            underline: u32,
            strikeout: u32,
            charset: u32,
            out_precision: u32,
            clip_precision: u32,
            quality: u32,
            pitch_and_family: u32,
            face: *const u16,
        ) -> *mut c_void;
        fn SetBkMode(hdc: *mut c_void, mode: i32) -> i32;
        fn SetBkColor(hdc: *mut c_void, color: u32) -> u32;
        fn SetTextColor(hdc: *mut c_void, color: u32) -> u32;
        fn TextOutW(hdc: *mut c_void, x: i32, y: i32, text: *const u16, count: i32) -> i32;
        fn GetTextExtentPoint32W(
            hdc: *mut c_void,
            text: *const u16,
            count: i32,
            size: *mut GdiSize,
        ) -> i32;
        fn GetTextFaceW(hdc: *mut c_void, count: i32, face: *mut u16) -> i32;
        fn GdiFlush() -> i32;
    }

    const OPAQUE_BK: i32 = 2;
    const DEFAULT_CHARSET: u32 = 1;
    const OUT_TT_PRECIS: u32 = 4;
    const CLEARTYPE_NATURAL_QUALITY: u32 = 6;
    const DEFAULT_GUI_FONT: i32 = 17;
    const FW_NORMAL: i32 = 400;
    const FW_SEMIBOLD: i32 = 600;
    const FW_BOLD: i32 = 700;

    /// Script bucket for selecting the sharpest installed TrueType face.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum Script {
        Latin,
        CjkSimplified,
        CjkTraditional,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct FontKey {
        face: FontRole,
        px_height: u32,
        script: Script,
    }

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    struct RunKey {
        font: FontKey,
        text: String,
    }

    struct ResolvedFace {
        name: &'static str,
        wide: Vec<u16>,
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    fn probe_installed(candidates: &[&'static str]) -> ResolvedFace {
        // SAFETY: self-owned memory DC and temporary font objects, released before returning.
        let picked = unsafe {
            let dc = CreateCompatibleDC(std::ptr::null_mut());
            if dc.is_null() {
                None
            } else {
                let found = candidates.iter().copied().find(|&family| {
                    let asked = wide_z(family);
                    let font = CreateFontW(
                        -18,
                        0,
                        0,
                        0,
                        FW_NORMAL,
                        0,
                        0,
                        0,
                        DEFAULT_CHARSET,
                        OUT_TT_PRECIS,
                        0,
                        CLEARTYPE_NATURAL_QUALITY,
                        0,
                        asked.as_ptr(),
                    );
                    if font.is_null() {
                        return false;
                    }
                    let old = SelectObject(dc, font);
                    if old.is_null() {
                        DeleteObject(font);
                        return false;
                    }
                    let mut got = [0u16; 64];
                    let len = GetTextFaceW(dc, got.len() as i32, got.as_mut_ptr());
                    SelectObject(dc, old);
                    DeleteObject(font);
                    let len = usize::try_from(len).unwrap_or(0).min(got.len());
                    let actual = String::from_utf16_lossy(&got[..len]);
                    let actual = actual.trim_end_matches('\0');
                    actual.eq_ignore_ascii_case(family)
                        || actual
                            .to_ascii_lowercase()
                            .starts_with(&family.to_ascii_lowercase())
                });
                DeleteDC(dc);
                found
            }
        };
        let name = picked.unwrap_or(candidates[0]);
        ResolvedFace {
            name,
            wide: wide_z(name),
        }
    }

    fn ui_face() -> &'static ResolvedFace {
        static FACE: OnceLock<ResolvedFace> = OnceLock::new();
        FACE.get_or_init(|| probe_installed(&["Bahnschrift", "Segoe UI", "Arial"]))
    }

    fn mono_face() -> &'static ResolvedFace {
        static FACE: OnceLock<ResolvedFace> = OnceLock::new();
        FACE.get_or_init(|| probe_installed(&["Cascadia Mono", "Consolas", "Courier New"]))
    }

    fn cjk_sc_face() -> &'static ResolvedFace {
        static FACE: OnceLock<ResolvedFace> = OnceLock::new();
        FACE.get_or_init(|| probe_installed(&["Microsoft YaHei UI", "Microsoft YaHei", "SimHei"]))
    }

    fn cjk_tc_face() -> &'static ResolvedFace {
        static FACE: OnceLock<ResolvedFace> = OnceLock::new();
        FACE.get_or_init(|| {
            probe_installed(&[
                "Microsoft JhengHei UI",
                "Microsoft JhengHei",
                "Microsoft YaHei UI",
            ])
        })
    }

    pub(super) fn ui_face_name() -> &'static str {
        ui_face().name
    }

    pub(super) fn mono_face_name() -> &'static str {
        mono_face().name
    }

    /// Gamma-shaped coverage LUT for crisp light-on-dark typography.
    fn coverage_lut() -> &'static [u8; 256] {
        static LUT: OnceLock<[u8; 256]> = OnceLock::new();
        LUT.get_or_init(|| {
            let mut lut = [0u8; 256];
            for i in 1..256 {
                let x = i as f32 / 255.0;
                // Mild stem lift keeps Bahnschrift & Cascadia Mono crisp over dark obsidian glass.
                let y = x.powf(0.84);
                lut[i] = (y * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            lut
        })
    }

    struct Surface {
        dc: *mut c_void,
        bmp: *mut c_void,
        old_bmp: *mut c_void,
        bits: *mut u32,
        width: u32,
        height: u32,
    }

    impl Surface {
        fn new(width: u32, height: u32) -> Option<Self> {
            // SAFETY: owns DC and DIB section; cleaned up in Drop.
            unsafe {
                let dc = CreateCompatibleDC(std::ptr::null_mut());
                if dc.is_null() {
                    return None;
                }
                let mut s = Self {
                    dc,
                    bmp: std::ptr::null_mut(),
                    old_bmp: std::ptr::null_mut(),
                    bits: std::ptr::null_mut(),
                    width: 0,
                    height: 0,
                };
                if !s.resize(width.max(256), height.max(64)) {
                    DeleteDC(dc);
                    return None;
                }
                Some(s)
            }
        }

        fn resize(&mut self, min_w: u32, min_h: u32) -> bool {
            if min_w <= self.width && min_h <= self.height && !self.bmp.is_null() {
                return true;
            }
            let new_w = min_w.max(self.width).next_power_of_two().clamp(256, 4096);
            let new_h = min_h.max(self.height).next_power_of_two().clamp(64, 512);
            let info = BitmapInfo {
                header: BitmapInfoHeader {
                    size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                    width: new_w as i32,
                    height: -(new_h as i32),
                    planes: 1,
                    bit_count: 32,
                    compression: 0,
                    size_image: 0,
                    x_pels_per_meter: 0,
                    y_pels_per_meter: 0,
                    clr_used: 0,
                    clr_important: 0,
                },
                colors: [0],
            };
            // SAFETY: valid memory DC and top-down 32-bit DIB header.
            unsafe {
                let mut bits_ptr: *mut c_void = std::ptr::null_mut();
                let bmp =
                    CreateDIBSection(self.dc, &info, 0, &mut bits_ptr, std::ptr::null_mut(), 0);
                if bmp.is_null() || bits_ptr.is_null() {
                    if !bmp.is_null() {
                        DeleteObject(bmp);
                    }
                    return false;
                }
                if !self.bmp.is_null() {
                    SelectObject(self.dc, self.old_bmp);
                    DeleteObject(self.bmp);
                }
                self.old_bmp = SelectObject(self.dc, bmp);
                self.bmp = bmp;
                self.bits = bits_ptr.cast::<u32>();
                self.width = new_w;
                self.height = new_h;
                true
            }
        }
    }

    impl Drop for Surface {
        fn drop(&mut self) {
            // SAFETY: releases owned GDI bitmap and DC.
            unsafe {
                if !self.bmp.is_null() {
                    SelectObject(self.dc, self.old_bmp);
                    DeleteObject(self.bmp);
                }
                if !self.dc.is_null() {
                    DeleteDC(self.dc);
                }
            }
        }
    }

    struct Engine {
        surface: Option<Surface>,
        fonts: HashMap<FontKey, (*mut c_void, bool)>,
        runs: HashMap<RunKey, RasterRun>,
    }

    // SAFETY: guarded exclusively by a global Mutex; GDI objects are not thread-affine.
    unsafe impl Send for Engine {}

    impl Drop for Engine {
        fn drop(&mut self) {
            for (_, (hfont, owned)) in self.fonts.drain() {
                if owned && !hfont.is_null() {
                    // SAFETY: deleting HFONT created by CreateFontW.
                    unsafe {
                        DeleteObject(hfont);
                    }
                }
            }
        }
    }

    impl Engine {
        fn new() -> Self {
            Self {
                surface: Surface::new(512, 96),
                fonts: HashMap::new(),
                runs: HashMap::new(),
            }
        }

        fn font(&mut self, key: FontKey) -> *mut c_void {
            if let Some(&(h, _)) = self.fonts.get(&key) {
                return h;
            }
            let (face, weight) = match (key.script, key.face) {
                (Script::CjkSimplified, FontRole::UiBold | FontRole::MonoBold) => {
                    (cjk_sc_face(), FW_BOLD)
                }
                (Script::CjkSimplified, FontRole::UiSemibold | FontRole::MonoSemibold) => {
                    (cjk_sc_face(), FW_SEMIBOLD)
                }
                (Script::CjkSimplified, _) => (cjk_sc_face(), FW_NORMAL),
                (Script::CjkTraditional, FontRole::UiBold | FontRole::MonoBold) => {
                    (cjk_tc_face(), FW_BOLD)
                }
                (Script::CjkTraditional, FontRole::UiSemibold | FontRole::MonoSemibold) => {
                    (cjk_tc_face(), FW_SEMIBOLD)
                }
                (Script::CjkTraditional, _) => (cjk_tc_face(), FW_NORMAL),
                (Script::Latin, FontRole::UiRegular) => (ui_face(), FW_NORMAL),
                (Script::Latin, FontRole::UiSemibold) => (ui_face(), FW_SEMIBOLD),
                (Script::Latin, FontRole::UiBold) => (ui_face(), FW_BOLD),
                (Script::Latin, FontRole::MonoRegular) => (mono_face(), FW_NORMAL),
                (Script::Latin, FontRole::MonoSemibold) => (mono_face(), FW_SEMIBOLD),
                (Script::Latin, FontRole::MonoBold) => (mono_face(), FW_BOLD),
            };
            // SAFETY: creates a TrueType HFONT or falls back to Windows stock DEFAULT_GUI_FONT.
            let (hfont, owned) = unsafe {
                let f = CreateFontW(
                    -(key.px_height as i32),
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET,
                    OUT_TT_PRECIS,
                    0,
                    CLEARTYPE_NATURAL_QUALITY,
                    0,
                    face.wide.as_ptr(),
                );
                if !f.is_null() {
                    (f, true)
                } else {
                    (GetStockObject(DEFAULT_GUI_FONT), false)
                }
            };
            self.fonts.insert(key, (hfont, owned));
            hfont
        }

        fn rasterize(
            &mut self,
            role: FontRole,
            px_height: u32,
            text: &str,
            traditional_cjk: bool,
        ) -> RasterRun {
            let has_cjk = text.chars().any(|c| pegasus_core::i18n::char_width(c) == 2);
            let script = if has_cjk {
                if traditional_cjk {
                    Script::CjkTraditional
                } else {
                    Script::CjkSimplified
                }
            } else {
                Script::Latin
            };
            let font_key = FontKey {
                face: role,
                px_height,
                script,
            };
            let run_key = RunKey {
                font: font_key,
                text: text.to_owned(),
            };
            if let Some(hit) = self.runs.get(&run_key) {
                return hit.clone();
            }

            let hfont = self.font(font_key);
            let Some(surface) = self.surface.as_mut() else {
                return RasterRun {
                    width: 0,
                    height: px_height,
                    alpha: Arc::from([]),
                };
            };

            let utf16: Vec<u16> = text.encode_utf16().collect();
            let count = utf16.len().min(i32::MAX as usize) as i32;

            // SAFETY: valid memory DC, selected HFONT, and UTF-16 buffer.
            let (out_w, out_h, alpha_vec) = unsafe {
                let old_font = SelectObject(surface.dc, hfont);
                let mut extent = GdiSize { cx: 0, cy: 0 };
                GetTextExtentPoint32W(surface.dc, utf16.as_ptr(), count, &mut extent);
                // Add 2 px horizontal overhang guard for italic/ClearType edge taps.
                let w = (extent.cx.max(1) as u32 + 2).min(4096);
                let h = (extent.cy.max(px_height as i32) as u32).min(512);
                if !surface.resize(w, h) {
                    SelectObject(surface.dc, old_font);
                    return RasterRun {
                        width: 0,
                        height: px_height,
                        alpha: Arc::from([]),
                    };
                }
                let stride = surface.width as usize;
                // Clear only the rectangle we will render into.
                for y in 0..h as usize {
                    std::ptr::write_bytes(surface.bits.add(y * stride), 0, w as usize);
                }
                SetBkMode(surface.dc, OPAQUE_BK);
                SetBkColor(surface.dc, 0x0000_0000);
                SetTextColor(surface.dc, 0x00FF_FFFF);
                TextOutW(surface.dc, 1, 0, utf16.as_ptr(), count);
                GdiFlush();
                SelectObject(surface.dc, old_font);

                let lut = coverage_lut();
                let mut alpha = vec![0u8; (w * h) as usize];
                for y in 0..h as usize {
                    let src = std::slice::from_raw_parts(surface.bits.add(y * stride), w as usize);
                    let dst = &mut alpha[y * w as usize..(y + 1) * w as usize];
                    for (out, &px) in dst.iter_mut().zip(src.iter()) {
                        let r = (px >> 16) & 0xFF;
                        let g = (px >> 8) & 0xFF;
                        let b = px & 0xFF;
                        let lum = ((77 * r + 150 * g + 29 * b) >> 8) as usize;
                        *out = lut[lum];
                    }
                }
                (extent.cx.max(1) as u32, h, (w, alpha))
            };

            // Pack down to exact `out_w` (keeping overhang if non-zero in rightmost column).
            let (buf_w, raw_alpha) = alpha_vec;
            let final_w = out_w.min(buf_w);
            let mut packed = Vec::with_capacity((final_w * out_h) as usize);
            for y in 0..out_h as usize {
                // Offset by 1 to strip the left overhang guard pixel unless it had ink.
                let start = y * buf_w as usize + usize::from(buf_w > final_w);
                packed.extend_from_slice(&raw_alpha[start..start + final_w as usize]);
            }

            let run = RasterRun {
                width: final_w,
                height: out_h,
                alpha: Arc::from(packed),
            };
            if self.runs.len() >= 2048 {
                self.runs.clear();
            }
            self.runs.insert(run_key, run.clone());
            run
        }
    }

    pub(super) fn rasterize(
        face_role: FontRole,
        px_height: u32,
        text: &str,
        traditional_cjk: bool,
    ) -> RasterRun {
        static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
        let mutex = ENGINE.get_or_init(|| Mutex::new(Engine::new()));
        mutex.lock().unwrap_or_else(|e| e.into_inner()).rasterize(
            face_role,
            px_height,
            text,
            traditional_cjk,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truetype_rasterizes_antialiased_ui_and_mono_text() {
        let ui = rasterize_text(FontRole::UiSemibold, 20, "PegasusVI Settings");
        assert!(ui.width >= 90, "unexpected UI width: {}", ui.width);
        assert!(ui.height >= 18, "unexpected UI height: {}", ui.height);
        let non_zero = ui.alpha.iter().filter(|&&a| a > 0).count();
        let partial = ui.alpha.iter().filter(|&&a| a > 0 && a < 255).count();
        assert!(non_zero > 100, "glyph bitmap should contain ink");
        assert!(
            partial > 20,
            "TrueType output must be anti-aliased (partial alpha pixels)"
        );

        let mono = rasterize_text(FontRole::MonoSemibold, 18, "120.5 FPS");
        assert!(mono.width >= 50);
        assert!(mono.alpha.iter().any(|&a| a > 0 && a < 255));
    }

    #[test]
    fn mono_digits_have_tabular_constant_width() {
        let w1 = measure_text(FontRole::MonoRegular, 16, "111.1").0;
        let w8 = measure_text(FontRole::MonoRegular, 16, "888.8").0;
        assert_eq!(
            w1, w8,
            "monospace telemetry numerals must not jitter horizontally"
        );
    }

    #[test]
    fn unicode_and_cjk_rasterize_cleanly() {
        for sample in ["Français", "Türkçe", "Łódź", "简体中文设置", "繁體中文設定"]
        {
            let run = rasterize_text(FontRole::UiRegular, 18, sample);
            assert!(run.width > 20, "sample {sample:?} width {}", run.width);
            assert!(
                run.alpha.iter().any(|&a| a > 128),
                "sample {sample:?} produced blank bitmap"
            );
        }
    }

    #[test]
    fn ellipsize_and_wrap_respect_pixel_budget() {
        let long =
            "Global illumination quality setting controls bounce light precision across the world";
        let cut = ellipsize(FontRole::UiRegular, 16, long, 180);
        assert!(cut.ends_with("..."));
        assert!(measure_text(FontRole::UiRegular, 16, &cut).0 <= 180);

        let wrapped = wrap_text(FontRole::UiRegular, 16, long, 220);
        assert!(wrapped.len() >= 2);
        for line in &wrapped {
            assert!(measure_text(FontRole::UiRegular, 16, line).0 <= 220);
        }
    }

    #[test]
    fn chinese_runs_fill_their_lines_and_no_line_starts_with_a_closing_mark() {
        // Spaces stand around the Latin parts only: the runs between them break anywhere.
        let text = "将流式纹理整体降低 1 或 2 级：每级节省约 75% 的近景纹理显存，适合显存吃紧时使用（见 F2 面板）。";
        let room = 300;
        let lines = wrap_text(FontRole::UiRegular, 14, text, room);
        assert!(lines.len() >= 2, "{lines:?}");
        for (i, line) in lines.iter().enumerate() {
            let width = measure_text(FontRole::UiRegular, 14, line).0;
            assert!(width <= room, "{line:?} is {width} wide");
            assert!(
                !line.starts_with(closes) && !line.starts_with(' ') && !line.ends_with(' '),
                "{line:?}"
            );
            // Every line but the last is filled to within two characters of its room.
            assert!(
                i + 1 == lines.len() || width + 2 * 14 + 8 > room,
                "{line:?} is only {width} wide"
            );
        }
        // Nothing is lost or added but the spaces at the breaks.
        let squeezed: String = lines.concat().chars().filter(|c| *c != ' ').collect();
        assert_eq!(
            squeezed,
            text.chars().filter(|c| *c != ' ').collect::<String>()
        );
        // A Latin part inside a run stays whole, and a closing mark takes what stands before it along.
        for room in (120..=260).step_by(7) {
            let lines = wrap_text(
                FontRole::UiRegular,
                14,
                "并在模型旁放置nvngx_dlssd.dll；实时生效（见面板）。关闭时与之前一致。",
                room,
            );
            let name_whole = lines.iter().any(|l| l.contains("nvngx_dlssd.dll"));
            assert!(name_whole, "{room}: {lines:?}");
            assert!(
                lines.iter().all(|l| !l.starts_with(closes)),
                "{room}: {lines:?}"
            );
            assert!(
                lines
                    .iter()
                    .all(|l| measure_text(FontRole::UiRegular, 14, l).0 <= room),
                "{room}: {lines:?}"
            );
        }
        // Latin text wraps by its words as before.
        let latin = wrap_text(
            FontRole::UiRegular,
            14,
            "Render scale while DLSS or FSR upscales the picture",
            160,
        );
        assert!(latin.iter().all(|l| {
            !l.ends_with(' ')
                && l.split(' ')
                    .all(|w| "Render scale while DLSS or FSR upscales the picture".contains(w))
        }));
    }
}
