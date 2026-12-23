//! Anti-aliased TrueType typography engine for PegasusVI overlays and HUD panels.
//!
//! Rasterizes UI labels and tabular telemetry figures onto a reusable 32-bit top-down
//! Windows GDI DIB section with ClearType subpixel filtering converted to gamma-lifted
//! grayscale coverage masks, cached by `(role, height, script, text)`.
//!
//! Family fallback chains:
//! - UI text: `Bahnschrift` -> `Segoe UI` -> `Arial` -> stock `DEFAULT_GUI_FONT`.
//! - Monospace numerals: `Cascadia Mono` -> `Consolas` -> `Courier New` -> `DEFAULT_GUI_FONT`.
//! - Simplified / Traditional CJK: `Microsoft YaHei UI` / `Microsoft JhengHei UI`.

use std::sync::Arc;

/// Visual role determining font family and stroke weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FontRole {
    UiRegular,
    UiSemibold,
    UiBold,
    MonoRegular,
    MonoSemibold,
    MonoBold,
}

/// Cached row-major grayscale coverage mask (`0..=255`) for a rasterized text run.
#[derive(Debug, Clone)]
pub struct RasterRun {
    pub width: u32,
    pub height: u32,
    pub alpha: Arc<[u8]>,
}

impl RasterRun {
    fn empty(height: u32) -> Self {
        Self {
            width: 0,
            height,
            alpha: Arc::from([]),
        }
    }
}

/// Measures the pixel bounding box `(width, height)` of `text` at `px_height`.
pub fn measure_text(role: FontRole, px_height: u32, text: &str) -> (u32, u32) {
    let glyph_run = rasterize_text(role, px_height, text);
    (glyph_run.width, glyph_run.height)
}

/// Rasterizes `text` using `role` at native pixel height `px_height` (clamped to `8..=96`).
pub fn rasterize_text(role: FontRole, px_height: u32, text: &str) -> RasterRun {
    let clamped_px = px_height.clamp(8, 96);
    if text.is_empty() {
        return RasterRun::empty(clamped_px);
    }
    #[cfg(windows)]
    {
        let prefer_tc = pegasus_core::i18n::language() == "zh-TW";
        gdi_backend::render_run(role, clamped_px, text, prefer_tc)
    }
    #[cfg(not(windows))]
    {
        let _ = role;
        RasterRun::empty(clamped_px)
    }
}

/// Returns the resolved TrueType family chosen for proportional UI labels.
pub fn active_ui_face() -> &'static str {
    #[cfg(windows)]
    {
        gdi_backend::resolved_ui_family()
    }
    #[cfg(not(windows))]
    {
        "none"
    }
}

/// Returns the resolved TrueType family chosen for tabular monospace figures.
pub fn active_mono_face() -> &'static str {
    #[cfg(windows)]
    {
        gdi_backend::resolved_mono_family()
    }
    #[cfg(not(windows))]
    {
        "none"
    }
}

/// Truncates `text` with `"..."` when its measured pixel width exceeds `max_w`.
pub fn ellipsize(role: FontRole, px_height: u32, text: &str, max_w: u32) -> String {
    if max_w == 0 || measure_text(role, px_height, text).0 <= max_w {
        return text.to_owned();
    }
    const SUFFIX: &str = "...";
    let suffix_w = measure_text(role, px_height, SUFFIX).0;
    if suffix_w >= max_w {
        return String::new();
    }

    let boundaries: Vec<usize> = text
        .char_indices()
        .map(|(idx, _)| idx)
        .chain(std::iter::once(text.len()))
        .collect();

    let (mut low, mut high) = (0usize, boundaries.len() - 1);
    while low < high {
        let mid = (low + high).div_ceil(2);
        let prefix = &text[..boundaries[mid]];
        if measure_text(role, px_height, prefix).0 + suffix_w <= max_w {
            low = mid;
        } else {
            high = mid - 1;
        }
    }

    let trimmed = text[..boundaries[low]].trim_end_matches(' ');
    let mut result = String::with_capacity(trimmed.len() + SUFFIX.len());
    result.push_str(trimmed);
    result.push_str(SUFFIX);
    result
}

fn is_cjk_wide(ch: char) -> bool {
    pegasus_core::i18n::char_width(ch) == 2
}

fn is_kinsoku_closing(ch: char) -> bool {
    matches!(
        ch,
        '，' | '。' | '、' | '；' | '：' | '！' | '？' | '）' | '」' | '』' | '》' | '”' | '’'
    )
}

/// Splits a whitespace-free token containing CJK characters into indivisible line-break atoms.
///
/// Adjacent narrow Latin/numeric runs stay intact (e.g. filenames like `nvngx_dlssd.dll`),
/// each CJK ideograph forms its own breakable atom, and East Asian closing punctuation marks
/// attach to the preceding atom so they never begin a wrapped line.
fn split_cjk_atoms(token: &str) -> Vec<&str> {
    let mut atoms: Vec<(usize, usize)> = Vec::new();
    let mut iter = token.char_indices().peekable();

    while let Some((start, ch)) = iter.next() {
        let end = if is_kinsoku_closing(ch) {
            let close_end = start + ch.len_utf8();
            if let Some(prev) = atoms.last_mut() {
                prev.1 = close_end;
                continue;
            }
            close_end
        } else if is_cjk_wide(ch) {
            start + ch.len_utf8()
        } else {
            let mut run_end = start + ch.len_utf8();
            while let Some(&(next_i, next_ch)) = iter.peek() {
                if is_cjk_wide(next_ch) || is_kinsoku_closing(next_ch) {
                    break;
                }
                iter.next();
                run_end = next_i + next_ch.len_utf8();
            }
            run_end
        };
        atoms.push((start, end));
    }

    atoms.into_iter().map(|(s, e)| &token[s..e]).collect()
}

fn push_char_wrapped(
    role: FontRole,
    px_height: u32,
    atom: &str,
    max_w: u32,
    line: &mut String,
    out: &mut Vec<String>,
) {
    for ch in atom.chars() {
        let mut trial = line.clone();
        trial.push(ch);
        if !line.is_empty() && measure_text(role, px_height, &trial).0 > max_w {
            out.push(std::mem::take(line));
        }
        line.push(ch);
    }
}

/// Wraps `text` into pixel-measured lines never wider than `max_w` pixels.
pub fn wrap_text(role: FontRole, px_height: u32, text: &str, max_w: u32) -> Vec<String> {
    if text.is_empty() || max_w == 0 {
        return Vec::new();
    }

    let mut wrapped: Vec<String> = Vec::new();
    let mut line = String::new();

    for word in text.split_whitespace() {
        let joined = if line.is_empty() {
            word.to_owned()
        } else {
            format!("{line} {word}")
        };
        if measure_text(role, px_height, &joined).0 <= max_w {
            line = joined;
            continue;
        }

        if word.chars().any(is_cjk_wide) {
            let mut need_space = !line.is_empty();
            for atom in split_cjk_atoms(word) {
                let candidate = if need_space {
                    format!("{line} {atom}")
                } else {
                    format!("{line}{atom}")
                };
                if measure_text(role, px_height, &candidate).0 <= max_w {
                    line = candidate;
                    need_space = false;
                    continue;
                }
                if !line.is_empty() {
                    wrapped.push(std::mem::take(&mut line));
                }
                need_space = false;
                if measure_text(role, px_height, atom).0 <= max_w {
                    line.push_str(atom);
                } else {
                    push_char_wrapped(role, px_height, atom, max_w, &mut line, &mut wrapped);
                }
            }
            continue;
        }

        if !line.is_empty() {
            wrapped.push(std::mem::take(&mut line));
        }
        if measure_text(role, px_height, word).0 <= max_w {
            line.push_str(word);
        } else {
            push_char_wrapped(role, px_height, word, max_w, &mut line, &mut wrapped);
        }
    }

    if !line.is_empty() {
        wrapped.push(line);
    }
    wrapped
}

/// Rasterizes and alpha-blends `text` onto an RGB24 pixel surface at `(x, y)`.
/// When `max_w > 0`, strings exceeding `max_w` are ellipsized cleanly first.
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
    let mut run = rasterize_text(role, px_height, text);
    if max_w > 0 && run.width > max_w {
        let truncated = ellipsize(role, px_height, text, max_w);
        run = rasterize_text(role, px_height, &truncated);
    }
    blit_alpha(pixels, canvas_w, canvas_h, x, y, &run, colour);
    (run.width, run.height)
}

/// Composites a rasterized grayscale alpha run onto an RGB24 canvas at `(x, y)`.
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
    let x_start = x.max(0);
    let y_start = y.max(0);
    let x_end = (x + run.width as i32).min(canvas_w as i32);
    let y_end = (y + run.height as i32).min(canvas_h as i32);
    if x_start >= x_end || y_start >= y_end {
        return;
    }

    let src_x = (x_start - x) as usize;
    let src_y = (y_start - y) as usize;
    let dst_x = x_start as usize;
    let dst_y = y_start as usize;
    let span_w = (x_end - x_start) as usize;
    let span_h = (y_end - y_start) as usize;
    let run_stride = run.width as usize;
    let dst_stride = canvas_w as usize;
    let [cr, cg, cb] = [
        u32::from(colour[0]),
        u32::from(colour[1]),
        u32::from(colour[2]),
    ];

    for row in 0..span_h {
        let s_off = (src_y + row) * run_stride + src_x;
        let d_off = (dst_y + row) * dst_stride + dst_x;
        let cov_slice = &run.alpha[s_off..s_off + span_w];
        let pix_slice = &mut pixels[d_off..d_off + span_w];
        for (dst_px, &cov) in pix_slice.iter_mut().zip(cov_slice.iter()) {
            if cov == 0 {
                continue;
            }
            if cov == 255 {
                *dst_px = colour;
                continue;
            }
            let a = u32::from(cov);
            let inv = 255 - a;
            dst_px[0] = ((u32::from(dst_px[0]) * inv + cr * a + 127) / 255) as u8;
            dst_px[1] = ((u32::from(dst_px[1]) * inv + cg * a + 127) / 255) as u8;
            dst_px[2] = ((u32::from(dst_px[2]) * inv + cb * a + 127) / 255) as u8;
        }
    }
}

// Win32 GDI ClearType rasterization backend.
#[cfg(windows)]
mod gdi_backend {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::{Arc, Mutex, OnceLock};

    use windows::Win32::Foundation::{COLORREF, SIZE};
    use windows::Win32::Graphics::Gdi::{
        BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLEARTYPE_NATURAL_QUALITY, CLIP_DEFAULT_PRECIS,
        CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DEFAULT_GUI_FONT,
        DIB_RGB_COLORS, DeleteDC, DeleteObject, FONT_QUALITY, FW_BOLD, FW_NORMAL, FW_SEMIBOLD,
        GdiFlush, GetStockObject, GetTextExtentPoint32W, GetTextFaceW, HBITMAP, HDC, HFONT,
        HGDIOBJ, OPAQUE, OUT_TT_PRECIS, SelectObject, SetBkColor, SetBkMode, SetTextColor,
        TextOutW,
    };
    use windows::core::PCWSTR;

    use super::{FontRole, RasterRun, is_cjk_wide};

    const MAX_CACHED_RUNS: usize = 2048;
    const MIN_DIB_W: u32 = 256;
    const MAX_DIB_W: u32 = 4096;
    const MIN_DIB_H: u32 = 64;
    const MAX_DIB_H: u32 = 512;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum ScriptGroup {
        Latin,
        SimplifiedCjk,
        TraditionalCjk,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct FaceSpec {
        role: FontRole,
        px_height: u32,
        script: ScriptGroup,
    }

    struct FamilyChoice {
        name: &'static str,
        utf16z: Vec<u16>,
    }

    fn to_utf16z(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn choose_installed_family(candidates: &[&'static str]) -> FamilyChoice {
        // SAFETY: temporary memory DC and font handles are destroyed before returning.
        let matched = unsafe {
            let mem_dc = CreateCompatibleDC(None);
            if mem_dc.is_invalid() {
                None
            } else {
                let winner = candidates.iter().copied().find(|&family| {
                    let wide = to_utf16z(family);
                    let probe_font = CreateFontW(
                        -18,
                        0,
                        0,
                        0,
                        FW_NORMAL.0 as i32,
                        0,
                        0,
                        0,
                        DEFAULT_CHARSET,
                        OUT_TT_PRECIS,
                        CLIP_DEFAULT_PRECIS,
                        FONT_QUALITY(CLEARTYPE_NATURAL_QUALITY as u8),
                        0,
                        PCWSTR::from_raw(wide.as_ptr()),
                    );
                    if probe_font.is_invalid() {
                        return false;
                    }
                    let prev_obj = SelectObject(mem_dc, HGDIOBJ(probe_font.0));
                    if prev_obj.is_invalid() {
                        let _ = DeleteObject(HGDIOBJ(probe_font.0));
                        return false;
                    }
                    let mut actual_buf = [0u16; 64];
                    let written = GetTextFaceW(mem_dc, Some(&mut actual_buf));
                    let _ = SelectObject(mem_dc, prev_obj);
                    let _ = DeleteObject(HGDIOBJ(probe_font.0));
                    let count = usize::try_from(written).unwrap_or(0).min(actual_buf.len());
                    let actual = String::from_utf16_lossy(&actual_buf[..count]);
                    let trimmed = actual.trim_end_matches('\0');
                    trimmed.eq_ignore_ascii_case(family)
                        || trimmed
                            .to_ascii_lowercase()
                            .starts_with(&family.to_ascii_lowercase())
                });
                let _ = DeleteDC(mem_dc);
                winner
            }
        };

        let chosen = matched.unwrap_or(candidates[0]);
        FamilyChoice {
            name: chosen,
            utf16z: to_utf16z(chosen),
        }
    }

    fn ui_family() -> &'static FamilyChoice {
        static UI: OnceLock<FamilyChoice> = OnceLock::new();
        UI.get_or_init(|| choose_installed_family(&["Bahnschrift", "Segoe UI", "Arial"]))
    }

    fn mono_family() -> &'static FamilyChoice {
        static MONO: OnceLock<FamilyChoice> = OnceLock::new();
        MONO.get_or_init(|| choose_installed_family(&["Cascadia Mono", "Consolas", "Courier New"]))
    }

    fn sc_family() -> &'static FamilyChoice {
        static SC: OnceLock<FamilyChoice> = OnceLock::new();
        SC.get_or_init(|| {
            choose_installed_family(&["Microsoft YaHei UI", "Microsoft YaHei", "SimHei"])
        })
    }

    fn tc_family() -> &'static FamilyChoice {
        static TC: OnceLock<FamilyChoice> = OnceLock::new();
        TC.get_or_init(|| {
            choose_installed_family(&[
                "Microsoft JhengHei UI",
                "Microsoft JhengHei",
                "Microsoft YaHei UI",
            ])
        })
    }

    pub(super) fn resolved_ui_family() -> &'static str {
        ui_family().name
    }

    pub(super) fn resolved_mono_family() -> &'static str {
        mono_family().name
    }

    /// Precomputed gamma-lifted coverage curve for crisp light-on-dark overlay glyphs.
    fn stem_lift_lut() -> &'static [u8; 256] {
        static TABLE: OnceLock<[u8; 256]> = OnceLock::new();
        TABLE.get_or_init(|| {
            let mut lut = [0u8; 256];
            for (idx, slot) in lut.iter_mut().enumerate().skip(1) {
                let norm = idx as f32 / 255.0;
                *slot = (norm.powf(0.84) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            lut
        })
    }

    struct ScratchDib {
        dc: HDC,
        bitmap: HBITMAP,
        prior_obj: HGDIOBJ,
        pixels: *mut u32,
        width: u32,
        height: u32,
    }

    impl ScratchDib {
        fn create(init_w: u32, init_h: u32) -> Option<Self> {
            // SAFETY: allocates a memory DC and top-down 32bpp DIB section, released in `Drop`.
            unsafe {
                let dc = CreateCompatibleDC(None);
                if dc.is_invalid() {
                    return None;
                }
                let mut dib = Self {
                    dc,
                    bitmap: HBITMAP::default(),
                    prior_obj: HGDIOBJ::default(),
                    pixels: std::ptr::null_mut(),
                    width: 0,
                    height: 0,
                };
                if !dib.ensure_capacity(init_w.max(MIN_DIB_W), init_h.max(MIN_DIB_H)) {
                    let _ = DeleteDC(dc);
                    return None;
                }
                Some(dib)
            }
        }

        fn ensure_capacity(&mut self, req_w: u32, req_h: u32) -> bool {
            if !self.bitmap.is_invalid() && req_w <= self.width && req_h <= self.height {
                return true;
            }
            let target_w = req_w
                .max(self.width)
                .next_power_of_two()
                .clamp(MIN_DIB_W, MAX_DIB_W);
            let target_h = req_h
                .max(self.height)
                .next_power_of_two()
                .clamp(MIN_DIB_H, MAX_DIB_H);

            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: target_w as i32,
                    biHeight: -(target_h as i32), // top-down scanline order
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };

            // SAFETY: valid memory DC and initialized top-down 32-bit `BITMAPINFO`.
            unsafe {
                let mut raw_bits: *mut c_void = std::ptr::null_mut();
                let Ok(new_bmp) =
                    CreateDIBSection(Some(self.dc), &bmi, DIB_RGB_COLORS, &mut raw_bits, None, 0)
                else {
                    return false;
                };
                if new_bmp.is_invalid() || raw_bits.is_null() {
                    if !new_bmp.is_invalid() {
                        let _ = DeleteObject(HGDIOBJ(new_bmp.0));
                    }
                    return false;
                }
                if !self.bitmap.is_invalid() {
                    let _ = SelectObject(self.dc, self.prior_obj);
                    let _ = DeleteObject(HGDIOBJ(self.bitmap.0));
                }
                self.prior_obj = SelectObject(self.dc, HGDIOBJ(new_bmp.0));
                self.bitmap = new_bmp;
                self.pixels = raw_bits.cast::<u32>();
                self.width = target_w;
                self.height = target_h;
                true
            }
        }
    }

    impl Drop for ScratchDib {
        fn drop(&mut self) {
            // SAFETY: restores original stock bitmap and frees owned GDI bitmap + DC.
            unsafe {
                if !self.bitmap.is_invalid() {
                    let _ = SelectObject(self.dc, self.prior_obj);
                    let _ = DeleteObject(HGDIOBJ(self.bitmap.0));
                }
                if !self.dc.is_invalid() {
                    let _ = DeleteDC(self.dc);
                }
            }
        }
    }

    struct FontCache {
        dib: Option<ScratchDib>,
        handles: HashMap<FaceSpec, (HFONT, bool)>,
        runs: HashMap<FaceSpec, HashMap<String, RasterRun>>,
        run_count: usize,
    }

    // SAFETY: guarded exclusively by a static `Mutex`; memory DC/HFONT are not thread-affine.
    unsafe impl Send for FontCache {}

    impl Drop for FontCache {
        fn drop(&mut self) {
            for (_, (hfont, owned)) in self.handles.drain() {
                if owned && !hfont.is_invalid() {
                    // SAFETY: destroys owned `HFONT` created via `CreateFontW`.
                    let _ = unsafe { DeleteObject(HGDIOBJ(hfont.0)) };
                }
            }
        }
    }

    impl FontCache {
        fn new() -> Self {
            Self {
                dib: ScratchDib::create(512, 96),
                handles: HashMap::new(),
                runs: HashMap::new(),
                run_count: 0,
            }
        }

        fn lookup_or_create_font(&mut self, spec: FaceSpec) -> HFONT {
            if let Some(&(existing, _)) = self.handles.get(&spec) {
                return existing;
            }
            let weight = match spec.role {
                FontRole::UiRegular | FontRole::MonoRegular => FW_NORMAL.0 as i32,
                FontRole::UiSemibold | FontRole::MonoSemibold => FW_SEMIBOLD.0 as i32,
                FontRole::UiBold | FontRole::MonoBold => FW_BOLD.0 as i32,
            };
            let family = match (spec.script, spec.role) {
                (ScriptGroup::SimplifiedCjk, _) => sc_family(),
                (ScriptGroup::TraditionalCjk, _) => tc_family(),
                (
                    ScriptGroup::Latin,
                    FontRole::MonoRegular | FontRole::MonoSemibold | FontRole::MonoBold,
                ) => mono_family(),
                (ScriptGroup::Latin, _) => ui_family(),
            };

            // SAFETY: creates a ClearType TrueType font or falls back to stock `DEFAULT_GUI_FONT`.
            let (hfont, owned) = unsafe {
                let created = CreateFontW(
                    -(spec.px_height as i32),
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET,
                    OUT_TT_PRECIS,
                    CLIP_DEFAULT_PRECIS,
                    FONT_QUALITY(CLEARTYPE_NATURAL_QUALITY as u8),
                    0,
                    PCWSTR::from_raw(family.utf16z.as_ptr()),
                );
                if created.is_invalid() {
                    (HFONT(GetStockObject(DEFAULT_GUI_FONT).0), false)
                } else {
                    (created, true)
                }
            };
            self.handles.insert(spec, (hfont, owned));
            hfont
        }

        fn render(
            &mut self,
            role: FontRole,
            px_height: u32,
            text: &str,
            prefer_tc: bool,
        ) -> RasterRun {
            let script = if text.chars().any(is_cjk_wide) {
                if prefer_tc {
                    ScriptGroup::TraditionalCjk
                } else {
                    ScriptGroup::SimplifiedCjk
                }
            } else {
                ScriptGroup::Latin
            };
            let spec = FaceSpec {
                role,
                px_height,
                script,
            };
            if let Some(cached) = self.runs.get(&spec).and_then(|bucket| bucket.get(text)) {
                return cached.clone();
            }

            let hfont = self.lookup_or_create_font(spec);
            let Some(dib) = self.dib.as_mut() else {
                return RasterRun::empty(px_height);
            };
            let utf16: Vec<u16> = text.encode_utf16().collect();

            // SAFETY: valid memory DC, selected `HFONT`, and live UTF-16 slice.
            let (exact_w, out_h, pad_w, raw_alpha) = unsafe {
                let prior_font = SelectObject(dib.dc, HGDIOBJ(hfont.0));
                let mut dims = SIZE::default();
                let _ = GetTextExtentPoint32W(dib.dc, &utf16, &mut dims);
                let exact_w = (dims.cx.max(1) as u32).min(MAX_DIB_W);
                let pad_w = (exact_w + 2).min(MAX_DIB_W);
                let out_h = (dims.cy.max(px_height as i32) as u32).min(MAX_DIB_H);
                if !dib.ensure_capacity(pad_w, out_h) {
                    let _ = SelectObject(dib.dc, prior_font);
                    return RasterRun::empty(px_height);
                }

                let stride = dib.width as usize;
                for row in 0..out_h as usize {
                    std::ptr::write_bytes(dib.pixels.add(row * stride), 0, pad_w as usize);
                }
                let _ = SetBkMode(dib.dc, OPAQUE);
                let _ = SetBkColor(dib.dc, COLORREF(0x0000_0000));
                let _ = SetTextColor(dib.dc, COLORREF(0x00FF_FFFF));
                let _ = TextOutW(dib.dc, 1, 0, &utf16);
                let _ = GdiFlush();
                let _ = SelectObject(dib.dc, prior_font);

                let lut = stem_lift_lut();
                let mut coverage = vec![0u8; (pad_w * out_h) as usize];
                for row in 0..out_h as usize {
                    let src_line =
                        std::slice::from_raw_parts(dib.pixels.add(row * stride), pad_w as usize);
                    let dst_line = &mut coverage[row * pad_w as usize..(row + 1) * pad_w as usize];
                    for (dst_byte, &argb) in dst_line.iter_mut().zip(src_line.iter()) {
                        let r = (argb >> 16) & 0xFF;
                        let g = (argb >> 8) & 0xFF;
                        let b = argb & 0xFF;
                        let luma = ((77 * r + 150 * g + 29 * b) >> 8) as usize;
                        *dst_byte = lut[luma];
                    }
                }
                (exact_w, out_h, pad_w, coverage)
            };

            let final_w = exact_w.min(pad_w);
            let left_skip = usize::from(pad_w > final_w);
            let mut tight = Vec::with_capacity((final_w * out_h) as usize);
            for row in 0..out_h as usize {
                let offset = row * pad_w as usize + left_skip;
                tight.extend_from_slice(&raw_alpha[offset..offset + final_w as usize]);
            }

            let built = RasterRun {
                width: final_w,
                height: out_h,
                alpha: Arc::from(tight),
            };
            if self.run_count >= MAX_CACHED_RUNS {
                self.runs.clear();
                self.run_count = 0;
            }
            self.runs
                .entry(spec)
                .or_default()
                .insert(text.to_owned(), built.clone());
            self.run_count += 1;
            built
        }
    }

    pub(super) fn render_run(
        role: FontRole,
        px_height: u32,
        text: &str,
        prefer_tc: bool,
    ) -> RasterRun {
        static CACHE: OnceLock<Mutex<FontCache>> = OnceLock::new();
        let guard = CACHE.get_or_init(|| Mutex::new(FontCache::new()));
        guard
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .render(role, px_height, text, prefer_tc)
    }
}

#[cfg(test)]
mod font_engine_tests {
    use super::{FontRole, ellipsize, is_kinsoku_closing, measure_text, rasterize_text, wrap_text};

    #[test]
    fn truetype_rasterization_produces_antialiased_ui_and_mono_runs() {
        let ui_run = rasterize_text(FontRole::UiSemibold, 20, "PegasusVI Settings");
        assert!(ui_run.width >= 90, "unexpected UI width: {}", ui_run.width);
        assert!(
            ui_run.height >= 18,
            "unexpected UI height: {}",
            ui_run.height
        );
        let inked = ui_run.alpha.iter().filter(|&&a| a > 0).count();
        let antialiased = ui_run.alpha.iter().filter(|&&a| a > 0 && a < 255).count();
        assert!(inked > 100, "rasterized bitmap must contain ink");
        assert!(antialiased > 20, "rasterized bitmap must be anti-aliased");

        let mono_run = rasterize_text(FontRole::MonoSemibold, 18, "120.5 FPS");
        assert!(mono_run.width >= 50);
        assert!(mono_run.alpha.iter().any(|&a| a > 0 && a < 255));
    }

    #[test]
    fn monospace_figures_keep_identical_tabular_width() {
        let narrow = measure_text(FontRole::MonoRegular, 16, "111.1").0;
        let wide = measure_text(FontRole::MonoRegular, 16, "888.8").0;
        assert_eq!(narrow, wide, "monospace telemetry numerals must align");
    }

    #[test]
    fn european_diacritics_and_cjk_scripts_render_with_ink() {
        for sample in ["Français", "Türkçe", "Łódź", "简体中文设置", "繁體中文設定"]
        {
            let run = rasterize_text(FontRole::UiRegular, 18, sample);
            assert!(run.width > 20, "sample {sample:?} width {}", run.width);
            let has_opaque_ink = run.alpha.iter().any(|&a| a > 128);
            assert!(has_opaque_ink, "sample {sample:?} lacked opaque ink");
        }
    }

    // Verifies Latin ellipsis truncation and pixel-bounded line wrapping.
    #[test]
    fn ellipsize_and_latin_wrap_obey_pixel_limit() {
        let sentence =
            "Global illumination quality controls bounce light accuracy across the world";
        let shortened = ellipsize(FontRole::UiRegular, 16, sentence, 180);
        assert!(shortened.ends_with("..."));
        assert!(measure_text(FontRole::UiRegular, 16, &shortened).0 <= 180);

        let lines = wrap_text(FontRole::UiRegular, 16, sentence, 220);
        assert!(lines.len() >= 2);
        for line in &lines {
            assert!(measure_text(FontRole::UiRegular, 16, line).0 <= 220);
        }
    }

    #[test]
    fn cjk_wrapping_fills_lines_keeps_latin_intact_and_avoids_leading_closing_marks() {
        let zh = "将流式纹理整体降低 1 或 2 级：每级节省约 75% 的近景纹理显存，适合显存吃紧时使用（见 F2 面板）。";
        let budget = 300;
        let lines = wrap_text(FontRole::UiRegular, 14, zh, budget);
        assert!(lines.len() >= 2, "{lines:?}");
        for (idx, line) in lines.iter().enumerate() {
            let px_w = measure_text(FontRole::UiRegular, 14, line).0;
            assert!(px_w <= budget, "{line:?} measured {px_w}px > {budget}px");
            assert!(
                !line.starts_with(is_kinsoku_closing)
                    && !line.starts_with(' ')
                    && !line.ends_with(' '),
                "bad line boundaries: {line:?}"
            );
            assert!(
                idx + 1 == lines.len() || px_w + 2 * 14 + 8 > budget,
                "non-final line {line:?} too short ({px_w}px / {budget}px)"
            );
        }
        let rejoined: String = lines.concat().chars().filter(|&c| c != ' ').collect();
        let expected: String = zh.chars().filter(|&c| c != ' ').collect();
        assert_eq!(rejoined, expected);

        let mixed = "并在模型旁放置nvngx_dlssd.dll；实时生效（见面板）。关闭时与之前一致。";
        for width_cap in (120..=260).step_by(7) {
            let wrapped = wrap_text(FontRole::UiRegular, 14, mixed, width_cap);
            assert!(
                wrapped.iter().any(|l| l.contains("nvngx_dlssd.dll")),
                "filename split at {width_cap}px: {wrapped:?}"
            );
            assert!(
                wrapped.iter().all(|l| !l.starts_with(is_kinsoku_closing)
                    && measure_text(FontRole::UiRegular, 14, l).0 <= width_cap),
                "wrap violation at {width_cap}px: {wrapped:?}"
            );
        }
    }
}
