//! Clean-room Windows GDI ClearType TrueType font rasterizer with LRU run cache.
//! Uses `Bahnschrift` / `Segoe UI` for crisp geometric UI labels and
//! `Cascadia Mono` / `Consolas` for tabular coordinate/telemetry numbers.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use windows_sys::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLIP_DEFAULT_PRECIS,
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DEFAULT_PITCH,
    DIB_RGB_COLORS, DeleteDC, DeleteObject, FF_SWISS, FW_BOLD, FW_NORMAL, FW_SEMIBOLD,
    GetTextExtentPoint32W, HBITMAP, HDC, HFONT, OUT_TT_PRECIS, SelectObject, SetBkColor, SetBkMode,
    SetTextColor, TRANSPARENT, TextOutW,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FontFace {
    UiRegular,
    UiSemibold,
    UiBold,
    MonoSemibold,
}

#[derive(Debug, Clone)]
pub struct GlyphRun {
    pub width: u32,
    pub height: u32,
    pub alpha: Arc<[u8]>,
}

struct GdiFontCache {
    dc: HDC,
    dib: HBITMAP,
    bits: *mut u32,
    dib_w: i32,
    dib_h: i32,
    fonts: HashMap<(FontFace, u32), HFONT>,
    runs: HashMap<(FontFace, u32), HashMap<String, GlyphRun>>,
    run_count: usize,
}

// SAFETY: Access is serialized through a process-wide Mutex; Win32 GDI handles are owned exclusively.
unsafe impl Send for GdiFontCache {}

impl GdiFontCache {
    fn new() -> Self {
        let dc = unsafe { CreateCompatibleDC(std::ptr::null_mut()) };
        let mut s = Self {
            dc,
            dib: std::ptr::null_mut(),
            bits: std::ptr::null_mut(),
            dib_w: 0,
            dib_h: 0,
            fonts: HashMap::new(),
            runs: HashMap::new(),
            run_count: 0,
        };
        s.ensure_surface(1024, 96);
        s
    }

    fn ensure_surface(&mut self, w: i32, h: i32) {
        let need_w = w.max(256).min(2048);
        let need_h = h.max(64).min(256);
        if self.dib_w >= need_w && self.dib_h >= need_h && !self.dib.is_null() {
            return;
        }
        if !self.dib.is_null() {
            unsafe { DeleteObject(self.dib as _) };
            self.dib = std::ptr::null_mut();
            self.bits = std::ptr::null_mut();
        }
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: need_w,
                biHeight: -need_h, // top-down DIB
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..Default::default()
            },
            bmiColors: [Default::default()],
        };
        let mut raw_bits: *mut core::ffi::c_void = std::ptr::null_mut();
        let dib = unsafe {
            CreateDIBSection(
                self.dc,
                &bmi,
                DIB_RGB_COLORS,
                &mut raw_bits,
                std::ptr::null_mut(),
                0,
            )
        };
        if !dib.is_null() && !raw_bits.is_null() {
            unsafe { SelectObject(self.dc, dib as _) };
            self.dib = dib;
            self.bits = raw_bits.cast::<u32>();
            self.dib_w = need_w;
            self.dib_h = need_h;
        }
    }

    fn font_handle(&mut self, face: FontFace, px: u32) -> HFONT {
        if let Some(&h) = self.fonts.get(&(face, px)) {
            return h;
        }
        let (family, weight): (&str, i32) = match face {
            FontFace::UiRegular => ("Segoe UI", FW_NORMAL as i32),
            FontFace::UiSemibold => ("Segoe UI Semibold", FW_SEMIBOLD as i32),
            FontFace::UiBold => ("Segoe UI", FW_BOLD as i32),
            FontFace::MonoSemibold => ("Cascadia Mono", FW_SEMIBOLD as i32),
        };
        let wide: Vec<u16> = family.encode_utf16().chain(std::iter::once(0)).collect();
        let h = unsafe {
            CreateFontW(
                -(px as i32),
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                DEFAULT_CHARSET as u32,
                OUT_TT_PRECIS as u32,
                CLIP_DEFAULT_PRECIS as u32,
                ANTIALIASED_QUALITY as u32,
                (DEFAULT_PITCH | FF_SWISS) as u32,
                wide.as_ptr(),
            )
        };
        self.fonts.insert((face, px), h);
        h
    }

    fn rasterize(&mut self, face: FontFace, px: u32, text: &str) -> GlyphRun {
        let px = px.clamp(9, 72);
        if text.is_empty() || self.dc.is_null() {
            return GlyphRun {
                width: 0,
                height: px,
                alpha: Arc::from([]),
            };
        }
        if let Some(cached) = self
            .runs
            .get(&(face, px))
            .and_then(|bucket| bucket.get(text))
        {
            return cached.clone();
        }
        if self.run_count > 2048 {
            self.runs.clear();
            self.run_count = 0;
        }

        let wide: Vec<u16> = text.encode_utf16().collect();
        let hfont = self.font_handle(face, px);
        unsafe { SelectObject(self.dc, hfont as _) };

        let mut sz = windows_sys::Win32::Foundation::SIZE { cx: 0, cy: 0 };
        unsafe { GetTextExtentPoint32W(self.dc, wide.as_ptr(), wide.len() as i32, &mut sz) };
        let w = (sz.cx + 2).clamp(1, 2000);
        let h = (sz.cy + 2).clamp(px as i32, 240);
        self.ensure_surface(w, h);
        if self.bits.is_null() {
            return GlyphRun {
                width: w as u32,
                height: h as u32,
                alpha: Arc::from(vec![0u8; (w * h) as usize]),
            };
        }

        // Clear target rectangle to black before rendering white antialiased glyphs.
        let stride = self.dib_w as usize;
        for y in 0..h as usize {
            let row =
                unsafe { std::slice::from_raw_parts_mut(self.bits.add(y * stride), w as usize) };
            row.fill(0);
        }

        unsafe {
            SetBkMode(self.dc, TRANSPARENT as i32);
            SetBkColor(self.dc, 0x0000_0000);
            SetTextColor(self.dc, 0x00FF_FFFF);
            TextOutW(self.dc, 1, 0, wide.as_ptr(), wide.len() as i32);
        }

        let mut alpha = vec![0u8; (w * h) as usize];
        for y in 0..h as usize {
            let src = unsafe { std::slice::from_raw_parts(self.bits.add(y * stride), w as usize) };
            let dst = &mut alpha[y * w as usize..(y + 1) * w as usize];
            for (d, &px_val) in dst.iter_mut().zip(src.iter()) {
                let b = px_val & 0xFF;
                let g = (px_val >> 8) & 0xFF;
                let r = (px_val >> 16) & 0xFF;
                *d = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
            }
        }
        let run = GlyphRun {
            width: w as u32,
            height: h as u32,
            alpha: Arc::from(alpha),
        };
        self.runs
            .entry((face, px))
            .or_default()
            .insert(text.to_owned(), run.clone());
        self.run_count += 1;
        run
    }
}

impl Drop for GdiFontCache {
    fn drop(&mut self) {
        for &f in self.fonts.values() {
            if !f.is_null() {
                unsafe { DeleteObject(f as _) };
            }
        }
        if !self.dib.is_null() {
            unsafe { DeleteObject(self.dib as _) };
        }
        if !self.dc.is_null() {
            unsafe { DeleteDC(self.dc) };
        }
    }
}

fn cache() -> &'static Mutex<GdiFontCache> {
    static CACHE: OnceLock<Mutex<GdiFontCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(GdiFontCache::new()))
}

pub fn rasterize(face: FontFace, px: u32, text: &str) -> GlyphRun {
    cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .rasterize(face, px, text)
}

pub fn measure(face: FontFace, px: u32, text: &str) -> (u32, u32) {
    let run = rasterize(face, px, text);
    (run.width, run.height)
}

pub fn truncate(face: FontFace, px: u32, text: &str, max_w: u32) -> String {
    if measure(face, px, text).0 <= max_w || max_w < 16 {
        return text.to_owned();
    }
    let mut out = String::new();
    for ch in text.chars() {
        out.push(ch);
        let probe = format!("{out}...");
        if measure(face, px, &probe).0 > max_w {
            out.pop();
            break;
        }
    }
    format!("{out}...")
}
