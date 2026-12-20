//! Host TrueType outline extraction via Windows GDI (`GetGlyphOutlineW`).
//!
//! Queries native unhinted quadratic-spline glyph curves directly into
//! em-normalized coordinates without rasterizing bitmaps.

use windows_sys::Win32::Graphics::Gdi as gdi;

use pegasus_formats::gfx::{Contour, Edge};

use super::{EmCoord, GlyphOutline};

/// Em height in pixels requested from GDI when sampling glyph outlines.
const OUTLINE_EM_HEIGHT: i32 = 1024;
/// Upper safety cap on a single `GetGlyphOutlineW` response buffer (1 MiB).
const MAX_OUTLINE_BUFFER: u32 = 1024 * 1024;
/// Sentinel glyph index returned by `GetGlyphIndicesW` for missing code points.
const MISSING_GLYPH_INDEX: u16 = 0xffff;
/// Sentinel returned by `GetGlyphOutlineW` on failure (`GDI_ERROR`).
const GDI_OUTLINE_ERROR: u32 = u32::MAX;

/// Preferred font family search chains: bold UI letters first, symbol fallback second
/// (covering Wine/Proton hosts that ship Tahoma, DejaVu Sans, or MS Gothic).
const LETTER_FAMILIES: &[&str] = &["Segoe UI", "Tahoma"];
const SYMBOL_FAMILIES: &[&str] = &["Segoe UI Symbol", "DejaVu Sans", "MS Gothic"];

/// Loaded host font stack providing outlines for alphanumeric keys and special symbols.
pub(super) struct Fonts {
    slots: [Option<GdiFace>; 2],
}

impl Fonts {
    /// Opens the primary letter face and fallback symbol face on the current host.
    pub(super) fn open() -> Self {
        let primary = GdiFace::open_preferred(LETTER_FAMILIES);
        let symbols = GdiFace::open_preferred(SYMBOL_FAMILIES);
        Self {
            slots: [primary, symbols],
        }
    }

    /// Extracts the vector outline of `ch` from the first configured face containing it.
    pub(super) fn glyph(&self, ch: char) -> Option<GlyphOutline> {
        self.slots
            .iter()
            .flatten()
            .find_map(|face| face.extract_glyph(ch))
    }
}

/// RAII wrapper around a memory `HDC` with a bold TrueType `HFONT` selected into it.
struct GdiFace {
    hdc: gdi::HDC,
    hfont: gdi::HFONT,
    previous_obj: gdi::HGDIOBJ,
}

impl GdiFace {
    fn open_preferred(candidates: &[&str]) -> Option<Self> {
        for &family in candidates {
            if let Some(face) = Self::create_family(family)
                && face.matches_family_name(family)
            {
                return Some(face);
            }
        }
        candidates
            .first()
            .and_then(|&fallback| Self::create_family(fallback))
    }

    fn create_family(family: &str) -> Option<Self> {
        let wide_name: Vec<u16> = family.encode_utf16().chain(std::iter::once(0)).collect();
        let default_metric: i32 = 0;
        let default_style: u32 = 0;
        let charset = u32::from(gdi::DEFAULT_CHARSET);
        // SAFETY: Valid Win32 GDI lifecycle calls; `wide_name` is NUL-terminated for the call.
        unsafe {
            let hdc = gdi::CreateCompatibleDC(std::ptr::null_mut());
            if hdc.is_null() {
                return None;
            }
            let hfont = gdi::CreateFontW(
                -OUTLINE_EM_HEIGHT,
                default_metric,
                default_metric,
                default_metric,
                gdi::FW_BOLD as i32,
                default_style,
                default_style,
                default_style,
                charset,
                default_style,
                default_style,
                default_style,
                default_style,
                wide_name.as_ptr(),
            );
            if hfont.is_null() {
                gdi::DeleteDC(hdc);
                return None;
            }
            let previous_obj = gdi::SelectObject(hdc, hfont);
            Some(Self {
                hdc,
                hfont,
                previous_obj,
            })
        }
    }

    fn matches_family_name(&self, expected: &str) -> bool {
        let mut buf = [0u16; 64];
        // SAFETY: `buf` length matches the capacity parameter passed to `GetTextFaceW`.
        let chars_written =
            unsafe { gdi::GetTextFaceW(self.hdc, buf.len() as i32, buf.as_mut_ptr()) };
        if chars_written <= 0 {
            return false;
        }
        let count = (chars_written as usize).min(buf.len());
        let actual = String::from_utf16_lossy(&buf[..count]);
        actual.trim_end_matches('\0').eq_ignore_ascii_case(expected)
    }

    fn query_outline_bytes(
        &self,
        code_unit: u16,
        metrics: &mut gdi::GLYPHMETRICS,
        dest: Option<&mut [u8]>,
    ) -> u32 {
        let xform = identity_mat2();
        let format_flags = gdi::GGO_NATIVE | gdi::GGO_UNHINTED;
        let (cap, out_ptr) = match dest {
            Some(slice) => (slice.len() as u32, slice.as_mut_ptr().cast()),
            None => (0u32, std::ptr::null_mut()),
        };
        // SAFETY: `out_ptr` is null when `cap == 0` or valid for `cap` writable bytes.
        unsafe {
            gdi::GetGlyphOutlineW(
                self.hdc,
                u32::from(code_unit),
                format_flags,
                metrics as *mut gdi::GLYPHMETRICS,
                cap,
                out_ptr,
                &xform as *const gdi::MAT2,
            )
        }
    }

    fn extract_glyph(&self, ch: char) -> Option<GlyphOutline> {
        let mut utf16_buf = [0u16; 2];
        let encoded = ch.encode_utf16(&mut utf16_buf);
        if encoded.len() != 1 {
            return None;
        }
        let code_unit = encoded[0];

        let mut glyph_idx = MISSING_GLYPH_INDEX;
        // SAFETY: Queries glyph existence for a single BMP UTF-16 code unit.
        unsafe {
            gdi::GetGlyphIndicesW(
                self.hdc,
                &code_unit as *const u16,
                1,
                &mut glyph_idx as *mut u16,
                gdi::GGI_MARK_NONEXISTING_GLYPHS,
            );
        }
        if glyph_idx == MISSING_GLYPH_INDEX {
            return None;
        }

        let mut glyph_metrics = gdi::GLYPHMETRICS::default();
        let required_bytes = self.query_outline_bytes(code_unit, &mut glyph_metrics, None);
        if required_bytes == GDI_OUTLINE_ERROR || required_bytes > MAX_OUTLINE_BUFFER {
            return None;
        }

        let byte_len = usize::try_from(required_bytes).ok()?;
        let mut raw_outline = vec![0u8; byte_len];
        let copied =
            self.query_outline_bytes(code_unit, &mut glyph_metrics, Some(&mut raw_outline));
        if copied != required_bytes {
            return None;
        }

        let parsed_contours = decode_tt_polygons(&raw_outline)?;
        Some(GlyphOutline {
            contours: parsed_contours,
            advance_em: f64::from(glyph_metrics.gmCellIncX) / f64::from(OUTLINE_EM_HEIGHT),
        })
    }
}

impl Drop for GdiFace {
    fn drop(&mut self) {
        // SAFETY: Restores the original GDI font object before releasing `hfont` and `hdc`.
        unsafe {
            if !self.previous_obj.is_null() {
                gdi::SelectObject(self.hdc, self.previous_obj);
            }
            gdi::DeleteObject(self.hfont);
            gdi::DeleteDC(self.hdc);
        }
    }
}

const fn fixed_int(whole: i16) -> gdi::FIXED {
    gdi::FIXED {
        fract: 0,
        value: whole,
    }
}

const fn identity_mat2() -> gdi::MAT2 {
    gdi::MAT2 {
        eM11: fixed_int(1),
        eM12: fixed_int(0),
        eM21: fixed_int(0),
        eM22: fixed_int(1),
    }
}

/// Bounds-checked cursor for decoding `TTPOLYGONHEADER` + `TTPOLYCURVE` buffers.
struct OutlineStream<'buf> {
    slice: &'buf [u8],
    cursor: usize,
}

impl<'buf> OutlineStream<'buf> {
    const fn new(slice: &'buf [u8]) -> Self {
        Self { slice, cursor: 0 }
    }

    fn read_u16(&mut self) -> Option<u16> {
        let end = self.cursor.checked_add(2)?;
        let raw: [u8; 2] = self.slice.get(self.cursor..end)?.try_into().ok()?;
        self.cursor = end;
        Some(u16::from_le_bytes(raw))
    }

    fn read_u32(&mut self) -> Option<u32> {
        let end = self.cursor.checked_add(4)?;
        let raw: [u8; 4] = self.slice.get(self.cursor..end)?.try_into().ok()?;
        self.cursor = end;
        Some(u32::from_le_bytes(raw))
    }

    fn read_fixed_em(&mut self) -> Option<f64> {
        let raw = self.read_u32()? as i32;
        Some(f64::from(raw) / (65_536.0 * f64::from(OUTLINE_EM_HEIGHT)))
    }

    fn read_em_coord(&mut self) -> Option<EmCoord> {
        let x = self.read_fixed_em()?;
        let y = self.read_fixed_em()?;
        Some([x, y])
    }
}

/// Decodes a Windows GDI `GGO_NATIVE` outline buffer into closed em-space contours.
///
/// Each `TTPOLYGONHEADER` (16 bytes: `cb`, `dwType`, `pfxStart`) is followed by
/// `TTPOLYCURVE` segments (`wType`, `cpfx`, `apfx[cpfx]`). Quadratic TrueType
/// B-splines expand implied on-curve midpoints between adjacent off-curve controls.
fn decode_tt_polygons(raw: &[u8]) -> Option<Vec<Contour<EmCoord>>> {
    let mut contours_out = Vec::new();
    let mut poly_start = 0usize;

    while poly_start < raw.len() {
        let mut header = OutlineStream::new(raw.get(poly_start..)?);
        let poly_bytes = usize::try_from(header.read_u32()?).ok()?;
        if poly_bytes < 16 {
            return None;
        }
        let poly_end = poly_start.checked_add(poly_bytes)?;
        if poly_end > raw.len() {
            return None;
        }
        let _poly_type = header.read_u32()?;
        let start_pt = header.read_em_coord()?;

        let mut curves = OutlineStream::new(raw.get(poly_start + 16..poly_end)?);
        let mut segments: Vec<Edge<EmCoord>> = Vec::new();
        let mut current_pt = start_pt;

        while curves.cursor < curves.slice.len() {
            let prim_kind = u32::from(curves.read_u16()?);
            let pt_count = usize::from(curves.read_u16()?);
            let pts_bytes = pt_count.checked_mul(8)?;
            if curves.cursor.checked_add(pts_bytes)? > curves.slice.len() {
                return None;
            }
            let mut pts = Vec::with_capacity(pt_count);
            for _ in 0..pt_count {
                pts.push(curves.read_em_coord()?);
            }

            match prim_kind {
                gdi::TT_PRIM_LINE => {
                    for &p in &pts {
                        segments.push(Edge::Line(p));
                        current_pt = p;
                    }
                }
                gdi::TT_PRIM_QSPLINE => {
                    if pts.len() >= 2 {
                        let last_pair = pts.len() - 2;
                        for idx in 0..=last_pair {
                            let ctrl = pts[idx];
                            let next = pts[idx + 1];
                            let anchor = if idx == last_pair {
                                next
                            } else {
                                [(ctrl[0] + next[0]) * 0.5, (ctrl[1] + next[1]) * 0.5]
                            };
                            segments.push(Edge::Curve {
                                control: ctrl,
                                to: anchor,
                            });
                            current_pt = anchor;
                        }
                    }
                }
                _ => return None,
            }
        }

        if current_pt != start_pt {
            segments.push(Edge::Line(start_pt));
        }
        contours_out.push(Contour {
            start: start_pt,
            edges: segments,
        });
        poly_start = poly_end;
    }

    Some(contours_out)
}

#[cfg(test)]
mod tests {
    use pegasus_core::pad::fallback_key;
    use pegasus_formats::gfx::Edge;

    use super::super::{ICON_CATALOG, resolve_vk_label};
    use super::{Fonts, OUTLINE_EM_HEIGHT, decode_tt_polygons};

    fn pack_point_fx(px_x: i32, px_y: i32) -> [u8; 8] {
        let fx = (px_x << 16).to_le_bytes();
        let fy = (px_y << 16).to_le_bytes();
        [fx[0], fx[1], fx[2], fx[3], fy[0], fy[1], fy[2], fy[3]]
    }

    #[test]
    fn host_fonts_provide_valid_em_outlines_for_every_prompt_character() {
        let host = Fonts::open();
        let mut charset: Vec<char> = Vec::new();
        for &(_, ctrls) in ICON_CATALOG {
            for &ctrl in ctrls {
                if let Some(txt) = resolve_vk_label(fallback_key(ctrl)) {
                    charset.extend(txt.chars());
                }
            }
        }
        charset.extend("Mouse0123456789-=;,./`[]\\'".chars());
        charset.sort_unstable();
        charset.dedup();

        for ch in charset {
            let glyph = host
                .glyph(ch)
                .unwrap_or_else(|| panic!("missing host glyph for '{ch}'"));
            assert!(
                glyph.advance_em > 0.1 && glyph.advance_em < 1.5,
                "unexpected advance {} for '{ch}'",
                glyph.advance_em
            );
            assert!(!glyph.contours.is_empty(), "empty contours for '{ch}'");
            for path in &glyph.contours {
                for pt in path.points() {
                    assert!(
                        (-0.1..=glyph.advance_em + 0.1).contains(&pt[0]),
                        "x={} out of range for '{ch}'",
                        pt[0]
                    );
                    assert!(
                        (-0.4..=1.2).contains(&pt[1]),
                        "y={} out of range for '{ch}'",
                        pt[1]
                    );
                }
            }
        }
    }

    fn curve_seg(ctrl: [f64; 2], anchor: [f64; 2]) -> Edge<super::EmCoord> {
        Edge::Curve {
            control: ctrl,
            to: anchor,
        }
    }

    /// Validates quadratic TrueType B-spline midpoint expansion and contour closure.
    #[test]
    fn polygon_decoder_expands_qspline_midpoints_and_closes_contour() {
        let em = OUTLINE_EM_HEIGHT;
        let mut raw = Vec::new();
        // Header (16 B) + line (12 B) + 3-point qspline (28 B) = 56 B.
        raw.extend_from_slice(&56u32.to_le_bytes());
        raw.extend_from_slice(&24u32.to_le_bytes()); // TT_POLYGON_TYPE
        raw.extend_from_slice(&pack_point_fx(0, 0));
        // TT_PRIM_LINE (1), 1 point
        raw.extend_from_slice(&[1, 0, 1, 0]);
        raw.extend_from_slice(&pack_point_fx(em, 0));
        // TT_PRIM_QSPLINE (2), 3 points
        raw.extend_from_slice(&[2, 0, 3, 0]);
        raw.extend_from_slice(&pack_point_fx(em, em));
        raw.extend_from_slice(&pack_point_fx(0, em));
        raw.extend_from_slice(&pack_point_fx(0, em / 2));

        let decoded = decode_tt_polygons(&raw).expect("valid polygon");
        assert_eq!(decoded.len(), 1);
        let c = &decoded[0];
        assert_eq!(c.start, [0.0, 0.0]);
        assert_eq!(c.edges.len(), 4);
        assert_eq!(c.edges[0], Edge::Line([1.0, 0.0]));
        assert_eq!(c.edges[1], curve_seg([1.0, 1.0], [0.5, 1.0]));
        assert_eq!(c.edges[2], curve_seg([0.0, 1.0], [0.0, 0.5]));
        assert_eq!(c.edges[3], Edge::Line([0.0, 0.0]));
    }

    #[test]
    fn polygon_decoder_rejects_truncated_headers_and_overrunning_curves() {
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&64u32.to_le_bytes());
        truncated.extend_from_slice(&24u32.to_le_bytes());
        truncated.extend_from_slice(&pack_point_fx(0, 0));
        assert!(decode_tt_polygons(&truncated).is_none());

        // Curve declares 2 points inside a 28-byte polygon that only fits 1.
        let mut overrunning = Vec::new();
        overrunning.extend_from_slice(&28u32.to_le_bytes());
        overrunning.extend_from_slice(&24u32.to_le_bytes());
        overrunning.extend_from_slice(&pack_point_fx(0, 0));
        overrunning.extend_from_slice(&[1, 0, 2, 0]);
        overrunning.extend_from_slice(&pack_point_fx(1, 1));
        overrunning.extend_from_slice(&16u32.to_le_bytes());
        overrunning.extend_from_slice(&24u32.to_le_bytes());
        overrunning.extend_from_slice(&pack_point_fx(0, 0));
        assert!(decode_tt_polygons(&overrunning).is_none());
    }
}
