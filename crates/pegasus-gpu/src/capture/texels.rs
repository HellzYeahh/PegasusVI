//! Dumped targets as pictures and numbers: the host format's texels turned
//! into 8-bit RGBA (8-bit colour as it is; everything else scaled so it
//! shows its structure), with what the values hold, and the counts kept of
//! 24-bit depth planes and stencil planes.

/// Decodes an IEEE half-precision value.
pub(crate) fn half_float(bits: u16) -> f32 {
    let negative = bits & 0x8000 != 0;
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f32::from(bits & 0x3ff);
    let magnitude = match exponent {
        0 => fraction * 2f32.powi(-24),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + fraction / 1024.0) * 2f32.powi(e - 15),
    };
    if negative { -magnitude } else { magnitude }
}

/// An unsigned float with a 5-bit exponent above `mantissa_bits` bits of
/// mantissa: the 11- and 10-bit channels of R11G11B10_FLOAT.
pub(crate) fn packed_float(bits: u32, mantissa_bits: u32) -> f32 {
    let steps = (1u32 << mantissa_bits) as f32;
    let exponent = (bits >> mantissa_bits) & 0x1f;
    let mantissa = (bits & ((1 << mantissa_bits) - 1)) as f32;
    match exponent {
        0 => mantissa / steps * 2f32.powi(-14),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + mantissa / steps) * 2f32.powi(e as i32 - 15),
    }
}

fn word16(texel: &[u8], index: usize) -> u16 {
    u16::from_le_bytes([texel[2 * index], texel[2 * index + 1]])
}

fn word32(texel: &[u8], index: usize) -> u32 {
    let at = 4 * index;
    u32::from_le_bytes([texel[at], texel[at + 1], texel[at + 2], texel[at + 3]])
}

fn float32(texel: &[u8], index: usize) -> f32 {
    f32::from_bits(word32(texel, index))
}

/// Reads one texel's channels as numbers (a single channel repeated).
type Channels = fn(&[u8]) -> [f32; 3];

/// How a host format (`DXGI_FORMAT` value) is turned into a picture.
enum Layout {
    /// 8-bit RGBA, taken as it is.
    RgbaBytes,
    /// 8-bit BGRA, swapped.
    BgraBytes,
    /// Any other format the dump reads: bytes a texel and how to read them.
    Numbers(usize, Channels),
}

fn layout(format: u32) -> Option<Layout> {
    let numbers = |bytes: usize, read: Channels| Some(Layout::Numbers(bytes, read));
    match format {
        27..=32 => Some(Layout::RgbaBytes),
        // B8G8R8A8 and B8G8R8X8; 89 (R10G10B10_XR_BIAS_A2) is read as numbers.
        87 | 88 | 90..=93 => Some(Layout::BgraBytes),
        23..=25 | 89 => numbers(4, |t| {
            let w = word32(t, 0);
            [w & 0x3ff, (w >> 10) & 0x3ff, (w >> 20) & 0x3ff].map(|c| c as f32)
        }),
        26 => numbers(4, |t| {
            let w = word32(t, 0);
            [
                packed_float(w & 0x7ff, 6),
                packed_float((w >> 11) & 0x7ff, 6),
                packed_float(w >> 22, 5),
            ]
        }),
        9..=10 => numbers(8, |t| [0, 1, 2].map(|i| half_float(word16(t, i)))),
        11..=14 => numbers(8, |t| [0, 1, 2].map(|i| f32::from(word16(t, i)))),
        33..=34 => numbers(4, |t| {
            [half_float(word16(t, 0)), half_float(word16(t, 1)), 0.0]
        }),
        1..=2 => numbers(16, |t| [0, 1, 2].map(|i| float32(t, i))),
        15..=16 => numbers(8, |t| [float32(t, 0), float32(t, 1), 0.0]),
        35..=38 => numbers(4, |t| {
            [f32::from(word16(t, 0)), f32::from(word16(t, 1)), 0.0]
        }),
        48..=52 => numbers(2, |t| [f32::from(t[0]), f32::from(t[1]), 0.0]),
        // One channel (depth planes too), shown as grey.
        39..=43 => numbers(4, |t| [float32(t, 0); 3]),
        19..=22 => numbers(8, |t| [float32(t, 0); 3]),
        44..=47 => numbers(4, |t| [(word32(t, 0) & 0x00ff_ffff) as f32; 3]),
        53..=54 => numbers(2, |t| [half_float(word16(t, 0)); 3]),
        55..=59 => numbers(2, |t| [f32::from(word16(t, 0)); 3]),
        60..=65 => numbers(1, |t| [f32::from(t[0]); 3]),
        _ => None,
    }
}

/// Formats of one channel, scaled from their lowest value to their highest
/// (the others from 0 to their highest).
fn single_channel(format: u32) -> bool {
    matches!(format, 19..=22 | 39..=47 | 53..=65)
}

/// Float colour (scene light), shown through a cube root: scaled linearly a
/// night scene under one lamp comes out black.
fn cube_rooted(format: u32) -> bool {
    matches!(format, 1..=2 | 9..=10 | 26)
}

/// What a target read as numbers holds.
#[derive(Debug, PartialEq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) struct Values {
    pub(super) low: f32,
    pub(super) high: f32,
    /// Texels with a finite channel above `low`, in percent.
    pub(super) nonzero_percent: f32,
    pub(super) nan_percent: f32,
    pub(super) infinite_percent: f32,
}

/// An R32_UINT target read as packed light (R9G9B9E5) and as plain words.
#[derive(Debug, PartialEq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) struct Words {
    /// Texels with any bit set, in percent.
    pub(super) nonzero_bits_percent: f32,
    /// The highest channel of the packed reading.
    pub(super) packed_high: f32,
    /// Words that are 0, 1 to 15, 16 to 255, up to 24 bits, larger, all ones.
    pub(super) classes: [usize; 6],
    pub(super) highest_below_ones: u32,
}

/// A target turned into a picture.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) struct Picture {
    pub(crate) rgba: Vec<u8>,
    /// For formats read as numbers.
    pub(super) values: Option<Values>,
    /// For small float colour targets (16 texels or fewer): every texel's
    /// four channels.
    pub(super) texels: Vec<(usize, usize, [f32; 4])>,
    /// For R32_UINT (format 42).
    pub(super) words: Option<Words>,
}

/// The texels of `rows` (`pitch` bytes apart) in host format `format` as
/// 8-bit RGBA, `None` for a format the dump does not read. A texel with a
/// NaN channel is magenta, one with an infinite channel cyan.
pub(crate) fn picture(
    format: u32,
    across: usize,
    down: usize,
    pitch: usize,
    rows: &[u8],
) -> Option<Picture> {
    let layout = layout(format)?;
    let bpp = match layout {
        Layout::Numbers(size, _) => size,
        Layout::RgbaBytes | Layout::BgraBytes => 4,
    };
    if !super::rows_fit(across, down, bpp, pitch, rows.len()) {
        return None;
    }
    let texel_at = |x: usize, y: usize, size: usize| &rows[y * pitch + x * size..][..size];
    let mut rgba = Vec::with_capacity(across.checked_mul(down)?.checked_mul(4)?);
    let (size, read) = match layout {
        Layout::Numbers(size, read) => (size, read),
        eight_bit => {
            let swap = matches!(eight_bit, Layout::BgraBytes);
            for y in 0..down {
                for x in 0..across {
                    let t = texel_at(x, y, 4);
                    if swap {
                        rgba.extend([t[2], t[1], t[0], 255]);
                    } else {
                        rgba.extend([t[0], t[1], t[2], 255]);
                    }
                }
            }
            return Some(Picture {
                rgba,
                values: None,
                texels: Vec::new(),
                words: None,
            });
        }
    };
    let numbers: Vec<[f32; 3]> = (0..down)
        .flat_map(|y| (0..across).map(move |x| (x, y)))
        .map(|(x, y)| read(texel_at(x, y, size)))
        .collect();
    let finite = || numbers.iter().flatten().copied().filter(|c| c.is_finite());
    let (low, high) = if single_channel(format) {
        finite().fold((f32::MAX, f32::MIN), |(lo, hi), c| (lo.min(c), hi.max(c)))
    } else {
        (0.0, finite().fold(0.0f32, f32::max))
    };
    let span = (high - low).max(1e-20);
    let percent = |count: usize| count as f32 * 100.0 / numbers.len().max(1) as f32;
    let with = |test: fn(f32) -> bool| {
        numbers
            .iter()
            .filter(|n| n.iter().any(|&c| test(c)))
            .count()
    };
    let above = numbers
        .iter()
        .filter(|n| n.iter().any(|&c| c.is_finite() && c > low))
        .count();
    let values = Values {
        low,
        high,
        nonzero_percent: percent(above),
        nan_percent: percent(with(f32::is_nan)),
        infinite_percent: percent(with(f32::is_infinite)),
    };

    let mut texels = Vec::new();
    if matches!(format, 1..=2 | 9..=10) && across * down <= 16 {
        for y in 0..down {
            for x in 0..across {
                let t = texel_at(x, y, size);
                let four = if size == 16 {
                    [0, 1, 2, 3].map(|i| float32(t, i))
                } else {
                    [0, 1, 2, 3].map(|i| half_float(word16(t, i)))
                };
                texels.push((x, y, four));
            }
        }
    }

    let words = (format == 42).then(|| {
        let mut any_bits = 0usize;
        let mut packed_high = 0f32;
        let mut classes = [0usize; 6];
        let mut highest_below_ones = 0u32;
        for y in 0..down {
            for x in 0..across {
                let w = word32(texel_at(x, y, 4), 0);
                any_bits += usize::from(w != 0);
                let scale = 2f32.powi((w >> 27) as i32 - 24);
                for channel in 0..3 {
                    packed_high = packed_high.max(((w >> (9 * channel)) & 0x1ff) as f32 * scale);
                }
                let class = match w {
                    0 => 0,
                    1..=15 => 1,
                    16..=255 => 2,
                    256..=0x00ff_ffff => 3,
                    u32::MAX => 5,
                    _ => 4,
                };
                classes[class] += 1;
                if w != u32::MAX {
                    highest_below_ones = highest_below_ones.max(w);
                }
            }
        }
        Words {
            nonzero_bits_percent: any_bits as f32 * 100.0 / (across * down).max(1) as f32,
            packed_high,
            classes,
            highest_below_ones,
        }
    });

    let curve = cube_rooted(format);
    for n in &numbers {
        if n.iter().any(|c| c.is_nan()) {
            rgba.extend([255, 0, 255, 255]);
        } else if n.iter().any(|c| c.is_infinite()) {
            rgba.extend([0, 255, 255, 255]);
        } else {
            let [r, g, b] = n.map(|c| {
                let t = ((c - low) / span).clamp(0.0, 1.0);
                ((if curve { t.cbrt() } else { t }) * 255.0) as u8
            });
            rgba.extend([r, g, b, 255]);
        }
    }
    Some(Picture {
        rgba,
        values: Some(values),
        texels,
        words,
    })
}

/// Most common first: `(distinct values, up to `keep` of (value, count))`.
/// Values of equal count come lowest first.
#[cfg(any(feature = "diagnostics", test))]
fn most_common(
    counts: std::collections::HashMap<u32, u32>,
    keep: usize,
) -> (usize, Vec<(u32, u32)>) {
    let mut ranked: Vec<(u32, u32)> = counts.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let distinct = ranked.len();
    ranked.truncate(keep);
    (distinct, ranked)
}

/// A 24-bit depth plane read back as 32-bit words: its depth values (low 24
/// bits) and its top bytes, each as (distinct values, the 12 most common).
#[cfg(any(feature = "diagnostics", test))]
pub(super) fn depth24_counts(
    across: usize,
    down: usize,
    pitch: usize,
    rows: &[u8],
) -> ((usize, Vec<(u32, u32)>), (usize, Vec<(u32, u32)>)) {
    let mut depths = std::collections::HashMap::<u32, u32>::new();
    let mut tops = std::collections::HashMap::<u32, u32>::new();
    for y in 0..down {
        for chunk in rows[y * pitch..][..across * 4].chunks_exact(4) {
            let w = word32(chunk, 0);
            *depths.entry(w & 0x00ff_ffff).or_insert(0) += 1;
            *tops.entry(w >> 24).or_insert(0) += 1;
        }
    }
    (most_common(depths, 12), most_common(tops, 12))
}

/// A stencil plane: the 16 most common values (value, texels), the texels
/// having each bit, and the box (left, top, right, bottom) of the texels
/// with bit 3 (0x08; `u32::MAX, u32::MAX, 0, 0` when none has it).
#[cfg(any(feature = "diagnostics", test))]
pub(super) struct Stencil {
    pub(super) values: Vec<(usize, u32)>,
    pub(super) bits: [u32; 8],
    pub(super) bit3_box: [u32; 4],
}

/// Counts a stencil plane of one byte a texel; the last row may stop at
/// `width` bytes.
#[cfg(any(feature = "diagnostics", test))]
pub(super) fn stencil_counts(across: usize, down: usize, pitch: usize, rows: &[u8]) -> Stencil {
    let mut per_value = [0u32; 256];
    let mut bits = [0u32; 8];
    let mut bit3_box = [u32::MAX, u32::MAX, 0, 0];
    for y in 0..down {
        for (x, &v) in rows[y * pitch..][..across].iter().enumerate() {
            per_value[usize::from(v)] += 1;
            for (bit, count) in bits.iter_mut().enumerate() {
                *count += u32::from((v >> bit) & 1);
            }
            if v & 0x08 != 0 {
                let (x, y) = (x as u32, y as u32);
                bit3_box = [
                    bit3_box[0].min(x),
                    bit3_box[1].min(y),
                    bit3_box[2].max(x),
                    bit3_box[3].max(y),
                ];
            }
        }
    }
    let mut values: Vec<(usize, u32)> = per_value
        .iter()
        .enumerate()
        .filter(|(_, n)| **n != 0)
        .map(|(v, n)| (v, *n))
        .collect();
    values.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    values.truncate(16);
    Stencil {
        values,
        bits,
        bit3_box,
    }
}

/// `PEGASUS_DUMP_RAW`'s list of `<width>x<height>` sizes; entries that do
/// not parse are left out (an empty result means every size).
#[cfg(any(feature = "diagnostics", test))]
pub(super) fn raw_sizes(text: &str) -> Vec<(u64, u32)> {
    text.split(',')
        .filter_map(|entry| {
            let (w, h) = entry.trim().split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?))
        })
        .collect()
}

/// Whether a target of `width` x `height` is written raw, given the parsed
/// switch (`None`: unset).
#[cfg(any(feature = "diagnostics", test))]
pub(super) fn raw_size_wanted(sizes: Option<&[(u64, u32)]>, width: u64, height: u32) -> bool {
    match sizes {
        None => false,
        Some([]) => true,
        Some(list) => list.contains(&(width, height)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halves(values: [u16; 4]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn half_and_packed_floats() {
        assert_eq!(half_float(0x3c00), 1.0);
        assert_eq!(half_float(0xc000), -2.0);
        assert_eq!(half_float(0x0001), 2f32.powi(-24));
        assert!(half_float(0x7c00).is_infinite());
        assert!(half_float(0x7e00).is_nan());
        // 11-bit: exponent 15, mantissa 0 is 1.0; 10-bit the same.
        assert_eq!(packed_float(15 << 6, 6), 1.0);
        assert_eq!(packed_float(15 << 5, 5), 1.0);
        assert_eq!(packed_float((16 << 6) | 32, 6), 3.0);
        assert_eq!(packed_float(1, 6), 2f32.powi(-14) / 64.0);
        assert!(packed_float(31 << 6, 6).is_infinite());
        assert!(packed_float((31 << 5) | 1, 5).is_nan());
    }

    #[test]
    fn eight_bit_colour_is_taken_as_is() {
        let rows = [
            1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 9, 10, 11, 12, 13, 14, 15, 16, 0, 0, 0, 0,
        ];
        let p = picture(28, 2, 2, 12, &rows).unwrap();
        assert_eq!(
            p.rgba,
            [1, 2, 3, 255, 5, 6, 7, 255, 9, 10, 11, 255, 13, 14, 15, 255]
        );
        assert!(p.values.is_none());
        let p = picture(87, 2, 2, 12, &rows).unwrap();
        assert_eq!(
            p.rgba,
            [3, 2, 1, 255, 7, 6, 5, 255, 11, 10, 9, 255, 15, 14, 13, 255]
        );
    }

    #[test]
    fn every_format_family_is_read() {
        let read = [
            1, 2, 9, 10, 11, 14, 15, 16, 19, 22, 23, 25, 26, 27, 32, 33, 34, 35, 38, 39, 43, 44,
            47, 48, 52, 53, 54, 55, 59, 60, 65, 87, 88, 89, 90, 93,
        ];
        for format in read {
            assert!(layout(format).is_some(), "format {format}");
        }
        for format in [0, 3, 8, 17, 18, 66, 70, 86, 94, 95, 98] {
            assert!(layout(format).is_none(), "format {format}");
        }
    }

    #[test]
    fn float_colour_scaled_by_its_highest_through_a_cube_root() {
        // Four R16G16B16A16_FLOAT texels: 8.0, 1.0, NaN and infinity in red.
        let mut bytes = Vec::new();
        for red in [0x4800u16, 0x3c00, 0x7e00, 0x7c00] {
            bytes.extend(halves([red, 0, 0, 0x3c00]));
        }
        let p = picture(10, 4, 1, 32, &bytes).unwrap();
        // 8.0 is the highest finite: white red; 1.0 is cbrt(1/8) = 0.5.
        assert_eq!(&p.rgba[..8], &[255, 0, 0, 255, 127, 0, 0, 255]);
        assert_eq!(&p.rgba[8..], &[255, 0, 255, 255, 0, 255, 255, 255]);
        let v = p.values.unwrap();
        assert_eq!((v.low, v.high), (0.0, 8.0));
        assert_eq!(
            (v.nonzero_percent, v.nan_percent, v.infinite_percent),
            (50.0, 25.0, 25.0)
        );
        // Four texels or fewer: each texel's four channels.
        assert_eq!(p.texels.len(), 4);
        assert_eq!(p.texels[1], (1, 0, [1.0, 0.0, 0.0, 1.0]));
        assert!(p.words.is_none());
    }

    #[test]
    fn single_channel_scaled_from_low_to_high() {
        // R32_FLOAT: 2, 4, 6 and 3.
        let rows: Vec<u8> = [2.0f32, 4.0, 6.0, 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let p = picture(41, 4, 1, 16, &rows).unwrap();
        let grey: Vec<u8> = p.rgba.chunks(4).map(|t| t[0]).collect();
        assert_eq!(grey, [0, 127, 255, 63]);
        assert!(
            p.rgba
                .chunks(4)
                .all(|t| t[0] == t[1] && t[1] == t[2] && t[3] == 255)
        );
        let v = p.values.unwrap();
        assert_eq!((v.low, v.high, v.nonzero_percent), (2.0, 6.0, 75.0));
        assert!(p.texels.is_empty());
    }

    #[test]
    fn depth24_reads_the_low_24_bits() {
        // D24_UNORM_S8_UINT words: depth 0x800000 with top 0x01, and 0.
        let rows: Vec<u8> = [0x0180_0000u32, 0, 0x0180_0000, 0x0180_0000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let p = picture(45, 2, 2, 8, &rows).unwrap();
        let grey: Vec<u8> = p.rgba.chunks(4).map(|t| t[0]).collect();
        assert_eq!(grey, [255, 0, 255, 255]);
        let (depths, tops) = depth24_counts(2, 2, 8, &rows);
        assert_eq!(depths, (2, vec![(0x80_0000, 3), (0, 1)]));
        assert_eq!(tops, (2, vec![(1, 3), (0, 1)]));
    }

    #[test]
    fn depth24_keeps_the_twelve_most_common() {
        let words: Vec<u32> = (0..20u32)
            .flat_map(|v| std::iter::repeat_n(v, (v + 1) as usize))
            .collect();
        let rows: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (depths, tops) = depth24_counts(words.len(), 1, rows.len(), &rows);
        assert_eq!(depths.0, 20);
        assert_eq!(depths.1.len(), 12);
        assert_eq!(depths.1[0], (19, 20));
        assert_eq!(depths.1[11], (8, 9));
        assert_eq!(tops, (1, vec![(0, words.len() as u32)]));
    }

    #[test]
    fn r10g10b10_and_r11g11b10() {
        let w = 1023u32 | (512 << 10);
        let p = picture(24, 1, 1, 4, &w.to_le_bytes()).unwrap();
        assert_eq!(&p.rgba[..], &[255, 127, 0, 255]);
        // R11G11B10: red 1.0, green 8.0, blue 0 (cube root).
        let w = (15u32 << 6) | ((18u32 << 6) << 11);
        let p = picture(26, 1, 1, 4, &w.to_le_bytes()).unwrap();
        assert_eq!(&p.rgba[..], &[127, 255, 0, 255]);
    }

    #[test]
    fn packed_light_and_word_classes() {
        let words = [
            0u32,
            7,
            200,
            0x4321,
            0x0100_0000,
            u32::MAX,
            (25 << 27) | 3 | (5 << 9),
        ];
        let rows: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let p = picture(42, words.len(), 1, rows.len(), &rows).unwrap();
        let w = p.words.unwrap();
        assert_eq!(w.classes, [1, 1, 1, 1, 2, 1]);
        assert_eq!(w.highest_below_ones, (25 << 27) | 3 | (5 << 9));
        assert!((w.nonzero_bits_percent - 600.0 / 7.0).abs() < 1e-4);
        // All ones: exponent 31 gives 2^7 times 511.
        assert_eq!(w.packed_high, 511.0 * 128.0);
    }

    #[test]
    fn stencil_values_bits_and_box() {
        // 3x2 with pitch 4: values 8 at (1,0) and (2,1), 1 elsewhere.
        let rows = [1, 8, 1, 0xee, 1, 1, 8];
        let s = stencil_counts(3, 2, 4, &rows);
        assert_eq!(s.values, vec![(1, 4), (8, 2)]);
        assert_eq!(s.bits, [4, 0, 0, 2, 0, 0, 0, 0]);
        assert_eq!(s.bit3_box, [1, 0, 2, 1]);
        let none = stencil_counts(2, 1, 2, &[0, 2]);
        assert_eq!(none.bit3_box, [u32::MAX, u32::MAX, 0, 0]);
        assert_eq!(none.values, vec![(0, 1), (2, 1)]);
        let many: Vec<u8> = (0..40).collect();
        assert_eq!(stencil_counts(40, 1, 40, &many).values.len(), 16);
    }

    #[test]
    fn raw_switch_sizes() {
        assert_eq!(
            raw_sizes("1488x832, 744x416"),
            vec![(1488, 832), (744, 416)]
        );
        assert_eq!(raw_sizes("all"), vec![]);
        assert_eq!(raw_sizes(""), vec![]);
        assert_eq!(raw_sizes("10x5,junk,3x"), vec![(10, 5)]);
        assert!(!raw_size_wanted(None, 10, 5));
        assert!(raw_size_wanted(Some(&[]), 10, 5));
        assert!(raw_size_wanted(Some(&[(10, 5)]), 10, 5));
        assert!(!raw_size_wanted(Some(&[(10, 5)]), 5, 10));
    }
}
