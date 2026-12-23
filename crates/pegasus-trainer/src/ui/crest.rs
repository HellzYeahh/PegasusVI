//! Draw straight-alpha pixels directly from the launcher's pre-sized ICO bitmaps.
//! The 256 px PNG and the 1-bit legacy masks are not needed for menu headers.

use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq)]
struct CrestTexel {
    dx: u16,
    dy: u16,
    rgb: [u8; 3],
    alpha: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CrestKey {
    ptr: usize,
    len: usize,
    size: u32,
}

const MAX_CACHED_SIZES: usize = 4;

static CREST_CACHE: Mutex<Vec<(CrestKey, Arc<[CrestTexel]>)>> = Mutex::new(Vec::new());

fn frame(ico: &[u8], size: usize) -> Option<(usize, &[u8])> {
    let header = ico.get(..6)?;
    if header[..4] != [0, 0, 1, 0] {
        return None;
    }
    let count = u16::from_le_bytes([header[4], header[5]]) as usize;
    let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
    ico.get(6..6 + 16 * count)?
        .chunks_exact(16)
        .filter_map(|entry| {
            let n = entry[0] as usize;
            if n == 0 || n != entry[1] as usize {
                return None;
            }
            let dib = ico.get(word(&entry[12..])..)?.get(..word(&entry[8..]))?;
            let h = dib.get(..40)?;
            if word(h) != 40
                || word(&h[4..]) != n
                || word(&h[8..]) != 2 * n
                || h[12..16] != [1, 0, 32, 0]
                || word(&h[16..]) != 0
            {
                return None;
            }
            Some((n, dib.get(40..40 + 4 * n * n)?))
        })
        .min_by_key(|&(n, _)| (n.abs_diff(size), n < size))
}

fn resample_uncached(ico: &[u8], size: i32) -> Option<Vec<CrestTexel>> {
    if size <= 0 || size > i32::from(u16::MAX) {
        return None;
    }
    let (n, pixels) = frame(ico, size as usize)?;
    // ICO DIB scanlines run bottom-up and store blue first.
    let sample = |u: usize, v: usize| {
        let i = 4 * ((n - 1 - v) * n + u);
        (
            [pixels[i + 2], pixels[i + 1], pixels[i]],
            pixels[i + 3] as f32 / 255.,
        )
    };
    let mut out = Vec::with_capacity((size as usize) * (size as usize));
    if n == size as usize {
        for v in 0..n {
            for u in 0..n {
                let (rgb, a) = sample(u, v);
                if a > 0. {
                    out.push(CrestTexel {
                        dx: u as u16,
                        dy: v as u16,
                        rgb,
                        alpha: a,
                    });
                }
            }
        }
        return Some(out);
    }

    // Bilinear filtering in premultiplied space keeps the thin rim free of halos.
    let axis = |p: i32| {
        let f = ((p as f32 + 0.5) * n as f32 / size as f32 - 0.5).clamp(0., (n - 1) as f32);
        let i = f as usize;
        [(i, 1. - f.fract()), ((i + 1).min(n - 1), f.fract())]
    };
    for dy in 0..size {
        let rows = axis(dy);
        for dx in 0..size {
            let mut rgb = [0.; 3];
            let mut alpha = 0.;
            for (u, wx) in axis(dx) {
                for (v, wy) in rows {
                    let (color, a) = sample(u, v);
                    let weight = wx * wy * a;
                    alpha += weight;
                    for c in 0..3 {
                        rgb[c] += color[c] as f32 * weight;
                    }
                }
            }
            if alpha > 0. {
                out.push(CrestTexel {
                    dx: dx as u16,
                    dy: dy as u16,
                    rgb: rgb.map(|v| (v / alpha).round() as u8),
                    alpha: alpha.min(1.),
                });
            }
        }
    }
    Some(out)
}

fn cached_texels(ico: &[u8], size: i32) -> Option<Arc<[CrestTexel]>> {
    let key = CrestKey {
        ptr: ico.as_ptr() as usize,
        len: ico.len(),
        size: size as u32,
    };
    {
        let mut cache = CREST_CACHE.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
            if pos != 0 {
                let entry = cache.remove(pos);
                cache.insert(0, entry);
            }
            return Some(Arc::clone(&cache[0].1));
        }
    }
    let decoded = Arc::<[CrestTexel]>::from(resample_uncached(ico, size)?);
    let mut cache = CREST_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
        return Some(Arc::clone(&cache[pos].1));
    }
    cache.insert(0, (key, Arc::clone(&decoded)));
    cache.truncate(MAX_CACHED_SIZES);
    Some(decoded)
}

/// Plot absolute coordinates with unpremultiplied RGB and coverage in 0..=1.
pub(super) fn draw(
    ico: &[u8],
    x: i32,
    y: i32,
    size: i32,
    mut plot: impl FnMut(i32, i32, [u8; 3], f32),
) {
    if size <= 0 || x.checked_add(size - 1).is_none() || y.checked_add(size - 1).is_none() {
        return;
    }
    let Some(texels) = cached_texels(ico, size) else {
        return;
    };
    for &px in texels.iter() {
        plot(x + i32::from(px.dx), y + i32::from(px.dy), px.rgb, px.alpha);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAUNCHER_ICON: &[u8] = include_bytes!("../../../../assets/pegasus.ico");

    #[test]
    fn cached_trainer_crest_matches_uncached_bit_exact() {
        for size in [32, 48, 64, 71, 96] {
            let expected: Vec<_> = resample_uncached(LAUNCHER_ICON, size)
                .unwrap()
                .into_iter()
                .map(|px| {
                    (
                        17 + i32::from(px.dx),
                        18 + i32::from(px.dy),
                        px.rgb,
                        px.alpha.to_bits(),
                    )
                })
                .collect();
            for pass in 0..2 {
                let mut got = Vec::new();
                draw(LAUNCHER_ICON, 17, 18, size, |x, y, rgb, alpha| {
                    got.push((x, y, rgb, alpha.to_bits()));
                });
                assert_eq!(
                    got, expected,
                    "trainer crest mismatch at {size}px pass={pass}"
                );
            }
        }
    }
}
