//! Draw straight-alpha pixels directly from the launcher's pre-sized ICO bitmaps.
//! The 256 px PNG and the 1-bit legacy masks are not needed for menu headers.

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
    let Some((n, pixels)) = frame(ico, size as usize) else {
        return;
    };
    // ICO DIB scanlines run bottom-up and store blue first.
    let sample = |u: usize, v: usize| {
        let i = 4 * ((n - 1 - v) * n + u);
        (
            [pixels[i + 2], pixels[i + 1], pixels[i]],
            pixels[i + 3] as f32 / 255.,
        )
    };
    if n == size as usize {
        for v in 0..n {
            for u in 0..n {
                let (rgb, a) = sample(u, v);
                if a > 0. {
                    plot(x + u as i32, y + v as i32, rgb, a);
                }
            }
        }
        return;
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
                plot(
                    x + dx,
                    y + dy,
                    rgb.map(|v| (v / alpha).round() as u8),
                    alpha.min(1.),
                );
            }
        }
    }
}
