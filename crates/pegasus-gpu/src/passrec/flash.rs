//! The flash detector (`PEGASUS_RECORD_FLASH=1`): rows of each shown picture
//! read back, reduced to block brightness, and a block that jumps for one
//! frame against steady neighbours taken for a flash.

use std::collections::VecDeque;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;

use super::settings::{AGREE, ALIGN, FLASH_BLOCKS, FLASH_COLUMNS, FLASH_ROWS, JUMP, SLOTS};
use super::tally::Tally;
use super::{TALLY, device, lock, settings};

/// A read-back buffer for one present's rows.
struct RowSlot {
    buffer: ID3D12Resource,
    capacity: u64,
    frame: u64,
    /// The submission that carries the row copies; 0 until it is sent.
    carried_by: u64,
    /// Rows copied and not read yet.
    waiting: bool,
    texels_wide: u32,
    format: u32,
    /// Bytes from one row to the next in the slot.
    row_step: u64,
}

/// The brightness of the latest frames read, to compare three in a row.
#[derive(Default)]
pub(super) struct Detector {
    /// Frame and block means, consecutive frames only.
    recent: VecDeque<(u64, Vec<f32>)>,
}

impl Detector {
    /// Frame `frame`'s block means: when it completes three consecutive
    /// frames, the middle one's flashing blocks and the highest score
    /// (`None` before that).
    pub(super) fn push(&mut self, frame: u64, means: Vec<f32>) -> Option<(u64, u32, f32)> {
        let follows = self
            .recent
            .back()
            .is_none_or(|(last, kept)| last + 1 == frame && kept.len() == means.len());
        if !follows {
            self.recent.clear();
        }
        self.recent.push_back((frame, means));
        if self.recent.len() > 3 {
            self.recent.pop_front();
        }
        if self.recent.len() < 3 {
            return None;
        }
        let (before, (middle, now), after) =
            (&self.recent[0].1, &self.recent[1], &self.recent[2].1);
        let mut flashing = 0u32;
        let mut top_score = 0f32;
        for ((b, n), a) in before.iter().zip(now).zip(after) {
            // Only where the frames on both sides agree (a NaN never does).
            let agree = (b - a).abs() < AGREE;
            if !agree {
                continue;
            }
            let (from_before, from_after) = ((n - b).abs(), (n - a).abs());
            top_score = top_score.max(from_before.min(from_after));
            if from_before > JUMP && from_after > JUMP {
                flashing += 1;
            }
        }
        Some((*middle, flashing, top_score))
    }
}

/// The detector's slots and history.
#[derive(Default)]
struct FlashState {
    slots: Vec<RowSlot>,
    /// The slot the present in hand copied into.
    in_hand: Option<usize>,
    detector: Detector,
    /// The warning about a format was given.
    warned: bool,
}

static FLASH: Mutex<Option<FlashState>> = Mutex::new(None);

/// Bytes a texel of the shown formats the detector reads.
pub(super) fn bytes_per_texel(format: u32) -> Option<u64> {
    const R16G16B16A16_FLOAT: u32 = 10;
    match format {
        R16G16B16A16_FLOAT => Some(8),
        // R10G10B10A2, R8G8B8A8 and its sRGB, B8G8R8A8 and its sRGB.
        24 | 28 | 29 | 87 | 91 => Some(4),
        _ => None,
    }
}

/// In the host's present list `own`, with `shown` (the picture presented)
/// where a copy can read it: [`FLASH_ROWS`] rows spread over it copied into
/// a read-back slot for `frame`. Whether they were.
pub(crate) fn rows(own: &ID3D12GraphicsCommandList, shown: &ID3D12Resource, frame: u64) -> bool {
    if !settings().is_some_and(|s| s.flash) {
        return false;
    }
    // SAFETY: the texture is alive.
    let desc = unsafe { shown.GetDesc() };
    let format = desc.Format.0 as u32;
    let mut held = lock(&FLASH);
    let sampler = held.get_or_insert_with(FlashState::default);
    sampler.in_hand = None;
    let Some(texel) = bytes_per_texel(format) else {
        if !sampler.warned {
            sampler.warned = true;
            tracing::warn!(
                format,
                "pass recorder: the flash detector does not read this presented format; it is off"
            );
        }
        return false;
    };
    let texels_wide = desc.Width as u32;
    let tall = desc.Height;
    if tall < FLASH_ROWS {
        return false;
    }
    let row_step = (u64::from(texels_wide) * texel).next_multiple_of(ALIGN);
    let needed = row_step * u64::from(FLASH_ROWS);
    let reusable = sampler
        .slots
        .iter()
        .position(|s| !s.waiting && s.capacity >= needed);
    let chosen = match reusable {
        Some(free) => free,
        None => {
            // A new slot, or a free one too small made again.
            let count = sampler.slots.len();
            let place = match count < SLOTS {
                true => Some(count),
                false => sampler.slots.iter().position(|s| !s.waiting),
            };
            let Some(place) = place else {
                TALLY.bump(Tally::RowsBusy);
                return false;
            };
            let made = device::buffer(
                D3D12_HEAP_TYPE_READBACK,
                needed,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let Some(buffer) = made else {
                return false;
            };
            let fresh = RowSlot {
                buffer,
                capacity: needed,
                frame,
                carried_by: 0,
                waiting: false,
                texels_wide,
                format,
                row_step,
            };
            match place == count {
                true => sampler.slots.push(fresh),
                false => sampler.slots[place] = fresh,
            }
            place
        }
    };
    let slot = &mut sampler.slots[chosen];
    slot.frame = frame;
    slot.carried_by = 0;
    slot.waiting = true;
    slot.texels_wide = texels_wide;
    slot.format = format;
    slot.row_step = row_step;
    for band in 0..FLASH_ROWS {
        // The middle row of each of FLASH_ROWS equal bands.
        let middle = (2 * band + 1) * tall / (2 * FLASH_ROWS);
        let one_row = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: row_step * u64::from(band),
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: desc.Format,
                Width: texels_wide,
                Height: 1,
                Depth: 1,
                RowPitch: row_step as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: the location borrows the buffer; it does not release it.
            pResource: unsafe { std::mem::transmute_copy(&slot.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: one_row,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above, for the shown picture.
            pResource: unsafe { std::mem::transmute_copy(shown) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let source_row = D3D12_BOX {
            left: 0,
            top: middle,
            front: 0,
            right: texels_wide,
            bottom: middle + 1,
            back: 1,
        };
        // SAFETY: the list is open; the picture is where a copy reads it;
        // the row lies inside it and inside the slot.
        unsafe { own.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&source_row)) };
    }
    sampler.in_hand = Some(chosen);
    TALLY.bump(Tally::RowsRead);
    true
}

/// The present list [`rows`] copied into was sent as submission `flown`
/// (0: it was run and waited for).
pub(crate) fn rows_sent(copied: bool, flown: u64) {
    if !copied {
        return;
    }
    let mut held = lock(&FLASH);
    let Some(sampler) = held.as_mut() else {
        return;
    };
    let Some(chosen) = sampler.in_hand.take() else {
        return;
    };
    sampler.slots[chosen].carried_by = match flown {
        0 => crate::host::started_through().max(1),
        n => n,
    };
}

/// A 16-bit float's value.
pub(super) fn half(bits: u16) -> f32 {
    let negative = bits & 0x8000 != 0;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let value = match exponent {
        // Subnormal: mantissa x 2^-24.
        0 => mantissa as f32 / 1024.0 / 16384.0,
        0x1f => f32::INFINITY,
        // Rebias 15 -> 127 and widen the mantissa 10 -> 23 bits.
        _ => f32::from_bits(((exponent + 112) << 23) | (mantissa << 13)),
    };
    if negative { -value } else { value }
}

/// The brightness (Rec. 709 weights) of one texel `p` of `format`.
pub(super) fn luma(format: u32, p: &[u8]) -> f32 {
    let weigh = |r: f32, g: f32, b: f32| 0.2126 * r + 0.7152 * g + 0.0722 * b;
    match format {
        28 | 29 => weigh(f32::from(p[0]), f32::from(p[1]), f32::from(p[2])) / 255.0,
        87 | 91 => weigh(f32::from(p[2]), f32::from(p[1]), f32::from(p[0])) / 255.0,
        // R10G10B10A2: three 10-bit channels from the low bits up.
        24 => {
            let packed = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
            let channel = |shift: u32| ((packed >> shift) & 0x3ff) as f32 / 1023.0;
            weigh(channel(0), channel(10), channel(20))
        }
        10 => {
            let channel = |i: usize| half(u16::from_le_bytes([p[2 * i], p[2 * i + 1]]));
            weigh(channel(0), channel(1), channel(2))
        }
        _ => 0.0,
    }
}

/// Block means of rows read back: bands of 4 rows by [`FLASH_COLUMNS`]
/// columns.
pub(super) fn block_means(
    read: &[u8],
    row_step: usize,
    texels_wide: usize,
    format: u32,
    texel: usize,
) -> Vec<f32> {
    let across = FLASH_COLUMNS as usize;
    let blocks = (FLASH_ROWS as usize / 4) * across;
    let mut sum = vec![0f32; blocks];
    let mut seen = vec![0u32; blocks];
    for row_no in 0..FLASH_ROWS as usize {
        let row = &read[row_no * row_step..];
        let first_block = (row_no / 4) * across;
        for column in 0..texels_wide {
            let block = first_block + column * across / texels_wide;
            sum[block] += luma(format, &row[column * texel..][..texel]);
            seen[block] += 1;
        }
    }
    sum.iter()
        .zip(&seen)
        .map(|(total, &n)| total / n.max(1) as f32)
        .collect()
}

/// The rows whose copies have run, read and compared: a flash's frame, its
/// blocks and its score, if one was found.
pub(super) fn poll() -> Option<(u64, u32, f32)> {
    let done_upto = crate::host::finished_through();
    let mut held = lock(&FLASH);
    let sampler = held.as_mut()?;
    let mut frames_read: Vec<(u64, Vec<f32>)> = Vec::new();
    for slot in sampler.slots.iter_mut() {
        if !slot.waiting || slot.carried_by == 0 || slot.carried_by > done_upto {
            continue;
        }
        slot.waiting = false;
        let Some(texel) = bytes_per_texel(slot.format) else {
            continue;
        };
        let span_bytes = slot.row_step * u64::from(FLASH_ROWS);
        let mut data = std::ptr::null_mut();
        let span = D3D12_RANGE {
            Begin: 0,
            End: span_bytes as usize,
        };
        // SAFETY: the copy has run; the range spans the rows.
        let map_result = unsafe { slot.buffer.Map(0, Some(&span), Some(&mut data)) };
        if map_result.is_err() || data.is_null() {
            continue;
        }
        // SAFETY: the range just mapped.
        let rows_read =
            unsafe { std::slice::from_raw_parts(data.cast::<u8>(), span_bytes as usize) };
        let means = block_means(
            rows_read,
            slot.row_step as usize,
            slot.texels_wide as usize,
            slot.format,
            texel as usize,
        );
        let nothing_written = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: mapped above.
        unsafe { slot.buffer.Unmap(0, Some(&nothing_written)) };
        frames_read.push((slot.frame, means));
    }
    frames_read.sort_by_key(|(frame, _)| *frame);
    let mut flash = None;
    for (frame, means) in frames_read {
        let Some((middle, flashing, score)) = sampler.detector.push(frame, means) else {
            continue;
        };
        TALLY.score(score);
        if flash.is_none() && flashing >= FLASH_BLOCKS {
            flash = Some((middle, flashing, score));
        }
    }
    flash
}
