//! PegasusVI frame screenshot capture and diagnostics target/pixel inspection.
//!
//! When `PEGASUS_CAPTURE=<dir>` is set, saves RGB PNG frames at half resolution
//! (set `PEGASUS_CAPTURE_NATIVE=1` for output-resolution screenshots)
//! asynchronously on a background encoder thread (using `zlib-rs` + IEEE CRC32)
//! on power-of-two frames, requested frame lists, world-entry cadence, or on
//! demand (F7 / `now` trigger file). Under `feature = "diagnostics"`, also
//! provides operation logs, black-frame pixel probing, render-target dumps, and
//! per-draw pixel-cell / buffer-byte readbacks.
//!
//! The dumps write, per dumped frame: `frame-<n>-ops.txt` (one line per
//! recorded operation, `<n> list <list> <what>`), `frame-<n>-cells.txt`,
//! `frame-<n>-bytes.txt` (text in `bytes_file`), and per target a picture
//! (formats decoded in `texels`), with `PEGASUS_DUMP_RAW` its raw rows too.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;

static DEMAND_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static FIRST_WORLD_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// Returns the configured `PEGASUS_CAPTURE` output directory, if enabled.
pub(crate) fn capture_dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| pegasus_core::env::var_os("PEGASUS_CAPTURE").map(PathBuf::from))
        .as_ref()
}

/// [`capture_dir`] under the name older callers know it by.
#[allow(unused_imports)]
pub(crate) use self::capture_dir as folder;

fn world_capture_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| pegasus_core::env::var_os("PEGASUS_CAPTURE_WORLD").is_some())
}

/// How many frames from the one asked for on demand are captured: a lone
/// count in `PEGASUS_CAPTURE_FRAMES` (read as it is, untrimmed; a list of
/// frame numbers does not parse as one and leaves the run at 1).
fn demand_window_len() -> u64 {
    static COUNT: OnceLock<u64> = OnceLock::new();
    *COUNT.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_CAPTURE_FRAMES")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(1)
    })
}

fn is_on_demand_frame(frame_idx: u64) -> bool {
    let base = DEMAND_FRAME.load(Ordering::Relaxed);
    base != u64::MAX && frame_idx >= base && frame_idx.saturating_sub(base) < demand_window_len()
}

/// Arms an on-demand frame capture three presents ahead (triggered by F7).
pub fn on_key() {
    // F7 on-demand screenshot/target capture
    if capture_dir().is_none() {
        tracing::warn!("pegasus capture key ignored: PEGASUS_CAPTURE is not set");
        return;
    }
    let target_frame = crate::queue::presented().saturating_add(3);
    DEMAND_FRAME.store(target_frame, Ordering::Relaxed);
    tracing::debug!(target_frame, "pegasus on-demand frame capture armed");
}

/// Returns true when `frame_idx` is explicitly scheduled for full capture/tracing.
pub(crate) fn listed(frame_idx: u64) -> bool {
    static EXPLICIT_LIST: OnceLock<Vec<u64>> = OnceLock::new();
    let explicit = EXPLICIT_LIST
        .get_or_init(|| {
            pegasus_core::env::var("PEGASUS_CAPTURE_FRAMES")
                .unwrap_or_default()
                .split(',')
                .filter_map(|tok| tok.trim().parse::<u64>().ok())
                .collect()
        })
        .contains(&frame_idx);

    static LAST_POLL_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    if LAST_POLL_FRAME.swap(frame_idx, Ordering::Relaxed) != frame_idx
        && let Some(dir) = capture_dir()
        && std::fs::remove_file(dir.join("now")).is_ok()
    {
        DEMAND_FRAME.store(frame_idx.saturating_add(2), Ordering::Relaxed);
    }

    let world_start = FIRST_WORLD_FRAME.load(Ordering::Relaxed);
    let world_milestone =
        world_start != u64::MAX && matches!(frame_idx.wrapping_sub(world_start), 2 | 6 | 30 | 80);

    explicit || is_on_demand_frame(frame_idx) || world_milestone
}

/// Tracks total draws presented so world-entry captures trigger automatically.
pub(crate) fn frame_drew(frame_idx: u64, total_draws: u64) {
    static PREV_DRAWS: AtomicU64 = AtomicU64::new(0);
    let prev = PREV_DRAWS.swap(total_draws, Ordering::Relaxed);
    if world_capture_enabled()
        && total_draws.saturating_sub(prev) >= 500
        && FIRST_WORLD_FRAME
            .compare_exchange(u64::MAX, frame_idx, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::debug!(
            frame_idx,
            next_a = frame_idx + 2,
            next_b = frame_idx + 6,
            "pegasus capture detected first 3D world frame (>=500 draws)"
        );
        #[cfg(feature = "diagnostics")]
        diag::flush_pre_world_ops();
    }
}

/// Returns true when a screenshot PNG should be saved for `frame_idx`.
pub(crate) fn wanted(frame_idx: u64) -> bool {
    if capture_dir().is_none() {
        return false;
    }
    let world_start = FIRST_WORLD_FRAME.load(Ordering::Relaxed);
    let pre_world_sample =
        world_capture_enabled() && world_start == u64::MAX && frame_idx.is_multiple_of(16);

    static WORLD_STRIDE: OnceLock<u64> = OnceLock::new();
    let stride = *WORLD_STRIDE.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_CAPTURE_WORLD_EVERY")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(8)
    });
    let in_world_sample = world_capture_enabled()
        && world_start != u64::MAX
        && frame_idx > world_start
        && (frame_idx - world_start).is_multiple_of(stride);

    frame_idx.is_power_of_two() || listed(frame_idx) || pre_world_sample || in_world_sample
}

/// How a readback's 4-byte texels become sRGB8 PNG pixels.
pub(crate) enum PngTexels {
    Rgba8,
    Bgra8,
    /// `R10G10B10A2_UNORM`: requantized, or tone-mapped from BT.2020 PQ to SDR sRGB
    /// when the picture was presented in HDR10 (never a washed-out grey PQ PNG).
    Rgb10(crate::hdr_color::Rgb10ToSrgb8),
}

impl PngTexels {
    /// The texel layout of a back-buffer readback in `format`; `pq` when the picture is
    /// HDR10. `None` for formats screenshots do not read.
    pub(crate) fn for_format(format: dxgi::DXGI_FORMAT, pq: bool) -> Option<Self> {
        match format {
            dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS
            | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
            | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => Some(Self::Rgba8),
            dxgi::DXGI_FORMAT_B8G8R8A8_TYPELESS
            | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM
            | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Some(Self::Bgra8),
            dxgi::DXGI_FORMAT_R10G10B10A2_TYPELESS | dxgi::DXGI_FORMAT_R10G10B10A2_UNORM => {
                Some(Self::Rgb10(crate::hdr_color::Rgb10ToSrgb8::new(
                    pq,
                    crate::hdr::paper_white(),
                    crate::hdr::peak_nits(),
                )))
            }
            _ => None,
        }
    }

    /// One 4-byte texel as sRGB8.
    #[inline]
    pub(crate) fn pixel(&self, px: &[u8]) -> [u8; 3] {
        match self {
            Self::Rgba8 => [px[0], px[1], px[2]],
            Self::Bgra8 => [px[2], px[1], px[0]],
            Self::Rgb10(convert) => {
                convert.convert(u32::from_le_bytes([px[0], px[1], px[2], px[3]]))
            }
        }
    }
}

/// Spawns an asynchronous screenshot write for `frame_idx`.
pub(crate) fn save(
    frame_idx: u64,
    width: u32,
    height: u32,
    row_pitch: usize,
    layout: &PngTexels,
    pixels: &[u8],
) {
    write_capture_png_as(
        &format!("frame-{frame_idx}"),
        width,
        height,
        row_pitch,
        layout,
        pixels,
    );
}

/// Only the visible texels are required on the last row.
pub(crate) fn rows_fit(width: usize, height: usize, bpp: usize, pitch: usize, len: usize) -> bool {
    let Some(active) = width.checked_mul(bpp) else {
        return false;
    };
    active != 0
        && active <= pitch
        && active <= len
        && height != 0
        && height - 1 <= (len - active) / pitch
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn write_capture_png(
    stem: &str,
    width: u32,
    height: u32,
    row_pitch: usize,
    is_bgra: bool,
    pixels: &[u8],
) {
    let layout = if is_bgra {
        PngTexels::Bgra8
    } else {
        PngTexels::Rgba8
    };
    write_capture_png_as(stem, width, height, row_pitch, &layout, pixels);
}

fn write_capture_png_as(
    stem: &str,
    width: u32,
    height: u32,
    row_pitch: usize,
    layout: &PngTexels,
    pixels: &[u8],
) {
    let Some(dir) = capture_dir() else {
        return;
    };
    if !rows_fit(width as usize, height as usize, 4, row_pitch, pixels.len()) {
        return;
    }
    static NATIVE: OnceLock<bool> = OnceLock::new();
    let native = *NATIVE
        .get_or_init(|| pegasus_core::env::var("PEGASUS_CAPTURE_NATIVE").is_ok_and(|v| v == "1"));
    let step = if native { 1 } else { 2 };
    let out_w = (width / step).max(1);
    let out_h = (height / step).max(1);
    let mut scanlines = Vec::with_capacity((out_w as usize * 3 + 1) * out_h as usize);

    for dst_y in 0..out_h as usize {
        scanlines.push(0u8); // PNG filter type: None
        let src_y = (dst_y * step as usize).min(height.saturating_sub(1) as usize);
        let row_slice = &pixels[src_y * row_pitch..];
        for dst_x in 0..out_w as usize {
            let src_x = (dst_x * step as usize).min(width.saturating_sub(1) as usize);
            let px = &row_slice[src_x * 4..src_x * 4 + 4];
            scanlines.extend_from_slice(&layout.pixel(px));
        }
    }

    let out_path = dir.join(format!("{stem}.png"));
    let job = move || {
        let png_bytes = encode_rgb8_png(out_w, out_h, &scanlines);
        match std::fs::write(&out_path, png_bytes) {
            Ok(()) => tracing::trace!(path = %out_path.display(), "pegasus capture PNG saved"),
            Err(err) => {
                tracing::warn!(path = %out_path.display(), %err, "pegasus capture PNG write failed")
            }
        }
    };
    if let Err(err) = std::thread::Builder::new()
        .name(String::from("capture"))
        .spawn(job)
    {
        tracing::warn!(%err, "pegasus capture failed to spawn PNG encoder thread");
    }
}

pub(crate) fn encode_rgb8_png(width: u32, height: u32, scanlines: &[u8]) -> Vec<u8> {
    let mut png = Vec::with_capacity(scanlines.len() / 2 + 64);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // 8 bits/channel
    ihdr[9] = 2; // truecolor RGB
    append_png_chunk(&mut png, b"IHDR", &ihdr);

    let mut deflated = vec![0u8; zlib_rs::compress_bound(scanlines.len())];
    let (compressed, rc) =
        zlib_rs::compress_slice(&mut deflated, scanlines, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    append_png_chunk(&mut png, b"IDAT", compressed);
    append_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn append_png_chunk(out: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let crc_origin = out.len();
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    let checksum = ieee_crc32(&out[crc_origin..]);
    out.extend_from_slice(&checksum.to_be_bytes());
}

fn ieee_crc32(input: &[u8]) -> u32 {
    let mut rem = u32::MAX;
    for &byte in input {
        rem ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (rem & 1).wrapping_neg();
            rem = (rem >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !rem
}

/// D3D12 may omit trailing padding from the last row's copy requirement.
/// F10, PNG and raw dumps all map full rows, including that last stride.
fn readback_bytes(
    fp: &d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    row_bytes: u64,
    required: u64,
) -> Option<u64> {
    let info = fp.Footprint;
    let pitch = u64::from(info.RowPitch);
    // These readers handle one uncompressed 2D plane at offset zero.
    if fp.Offset != 0
        || info.Depth != 1
        || info.Width == 0
        || rows == 0
        || rows != info.Height
        || row_bytes == 0
        || row_bytes > pitch
    {
        return None;
    }
    let padded = pitch * u64::from(rows);
    let size = required.max(padded);
    (required >= padded - pitch + row_bytes && size <= isize::MAX as u64).then_some(size)
}

/// Copies subresource 0 of `texture` into a freshly allocated D3D12 readback buffer.
pub(crate) fn read_back(
    device: &d3d12::ID3D12Device,
    cmd: &d3d12::ID3D12GraphicsCommandList,
    texture: &d3d12::ID3D12Resource,
) -> Option<(
    d3d12::ID3D12Resource,
    d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
)> {
    read_back_subresource(device, cmd, texture, 0)
}

fn read_back_subresource(
    device: &d3d12::ID3D12Device,
    cmd: &d3d12::ID3D12GraphicsCommandList,
    texture: &d3d12::ID3D12Resource,
    subresource: u32,
) -> Option<(
    d3d12::ID3D12Resource,
    d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
)> {
    let mut footprint = d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut required) = (0u32, 0u64, 0u64);
    // SAFETY: `texture` is a live COM resource; `GetCopyableFootprints` writes valid out-params.
    unsafe {
        let tex_desc = texture.GetDesc();
        device.GetCopyableFootprints(
            &tex_desc,
            subresource,
            1,
            0,
            Some(&mut footprint),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut required),
        );
    }
    let byte_size = readback_bytes(&footprint, rows, row_bytes, required)?;
    let heap_props = d3d12::D3D12_HEAP_PROPERTIES {
        Type: d3d12::D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let buf_desc = d3d12::D3D12_RESOURCE_DESC {
        Dimension: d3d12::D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: byte_size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: dxgi::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: d3d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut rb_opt: Option<d3d12::ID3D12Resource> = None;
    // SAFETY: valid D3D12 device, open command list, and non-aliasing copy locations.
    unsafe {
        device
            .CreateCommittedResource(
                &heap_props,
                d3d12::D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb_opt,
            )
            .ok()?;
        let rb = rb_opt?;
        crate::hostmem::committed(crate::hostmem::HostPool::Diagnostics, &heap_props, &rb);

        let dst_loc = d3d12::D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rb),
            Type: d3d12::D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let src_loc = d3d12::D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: d3d12::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: subresource,
            },
        };
        cmd.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
        Some((rb, footprint))
    }
}

/// Maps a completed readback buffer from [`read_back`] and dispatches PNG saving.
pub(crate) fn save_read_back(
    frame_idx: u64,
    readback: &d3d12::ID3D12Resource,
    footprint: &d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let fp = footprint.Footprint;
    let Some(layout) = PngTexels::for_format(fp.Format, crate::planes::back_buffer_is_pq()) else {
        tracing::warn!(
            format = fp.Format.0,
            "pegasus capture skipped unsupported readback format"
        );
        return;
    };
    let mut mapped = std::ptr::null_mut();
    // SAFETY: GPU copy has retired prior to calling `save_read_back`.
    unsafe {
        if readback.Map(0, None, Some(&mut mapped)).is_err() || mapped.is_null() {
            return;
        }
        let byte_len = (fp.RowPitch as usize).saturating_mul(fp.Height as usize);
        let slice = std::slice::from_raw_parts(mapped.cast::<u8>(), byte_len);
        save(
            frame_idx,
            fp.Width,
            fp.Height,
            fp.RowPitch as usize,
            &layout,
            slice,
        );
        readback.Unmap(0, None);
    }
}

/// The heap pick of a follow under its old name: `draw/probe.rs` of the
/// draw wave names it so.
#[cfg(feature = "diagnostics")]
#[allow(unused_imports)]
pub(crate) use diag::HeapPickRule as Pick;

/// A `PEGASUS_DUMP_DRAW_BYTES` entry under the name the contract gives it.
#[cfg(feature = "diagnostics")]
#[allow(unused_imports)]
pub(crate) use diag::DrawByteFilter as BytesWanted;

#[cfg(feature = "diagnostics")]
pub(crate) use diag::{
    BYTES_SLOT_CAP as BYTES_SLOT, DrawByteView as ByteView, DrawFollow as Follow,
    FOLLOW_BYTE_CAP as FOLLOW_MOST, black, bytes_wanted_list as bytes_wanted, cells_of_draw,
    dump_targets, keep_last_op, last_op_seq as last_op, note_target, op, probe, probe_cells,
    recent_levels, record_draw_bytes as draw_bytes,
};

#[cfg(feature = "diagnostics")]
mod bytes_file;
pub(crate) mod texels;

#[cfg(feature = "diagnostics")]
mod diag {
    use std::cell::Cell;
    use std::collections::VecDeque;
    use std::io::Write;
    use std::sync::{Arc, Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12 as d3d12;
    use windows::Win32::Graphics::Dxgi::Common as dxgi;

    use super::bytes_file::{self, DrawRead, ViewRead};
    use super::texels;
    use super::{
        DEMAND_FRAME, FIRST_WORLD_FRAME, capture_dir, is_on_demand_frame, listed, read_back,
        read_back_subresource, world_capture_enabled, write_capture_png,
    };

    pub(crate) const FOLLOW_BYTE_CAP: u64 = 1024 * 1024;
    pub(crate) const BYTES_SLOT_CAP: u64 = 2048u64;

    const PROBE_SIDE: u32 = 4;
    const PROBE_STRIDE_BYTES: u64 = 512;
    const CELL_COLS: u32 = 8;
    const CELL_ROWS: u32 = 6;
    const MAX_CELL_SLOTS: u64 = 1 << 20;
    const MAX_BYTE_SLOTS: u64 = 1 << 12;
    const PRE_WORLD_RING_CAP: usize = 6000;

    pub(crate) struct HeapPickRule {
        pub(crate) user: u32,         // user-data index
        pub(crate) slot_mask: u64,    // heap slot bitmask
        pub(crate) shift: u32,        // element shift count
        pub(crate) element_mask: u64, // element index mask
    }

    pub(crate) struct DrawFollow {
        pub(crate) target: String,             // destination view/slot name
        pub(crate) source: String,             // index source view name
        pub(crate) word: u64,                  // source dword index
        pub(crate) shift: u32,                 // right shift before mask
        pub(crate) mask: u64,                  // index bitmask
        pub(crate) scale: u64,                 // byte multiplier
        pub(crate) len: u64,                   // requested byte count
        pub(crate) count: u64,                 // repeated element count
        pub(crate) stride: u64,                // byte stride between elements
        pub(crate) pick: Option<HeapPickRule>, // optional packed heap pick
    }

    pub(crate) struct DrawByteFilter {
        pub(crate) hash: String,             // lowercase shader hash prefix
        pub(crate) follows: Vec<DrawFollow>, // indirect read rules
    }

    pub(crate) struct DrawByteView {
        pub(crate) label: String, // view label
        pub(crate) address: u64,  // guest virtual address
        pub(crate) len: u64,      // bytes to snapshot
        pub(crate) note: String,  // auxiliary annotation
        pub(crate) host: Result<(d3d12::ID3D12Resource, u64, String, u64), String>,
    }

    thread_local! {
        static LAST_OP_SEQ: Cell<u64> = const { Cell::new(0) };
    }

    fn pre_world_ring() -> &'static Mutex<VecDeque<String>> {
        static RING: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();
        RING.get_or_init(|| Mutex::new(VecDeque::new()))
    }

    /// The title textures a dumped frame renders to or writes, in first-use
    /// order, with their host copies held (the title may release a target
    /// before the frame is presented).
    type NotedTargets = Mutex<Vec<(usize, Arc<crate::resource::HostTexture>)>>;

    fn captured_targets() -> &'static NotedTargets {
        static NOTED: NotedTargets = Mutex::new(Vec::new());
        &NOTED
    }

    fn brightness_history() -> &'static Mutex<VecDeque<u8>> {
        static HIST: OnceLock<Mutex<VecDeque<u8>>> = OnceLock::new();
        HIST.get_or_init(|| Mutex::new(VecDeque::new()))
    }

    fn active_capture_frame(window_frame: u64) -> Option<u64> {
        if listed(window_frame) {
            return Some(window_frame);
        }
        let armed = DEMAND_FRAME.load(std::sync::atomic::Ordering::Relaxed);
        (armed == window_frame.saturating_add(1)).then_some(armed)
    }

    fn dumps_active(window_frame: u64) -> bool {
        static DUMP_ENV: OnceLock<bool> = OnceLock::new();
        let env_all =
            *DUMP_ENV.get_or_init(|| pegasus_core::env::var_os("PEGASUS_DUMP_TARGETS").is_some());
        active_capture_frame(window_frame)
            .is_some_and(|f| capture_dir().is_some() && (is_on_demand_frame(f) || env_all))
    }

    pub(super) fn flush_pre_world_ops() {
        let Some(dir) = capture_dir() else { return };
        let drained: Vec<String> = {
            let mut ring = pre_world_ring().lock().unwrap_or_else(|p| p.into_inner());
            ring.drain(..).collect()
        };
        // Written even with no lines: an empty file says nothing was drawn
        // before the world.
        let _ = std::fs::write(dir.join("before-world-ops.txt"), drained.join("\n"));
    }

    /// A line of `before-world-ops.txt`: the frame, the list, the operation.
    pub(super) fn ring_line(frame: u64, list_id: usize, what: &str) -> String {
        format!("frame {frame} list {list_id:#x} {what}")
    }

    /// A line of `frame-<n>-ops.txt`: its number in the file, the list, the
    /// operation.
    pub(super) fn write_op_line(
        sink: &mut impl Write,
        number: u64,
        list_id: usize,
        what: &str,
    ) -> std::io::Result<()> {
        writeln!(sink, "{number} list {list_id:#x} {what}")
    }

    pub(crate) fn op(list_id: usize, describe: impl FnOnce() -> String) {
        let window_frame = crate::queue::presented().saturating_add(1);
        let Some(target_frame) = active_capture_frame(window_frame) else {
            if world_capture_enabled()
                && FIRST_WORLD_FRAME.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX
            {
                static FRAME_CAP: OnceLock<Mutex<(u64, u32)>> = OnceLock::new();
                let mut cap = FRAME_CAP
                    .get_or_init(|| Mutex::new((0, 0)))
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if cap.0 != window_frame {
                    *cap = (window_frame, 0);
                }
                cap.1 += 1;
                if cap.1 > 300 {
                    return;
                }
                drop(cap);
                let msg = describe();
                let mut ring = pre_world_ring().lock().unwrap_or_else(|p| p.into_inner());
                if ring.len() >= PRE_WORLD_RING_CAP {
                    ring.pop_front();
                }
                ring.push_back(ring_line(window_frame, list_id, &msg));
            }
            return;
        };

        let Some(dir) = capture_dir() else { return };
        static OPEN_LOGS: OnceLock<Mutex<Vec<(u64, u64, std::fs::File)>>> = OnceLock::new();
        let text = describe();
        let mut open = OPEN_LOGS
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .unwrap_or_else(|p| p.into_inner());

        let slot_idx = if let Some(idx) = open.iter().position(|e| e.0 == target_frame) {
            idx
        } else if open.iter().any(|e| e.0 > target_frame) {
            return;
        } else {
            let Ok(file) = std::fs::File::create(dir.join(format!("frame-{target_frame}-ops.txt")))
            else {
                return;
            };
            if open.len() >= 3 {
                open.remove(0);
            }
            open.push((target_frame, 0, file));
            open.len() - 1
        };

        let entry = &mut open[slot_idx];
        entry.1 += 1;
        let _ = write_op_line(&mut entry.2, entry.1, list_id, &text);
        LAST_OP_SEQ.set(entry.1);
    }

    pub(crate) fn last_op_seq() -> u64 {
        LAST_OP_SEQ.get()
    }

    pub(crate) fn keep_last_op<R>(body: impl FnOnce() -> R) -> R {
        let saved = LAST_OP_SEQ.get();
        let result = body();
        LAST_OP_SEQ.set(saved);
        result
    }

    pub(crate) fn note_target(res_ptr: crate::object::This) {
        if res_ptr.is_null() || !dumps_active(crate::queue::presented().saturating_add(1)) {
            return;
        }
        let addr = res_ptr as usize;
        let mut list = captured_targets().lock().unwrap_or_else(|p| p.into_inner());
        if !list.iter().any(|&(k, _)| k == addr)
            && let Some(copy) = crate::resource::host_copy(res_ptr)
        {
            list.push((addr, copy));
        }
    }

    pub(crate) fn dump_targets(frame_idx: u64) {
        let targets = {
            let mut list = captured_targets().lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut *list)
        };
        let Some(host) = crate::host::host() else {
            return;
        };

        for (ord, (addr, copy)) in targets.iter().enumerate() {
            // SAFETY: live D3D12 resource inside `HostTexture`.
            let desc = unsafe { copy.texture.GetDesc() };
            if desc.SampleDesc.Count > 1
                || desc.Dimension != d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
            {
                continue;
            }
            dump_single_target(
                host,
                copy,
                frame_idx,
                ord,
                *addr as crate::object::This,
                &desc,
            );
        }
        flush_cell_probes(frame_idx);
        flush_byte_reads(frame_idx);
    }

    fn dump_single_target(
        host: &crate::host::Host,
        tex_copy: &crate::resource::HostTexture,
        frame_idx: u64,
        ord: usize,
        res_ptr: crate::object::This,
        desc: &d3d12::D3D12_RESOURCE_DESC,
    ) {
        let Ok(cmd_list) = host.new_list() else {
            return;
        };
        // Every submission has run: the list takes the texture from the
        // layouts they left to where a copy reads it, and back.
        let (to_src, to_back) =
            crate::barriers::bracket(tex_copy, crate::barriers::ACCESS_COPY_SOURCE);
        let d3d = cmd_list.d3d_list();
        crate::barriers::record_textures(d3d, &to_src);
        let main_rb = read_back(&host.device, d3d, &tex_copy.texture);
        // A depth-stencil target of one level and one slice keeps its stencil
        // plane in subresource 1 (the title's lighting reads it: material
        // class in the low bits, 0x08 for "inside a room").
        let has_single_slice = desc.MipLevels == 1 && desc.DepthOrArraySize == 1;
        let stencil_rb = (matches!(desc.Format.0, 19..=22 | 44..=47) && has_single_slice)
            .then(|| read_back_subresource(&host.device, d3d, &tex_copy.texture, 1))
            .flatten();
        crate::barriers::record_textures(d3d, &to_back);
        cmd_list.close();
        host.execute(&[&cmd_list]);

        if let Some((buf, fp)) = stencil_rb {
            log_stencil_summary(&buf, &fp, frame_idx, res_ptr);
        }
        let Some((buf, fp)) = main_rb else { return };
        let info = fp.Footprint;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: synchronous `host.execute` completed; map spans valid footprint rows.
        unsafe {
            if buf.Map(0, None, Some(&mut ptr)).is_err() || ptr.is_null() {
                return;
            }
            let pitch = info.RowPitch as usize;
            let raw_rows =
                std::slice::from_raw_parts(ptr.cast::<u8>(), pitch * info.Height as usize);
            if matches!(desc.Format.0, 44..=47) {
                let (depths, top_bytes) = texels::depth24_counts(
                    info.Width as usize,
                    info.Height as usize,
                    pitch,
                    raw_rows,
                );
                tracing::debug!(
                    resource = ?res_ptr,
                    ?depths,
                    ?top_bytes,
                    "capture: 24-bit depth plane, (distinct values, most common (value, texels))"
                );
            }
            if raw_dump_wanted(desc.Width, desc.Height) {
                let name = format!(
                    "frame-{frame_idx}-{ord:02}-{res_ptr:?}-{}x{}-f{}-p{pitch}.raw",
                    desc.Width, desc.Height, desc.Format.0
                );
                if let Some(dir) = capture_dir()
                    && let Err(error) = std::fs::write(dir.join(name), raw_rows)
                {
                    tracing::warn!(%error, "capture: raw texels of a target not written");
                }
            }
            match texels::picture(
                info.Format.0 as u32,
                info.Width as usize,
                info.Height as usize,
                pitch,
                raw_rows,
            ) {
                Some(shown) => {
                    log_picture_numbers(info.Format.0 as u32, &shown, info.Width, info.Height);
                    let stem = format!(
                        "frame-{frame_idx}-{ord:02}-{res_ptr:?}-{}x{}-f{}",
                        desc.Width, desc.Height, desc.Format.0
                    );
                    write_capture_png(
                        &stem,
                        info.Width,
                        info.Height,
                        info.Width as usize * 4,
                        false,
                        &shown.rgba,
                    );
                }
                None => tracing::debug!(
                    format = info.Format.0,
                    resource = ?res_ptr,
                    "capture: target left out, its format is not read"
                ),
            }
            buf.Unmap(0, None);
        }
    }

    /// The numbers [`texels::picture`] found in a target read as values.
    fn log_picture_numbers(format: u32, shown: &texels::Picture, width: u32, height: u32) {
        if let Some(v) = &shown.values {
            tracing::debug!(
                format,
                low = v.low,
                high = v.high,
                nonzero_percent = v.nonzero_percent,
                nan_percent = v.nan_percent,
                infinite_percent = v.infinite_percent,
                "capture: target values (picture scaled between low and high)"
            );
        }
        for (x, y, texel) in &shown.texels {
            tracing::debug!(format, x, y, ?texel, "capture: target texel, four channels");
        }
        if let Some(w) = &shown.words {
            tracing::debug!(
                format,
                nonzero_bits_percent = w.nonzero_bits_percent,
                packed_high = w.packed_high,
                "capture: target read as packed light (R9G9B9E5)"
            );
            tracing::debug!(
                format,
                width,
                height,
                zero = w.classes[0],
                one_to_15 = w.classes[1],
                to_255 = w.classes[2],
                to_24_bits = w.classes[3],
                larger = w.classes[4],
                all_ones = w.classes[5],
                highest_below_ones = w.highest_below_ones,
                "capture: target read as plain 32-bit words, by size"
            );
        }
    }

    /// `PEGASUS_DUMP_RAW`: whether a dumped target of this size is also
    /// written as its raw rows (`frame-<n>-<i>-<object>-<w>x<h>-f<format>-p<row
    /// pitch>.raw`). The value lists sizes (`1488x832,744x416`); a value with
    /// no size in it (`all`) means every target, gigabytes a frame.
    fn raw_dump_wanted(width: u64, height: u32) -> bool {
        static SIZES: OnceLock<Option<Vec<(u64, u32)>>> = OnceLock::new();
        let sizes = SIZES.get_or_init(|| {
            pegasus_core::env::var("PEGASUS_DUMP_RAW")
                .ok()
                .map(|text| texels::raw_sizes(&text))
        });
        texels::raw_size_wanted(sizes.as_deref(), width, height)
    }

    fn log_stencil_summary(
        buf: &d3d12::ID3D12Resource,
        fp: &d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        frame_idx: u64,
        res_ptr: crate::object::This,
    ) {
        let info = fp.Footprint;
        let (w, h, pitch) = (
            info.Width as usize,
            info.Height as usize,
            info.RowPitch as usize,
        );
        if w == 0 || h == 0 {
            return;
        }
        let mut ptr = std::ptr::null_mut();
        // SAFETY: readback completed prior to call; the mapping spans the
        // footprint's rows of one byte a texel, the last without padding.
        unsafe {
            if buf.Map(0, None, Some(&mut ptr)).is_err() || ptr.is_null() {
                return;
            }
            let raw = std::slice::from_raw_parts(ptr.cast::<u8>(), pitch * (h - 1) + w);
            let counted = texels::stencil_counts(w, h, pitch, raw);
            tracing::debug!(
                frame = frame_idx,
                resource = ?res_ptr,
                width = w,
                height = h,
                values = ?counted.values,
                texels_with_bit = ?counted.bits,
                bit3_box = ?counted.bit3_box,
                "capture: stencil plane, most common (value, texels), texels per bit, box of bit 0x08"
            );
            buf.Unmap(0, None);
        }
    }

    /// A follow repeats over this many elements at most.
    const FOLLOW_ELEMENT_CAP: u64 = 1 << 16;

    /// A view as the op record names it: `root<n>`, `u<n>` or `s<n>+<m>`.
    fn is_view_name(name: &str) -> bool {
        let digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
        if let Some(n) = name.strip_prefix("root") {
            return digits(n);
        }
        if let Some(n) = name.strip_prefix('u') {
            return digits(n);
        }
        name.strip_prefix('s')
            .and_then(|r| r.split_once('+'))
            .is_some_and(|(slot, dword)| digits(slot) && digits(dword))
    }

    /// Where a follow's offset comes from: (word, shift, mask) of the
    /// source view's value.
    type ValueBits = (u64, u32, u64);
    /// How much a follow reads: (scale, len, count, stride).
    type ReadShape = (u64, u64, u64, u64);

    fn follow_rule(
        target: &str,
        source: String,
        (word, shift, mask): ValueBits,
        (scale, len, count, stride): ReadShape,
        pick: Option<HeapPickRule>,
    ) -> DrawFollow {
        DrawFollow {
            target: target.into(),
            source,
            word,
            shift,
            mask,
            scale,
            len,
            count,
            stride,
            pick,
        }
    }

    /// One follow of a `PEGASUS_DUMP_DRAW_BYTES` entry, read right to left:
    /// `target@source.word[>>shift][&mask][*scale][#len][^count/stride]`, or
    /// `heap@u<index>&<slot mask>>><shift>&<element mask>[*scale][#len]` for
    /// a buffer the program picks from the view heap by a packed word.
    /// Numbers are decimal; `len` defaults to 64 bytes and is capped at
    /// [`FOLLOW_BYTE_CAP`], `count` at [`FOLLOW_ELEMENT_CAP`]; a zero `len` or
    /// `count`, or a shift of 32 or more, rejects the follow.
    pub(crate) fn parse_follow(spec: &str) -> Option<DrawFollow> {
        let (body, count, stride) = if let Some((body, repeat)) = spec.split_once('^') {
            let (n, step) = repeat.split_once('/')?;
            let n: u64 = n.parse().ok().filter(|&n| n > 0)?;
            (body, n.min(FOLLOW_ELEMENT_CAP), step.parse::<u64>().ok()?)
        } else {
            (spec, 1, 0)
        };
        let (body, len) = if let Some((body, bytes)) = body.split_once('#') {
            let bytes: u64 = bytes.parse().ok().filter(|&b| b > 0)?;
            (body, bytes.min(FOLLOW_BYTE_CAP))
        } else {
            (body, 64)
        };
        let (target, from) = body.split_once('@')?;
        let (from, scale) = from.split_once('*').unwrap_or((from, "1"));
        let read_shape = (scale.parse::<u64>().ok()?, len, count, stride);
        let shift_of = |t: &str| t.parse::<u32>().ok().filter(|&s| s < 32);
        let whole_word = u64::from(u32::MAX);
        let picks_from_heap = target == "heap";
        if picks_from_heap {
            let (index_text, masks) = from.strip_prefix('u')?.split_once('&')?;
            let (slot_text, rest) = masks.split_once(">>")?;
            let (shift_text, element_text) = rest.split_once('&')?;
            let index: u32 = index_text.parse().ok()?;
            let slot_bits: u64 = slot_text.parse().ok()?;
            let pick_shift = shift_of(shift_text)?;
            let element_bits: u64 = element_text.parse().ok()?;
            // A heap pick reads one element only.
            if count > 1 {
                return None;
            }
            let rule = HeapPickRule {
                user: index,
                slot_mask: slot_bits,
                shift: pick_shift,
                element_mask: element_bits,
            };
            return Some(follow_rule(
                target,
                format!("u{index}"),
                (0, 0, whole_word),
                read_shape,
                Some(rule),
            ));
        }
        let (source, word_part) = from.rsplit_once('.')?;
        let (word_part, mask) = match word_part.split_once('&') {
            Some((w, m)) => (w, m.parse().ok()?),
            None => (word_part, whole_word),
        };
        let (word, shift) = match word_part.split_once(">>") {
            Some((w, s)) => (w, shift_of(s)?),
            None => (word_part, 0),
        };
        let bits = (word.parse::<u64>().ok()?, shift, mask);
        let named = (target == "slot" || is_view_name(target)) && is_view_name(source);
        named.then(|| follow_rule(target, source.into(), bits, read_shape, None))
    }

    /// One `PEGASUS_DUMP_DRAW_BYTES` entry: `<hash>[:<follow>...]`. A follow
    /// that does not parse is left out with a warning.
    fn parse_byte_filter(entry: &str) -> DrawByteFilter {
        let mut pieces = entry.split(':');
        let hash = pieces
            .next()
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let mut parsed_rules = Vec::new();
        for spec in pieces {
            match parse_follow(spec) {
                Some(parsed) => parsed_rules.push(parsed),
                None => tracing::warn!(
                    entry,
                    follow = spec,
                    "PEGASUS_DUMP_DRAW_BYTES: follow left out; the forms are \
                     <view or slot>@<view>.<word>[>><shift>][&<mask>][*<scale>][#<bytes>][^<count>/<stride>] \
                     with views s<slot>+<dword>, root<slot> or u<index>, and \
                     heap@u<index>&<slot mask>>><shift>&<element mask>[*<scale>][#<bytes>], numbers in decimal"
                ),
            }
        }
        DrawByteFilter {
            hash,
            follows: parsed_rules,
        }
    }

    pub(crate) fn bytes_wanted_list() -> Option<&'static [DrawByteFilter]> {
        static SPEC: OnceLock<Vec<DrawByteFilter>> = OnceLock::new();
        let list = SPEC.get_or_init(|| {
            let raw = pegasus_core::env::var("PEGASUS_DUMP_DRAW_BYTES").unwrap_or_default();
            let filters: Vec<DrawByteFilter> = raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(parse_byte_filter)
                .collect();
            if !filters.is_empty() {
                tracing::debug!(
                    programs = filters.len(),
                    "PEGASUS_DUMP_DRAW_BYTES: the draws of these programs in dumped frames write the leading \
                     bytes of every buffer they read, host copy beside title memory, to frame-<n>-bytes.txt"
                );
            }
            filters
        });
        (!list.is_empty() && dumps_active(crate::queue::presented().saturating_add(1)))
            .then_some(list)
    }

    /// The draws of the programs `PEGASUS_DUMP_DRAW_BYTES` names, in the
    /// dumped frames, with the readback buffer their host bytes go to.
    struct ByteProbeState {
        buffer: d3d12::ID3D12Resource,
        /// The next free slot.
        next_slot: u64,
        entries: Vec<DrawRead>,
        /// Views whose host bytes were not read for want of a slot.
        no_room: u64,
    }

    fn byte_probes() -> &'static Mutex<Option<ByteProbeState>> {
        static STATE: OnceLock<Mutex<Option<ByteProbeState>>> = OnceLock::new();
        STATE.get_or_init(|| Mutex::new(None))
    }

    /// Before a draw (line `op_seq` of the frame's operations) of
    /// `stage_name`: reads each of `bound_views` in title memory now, and
    /// records on `cmd_list` copies of the host's bytes into the readback
    /// buffer, for `frame-<n>-bytes.txt`. `extra_notes` are printed with the
    /// draw.
    pub(crate) fn record_draw_bytes(
        cmd_list: &crate::host::HostList,
        op_seq: u64,
        stage_name: String,
        extra_notes: Vec<String>,
        bound_views: Vec<DrawByteView>,
    ) {
        let win = crate::queue::presented().saturating_add(1);
        let target_frame = active_capture_frame(win).unwrap_or(win);
        let mut guard = byte_probes().lock().unwrap_or_else(|p| p.into_inner());
        if guard.is_none() {
            let heap = d3d12::D3D12_HEAP_PROPERTIES {
                Type: d3d12::D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let desc = d3d12::D3D12_RESOURCE_DESC {
                Dimension: d3d12::D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: BYTES_SLOT_CAP * MAX_BYTE_SLOTS,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: d3d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let Some(host) = crate::host::host() else {
                return;
            };
            let mut buf_opt: Option<d3d12::ID3D12Resource> = None;
            // SAFETY: standard committed readback buffer allocation.
            let ok = unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        d3d12::D3D12_HEAP_FLAG_NONE,
                        &desc,
                        d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut buf_opt,
                    )
                    .is_ok()
            };
            let Some(rb_res) = buf_opt.filter(|_| ok) else {
                tracing::warn!("PEGASUS_DUMP_DRAW_BYTES: no readback buffer could be created");
                return;
            };
            crate::hostmem::committed(crate::hostmem::HostPool::Diagnostics, &heap, &rb_res);
            *guard = Some(ByteProbeState {
                buffer: rb_res,
                next_slot: 0,
                entries: Vec::new(),
                no_room: 0,
            });
        }
        let Some(state) = guard.as_mut() else { return };
        let mut synced = false;
        let mut captured = Vec::with_capacity(bound_views.len());
        for view in bound_views {
            let copy_len = view.len.min(BYTES_SLOT_CAP);
            let mut guest_bytes = vec![0u8; copy_len as usize];
            let guest_ok = view.address != 0
                && crate::host::read_title(view.address as *const u8, &mut guest_bytes);
            let host_res = view.host.and_then(|(src_buf, off, desc_str, held)| {
                // SAFETY: live D3D12 buffer passed by caller.
                let width = unsafe { src_buf.GetDesc() }.Width;
                // Neither past the buffer's end nor past what it holds of the
                // view's memory (beyond that lie another copy's bytes).
                let n = copy_len.min(width.saturating_sub(off)).min(held);
                if n == 0 {
                    return Err(format!(
                        "{desc_str}: nothing held at offset {off:#x} (buffer is {width:#x} bytes)"
                    ));
                }
                if state.next_slot >= MAX_BYTE_SLOTS {
                    state.no_room += 1;
                    return Err(format!("{desc_str}: readback buffer full"));
                }
                let slot = state.next_slot;
                state.next_slot += 1;
                // What the list's shaders wrote before comes first.
                if !synced {
                    crate::barriers::wait(cmd_list, crate::barriers::OwnWait::AheadOfDump);
                    synced = true;
                }
                // SAFETY: open command list and in-bounds buffer copy.
                unsafe {
                    cmd_list.d3d_list().CopyBufferRegion(
                        &state.buffer,
                        slot * BYTES_SLOT_CAP,
                        &src_buf,
                        off,
                        n,
                    )
                };
                Ok((slot, n, format!("{desc_str}+{off:#x}")))
            });
            captured.push(ViewRead {
                label: view.label,
                address: view.address,
                len: copy_len,
                note: view.note,
                title: guest_ok.then_some(guest_bytes),
                host: host_res,
            });
        }
        state.entries.push(DrawRead {
            frame: target_frame,
            op: op_seq,
            stage: stage_name,
            notes: extra_notes,
            views: captured,
        });
    }

    /// At the present of `frame_idx`, every submission having run: writes
    /// `frame-<n>-bytes.txt` for the draws noted up to that frame, by their
    /// line in the frame's operations, and logs the counts.
    fn flush_byte_reads(frame_idx: u64) {
        let mut guard = byte_probes().lock().unwrap_or_else(|p| p.into_inner());
        let (Some(state), Some(dir)) = (guard.as_mut(), capture_dir()) else {
            return;
        };
        let (mut ready_rows, pending): (Vec<_>, Vec<_>) =
            state.entries.drain(..).partition(|e| e.frame <= frame_idx);
        state.entries = pending;
        let no_room = std::mem::take(&mut state.no_room);
        let used = state.next_slot;
        if state.entries.is_empty() {
            state.next_slot = 0;
        }
        if ready_rows.is_empty() {
            return;
        }
        ready_rows.sort_by_key(|draw| draw.op);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: GPU copies retired before present-time flush; the mapping
        // spans the slots handed out.
        let (body, totals) = unsafe {
            if state.buffer.Map(0, None, Some(&mut mapped)).is_err() {
                tracing::warn!(
                    frame = frame_idx,
                    "PEGASUS_DUMP_DRAW_BYTES: readback buffer could not be mapped"
                );
                return;
            }
            let host_mem =
                std::slice::from_raw_parts(mapped.cast::<u8>(), (used * BYTES_SLOT_CAP) as usize);
            let written = bytes_file::draw_lines(&ready_rows, host_mem, BYTES_SLOT_CAP);
            state.buffer.Unmap(0, None);
            written
        };
        tracing::debug!(
            frame = frame_idx,
            draws = totals.draws,
            views = totals.views,
            host_not_read = totals.unread,
            title_unreadable = totals.untitled,
            differ = totals.differ,
            no_room,
            "PEGASUS_DUMP_DRAW_BYTES: draws and views read; views with no host bytes, with no title \
             bytes, with the two differing, and left out for want of room"
        );
        let Ok(mut file) = std::fs::File::create(dir.join(format!("frame-{frame_idx}-bytes.txt")))
        else {
            return;
        };
        let _ = writeln!(file, "{}", bytes_file::header(frame_idx, &totals, no_room));
        let _ = file.write_all(body.as_bytes());
    }

    /// Per draw: the frame, its line in the frame's operations, its first
    /// target, and the grid's first slot before the draw and after it.
    type CellRecord = (u64, u64, usize, u64, u64);

    /// The readback buffer of the grid probes and the draws that used it, in
    /// the dumped frames.
    struct CellProbeState {
        buffer: d3d12::ID3D12Resource,
        next_slot: u64,
        records: Vec<CellRecord>,
        /// Draws whose grid was skipped: the buffer was full.
        no_room: u64,
    }

    fn cell_probes() -> &'static Mutex<Option<CellProbeState>> {
        static STATE: OnceLock<Mutex<Option<CellProbeState>>> = OnceLock::new();
        STATE.get_or_init(|| Mutex::new(None))
    }

    pub(super) fn is_probeable_shape(
        fmt: i32,
        samples: u32,
        dim: i32,
        width: u64,
        height: u64,
    ) -> bool {
        let valid_fmt = matches!(fmt, 27..=29 | 87 | 90 | 91);
        let valid_dim = dim == d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D.0;
        valid_fmt && samples == 1 && valid_dim && width >= 64 && height >= 64
    }

    pub(crate) fn probe_cells(
        cmd: &d3d12::ID3D12GraphicsCommandList,
        tex: &d3d12::ID3D12Resource,
    ) -> Option<u64> {
        if !dumps_active(crate::queue::presented().saturating_add(1)) {
            return None;
        }
        // SAFETY: live D3D12 texture.
        let desc = unsafe { tex.GetDesc() };
        if !is_probeable_shape(
            desc.Format.0,
            desc.SampleDesc.Count,
            desc.Dimension.0,
            desc.Width,
            u64::from(desc.Height),
        ) {
            return None;
        }
        let cell_count = u64::from(CELL_COLS * CELL_ROWS);
        let (buf, base_slot) = {
            let mut guard = cell_probes().lock().unwrap_or_else(|p| p.into_inner());
            if guard.is_none() {
                let host = crate::host::host()?;
                let heap = d3d12::D3D12_HEAP_PROPERTIES {
                    Type: d3d12::D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let bdesc = d3d12::D3D12_RESOURCE_DESC {
                    Dimension: d3d12::D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: PROBE_STRIDE_BYTES * MAX_CELL_SLOTS,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: d3d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let mut rb_opt: Option<d3d12::ID3D12Resource> = None;
                // SAFETY: standard readback buffer creation.
                unsafe {
                    host.device
                        .CreateCommittedResource(
                            &heap,
                            d3d12::D3D12_HEAP_FLAG_NONE,
                            &bdesc,
                            d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut rb_opt,
                        )
                        .ok()?;
                }
                let cell_buf = rb_opt?;
                crate::hostmem::committed(crate::hostmem::HostPool::Diagnostics, &heap, &cell_buf);
                *guard = Some(CellProbeState {
                    buffer: cell_buf,
                    next_slot: 0,
                    records: Vec::new(),
                    no_room: 0,
                });
            }
            let state = guard.as_mut()?;
            if state.next_slot + cell_count > MAX_CELL_SLOTS {
                state.no_room += 1;
                return None;
            }
            let start = state.next_slot;
            state.next_slot += cell_count;
            (state.buffer.clone(), start)
        };

        let [pre_bar, post_bar] = crate::barriers::read_first(tex, 0x4, false)?;
        // SAFETY: open list, live resources, in-bounds 1x1 texel copy regions.
        unsafe {
            crate::barriers::record_textures(cmd, &[pre_bar]);
            for idx in 0..(CELL_COLS * CELL_ROWS) {
                let px_x = (2 * (idx % CELL_COLS) + 1) * (desc.Width as u32) / (2 * CELL_COLS);
                let px_y = (2 * (idx / CELL_COLS) + 1) * desc.Height / (2 * CELL_ROWS);
                copy_single_pixel(
                    cmd,
                    tex,
                    &buf,
                    desc.Format,
                    PROBE_STRIDE_BYTES * (base_slot + u64::from(idx)),
                    px_x,
                    px_y,
                );
            }
            crate::barriers::record_textures(cmd, &[post_bar]);
        }
        Some(base_slot)
    }

    pub(crate) fn cells_of_draw(op_seq: u64, target_addr: usize, before: u64, after: u64) {
        let win = crate::queue::presented().saturating_add(1);
        let frame_idx = active_capture_frame(win).unwrap_or(win);
        if let Some(state) = cell_probes()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_mut()
        {
            state
                .records
                .push((frame_idx, op_seq, target_addr, before, after));
        }
    }

    fn flush_cell_probes(frame_idx: u64) {
        let mut guard = cell_probes().lock().unwrap_or_else(|p| p.into_inner());
        let (Some(state), Some(dir)) = (guard.as_mut(), capture_dir()) else {
            return;
        };
        let (ready_cells, later): (Vec<_>, Vec<_>) =
            state.records.drain(..).partition(|r| r.0 <= frame_idx);
        state.records = later;
        let no_room = std::mem::take(&mut state.no_room);
        let used = state.next_slot;
        if state.records.is_empty() {
            state.next_slot = 0;
        }
        if ready_cells.is_empty() {
            return;
        }
        let Ok(mut out) = std::fs::File::create(dir.join(format!("frame-{frame_idx}-cells.txt")))
        else {
            return;
        };
        let mut ptr = std::ptr::null_mut();
        // SAFETY: GPU work retired before flush.
        unsafe {
            if state.buffer.Map(0, None, Some(&mut ptr)).is_err() {
                return;
            }
            let buf =
                std::slice::from_raw_parts(ptr.cast::<u8>(), (used * PROBE_STRIDE_BYTES) as usize);
            let sample = |slot: u64| -> u32 {
                let off = (slot * PROBE_STRIDE_BYTES) as usize;
                u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
            };
            let _ = out.write_all(cell_report(&ready_cells, sample, no_room).as_bytes());
            state.buffer.Unmap(0, None);
        }
    }

    /// The text of `frame-<n>-cells.txt`: a header with the grid and the
    /// counts, then one line per draw that changed a pixel of the grid (its
    /// line in the frame's operations, its target, each changed cell as
    /// `cell:before>after`, bytes in memory order). `sample` reads a slot.
    pub(super) fn cell_report(
        records: &[CellRecord],
        sample: impl Fn(u64) -> u32,
        no_room: u64,
    ) -> String {
        let mut text = format!(
            "grid {CELL_COLS}x{CELL_ROWS} of each draw's first target; {} draws read, {no_room} not for want of slots\n",
            records.len()
        );
        for &(_, op_seq, target, b_slot, a_slot) in records {
            let diffs: Vec<String> = (0..u64::from(CELL_COLS * CELL_ROWS))
                .filter(|&i| sample(b_slot + i) != sample(a_slot + i))
                .map(|i| format!("{i}:{:08x}>{:08x}", sample(b_slot + i), sample(a_slot + i)))
                .collect();
            if !diffs.is_empty() {
                text.push_str(&format!("{op_seq} {target:#x} {}\n", diffs.join(" ")));
            }
        }
        text
    }

    unsafe fn copy_single_pixel(
        cmd: &d3d12::ID3D12GraphicsCommandList,
        src_tex: &d3d12::ID3D12Resource,
        dst_buf: &d3d12::ID3D12Resource,
        format: dxgi::DXGI_FORMAT,
        dst_offset: u64,
        x: u32,
        y: u32,
    ) {
        let dst = d3d12::D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(dst_buf) },
            Type: d3d12::D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: dst_offset,
                    Footprint: d3d12::D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: format,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let src = d3d12::D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(src_tex) },
            Type: d3d12::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let region = d3d12::D3D12_BOX {
            left: x,
            top: y,
            front: 0,
            right: x + 1,
            bottom: y + 1,
            back: 1,
        };
        unsafe { cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, Some(&region)) };
    }

    /// Samples a 4x4 grid of pixels from `tex` into a readback buffer for black-frame detection.
    pub(crate) fn probe(
        device: &d3d12::ID3D12Device,
        cmd: &d3d12::ID3D12GraphicsCommandList,
        tex: &d3d12::ID3D12Resource,
    ) -> Option<d3d12::ID3D12Resource> {
        // SAFETY: live D3D12 texture.
        let desc = unsafe { tex.GetDesc() };
        if !is_probeable_shape(
            desc.Format.0,
            desc.SampleDesc.Count,
            desc.Dimension.0,
            desc.Width,
            u64::from(desc.Height),
        ) {
            return None;
        }
        let heap = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let bdesc = d3d12::D3D12_RESOURCE_DESC {
            Dimension: d3d12::D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: PROBE_STRIDE_BYTES * u64::from(PROBE_SIDE * PROBE_SIDE),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: d3d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut rb_opt: Option<d3d12::ID3D12Resource> = None;
        // SAFETY: valid device/list and non-degenerate 2D texture verified above.
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    d3d12::D3D12_HEAP_FLAG_NONE,
                    &bdesc,
                    d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb_opt,
                )
                .ok()?;
            let rb = rb_opt?;
            crate::hostmem::committed(crate::hostmem::HostPool::Diagnostics, &heap, &rb);
            for i in 0..(PROBE_SIDE * PROBE_SIDE) {
                let x = (2 * (i % PROBE_SIDE) + 1) * (desc.Width as u32) / (2 * PROBE_SIDE);
                let y = (2 * (i / PROBE_SIDE) + 1) * desc.Height / (2 * PROBE_SIDE);
                copy_single_pixel(
                    cmd,
                    tex,
                    &rb,
                    desc.Format,
                    PROBE_STRIDE_BYTES * u64::from(i),
                    x,
                    y,
                );
            }
            Some(rb)
        }
    }

    /// Evaluates whether every probed RGB channel in `readback` is below the black threshold (`8`).
    pub(crate) fn black(readback: &d3d12::ID3D12Resource) -> bool {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: GPU probe copy has completed before inspection.
        unsafe {
            if readback.Map(0, None, Some(&mut ptr)).is_err() {
                return false;
            }
            let total_bytes = (PROBE_STRIDE_BYTES * u64::from(PROBE_SIDE * PROBE_SIDE)) as usize;
            let buf = std::slice::from_raw_parts(ptr.cast::<u8>(), total_bytes);
            let peak_luma = buf
                .chunks(PROBE_STRIDE_BYTES as usize)
                .flat_map(|cell| cell[..3].iter().copied())
                .max()
                .unwrap_or(0);
            readback.Unmap(0, None);

            let mut hist = brightness_history()
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if hist.len() >= 12 {
                hist.pop_front();
            }
            hist.push_back(peak_luma);
            peak_luma < 8
        }
    }

    /// Returns the last 12 peak probed brightness levels (oldest first).
    pub(crate) fn recent_levels() -> Vec<u8> {
        brightness_history()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .copied()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::encode_rgb8_png;

    #[test]
    fn pixel_rows_reject_invalid_pitch_and_truncation() {
        use super::rows_fit;
        assert!(rows_fit(3440, 2, 4, 13824, 27584));
        assert!(!rows_fit(3440, 2, 4, 13824, 27583));
        assert!(!rows_fit(3440, 2, 4, 13759, 27584));
        assert!(!rows_fit(1, 1, 4, 0, 4));
        assert!(!rows_fit(1, 0, 4, 4, 4));
        assert!(!rows_fit(usize::MAX, 1, 4, 4, 4));
    }

    #[test]
    fn readback_keeps_the_full_last_pitch_for_sdr_and_hdr() {
        use super::{d3d12, readback_bytes};
        let mut fp = d3d12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        fp.Footprint.Width = 3440;
        fp.Footprint.Height = 1440;
        fp.Footprint.Depth = 1;
        for (bytes, pitch) in [(13_760, 13_824), (27_520, 27_648)] {
            fp.Footprint.RowPitch = pitch;
            let full = u64::from(pitch) * 1440;
            let required = full - u64::from(pitch) + bytes;
            assert_eq!(readback_bytes(&fp, 1440, bytes, required), Some(full));
            assert_eq!(readback_bytes(&fp, 1440, bytes, full), Some(full));
            assert_eq!(readback_bytes(&fp, 1440, bytes, required - 1), None);
            assert_eq!(readback_bytes(&fp, 1440, bytes, u64::MAX), None);
            assert_eq!(readback_bytes(&fp, 360, bytes, full), None);
        }
    }

    #[test]
    fn png_encoder_emits_valid_signature_and_chunks() {
        let scanlines = [0u8, 255, 0, 0, 0, 255, 0, 0, 0, 0, 255, 255, 255, 255];
        let png = encode_rgb8_png(2, 2, &scanlines);
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(png.windows(4).any(|w| w == b"IHDR"));
        assert!(png.windows(4).any(|w| w == b"IDAT"));
        assert!(png.ends_with(b"IEND\xAE\x42\x60\x82"));
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn probe_shape_guard_filters_invalid_textures() {
        use super::diag::is_probeable_shape;
        assert!(!is_probeable_shape(28, 2, 3, 1920, 1080));
        assert!(!is_probeable_shape(28, 1, 2, 1920, 1080));
        assert!(!is_probeable_shape(28, 1, 4, 1920, 1080));
        assert!(!is_probeable_shape(28, 1, 3, 63, 1080));
        assert!(!is_probeable_shape(28, 1, 3, 1920, 0));
        // Cases the old pinning test had: 4x samples, a buffer, an empty
        // texture, and a format outside the 8-bit set (R32G32B32A32_FLOAT).
        assert!(!is_probeable_shape(27, 4, 3, 1920, 1080));
        assert!(!is_probeable_shape(27, 1, 0, 1920, 1080));
        assert!(!is_probeable_shape(27, 1, 3, 0, 0));
        assert!(!is_probeable_shape(0, 1, 3, 1920, 1080));
        assert!(!is_probeable_shape(2, 1, 3, 1920, 1080));
        for fmt in [27i32, 28, 29, 87, 90, 91] {
            assert!(is_probeable_shape(fmt, 1, 3, 1920, 1080));
            assert!(is_probeable_shape(fmt, 1, 3, 64, 64));
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn draw_byte_follows_parse_as_before() {
        use super::diag::parse_follow;
        let plain = parse_follow("s1+8@root3.5>>4&255*16#128^3/32").unwrap();
        assert_eq!(
            (plain.target.as_str(), plain.source.as_str()),
            ("s1+8", "root3")
        );
        assert_eq!(
            (plain.word, plain.shift, plain.mask, plain.scale),
            (5, 4, 255, 16)
        );
        assert_eq!((plain.len, plain.count, plain.stride), (128, 3, 32));
        assert!(plain.pick.is_none());

        let bare = parse_follow("slot@u2.0").unwrap();
        assert_eq!(
            (bare.word, bare.shift, bare.mask, bare.scale),
            (0, 0, u64::from(u32::MAX), 1)
        );
        assert_eq!((bare.len, bare.count, bare.stride), (64, 1, 0));

        let heap = parse_follow("heap@u7&1023>>10&4095*48#96").unwrap();
        assert_eq!(
            (heap.source.as_str(), heap.word, heap.shift, heap.mask),
            ("u7", 0, 0, u64::from(u32::MAX))
        );
        assert_eq!((heap.scale, heap.len, heap.count), (48, 96, 1));
        let pick = heap.pick.unwrap();
        assert_eq!(
            (pick.user, pick.slot_mask, pick.shift, pick.element_mask),
            (7, 1023, 10, 4095)
        );

        // Caps: 64 Ki elements, 1 MiB.
        let capped = parse_follow("u1@u2.0#99999999^100000/4").unwrap();
        assert_eq!((capped.len, capped.count), (1 << 20, 1 << 16));

        for rejected in [
            "u1@u2.0#0",
            "u1@u2.0^0/4",
            "u1@u2.0>>32",
            "x1@u2.0",
            "u1@v2.0",
            "u1@u2",
            "heap@u7&1>>2&3^2/4",
            "heap@u7&1>>32&3",
            "s1@u2.0",
        ] {
            assert!(parse_follow(rejected).is_none(), "{rejected}");
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn ops_lines_name_the_list_in_hex() {
        use super::diag::{ring_line, write_op_line};
        let mut file = Vec::new();
        write_op_line(&mut file, 1, 0x1f20, "draw 3 vertices").unwrap();
        write_op_line(&mut file, 2, 0, "clear rtv").unwrap();
        assert_eq!(
            String::from_utf8(file).unwrap(),
            "1 list 0x1f20 draw 3 vertices\n2 list 0x0 clear rtv\n"
        );
        assert_eq!(
            ring_line(77, 0xabc, "copy 4 bytes"),
            "frame 77 list 0xabc copy 4 bytes"
        );
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn cells_file_has_its_grid_header_and_changed_cells() {
        use super::diag::cell_report;
        // Slots 0..48 before, 48..96 after; cells 2 and 47 change.
        let sample = |slot: u64| match slot {
            50 => 0x11223344,
            95 => 0xff,
            _ => 0,
        };
        let records = [(4, 12, 0x5000, 0, 48), (4, 13, 0x6000, 0, 0)];
        assert_eq!(
            cell_report(&records, sample, 3),
            "grid 8x6 of each draw's first target; 2 draws read, 3 not for want of slots\n\
             12 0x5000 2:00000000>11223344 47:00000000>000000ff\n"
        );
    }

    #[test]
    fn png_texels_tone_maps_unorm_and_typeless_rgb10_pq() {
        use super::PngTexels;
        use crate::hdr_color::{pack_rgb10, pq_encode_nits};
        use windows::Win32::Graphics::Dxgi::Common as dxgi;

        let white_pq = (pq_encode_nits(200.0) * 1023.0).round() as u16;
        let texel = pack_rgb10([white_pq; 3]).to_le_bytes();
        for fmt in [
            dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
            dxgi::DXGI_FORMAT_R10G10B10A2_TYPELESS,
        ] {
            let pq = PngTexels::for_format(fmt, true).expect("pq layout");
            let rgb = pq.pixel(&texel);
            assert!(rgb.iter().all(|&c| c >= 235), "{fmt:?}: {rgb:?}");

            let sdr = PngTexels::for_format(fmt, false).expect("sdr layout");
            let raw = sdr.pixel(&texel);
            assert!(raw.iter().all(|&c| c < 165), "{fmt:?} raw: {raw:?}");
        }
        assert!(PngTexels::for_format(dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS, false).is_some());
        assert!(PngTexels::for_format(dxgi::DXGI_FORMAT_B8G8R8A8_TYPELESS, false).is_some());
    }
}
