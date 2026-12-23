//! Frame screenshot capture and optional `diagnostics` target/pixel inspection.
//!
//! When `PEGASUS_CAPTURE=<dir>` is configured, encodes RGB8 PNG frames on a
//! background thread (half-res by default, or full output resolution when
//! `PEGASUS_CAPTURE_NATIVE=1`) using `zlib-rs` and IEEE CRC-32 across
//! power-of-two frames, explicit frame lists, world-entry cadence, and F7 /
//! `now`-file on-demand requests.
//!
//! When `feature = "diagnostics"` is enabled, additionally records per-frame
//! operation logs (`frame-<n>-ops.txt`), black-frame pixel probes, render-target
//! PNG/raw dumps (`texels`), per-draw grid cell deltas (`frame-<n>-cells.txt`),
//! and buffer byte diffs (`frame-<n>-bytes.txt` via `bytes_file`).

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12 as d3d;
use windows::Win32::Graphics::Dxgi::Common as dxgi;

static ARMED_DEMAND_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static WORLD_ENTRY_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// Returns the `PEGASUS_CAPTURE` destination directory, if configured.
pub(crate) fn capture_dir() -> Option<&'static PathBuf> {
    static OUTPUT_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    OUTPUT_DIR
        .get_or_init(|| pegasus_core::env::var_os("PEGASUS_CAPTURE").map(PathBuf::from))
        .as_ref()
}

/// Legacy alias for [`capture_dir`].
#[allow(unused_imports)]
pub(crate) use self::capture_dir as folder;

fn world_cadence_active() -> bool {
    static WORLD_FLAG: OnceLock<bool> = OnceLock::new();
    *WORLD_FLAG.get_or_init(|| pegasus_core::env::var_os("PEGASUS_CAPTURE_WORLD").is_some())
}

/// Number of consecutive frames captured on an on-demand trigger: parsed from a
/// single untrimmed positive integer in `PEGASUS_CAPTURE_FRAMES` (comma-lists
/// fall back to `1`).
fn demand_span_frames() -> u64 {
    static SPAN: OnceLock<u64> = OnceLock::new();
    *SPAN.get_or_init(|| {
        let Ok(raw) = pegasus_core::env::var("PEGASUS_CAPTURE_FRAMES") else {
            return 1;
        };
        raw.parse::<u64>().ok().filter(|&n| n > 0).unwrap_or(1)
    })
}

fn within_demand_span(frame_idx: u64) -> bool {
    let start = ARMED_DEMAND_FRAME.load(Ordering::Relaxed);
    start != u64::MAX
        && frame_idx >= start
        && frame_idx.saturating_sub(start) < demand_span_frames()
}

/// Arms an on-demand capture three presents ahead (bound to F7).
pub fn on_key() {
    if capture_dir().is_none() {
        tracing::warn!("pegasus capture key ignored: PEGASUS_CAPTURE is not set");
        return;
    }
    let scheduled = crate::queue::presented().saturating_add(3);
    ARMED_DEMAND_FRAME.store(scheduled, Ordering::Relaxed);
    tracing::debug!(
        target_frame = scheduled,
        "pegasus on-demand frame capture armed"
    );
}

/// Returns `true` when `frame_idx` is scheduled for explicit full capture/tracing.
pub(crate) fn listed(frame_idx: u64) -> bool {
    static REQUESTED_FRAMES: OnceLock<Vec<u64>> = OnceLock::new();
    let in_list = REQUESTED_FRAMES
        .get_or_init(|| {
            pegasus_core::env::var("PEGASUS_CAPTURE_FRAMES")
                .unwrap_or_default()
                .split(',')
                .filter_map(|item| item.trim().parse::<u64>().ok())
                .collect()
        })
        .contains(&frame_idx);

    static POLLED_AT: AtomicU64 = AtomicU64::new(u64::MAX);
    if POLLED_AT.swap(frame_idx, Ordering::Relaxed) != frame_idx
        && let Some(dir) = capture_dir()
        && std::fs::remove_file(dir.join("now")).is_ok()
    {
        ARMED_DEMAND_FRAME.store(frame_idx.saturating_add(2), Ordering::Relaxed);
    }

    let first_world = WORLD_ENTRY_FRAME.load(Ordering::Relaxed);
    let milestone =
        first_world != u64::MAX && matches!(frame_idx.wrapping_sub(first_world), 2 | 6 | 30 | 80);

    in_list || within_demand_span(frame_idx) || milestone
}

/// Observes cumulative draws per presented frame to detect 3D world entry (`>= 500` draws).
pub(crate) fn frame_drew(frame_idx: u64, total_draws: u64) {
    static PRIOR_DRAWS: AtomicU64 = AtomicU64::new(0);
    let prior = PRIOR_DRAWS.swap(total_draws, Ordering::Relaxed);
    if !world_cadence_active() || total_draws.saturating_sub(prior) < 500 {
        return;
    }
    if WORLD_ENTRY_FRAME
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

/// Returns `true` when a PNG screenshot should be captured for `frame_idx`.
pub(crate) fn wanted(frame_idx: u64) -> bool {
    if capture_dir().is_none() {
        return false;
    }
    let first_world = WORLD_ENTRY_FRAME.load(Ordering::Relaxed);
    let pre_world =
        world_cadence_active() && first_world == u64::MAX && frame_idx.is_multiple_of(16);

    static WORLD_PERIOD: OnceLock<u64> = OnceLock::new();
    let period = *WORLD_PERIOD.get_or_init(|| {
        let Ok(raw) = pegasus_core::env::var("PEGASUS_CAPTURE_WORLD_EVERY") else {
            return 8;
        };
        raw.trim()
            .parse::<u64>()
            .ok()
            .filter(|&n| n > 0)
            .unwrap_or(8)
    });
    let periodic_world = world_cadence_active()
        && first_world != u64::MAX
        && frame_idx > first_world
        && (frame_idx - first_world).is_multiple_of(period);

    frame_idx.is_power_of_two() || listed(frame_idx) || pre_world || periodic_world
}

/// Conversion rule from 4-byte back-buffer texels to sRGB8 PNG RGB triples.
pub(crate) enum PngTexels {
    Rgba8,
    Bgra8,
    /// `R10G10B10A2_UNORM`: requantized directly or tone-mapped from BT.2020 PQ
    /// to SDR sRGB when presenting in HDR10.
    Rgb10(crate::hdr_color::Rgb10ToSrgb8),
}

impl PngTexels {
    /// Selects the texel decoder for `format`, applying PQ tone-mapping when `pq` is set.
    pub(crate) fn for_format(format: dxgi::DXGI_FORMAT, pq: bool) -> Option<Self> {
        match format {
            dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS
            | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
            | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => Some(Self::Rgba8),
            dxgi::DXGI_FORMAT_B8G8R8A8_TYPELESS
            | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM
            | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Some(Self::Bgra8),
            dxgi::DXGI_FORMAT_R10G10B10A2_TYPELESS | dxgi::DXGI_FORMAT_R10G10B10A2_UNORM => {
                let mapper = crate::hdr_color::Rgb10ToSrgb8::new(
                    pq,
                    crate::hdr::paper_white(),
                    crate::hdr::peak_nits(),
                );
                Some(Self::Rgb10(mapper))
            }
            _ => None,
        }
    }

    /// Decodes a single 4-byte texel slice into `[r, g, b]`.
    #[inline]
    pub(crate) fn pixel(&self, texel: &[u8]) -> [u8; 3] {
        match self {
            Self::Rgba8 => [texel[0], texel[1], texel[2]],
            Self::Bgra8 => [texel[2], texel[1], texel[0]],
            Self::Rgb10(mapper) => {
                let packed = u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]);
                mapper.convert(packed)
            }
        }
    }
}

/// Validates that `height` strided rows of `width * bpp` bytes fit inside `len`
/// (trailing padding after the final row's visible texels is optional).
pub(crate) fn rows_fit(width: usize, height: usize, bpp: usize, pitch: usize, len: usize) -> bool {
    let Some(row_bytes) = width.checked_mul(bpp) else {
        return false;
    };
    if row_bytes == 0 || height == 0 || pitch < row_bytes || len < row_bytes {
        return false;
    }
    (height - 1) <= (len - row_bytes) / pitch
}

/// Queues an asynchronous PNG write named `frame-<frame_idx>.png`.
pub(crate) fn save(
    frame_idx: u64,
    width: u32,
    height: u32,
    row_pitch: usize,
    layout: &PngTexels,
    pixels: &[u8],
) {
    let stem = format!("frame-{frame_idx}");
    dispatch_png_write(&stem, width, height, row_pitch, layout, pixels);
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn save_rgba_or_bgra(
    stem: &str,
    width: u32,
    height: u32,
    row_pitch: usize,
    bgra: bool,
    pixels: &[u8],
) {
    let layout = if bgra {
        PngTexels::Bgra8
    } else {
        PngTexels::Rgba8
    };
    dispatch_png_write(stem, width, height, row_pitch, &layout, pixels);
}

fn dispatch_png_write(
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

    static FULL_RES: OnceLock<bool> = OnceLock::new();
    let stride_px: u32 = if *FULL_RES
        .get_or_init(|| pegasus_core::env::var("PEGASUS_CAPTURE_NATIVE").is_ok_and(|v| v == "1"))
    {
        1
    } else {
        2
    };
    let dst_w = (width / stride_px).max(1);
    let dst_h = (height / stride_px).max(1);
    let max_x = width.saturating_sub(1) as usize;
    let max_y = height.saturating_sub(1) as usize;
    let step = stride_px as usize;

    let mut raw_scanlines = Vec::with_capacity((dst_w as usize * 3 + 1) * dst_h as usize);
    for y in 0..dst_h as usize {
        raw_scanlines.push(0); // PNG filter byte: None
        let sy = (y * step).min(max_y);
        let row = &pixels[sy * row_pitch..];
        for x in 0..dst_w as usize {
            let sx = (x * step).min(max_x) * 4;
            raw_scanlines.extend_from_slice(&layout.pixel(&row[sx..sx + 4]));
        }
    }

    let dest_file = dir.join(format!("{stem}.png"));
    let spawn_res = std::thread::Builder::new()
        .name(String::from("capture"))
        .spawn(move || {
            let encoded = encode_rgb8_png(dst_w, dst_h, &raw_scanlines);
            match std::fs::write(&dest_file, encoded) {
                Ok(()) => tracing::trace!(path = %dest_file.display(), "pegasus capture PNG saved"),
                Err(err) => tracing::warn!(
                    path = %dest_file.display(),
                    %err,
                    "pegasus capture PNG write failed"
                ),
            }
        });
    if let Err(err) = spawn_res {
        tracing::warn!(%err, "pegasus capture failed to spawn PNG encoder thread");
    }
}

/// Encodes filter-prefixed 8-bit truecolor RGB scanlines into a valid PNG byte stream.
pub(crate) fn encode_rgb8_png(width: u32, height: u32, scanlines: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(scanlines.len() / 2 + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr_body = [0u8; 13];
    ihdr_body[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr_body[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr_body[8] = 8; // 8-bit depth
    ihdr_body[9] = 2; // RGB truecolor
    push_chunk(&mut out, *b"IHDR", &ihdr_body);

    let mut zlib_buf = vec![0u8; zlib_rs::compress_bound(scanlines.len())];
    let (idat, status) =
        zlib_rs::compress_slice(&mut zlib_buf, scanlines, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(status, zlib_rs::ReturnCode::Ok);
    push_chunk(&mut out, *b"IDAT", idat);
    push_chunk(&mut out, *b"IEND", &[]);
    out
}

fn push_chunk(dst: &mut Vec<u8>, tag: [u8; 4], data: &[u8]) {
    dst.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let crc_start = dst.len();
    dst.extend_from_slice(&tag);
    dst.extend_from_slice(data);
    let crc = crc32_ieee(&dst[crc_start..]);
    dst.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    let lut = TABLE.get_or_init(|| {
        let mut tbl = [0u32; 256];
        for (i, slot) in tbl.iter_mut().enumerate() {
            let mut v = i as u32;
            for _ in 0..8 {
                v = if (v & 1) != 0 {
                    (v >> 1) ^ 0xEDB8_8320
                } else {
                    v >> 1
                };
            }
            *slot = v;
        }
        tbl
    });
    let mut state = u32::MAX;
    for &b in bytes {
        let idx = ((state ^ u32::from(b)) & 0xFF) as usize;
        state = (state >> 8) ^ lut[idx];
    }
    !state
}

/// Allocates a row-major `D3D12_HEAP_TYPE_READBACK` buffer of `byte_len` bytes
/// in `COPY_DEST` state and registers it under `HostPool::Diagnostics`.
fn alloc_readback_buffer(device: &d3d::ID3D12Device, byte_len: u64) -> Option<d3d::ID3D12Resource> {
    let heap = d3d::D3D12_HEAP_PROPERTIES {
        Type: d3d::D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };

    let desc = d3d::D3D12_RESOURCE_DESC {
        Dimension: d3d::D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: byte_len,
        Layout: d3d::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        SampleDesc: dxgi::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        MipLevels: 1,
        DepthOrArraySize: 1,
        Height: 1,
        ..Default::default()
    };

    let mut created: Option<d3d::ID3D12Resource> = None;
    // SAFETY: Valid D3D12 device and initialized buffer descriptors.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                d3d::D3D12_HEAP_FLAG_NONE,
                &desc,
                d3d::D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut created,
            )
            .ok()?;
    }
    let buffer = created?;
    crate::hostmem::committed(crate::hostmem::HostPool::Diagnostics, &heap, &buffer);
    Some(buffer)
}

/// Computes the full row-padded readback buffer size for a 2D texture plane at
/// offset zero (retaining the final row's stride padding for full-row mappers).
fn readback_bytes(
    fp: &d3d::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    row_bytes: u64,
    required: u64,
) -> Option<u64> {
    let sub = fp.Footprint;
    let pitch = u64::from(sub.RowPitch);
    let invalid = fp.Offset != 0
        || sub.Depth != 1
        || sub.Width == 0
        || rows == 0
        || rows != sub.Height
        || row_bytes == 0
        || row_bytes > pitch;
    if invalid {
        return None;
    }
    let full_rows = pitch.checked_mul(u64::from(rows))?;
    let min_required = full_rows - pitch + row_bytes;
    let total = required.max(full_rows);
    if required < min_required || total > isize::MAX as u64 {
        return None;
    }
    Some(total)
}

/// Allocates a readback buffer and records a copy of subresource 0 of `texture`.
pub(crate) fn read_back(
    device: &d3d::ID3D12Device,
    cmd: &d3d::ID3D12GraphicsCommandList,
    texture: &d3d::ID3D12Resource,
) -> Option<(d3d::ID3D12Resource, d3d::D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    read_back_plane(device, cmd, texture, 0)
}

fn read_back_plane(
    device: &d3d::ID3D12Device,
    cmd: &d3d::ID3D12GraphicsCommandList,
    texture: &d3d::ID3D12Resource,
    subresource: u32,
) -> Option<(d3d::ID3D12Resource, d3d::D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    let mut placed = d3d::D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut row_count = 0u32;
    let mut row_width_bytes = 0u64;
    let mut copy_bytes = 0u64;

    // SAFETY: `texture` is live; output pointers point to initialized stack locals.
    unsafe {
        let tex_desc = texture.GetDesc();
        let sub_count = 1u32;
        device.GetCopyableFootprints(
            &tex_desc,
            subresource,
            sub_count,
            0,
            Some(&mut placed),
            Some(&mut row_count),
            Some(&mut row_width_bytes),
            Some(&mut copy_bytes),
        );
    }

    let alloc_bytes = readback_bytes(&placed, row_count, row_width_bytes, copy_bytes)?;
    let rb = alloc_readback_buffer(device, alloc_bytes)?;

    // SAFETY: `cmd` is open and both copy locations refer to live resources kept alive across the call.
    unsafe {
        let dst = d3d::D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rb),
            Type: d3d::D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: d3d::D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: placed,
            },
        };

        let src = d3d::D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: d3d::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: d3d::D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: subresource,
            },
        };

        cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
    }
    Some((rb, placed))
}

/// Maps a completed back-buffer readback from [`read_back`] and queues PNG encoding.
pub(crate) fn save_read_back(
    frame_idx: u64,
    readback: &d3d::ID3D12Resource,
    footprint: &d3d::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let sub = footprint.Footprint;
    let Some(texels) = PngTexels::for_format(sub.Format, crate::planes::back_buffer_is_pq()) else {
        tracing::warn!(
            format = sub.Format.0,
            "pegasus capture skipped unsupported readback format"
        );
        return;
    };

    let mut cpu_addr: *mut c_void = std::ptr::null_mut();
    // SAFETY: GPU copy retired prior to calling `save_read_back`.
    unsafe {
        if readback.Map(0, None, Some(&mut cpu_addr)).is_err() || cpu_addr.is_null() {
            return;
        }
        let span_bytes = (sub.RowPitch as usize).saturating_mul(sub.Height as usize);
        let mapped_slice = std::slice::from_raw_parts(cpu_addr.cast::<u8>(), span_bytes);
        save(
            frame_idx,
            sub.Width,
            sub.Height,
            sub.RowPitch as usize,
            &texels,
            mapped_slice,
        );
        readback.Unmap(0, None);
    }
}

/// Alias for `diag::HeapPickRule` expected by `draw/probe.rs`.
#[cfg(feature = "diagnostics")]
#[allow(unused_imports)]
pub(crate) use diag::HeapPickRule as Pick;

/// Alias for `diag::DrawByteFilter` expected by `draw/probe.rs`.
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
    use std::ffi::c_void;
    use std::io::Write;
    use std::sync::{Arc, Mutex, OnceLock, atomic};

    use windows::Win32::Graphics::Direct3D12 as d3d;
    use windows::Win32::Graphics::Dxgi::Common as dxgi;

    use super::bytes_file::{self, DrawRead, ViewRead};
    use super::texels;
    use super::{
        ARMED_DEMAND_FRAME, WORLD_ENTRY_FRAME, alloc_readback_buffer, capture_dir, listed,
        read_back, read_back_plane, save_rgba_or_bgra, within_demand_span, world_cadence_active,
    };

    pub(crate) const FOLLOW_BYTE_CAP: u64 = 1024 * 1024;
    pub(crate) const BYTES_SLOT_CAP: u64 = 2048;

    const BLACK_PROBE_GRID: u32 = 4;
    const PIXEL_SLOT_STRIDE: u64 = 512;
    const CELL_GRID_X: u32 = 8;
    const CELL_GRID_Y: u32 = 6;
    const CELL_BUFFER_SLOTS: u64 = 1 << 20;
    const BYTE_BUFFER_SLOTS: u64 = 1 << 12;
    const PRE_WORLD_LOG_CAP: usize = 6000;
    const MAX_FOLLOW_REPEAT: u64 = 1 << 16;

    pub(crate) struct HeapPickRule {
        pub(crate) user: u32,
        pub(crate) slot_mask: u64,
        pub(crate) shift: u32,
        pub(crate) element_mask: u64,
    }

    pub(crate) struct DrawFollow {
        pub(crate) pick: Option<HeapPickRule>,
        pub(crate) count: u64,
        pub(crate) stride: u64,
        pub(crate) len: u64,
        pub(crate) scale: u64,
        pub(crate) mask: u64,
        pub(crate) shift: u32,
        pub(crate) word: u64,
        pub(crate) source: String,
        pub(crate) target: String,
    }

    pub(crate) struct DrawByteFilter {
        pub(crate) hash: String,
        pub(crate) follows: Vec<DrawFollow>,
    }

    pub(crate) struct DrawByteView {
        pub(crate) label: String,
        pub(crate) address: u64,
        pub(crate) len: u64,
        pub(crate) note: String,
        pub(crate) host: Result<(d3d::ID3D12Resource, u64, String, u64), String>,
    }

    thread_local! {
        static THREAD_OP_SEQ: Cell<u64> = const { Cell::new(0) };
    }

    fn pre_world_log() -> &'static Mutex<VecDeque<String>> {
        static LOG: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();
        LOG.get_or_init(|| Mutex::new(VecDeque::new()))
    }

    type TargetTable = Mutex<Vec<(usize, Arc<crate::resource::HostTexture>)>>;

    fn noted_targets() -> &'static TargetTable {
        static TABLE: TargetTable = Mutex::new(Vec::new());
        &TABLE
    }

    fn luma_ring() -> &'static Mutex<VecDeque<u8>> {
        static RING: OnceLock<Mutex<VecDeque<u8>>> = OnceLock::new();
        RING.get_or_init(|| Mutex::new(VecDeque::new()))
    }

    fn target_frame_for_window(window_frame: u64) -> Option<u64> {
        if listed(window_frame) {
            return Some(window_frame);
        }
        let demand = ARMED_DEMAND_FRAME.load(atomic::Ordering::Relaxed);
        (demand == window_frame.saturating_add(1)).then_some(demand)
    }

    fn target_dumps_enabled(window_frame: u64) -> bool {
        static DUMP_ALL_FLAG: OnceLock<bool> = OnceLock::new();
        let dump_all = *DUMP_ALL_FLAG
            .get_or_init(|| pegasus_core::env::var_os("PEGASUS_DUMP_TARGETS").is_some());
        target_frame_for_window(window_frame)
            .is_some_and(|f| capture_dir().is_some() && (within_demand_span(f) || dump_all))
    }

    pub(super) fn flush_pre_world_ops() {
        let Some(dir) = capture_dir() else {
            return;
        };
        let lines: Vec<String> = {
            let mut ring = pre_world_log().lock().unwrap_or_else(|e| e.into_inner());
            ring.drain(..).collect()
        };
        let _ = std::fs::write(dir.join("before-world-ops.txt"), lines.join("\n"));
    }

    pub(super) fn ring_line(frame: u64, list_id: usize, what: &str) -> String {
        format!("frame {frame} list {list_id:#x} {what}")
    }

    pub(super) fn write_op_line(
        sink: &mut impl Write,
        number: u64,
        list_id: usize,
        what: &str,
    ) -> std::io::Result<()> {
        writeln!(sink, "{number} list {list_id:#x} {what}")
    }

    pub(crate) fn op(list_id: usize, describe: impl FnOnce() -> String) {
        let win_frame = crate::queue::presented().saturating_add(1);
        let Some(frame_num) = target_frame_for_window(win_frame) else {
            record_pre_world_op(win_frame, list_id, describe);
            return;
        };

        let Some(dir) = capture_dir() else {
            return;
        };
        let detail = describe();

        static FILES: OnceLock<Mutex<Vec<(u64, u64, std::fs::File)>>> = OnceLock::new();
        let mut files = FILES
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let pos = match files.iter().position(|e| e.0 == frame_num) {
            Some(i) => i,
            None if files.iter().any(|e| e.0 > frame_num) => return,
            None => {
                let Ok(fh) = std::fs::File::create(dir.join(format!("frame-{frame_num}-ops.txt")))
                else {
                    return;
                };
                if files.len() >= 3 {
                    files.remove(0);
                }
                files.push((frame_num, 0, fh));
                files.len() - 1
            }
        };

        let rec = &mut files[pos];
        rec.1 += 1;
        let _ = write_op_line(&mut rec.2, rec.1, list_id, &detail);
        THREAD_OP_SEQ.set(rec.1);
    }

    fn record_pre_world_op(win_frame: u64, list_id: usize, describe: impl FnOnce() -> String) {
        if !world_cadence_active() || WORLD_ENTRY_FRAME.load(atomic::Ordering::Relaxed) != u64::MAX
        {
            return;
        }
        static PER_FRAME_CAP: OnceLock<Mutex<(u64, u32)>> = OnceLock::new();
        {
            let mut st = PER_FRAME_CAP
                .get_or_init(|| Mutex::new((0, 0)))
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if st.0 != win_frame {
                *st = (win_frame, 0);
            }
            st.1 += 1;
            if st.1 > 300 {
                return;
            }
        }
        let line = ring_line(win_frame, list_id, &describe());
        let mut ring = pre_world_log().lock().unwrap_or_else(|e| e.into_inner());
        if ring.len() >= PRE_WORLD_LOG_CAP {
            ring.pop_front();
        }
        ring.push_back(line);
    }

    pub(crate) fn last_op_seq() -> u64 {
        THREAD_OP_SEQ.get()
    }

    pub(crate) fn keep_last_op<R>(body: impl FnOnce() -> R) -> R {
        let prev = THREAD_OP_SEQ.get();
        let out = body();
        THREAD_OP_SEQ.set(prev);
        out
    }

    pub(crate) fn note_target(res_ptr: crate::object::This) {
        if res_ptr.is_null() || !target_dumps_enabled(crate::queue::presented().saturating_add(1)) {
            return;
        }
        let key = res_ptr as usize;
        let mut guard = noted_targets().lock().unwrap_or_else(|e| e.into_inner());
        if guard.iter().any(|&(k, _)| k == key) {
            return;
        }
        if let Some(tex) = crate::resource::host_copy(res_ptr) {
            guard.push((key, tex));
        }
    }

    pub(crate) fn dump_targets(frame_idx: u64) {
        let list = {
            let mut guard = noted_targets().lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        let Some(host_ctx) = crate::host::host() else {
            return;
        };

        for (index, (raw_addr, tex)) in list.iter().enumerate() {
            // SAFETY: Live D3D12 texture inside `HostTexture`.
            let desc = unsafe { tex.texture.GetDesc() };
            if desc.SampleDesc.Count > 1
                || desc.Dimension != d3d::D3D12_RESOURCE_DIMENSION_TEXTURE2D
            {
                continue;
            }
            dump_one_target(
                host_ctx,
                tex,
                frame_idx,
                index,
                *raw_addr as crate::object::This,
                &desc,
            );
        }
        flush_cell_grid(frame_idx);
        flush_draw_bytes(frame_idx);
    }

    fn dump_one_target(
        host_ctx: &crate::host::Host,
        tex: &crate::resource::HostTexture,
        frame_idx: u64,
        ord: usize,
        res_ptr: crate::object::This,
        desc: &d3d::D3D12_RESOURCE_DESC,
    ) {
        let Ok(cmd_list) = host_ctx.new_list() else {
            return;
        };
        let (enter_copy, exit_copy) =
            crate::barriers::bracket(tex, crate::barriers::ACCESS_COPY_SOURCE);
        let d3d_cmd = cmd_list.d3d_list();
        crate::barriers::record_textures(d3d_cmd, &enter_copy);
        let primary_rb = read_back(&host_ctx.device, d3d_cmd, &tex.texture);
        let single_plane = desc.MipLevels == 1 && desc.DepthOrArraySize == 1;
        let stencil_rb = (single_plane && matches!(desc.Format.0, 19..=22 | 44..=47))
            .then(|| read_back_plane(&host_ctx.device, d3d_cmd, &tex.texture, 1))
            .flatten();
        crate::barriers::record_textures(d3d_cmd, &exit_copy);
        cmd_list.close();
        host_ctx.execute(&[&cmd_list]);

        if let Some((sbuf, sfp)) = stencil_rb {
            emit_stencil_stats(&sbuf, &sfp, frame_idx, res_ptr);
        }
        let Some((mbuf, mfp)) = primary_rb else {
            return;
        };

        let sub = mfp.Footprint;
        let mut cpu_addr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `host_ctx.execute` waited for copy completion; footprint rows fit in buffer.
        unsafe {
            if mbuf.Map(0, None, Some(&mut cpu_addr)).is_err() || cpu_addr.is_null() {
                return;
            }
            let pitch = sub.RowPitch as usize;
            let raw_plane =
                std::slice::from_raw_parts(cpu_addr.cast::<u8>(), pitch * sub.Height as usize);
            if matches!(desc.Format.0, 44..=47) {
                let (depths, top_bytes) = texels::depth24_counts(
                    sub.Width as usize,
                    sub.Height as usize,
                    pitch,
                    raw_plane,
                );
                tracing::debug!(
                    resource = ?res_ptr,
                    ?depths,
                    ?top_bytes,
                    "capture: 24-bit depth plane, (distinct values, most common (value, texels))"
                );
            }
            if want_raw_dump(desc.Width, desc.Height) {
                let fname = format!(
                    "frame-{frame_idx}-{ord:02}-{res_ptr:?}-{}x{}-f{}-p{pitch}.raw",
                    desc.Width, desc.Height, desc.Format.0
                );
                if let Some(dir) = capture_dir()
                    && let Err(error) = std::fs::write(dir.join(fname), raw_plane)
                {
                    tracing::warn!(%error, "capture: raw texels of a target not written");
                }
            }
            match texels::picture(
                sub.Format.0 as u32,
                sub.Width as usize,
                sub.Height as usize,
                pitch,
                raw_plane,
            ) {
                Some(pic) => {
                    emit_picture_stats(sub.Format.0 as u32, &pic, sub.Width, sub.Height);
                    let stem = format!(
                        "frame-{frame_idx}-{ord:02}-{res_ptr:?}-{}x{}-f{}",
                        desc.Width, desc.Height, desc.Format.0
                    );
                    save_rgba_or_bgra(
                        &stem,
                        sub.Width,
                        sub.Height,
                        sub.Width as usize * 4,
                        false,
                        &pic.rgba,
                    );
                }
                None => tracing::debug!(
                    format = sub.Format.0,
                    resource = ?res_ptr,
                    "capture: target left out, its format is not read"
                ),
            }
            mbuf.Unmap(0, None);
        }
    }

    fn emit_picture_stats(format: u32, pic: &texels::Picture, width: u32, height: u32) {
        if let Some(vals) = &pic.values {
            tracing::debug!(
                format,
                low = vals.low,
                high = vals.high,
                nonzero_percent = vals.nonzero_percent,
                nan_percent = vals.nan_percent,
                infinite_percent = vals.infinite_percent,
                "capture: target values (picture scaled between low and high)"
            );
        }
        for (x, y, texel) in &pic.texels {
            tracing::debug!(format, x, y, ?texel, "capture: target texel, four channels");
        }
        if let Some(words) = &pic.words {
            tracing::debug!(
                format,
                nonzero_bits_percent = words.nonzero_bits_percent,
                packed_high = words.packed_high,
                "capture: target read as packed light (R9G9B9E5)"
            );
            tracing::debug!(
                format,
                width,
                height,
                zero = words.classes[0],
                one_to_15 = words.classes[1],
                to_255 = words.classes[2],
                to_24_bits = words.classes[3],
                larger = words.classes[4],
                all_ones = words.classes[5],
                highest_below_ones = words.highest_below_ones,
                "capture: target read as plain 32-bit words, by size"
            );
        }
    }

    fn want_raw_dump(width: u64, height: u32) -> bool {
        static FILTER: OnceLock<Option<Vec<(u64, u32)>>> = OnceLock::new();
        let cfg = FILTER.get_or_init(|| {
            pegasus_core::env::var("PEGASUS_DUMP_RAW")
                .ok()
                .map(|raw| texels::raw_sizes(&raw))
        });
        texels::raw_size_wanted(cfg.as_deref(), width, height)
    }

    fn emit_stencil_stats(
        buf: &d3d::ID3D12Resource,
        fp: &d3d::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        frame_idx: u64,
        res_ptr: crate::object::This,
    ) {
        let sub = fp.Footprint;
        let width = sub.Width as usize;
        let height = sub.Height as usize;
        let pitch = sub.RowPitch as usize;
        if width == 0 || height == 0 {
            return;
        }
        let mut cpu_addr: *mut c_void = std::ptr::null_mut();
        // SAFETY: Copy finished prior to call; stencil plane is 1 byte/texel with unpadded last row.
        unsafe {
            if buf.Map(0, None, Some(&mut cpu_addr)).is_err() || cpu_addr.is_null() {
                return;
            }
            let raw =
                std::slice::from_raw_parts(cpu_addr.cast::<u8>(), pitch * (height - 1) + width);
            let stats = texels::stencil_counts(width, height, pitch, raw);
            tracing::debug!(
                frame = frame_idx,
                resource = ?res_ptr,
                width,
                height,
                values = ?stats.values,
                texels_with_bit = ?stats.bits,
                bit3_box = ?stats.bit3_box,
                "capture: stencil plane, most common (value, texels), texels per bit, box of bit 0x08"
            );
            buf.Unmap(0, None);
        }
    }

    fn valid_view_tag(name: &str) -> bool {
        let all_digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
        if let Some(idx) = name.strip_prefix("root") {
            return all_digits(idx);
        }
        if let Some(idx) = name.strip_prefix('u') {
            return all_digits(idx);
        }
        let Some(rest) = name.strip_prefix('s') else {
            return false;
        };
        rest.split_once('+')
            .is_some_and(|(slot, dword)| all_digits(slot) && all_digits(dword))
    }

    /// Parses one `PEGASUS_DUMP_DRAW_BYTES` follow expression.
    pub(crate) fn parse_follow(spec: &str) -> Option<DrawFollow> {
        let (head_a, count, stride) = match spec.split_once('^') {
            Some((prefix, rep)) => {
                let (cnt_s, step_s) = rep.split_once('/')?;
                let cnt = cnt_s.parse::<u64>().ok().filter(|&n| n > 0)?;
                let step = step_s.parse::<u64>().ok()?;
                (prefix, cnt.min(MAX_FOLLOW_REPEAT), step)
            }
            None => (spec, 1, 0),
        };
        let (head_b, len) = match head_a.split_once('#') {
            Some((prefix, bytes_s)) => {
                let bytes = bytes_s.parse::<u64>().ok().filter(|&n| n > 0)?;
                (prefix, bytes.min(FOLLOW_BYTE_CAP))
            }
            None => (head_a, 64),
        };
        let (target_s, rhs) = head_b.split_once('@')?;
        let (expr, scale_s) = rhs.split_once('*').unwrap_or((rhs, "1"));
        let scale = scale_s.parse::<u64>().ok()?;
        let parse_shift = |s: &str| s.parse::<u32>().ok().filter(|&v| v < 32);
        let full_u32 = u64::from(u32::MAX);

        if target_s == "heap" {
            if count > 1 {
                return None;
            }
            let (user_s, tail1) = expr.strip_prefix('u')?.split_once('&')?;
            let (slot_mask_s, tail2) = tail1.split_once(">>")?;
            let (shift_s, elem_mask_s) = tail2.split_once('&')?;
            let user = user_s.parse::<u32>().ok()?;
            let pick = HeapPickRule {
                user,
                slot_mask: slot_mask_s.parse::<u64>().ok()?,
                shift: parse_shift(shift_s)?,
                element_mask: elem_mask_s.parse::<u64>().ok()?,
            };
            return Some(DrawFollow {
                target: String::from("heap"),
                source: format!("u{user}"),
                word: 0,
                shift: 0,
                mask: full_u32,
                scale,
                len,
                count,
                stride,
                pick: Some(pick),
            });
        }

        let (src_s, field_s) = expr.rsplit_once('.')?;
        let (word_shift_s, mask) = match field_s.split_once('&') {
            Some((ws, m)) => (ws, m.parse::<u64>().ok()?),
            None => (field_s, full_u32),
        };
        let (word_s, shift) = match word_shift_s.split_once(">>") {
            Some((w, sh)) => (w, parse_shift(sh)?),
            None => (word_shift_s, 0),
        };
        let word = word_s.parse::<u64>().ok()?;
        let valid = (target_s == "slot" || valid_view_tag(target_s)) && valid_view_tag(src_s);
        valid.then(|| DrawFollow {
            target: target_s.to_owned(),
            source: src_s.to_owned(),
            word,
            shift,
            mask,
            scale,
            len,
            count,
            stride,
            pick: None,
        })
    }

    fn parse_filter_entry(raw_entry: &str) -> DrawByteFilter {
        let mut parts = raw_entry.split(':');
        let hash = parts
            .next()
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let mut follows = Vec::new();
        for token in parts {
            if let Some(rule) = parse_follow(token) {
                follows.push(rule);
            } else {
                tracing::warn!(
                    entry = raw_entry,
                    follow = token,
                    "PEGASUS_DUMP_DRAW_BYTES: follow left out; the forms are \
                     <view or slot>@<view>.<word>[>><shift>][&<mask>][*<scale>][#<bytes>][^<count>/<stride>] \
                     with views s<slot>+<dword>, root<slot> or u<index>, and \
                     heap@u<index>&<slot mask>>><shift>&<element mask>[*<scale>][#<bytes>], numbers in decimal"
                );
            }
        }
        DrawByteFilter { hash, follows }
    }

    pub(crate) fn bytes_wanted_list() -> Option<&'static [DrawByteFilter]> {
        static FILTERS: OnceLock<Vec<DrawByteFilter>> = OnceLock::new();
        let list = FILTERS.get_or_init(|| {
            let env_val = pegasus_core::env::var("PEGASUS_DUMP_DRAW_BYTES").unwrap_or_default();
            let parsed: Vec<DrawByteFilter> = env_val
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(parse_filter_entry)
                .collect();
            let filter_count = parsed.len();
            if filter_count > 0 {
                tracing::debug!(
                    programs = filter_count,
                    "PEGASUS_DUMP_DRAW_BYTES: the draws of these programs in dumped frames write the leading \
                     bytes of every buffer they read, host copy beside title memory, to frame-<n>-bytes.txt"
                );
            }
            parsed
        });
        (!list.is_empty() && target_dumps_enabled(crate::queue::presented().saturating_add(1)))
            .then_some(list)
    }

    struct DrawByteBufferPool {
        readback: d3d::ID3D12Resource,
        cursor: u64,
        draws: Vec<DrawRead>,
        dropped_slots: u64,
    }

    fn draw_byte_pool() -> &'static Mutex<Option<DrawByteBufferPool>> {
        static POOL: OnceLock<Mutex<Option<DrawByteBufferPool>>> = OnceLock::new();
        POOL.get_or_init(|| Mutex::new(None))
    }

    pub(crate) fn record_draw_bytes(
        cmd_list: &crate::host::HostList,
        op_seq: u64,
        stage_name: String,
        extra_notes: Vec<String>,
        bound_views: Vec<DrawByteView>,
    ) {
        let win = crate::queue::presented().saturating_add(1);
        let frame_num = target_frame_for_window(win).unwrap_or(win);
        let mut lock = draw_byte_pool().lock().unwrap_or_else(|e| e.into_inner());
        let pool = match lock.as_mut() {
            Some(existing) => existing,
            None => {
                let Some(host_ctx) = crate::host::host() else {
                    return;
                };
                let Some(rb) =
                    alloc_readback_buffer(&host_ctx.device, BYTES_SLOT_CAP * BYTE_BUFFER_SLOTS)
                else {
                    tracing::warn!("PEGASUS_DUMP_DRAW_BYTES: no readback buffer could be created");
                    return;
                };
                lock.insert(DrawByteBufferPool {
                    readback: rb,
                    cursor: 0,
                    draws: Vec::new(),
                    dropped_slots: 0,
                })
            }
        };
        let mut barrier_issued = false;
        let mut view_reads = Vec::with_capacity(bound_views.len());
        for view in bound_views {
            let read_len = view.len.min(BYTES_SLOT_CAP);
            let mut title_buf = vec![0u8; read_len as usize];
            let title_ok = view.address != 0
                && crate::host::read_title(view.address as *const u8, &mut title_buf);

            let host_copy = view.host.and_then(|(src, offset, label, held)| {
                // SAFETY: Live D3D12 buffer provided by caller.
                let buf_width = unsafe { src.GetDesc() }.Width;
                let bytes = read_len.min(buf_width.saturating_sub(offset)).min(held);
                if bytes == 0 {
                    return Err(format!(
                        "{label}: nothing held at offset {offset:#x} (buffer is {buf_width:#x} bytes)"
                    ));
                }
                if pool.cursor >= BYTE_BUFFER_SLOTS {
                    pool.dropped_slots += 1;
                    return Err(format!("{label}: readback buffer full"));
                }
                let slot = pool.cursor;
                pool.cursor += 1;
                if !barrier_issued {
                    crate::barriers::wait(cmd_list, crate::barriers::OwnWait::AheadOfDump);
                    barrier_issued = true;
                }
                // SAFETY: Open list and verified in-bounds buffer copy range.
                unsafe {
                    cmd_list.d3d_list().CopyBufferRegion(
                        &pool.readback,
                        slot * BYTES_SLOT_CAP,
                        &src,
                        offset,
                        bytes,
                    );
                }
                Ok((slot, bytes, format!("{label}+{offset:#x}")))
            });

            view_reads.push(ViewRead {
                label: view.label,
                address: view.address,
                len: read_len,
                note: view.note,
                title: title_ok.then_some(title_buf),
                host: host_copy,
            });
        }

        pool.draws.push(DrawRead {
            frame: frame_num,
            op: op_seq,
            stage: stage_name,
            notes: extra_notes,
            views: view_reads,
        });
    }

    fn flush_draw_bytes(frame_idx: u64) {
        let mut lock = draw_byte_pool().lock().unwrap_or_else(|e| e.into_inner());
        let (Some(pool), Some(dir)) = (lock.as_mut(), capture_dir()) else {
            return;
        };
        let (mut ready, deferred): (Vec<_>, Vec<_>) =
            pool.draws.drain(..).partition(|d| d.frame <= frame_idx);
        pool.draws = deferred;
        let dropped = std::mem::take(&mut pool.dropped_slots);
        let allocated = pool.cursor;
        if pool.draws.is_empty() {
            pool.cursor = 0;
        }
        if ready.is_empty() {
            return;
        }
        ready.sort_by_key(|d| d.op);

        let mut cpu_addr: *mut c_void = std::ptr::null_mut();
        // SAFETY: Present-time flush runs after GPU retirement; `allocated` slots were reserved.
        let (body, summary) = unsafe {
            if pool.readback.Map(0, None, Some(&mut cpu_addr)).is_err() {
                tracing::warn!(
                    frame = frame_idx,
                    "PEGASUS_DUMP_DRAW_BYTES: readback buffer could not be mapped"
                );
                return;
            }
            let data = std::slice::from_raw_parts(
                cpu_addr.cast::<u8>(),
                (allocated * BYTES_SLOT_CAP) as usize,
            );
            let res = bytes_file::draw_lines(&ready, data, BYTES_SLOT_CAP);
            pool.readback.Unmap(0, None);
            res
        };

        tracing::debug!(
            frame = frame_idx,
            draws = summary.draws,
            views = summary.views,
            host_not_read = summary.unread,
            title_unreadable = summary.untitled,
            differ = summary.differ,
            no_room = dropped,
            "PEGASUS_DUMP_DRAW_BYTES: draws and views read; views with no host bytes, with no title \
             bytes, with the two differing, and left out for want of room"
        );
        let Ok(mut fh) = std::fs::File::create(dir.join(format!("frame-{frame_idx}-bytes.txt")))
        else {
            return;
        };
        let _ = writeln!(fh, "{}", bytes_file::header(frame_idx, &summary, dropped));
        let _ = fh.write_all(body.as_bytes());
    }

    type CellRecord = (u64, u64, usize, u64, u64);

    struct CellGridPool {
        readback: d3d::ID3D12Resource,
        cursor: u64,
        draws: Vec<CellRecord>,
        dropped_draws: u64,
    }

    fn cell_grid_pool() -> &'static Mutex<Option<CellGridPool>> {
        static POOL: OnceLock<Mutex<Option<CellGridPool>>> = OnceLock::new();
        POOL.get_or_init(|| Mutex::new(None))
    }

    pub(super) fn is_probeable_shape(
        fmt: i32,
        samples: u32,
        dim: i32,
        width: u64,
        height: u64,
    ) -> bool {
        let supported_fmt = matches!(fmt, 27..=29 | 87 | 90 | 91);
        supported_fmt
            && samples == 1
            && dim == d3d::D3D12_RESOURCE_DIMENSION_TEXTURE2D.0
            && width >= 64
            && height >= 64
    }

    pub(crate) fn probe_cells(
        cmd: &d3d::ID3D12GraphicsCommandList,
        tex: &d3d::ID3D12Resource,
    ) -> Option<u64> {
        if !target_dumps_enabled(crate::queue::presented().saturating_add(1)) {
            return None;
        }
        // SAFETY: Live D3D12 texture.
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

        let grid_len = u64::from(CELL_GRID_X * CELL_GRID_Y);
        let (rb_buf, first_slot) = {
            let mut lock = cell_grid_pool().lock().unwrap_or_else(|e| e.into_inner());
            let pool = match lock.as_mut() {
                Some(existing) => existing,
                None => {
                    let host_ctx = crate::host::host()?;
                    let rb = alloc_readback_buffer(
                        &host_ctx.device,
                        PIXEL_SLOT_STRIDE * CELL_BUFFER_SLOTS,
                    )?;
                    lock.insert(CellGridPool {
                        readback: rb,
                        cursor: 0,
                        draws: Vec::new(),
                        dropped_draws: 0,
                    })
                }
            };
            if pool.cursor + grid_len > CELL_BUFFER_SLOTS {
                pool.dropped_draws += 1;
                return None;
            }
            let base = pool.cursor;
            pool.cursor += grid_len;
            (pool.readback.clone(), base)
        };

        let [before_bar, after_bar] = crate::barriers::read_first(tex, 0x4, false)?;
        crate::barriers::record_textures(cmd, &[before_bar]);
        for cell in 0..(CELL_GRID_X * CELL_GRID_Y) {
            let cx = (2 * (cell % CELL_GRID_X) + 1) * (desc.Width as u32) / (2 * CELL_GRID_X);
            let cy = (2 * (cell / CELL_GRID_X) + 1) * desc.Height / (2 * CELL_GRID_Y);
            // SAFETY: Open command list, live resources, in-bounds 1x1 texel coordinates.
            unsafe {
                copy_texel_1x1(
                    cmd,
                    tex,
                    &rb_buf,
                    desc.Format,
                    PIXEL_SLOT_STRIDE * (first_slot + u64::from(cell)),
                    cx,
                    cy,
                );
            }
        }
        crate::barriers::record_textures(cmd, &[after_bar]);
        Some(first_slot)
    }

    pub(crate) fn cells_of_draw(op_seq: u64, target_addr: usize, before: u64, after: u64) {
        let win = crate::queue::presented().saturating_add(1);
        let frame_num = target_frame_for_window(win).unwrap_or(win);
        if let Some(pool) = cell_grid_pool()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            pool.draws
                .push((frame_num, op_seq, target_addr, before, after));
        }
    }

    fn flush_cell_grid(frame_idx: u64) {
        let mut lock = cell_grid_pool().lock().unwrap_or_else(|e| e.into_inner());
        let (Some(pool), Some(dir)) = (lock.as_mut(), capture_dir()) else {
            return;
        };
        let (ready, pending): (Vec<_>, Vec<_>) =
            pool.draws.drain(..).partition(|r| r.0 <= frame_idx);
        pool.draws = pending;
        let dropped = std::mem::take(&mut pool.dropped_draws);
        let allocated = pool.cursor;
        if pool.draws.is_empty() {
            pool.cursor = 0;
        }
        if ready.is_empty() {
            return;
        }
        let Ok(mut fh) = std::fs::File::create(dir.join(format!("frame-{frame_idx}-cells.txt")))
        else {
            return;
        };
        let mut cpu_addr: *mut c_void = std::ptr::null_mut();
        // SAFETY: Present-time flush runs after GPU retirement.
        unsafe {
            if pool.readback.Map(0, None, Some(&mut cpu_addr)).is_err() {
                return;
            }
            let bytes = std::slice::from_raw_parts(
                cpu_addr.cast::<u8>(),
                (allocated * PIXEL_SLOT_STRIDE) as usize,
            );
            let read_slot = |slot: u64| -> u32 {
                let off = (slot * PIXEL_SLOT_STRIDE) as usize;
                u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            };
            let _ = fh.write_all(cell_report(&ready, read_slot, dropped).as_bytes());
            pool.readback.Unmap(0, None);
        }
    }

    pub(super) fn cell_report(
        records: &[CellRecord],
        sample: impl Fn(u64) -> u32,
        no_room: u64,
    ) -> String {
        let mut out = format!(
            "grid {CELL_GRID_X}x{CELL_GRID_Y} of each draw's first target; {} draws read, {no_room} not for want of slots\n",
            records.len()
        );
        for &(_, op_seq, target, pre, post) in records {
            let changed: Vec<String> = (0..u64::from(CELL_GRID_X * CELL_GRID_Y))
                .filter_map(|i| {
                    let a = sample(pre + i);
                    let b = sample(post + i);
                    (a != b).then(|| format!("{i}:{a:08x}>{b:08x}"))
                })
                .collect();
            if !changed.is_empty() {
                out.push_str(&format!("{op_seq} {target:#x} {}\n", changed.join(" ")));
            }
        }
        out
    }

    unsafe fn copy_texel_1x1(
        cmd: &d3d::ID3D12GraphicsCommandList,
        src_tex: &d3d::ID3D12Resource,
        dst_buf: &d3d::ID3D12Resource,
        format: dxgi::DXGI_FORMAT,
        dst_offset: u64,
        x: u32,
        y: u32,
    ) {
        let footprint = d3d::D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: dst_offset,
            Footprint: d3d::D3D12_SUBRESOURCE_FOOTPRINT {
                Format: format,
                RowPitch: 256,
                Width: 1,
                Height: 1,
                Depth: 1,
            },
        };

        let dst = d3d::D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(dst_buf) },
            Type: d3d::D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: d3d::D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };

        let src = d3d::D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(src_tex) },
            Type: d3d::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: d3d::D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };

        let box_1x1 = d3d::D3D12_BOX {
            back: 1,
            left: x,
            right: x + 1,
            top: y,
            bottom: y + 1,
            ..Default::default()
        };

        unsafe { cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, Some(&box_1x1)) };
    }

    /// Samples a 4x4 texel grid into a fresh readback buffer for black-frame checks.
    pub(crate) fn probe(
        device: &d3d::ID3D12Device,
        cmd: &d3d::ID3D12GraphicsCommandList,
        tex: &d3d::ID3D12Resource,
    ) -> Option<d3d::ID3D12Resource> {
        // SAFETY: Live D3D12 texture.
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
        let samples = u64::from(BLACK_PROBE_GRID * BLACK_PROBE_GRID);
        let rb = alloc_readback_buffer(device, PIXEL_SLOT_STRIDE * samples)?;
        for idx in 0..(BLACK_PROBE_GRID * BLACK_PROBE_GRID) {
            let sx =
                (2 * (idx % BLACK_PROBE_GRID) + 1) * (desc.Width as u32) / (2 * BLACK_PROBE_GRID);
            let sy = (2 * (idx / BLACK_PROBE_GRID) + 1) * desc.Height / (2 * BLACK_PROBE_GRID);
            // SAFETY: Open command list, valid texture and freshly allocated readback buffer.
            unsafe {
                copy_texel_1x1(
                    cmd,
                    tex,
                    &rb,
                    desc.Format,
                    PIXEL_SLOT_STRIDE * u64::from(idx),
                    sx,
                    sy,
                );
            }
        }
        Some(rb)
    }

    /// Returns `true` when every probed RGB sample is below the black threshold (`8`).
    pub(crate) fn black(readback: &d3d::ID3D12Resource) -> bool {
        let mut cpu_addr: *mut c_void = std::ptr::null_mut();
        // SAFETY: GPU copy retired prior to inspection.
        let max_rgb = unsafe {
            if readback.Map(0, None, Some(&mut cpu_addr)).is_err() {
                return false;
            }
            let total =
                (PIXEL_SLOT_STRIDE * u64::from(BLACK_PROBE_GRID * BLACK_PROBE_GRID)) as usize;
            let bytes = std::slice::from_raw_parts(cpu_addr.cast::<u8>(), total);
            let peak = bytes
                .chunks(PIXEL_SLOT_STRIDE as usize)
                .flat_map(|slot| slot[..3].iter().copied())
                .max()
                .unwrap_or(0);
            readback.Unmap(0, None);
            peak
        };

        let mut hist = luma_ring().lock().unwrap_or_else(|e| e.into_inner());
        if hist.len() >= 12 {
            hist.pop_front();
        }
        hist.push_back(max_rgb);
        max_rgb < 8
    }

    /// Returns the last 12 peak probed RGB channel levels (oldest first).
    pub(crate) fn recent_levels() -> Vec<u8> {
        luma_ring()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .collect()
    }
}

#[cfg(test)]
mod capture_unit_tests {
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
        use super::{d3d, readback_bytes};
        let mut fp = d3d::D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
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
