//! 16-bit typed buffer view reinterpretation for shaders that move 16-bit
//! lanes through unsigned integer handles.
//!
//! When the shader translator lowers 16-bit half-float or signed-int buffer
//! accesses onto unsigned integer handles (`HostShader::half_views`), native
//! `R16*_UINT` views already transport raw bit patterns without conversion.
//! Typed `R16*_FLOAT` and `R16*_SINT` buffer views require a transient
//! unsigned-integer twin view of identical lane geometry so reads/writes carry
//! bit patterns faithfully while preserving the title's original descriptor for
//! standard floating-point consumers.

use std::sync::Once;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering};

use crate::descriptor::View;

/// `D3D12_SRV_DIMENSION_BUFFER` / `D3D12_UAV_DIMENSION_BUFFER` / `D3D12_RESOURCE_DIMENSION_BUFFER`.
const DIM_BUFFER: u32 = 1;

/// DXGI 16-bit format constants relevant to raw-lane integer transport.
mod dxgi16 {
    pub const R16G16B16A16_FLOAT: u32 = 10;
    pub const R16G16B16A16_UINT: u32 = 12;
    pub const R16G16B16A16_SINT: u32 = 14;

    pub const R16G16_FLOAT: u32 = 34;
    pub const R16G16_UINT: u32 = 36;
    pub const R16G16_SINT: u32 = 38;

    pub const R16_FLOAT: u32 = 54;
    pub const R16_UINT: u32 = 57;
    pub const R16_SINT: u32 = 59;
}

/// Classification of a typed buffer view's DXGI format for 16-bit integer lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HalfViewKind {
    /// Already an unsigned 16-bit integer format; usable without a twin.
    NativeUnsigned,
    /// 16-bit float or signed format with a bit-compatible unsigned twin format.
    NeedsUnsignedTwin(u32),
    /// Format cannot be transparently aliased onto a 16-bit unsigned lane view.
    Incompatible,
}

#[inline]
const fn classify_format(dxgi_fmt: u32) -> HalfViewKind {
    match dxgi_fmt {
        dxgi16::R16G16B16A16_UINT | dxgi16::R16G16_UINT | dxgi16::R16_UINT => {
            HalfViewKind::NativeUnsigned
        }
        dxgi16::R16G16B16A16_FLOAT | dxgi16::R16G16B16A16_SINT => {
            HalfViewKind::NeedsUnsignedTwin(dxgi16::R16G16B16A16_UINT)
        }
        dxgi16::R16G16_FLOAT | dxgi16::R16G16_SINT => {
            HalfViewKind::NeedsUnsignedTwin(dxgi16::R16G16_UINT)
        }
        dxgi16::R16_FLOAT | dxgi16::R16_SINT => HalfViewKind::NeedsUnsignedTwin(dxgi16::R16_UINT),
        _ => HalfViewKind::Incompatible,
    }
}

/// Returns the non-zero DXGI format of `view` when it describes a typed buffer view.
#[inline]
fn typed_buffer_dxgi(view: &View) -> Option<u32> {
    let raw_fmt = match view {
        View::Shader(_, Some(words)) | View::Unordered(_, _, Some(words))
            if words[1] == DIM_BUFFER =>
        {
            words[0]
        }
        View::Placed(_, res_words, view_words)
            if res_words[0] == DIM_BUFFER && view_words[1] == DIM_BUFFER =>
        {
            view_words[0]
        }
        _ => return None,
    };
    (raw_fmt != 0).then_some(raw_fmt)
}

/// Clones `view` with its descriptor format field replaced by `replacement_fmt`.
fn clone_with_format(view: &View, replacement_fmt: u32) -> Option<View> {
    let mut cloned = view.clone();
    match &mut cloned {
        View::Shader(_, Some(words)) | View::Unordered(_, _, Some(words)) => {
            words[0] = replacement_fmt;
            Some(cloned)
        }
        View::Placed(_, _, view_words) => {
            view_words[0] = replacement_fmt;
            Some(cloned)
        }
        _ => None,
    }
}

/// Produces an unsigned 16-bit integer twin of `view` when `view` is a typed
/// 16-bit float or signed-integer buffer view; returns `None` otherwise.
pub(crate) fn twin(src_view: &View) -> Option<View> {
    let fmt = typed_buffer_dxgi(src_view)?;
    match classify_format(fmt) {
        HalfViewKind::NeedsUnsignedTwin(uint_fmt) => clone_with_format(src_view, uint_fmt),
        HalfViewKind::NativeUnsigned | HalfViewKind::Incompatible => None,
    }
}

/// Inspects the descriptor at a shader half-view binding site, returning a
/// synthesized unsigned twin if required and updating telemetry.
pub(crate) fn looked(slot_view: Option<&View>) -> Option<View> {
    bump_counter(N::Looked, 1);
    let dxgi = slot_view.and_then(typed_buffer_dxgi);

    #[cfg(feature = "diagnostics")]
    {
        let bucket = dxgi.map_or(0, |f| f.min(255)) as usize;
        TELEMETRY.format_hist[bucket].fetch_add(1, Ordering::Relaxed);
    }

    let Some(view_ref) = slot_view else {
        return None;
    };

    let Some(fmt) = dxgi else {
        bump_counter(N::Unhandled, 1);
        warn_unhandled_once(0);
        return None;
    };

    match classify_format(fmt) {
        HalfViewKind::NativeUnsigned => None,
        HalfViewKind::NeedsUnsignedTwin(_) => {
            // A view kind that carries no format words cannot be twinned: it
            // moves unconverted, like an incompatible format.
            let made = twin(view_ref);
            if made.is_none() {
                bump_counter(N::Unhandled, 1);
                warn_unhandled_once(fmt);
            }
            made
        }
        HalfViewKind::Incompatible => {
            bump_counter(N::Unhandled, 1);
            warn_unhandled_once(fmt);
            None
        }
    }
}

fn warn_unhandled_once(dxgi_fmt: u32) {
    static WARNED: Once = Once::new();
    WARNED.call_once(|| {
        tracing::warn!(
            dxgi_format = dxgi_fmt,
            "halves: shader performs uint16 lane transport on unsupported view (0 = non-typed/non-buffer); values pass unconverted"
        );
    });
}

/// Records shader translation metadata for any shader that binds 16-bit
/// half-view table slots.
pub(crate) fn translated(
    shader_hash: &str,
    stage_label: &str,
    emitted: &pegasus_shader::emit::HostShader,
) {
    if emitted.half_views.is_empty() {
        return;
    }
    bump_counter(N::Programs, 1);
    bump_counter(N::Places, emitted.half_views.len() as u64);
    bump_counter(N::Accesses, u64::from(emitted.half_accesses));
    tracing::debug!(
        stage = stage_label,
        shader_hash,
        slot_coords = ?emitted.half_views,
        uint16_accesses = emitted.half_accesses,
        "halves: registered shader using uint16 table-view lowering"
    );
}

/// Telemetry counters for 16-bit half-view lowering and runtime twin synthesis.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum HalfCounter {
    Programs = 0,
    Places = 1,
    Accesses = 2,
    Binds = 3,
    Looked = 4,
    Twins = 5,
    Fresh = 6,
    Unhandled = 7,
}

/// Short name the draw path uses for [`HalfCounter`] (`halves::N::Binds`).
pub(crate) type N = HalfCounter;

#[inline]
fn bump_counter(metric: N, delta: u64) {
    add(metric, delta);
}

#[cfg(feature = "diagnostics")]
struct HalfTelemetry {
    counters: [AtomicU64; 8],
    format_hist: [AtomicU64; 256],
}

#[cfg(feature = "diagnostics")]
impl HalfTelemetry {
    const fn new() -> Self {
        Self {
            counters: [const { AtomicU64::new(0) }; 8],
            format_hist: [const { AtomicU64::new(0) }; 256],
        }
    }
}

#[cfg(feature = "diagnostics")]
static TELEMETRY: HalfTelemetry = HalfTelemetry::new();

#[inline]
pub(crate) fn add(_metric: N, _delta: u64) {
    #[cfg(feature = "diagnostics")]
    TELEMETRY.counters[_metric as usize].fetch_add(_delta, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    let denom = frame_count.max(1.0);
    let total = |m: N| TELEMETRY.counters[m as usize].load(Ordering::Relaxed);
    let avg = |m: N| TELEMETRY.counters[m as usize].swap(0, Ordering::Relaxed) as f64 / denom;

    let mut seen_formats = Vec::new();
    for (idx, cell) in TELEMETRY.format_hist.iter().enumerate() {
        let hits = cell.load(Ordering::Relaxed);
        if hits > 0 {
            seen_formats.push(format!("{idx}={hits}"));
        }
    }
    let fmt_summary = if seen_formats.is_empty() {
        String::from("none")
    } else {
        seen_formats.join(", ")
    };

    tracing::debug!(
        "  halves[uint16]: shaders={} sites={} ops={} | /frame: binds={:.1} inspected={:.1} twins={:.1} fresh_lists={:.1} | unhandled={} | dxgi_hist=[{}]",
        total(N::Programs),
        total(N::Places),
        total(N::Accesses),
        avg(N::Binds),
        avg(N::Looked),
        avg(N::Twins),
        avg(N::Fresh),
        total(N::Unhandled),
        fmt_summary,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_buffer_srv(fmt: u32) -> View {
        let mut desc = [0u32; 10];
        desc[0] = fmt;
        desc[1] = DIM_BUFFER;
        View::Shader(0x1000, Some(desc))
    }

    #[test]
    fn classifies_all_16bit_variants_correctly() {
        assert_eq!(
            classify_format(dxgi16::R16G16B16A16_UINT),
            HalfViewKind::NativeUnsigned
        );
        assert_eq!(
            classify_format(dxgi16::R16G16_UINT),
            HalfViewKind::NativeUnsigned
        );
        assert_eq!(
            classify_format(dxgi16::R16_UINT),
            HalfViewKind::NativeUnsigned
        );

        assert_eq!(
            classify_format(dxgi16::R16G16B16A16_FLOAT),
            HalfViewKind::NeedsUnsignedTwin(dxgi16::R16G16B16A16_UINT)
        );
        assert_eq!(
            classify_format(dxgi16::R16G16B16A16_SINT),
            HalfViewKind::NeedsUnsignedTwin(dxgi16::R16G16B16A16_UINT)
        );
        assert_eq!(
            classify_format(dxgi16::R16G16_FLOAT),
            HalfViewKind::NeedsUnsignedTwin(dxgi16::R16G16_UINT)
        );
        assert_eq!(
            classify_format(dxgi16::R16G16_SINT),
            HalfViewKind::NeedsUnsignedTwin(dxgi16::R16G16_UINT)
        );
        assert_eq!(
            classify_format(dxgi16::R16_FLOAT),
            HalfViewKind::NeedsUnsignedTwin(dxgi16::R16_UINT)
        );
        assert_eq!(
            classify_format(dxgi16::R16_SINT),
            HalfViewKind::NeedsUnsignedTwin(dxgi16::R16_UINT)
        );

        assert_eq!(classify_format(28), HalfViewKind::Incompatible);
        assert_eq!(classify_format(0), HalfViewKind::Incompatible);
    }

    #[test]
    fn twin_rewrites_float_and_sint_buffer_views_only() {
        let float_view = make_buffer_srv(dxgi16::R16G16_FLOAT);
        let rewritten = twin(&float_view).expect("R16G16_FLOAT should produce uint twin");
        assert_eq!(typed_buffer_dxgi(&rewritten), Some(dxgi16::R16G16_UINT));

        let uint_view = make_buffer_srv(dxgi16::R16_UINT);
        assert!(twin(&uint_view).is_none());

        let mut tex_desc = [0u32; 10];
        tex_desc[0] = dxgi16::R16_FLOAT;
        tex_desc[1] = 4; // Texture2D
        let tex_view = View::Shader(0x2000, Some(tex_desc));
        assert!(twin(&tex_view).is_none());
    }
}
