//! The title's quad sample mask (slot 142, vt+0x470).
//!
//! The console lets a list replace the pipeline's sample mask with one of
//! sixteen bits per pixel of each 2 x 2 quad: the low sixteen bits for the
//! pixel at (x even, y even) of the window, then (x odd, y even), (x even,
//! y odd) and (x odd, y odd). (That order follows the hardware's layout of
//! such masks; no code of the title's spells it out.) The mask holds until
//! the next pipeline set. D3D12 has nothing like it, so a draw under a mask
//! that drops pixels runs with a variant of its pipeline whose pixel stage
//! kills the pixels the mask leaves out; the variant reads which ones from a
//! user-data word ([`QuadMask::bits`]). A mask that enables no pixel at all
//! skips the draw, unless its first stage writes memory.

use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// What a mask means for one pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Coverage {
    /// Each pixel keeps the pipeline's own samples: the mask changes nothing.
    Unchanged,
    /// Bit `(x & 1) | (y & 1) << 1` set for each pixel the mask enables; and
    /// whether some enabled pixel has only part of its samples (the variant
    /// draws such a pixel whole: it can only keep or kill pixels).
    Pixels { enabled: u32, partial: bool },
}

/// Works out what `mask` does to a pipeline drawing `samples` samples per
/// pixel under its own `sample_mask`. Sample bits past the target's count
/// are ignored on both sides.
pub(super) fn coverage(mask: u64, samples: u32, sample_mask: u32) -> Coverage {
    let live = if samples >= 16 {
        0xffff
    } else {
        (1u32 << samples) - 1
    };
    let per_pixel: [u32; 4] = std::array::from_fn(|pixel| (mask >> (pixel * 16)) as u32 & live);
    if per_pixel
        .iter()
        .all(|&samples_on| samples_on == sample_mask & live)
    {
        return Coverage::Unchanged;
    }
    let mut enabled = 0;
    let mut partial = false;
    for (pixel, &samples_on) in per_pixel.iter().enumerate() {
        if samples_on != 0 {
            enabled |= 1 << pixel;
            partial |= samples_on != live;
        }
    }
    Coverage::Pixels { enabled, partial }
}

/// One list's quad sample mask and the last verdict on it.
#[derive(Default)]
pub(super) struct QuadMask {
    /// The mask set since the last pipeline set; none: each pipeline's own.
    pub(super) mask: Option<u64>,
    /// The verdict for the host pipeline at this address, while neither the
    /// mask nor the pipeline changes.
    verdict: Option<(usize, Coverage)>,
    /// The pixels enabled for the last draw that ran with a variant, for its
    /// pixel stage (`pegasus_shader::emit::USER_QUAD_MASK`).
    bits: u32,
    /// Diagnostics: a mask that drops something was set, and no draw has
    /// gone by it so far.
    #[cfg(feature = "diagnostics")]
    unused: bool,
}

impl QuadMask {
    pub(super) fn bits(&self) -> u32 {
        self.bits
    }

    /// A pipeline was set: its own sample mask applies again.
    pub(super) fn pipeline_set(&mut self) {
        #[cfg(feature = "diagnostics")]
        if std::mem::take(&mut self.unused) {
            tally::frame(tally::Frame::DroppedUnused);
        }
        self.mask = None;
        self.verdict = None;
    }

    fn mask_set(&mut self, mask: u64) {
        self.mask = Some(mask);
        self.verdict = None;
        #[cfg(feature = "diagnostics")]
        {
            tally::frame(tally::Frame::Masks);
            let drops_samples = mask != u64::MAX;
            if drops_samples {
                tally::frame(tally::Frame::MasksDropping);
                self.unused = true;
            }
            tally::first_sight(mask);
        }
    }

    /// The verdict for a draw with `p`, worked out once per mask and
    /// pipeline.
    fn verdict(&mut self, p: &HostPipeline) -> Coverage {
        let Some(mask) = self.mask else {
            return Coverage::Unchanged;
        };
        let at = std::ptr::from_ref(p) as usize;
        match self.verdict {
            Some((cached_at, known)) if cached_at == at => known,
            _ => {
                let fresh = coverage(mask, p.title_samples, p.title_sample_mask);
                self.verdict = Some((at, fresh));
                fresh
            }
        }
    }

    /// Diagnostics: a draw went by the mask set last.
    #[cfg(feature = "diagnostics")]
    fn used(&mut self) {
        if std::mem::take(&mut self.unused) {
            tally::frame(tally::Frame::MasksUsed);
        }
    }
}

impl super::State {
    pub(crate) fn set_quad_mask(&mut self, enables: u64) {
        if self.quad.mask != Some(enables) {
            self.bump_state_epoch();
        }
        self.quad.mask_set(enables);
    }

    /// Whether the next draw is left out: the mask enables no pixel and the
    /// bound pipeline's first stage writes no memory, so the draw would leave
    /// nothing behind.
    pub(super) fn quad_masked_out(&mut self) -> bool {
        if self.quad.mask.is_none() {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if !matches!(self.quad.verdict(p), Coverage::Pixels { enabled: 0, .. }) {
            return false;
        }
        let first_writes = p
            .stages
            .first()
            .is_some_and(|stage| stage.translated().writes || stage.translated().writes_images);
        #[cfg(feature = "diagnostics")]
        if !first_writes {
            tally::frame(tally::Frame::Skipped);
            self.quad.used();
        }
        !first_writes
    }

    /// The pipeline a draw with `p` (the bound pipeline's host pipeline)
    /// runs with: the bound pipeline's quad variant
    /// (`crate::pipeline::masked_pipeline`) when the mask drops pixels and
    /// the variant exists with the same geometry stage, noting the pixels
    /// for it; otherwise `p`, drawing every pixel as without a mask.
    pub(super) fn quad_pipeline<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        #[cfg(feature = "diagnostics")]
        if self.quad.mask.is_some() {
            self.quad.used();
        }
        let Coverage::Pixels { enabled, partial } = self.quad.verdict(p) else {
            return p;
        };
        #[cfg(feature = "diagnostics")]
        tally::draw(enabled.count_ones() as usize, partial);
        #[cfg(not(feature = "diagnostics"))]
        let _ = partial;
        let variant = crate::pipeline::masked_pipeline(self.pipeline as This)
            .filter(|v| v.rects == p.rects && v.mesh == p.mesh);
        #[cfg(feature = "diagnostics")]
        tally::frame(if variant.is_some() {
            tally::Frame::DrawnWithVariant
        } else {
            tally::Frame::DrawnWhole
        });
        match variant {
            Some(variant) => {
                self.quad.bits = enabled;
                variant
            }
            None => p,
        }
    }
}

/// Diagnostics: a pixel program's quad variant was translated; whether the
/// console depth-tests the program before running it, and whether it
/// stores.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_translated(early_tested: bool, storing: bool) {
    tally::lifetime(tally::Lifetime::VariantsTranslated);
    if early_tested {
        tally::lifetime(tally::Lifetime::TranslatedEarlyTested);
        if storing {
            tally::lifetime(tally::Lifetime::TranslatedEarlyTestedStoring);
        }
    }
}

/// Diagnostics: a quad variant pipeline was made; whether it got a pixel
/// stage.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_made(with_pixel_stage: bool) {
    tally::lifetime(tally::Lifetime::PipelinesMade);
    if with_pixel_stage {
        tally::lifetime(tally::Lifetime::MadeWithPixelStage);
    }
}

#[cfg(feature = "diagnostics")]
pub(super) use tally::report as quad_report;

/// Diagnostics counts behind [`quad_report`].
#[cfg(feature = "diagnostics")]
mod tally {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Counted per frame (emptied by each report).
    #[derive(Clone, Copy)]
    pub(super) enum Frame {
        Masks,
        MasksDropping,
        /// A dropping mask replaced by a pipeline set before any draw.
        DroppedUnused,
        /// A dropping mask some draw went by.
        MasksUsed,
        DrawnWithVariant,
        DrawnWhole,
        /// Drawn with a pixel enabled for only part of its samples.
        PartlyCovered,
        Skipped,
    }

    /// Counted since the start.
    #[derive(Clone, Copy)]
    pub(super) enum Lifetime {
        VariantsTranslated,
        TranslatedEarlyTested,
        TranslatedEarlyTestedStoring,
        PipelinesMade,
        MadeWithPixelStage,
    }

    static FRAME: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    /// Draws by the number of pixels enabled, 0 to 4.
    static BY_PIXELS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    static LIFETIME: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    pub(super) fn frame(what: Frame) {
        FRAME[what as usize].fetch_add(1, Relaxed);
    }

    pub(super) fn lifetime(what: Lifetime) {
        LIFETIME[what as usize].fetch_add(1, Relaxed);
    }

    /// A draw under a mask that drops pixels.
    pub(super) fn draw(pixels: usize, partial: bool) {
        BY_PIXELS[pixels].fetch_add(1, Relaxed);
        if partial {
            frame(Frame::PartlyCovered);
        }
    }

    /// Logs each distinct mask value the first time it is set, up to 1,024.
    pub(super) fn first_sight(mask: u64) {
        static KNOWN: std::sync::Mutex<Option<crate::host::FastSet<u64>>> =
            std::sync::Mutex::new(None);
        let mut known = KNOWN
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let known = known.get_or_insert_with(Default::default);
        if known.len() >= 1024 || !known.insert(mask) {
            return;
        }
        let pixels = [0u32, 16, 32, 48].map(|shift| format!("{:#06x}", (mask >> shift) & 0xffff));
        tracing::debug!(
            frame = crate::frame::frame_index(),
            "quad sample mask {mask:#018x} seen for the first time; per pixel (x even y even, x odd y even, x even \
             y odd, x odd y odd): {}",
            pixels.join(" ")
        );
    }

    pub(crate) fn report(frame_count: f64) {
        let per_frame = |counter: &AtomicU64| counter.swap(0, Relaxed) as f64 / frame_count;
        let [
            masks,
            dropping,
            dropped_unused,
            used,
            variant,
            drawn_whole,
            partial,
            skipped,
        ] = FRAME.each_ref().map(per_frame);
        let by_pixels = BY_PIXELS.each_ref().map(per_frame);
        let [translated, early, early_storing, made, made_stage] =
            LIFETIME.each_ref().map(|c| c.load(Relaxed));
        tracing::debug!(
            "  quad sample mask, per frame: {masks:.1} masks set, {dropping:.1} dropping samples ({used:.1} of them \
             used by a draw, {dropped_unused:.1} replaced by a pipeline set first); {:.1} draws under a dropping \
             mask, by pixels enabled: none {:.1} (kept for their stores), 1 {:.1}, 2 {:.1}, 3 {:.1}, 4 with fewer \
             samples {:.1}; {variant:.1} drawn with the variant, {drawn_whole:.1} drawn whole (no variant yet, or none), \
             {partial:.1} with a pixel of only some samples (drawn whole); {skipped:.1} draws left out (no pixel); \
             since the start: {translated} pixel-program variants translated ({early} of programs depth-tested \
             before they run, {early_storing} of those storing through views, which the variant runs even for \
             pixels the depth test rejects), {made} variant pipelines made ({made_stage} with a pixel stage)",
            by_pixels.iter().sum::<f64>(),
            by_pixels[0],
            by_pixels[1],
            by_pixels[2],
            by_pixels[3],
            by_pixels[4],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{Coverage, coverage};

    #[test]
    fn a_mask_equal_to_the_pipelines_changes_nothing() {
        assert_eq!(coverage(u64::MAX, 1, 0xffff_ffff), Coverage::Unchanged);
        assert_eq!(coverage(0x0001_0001_0001_0001, 1, 1), Coverage::Unchanged);
        // Bits past the sample count do not matter.
        assert_eq!(
            coverage(0x000f_000f_000f_000f, 4, 0xffff_ffff),
            Coverage::Unchanged
        );
        assert_eq!(
            coverage(0x00ff_00ff_00ff_00ff, 4, 0x0000_000f),
            Coverage::Unchanged
        );
        // No samples at all: nothing to tell apart.
        assert_eq!(coverage(0, 0, 0xffff), Coverage::Unchanged);
    }

    #[test]
    fn pixels_are_numbered_from_the_low_bits_up() {
        assert_eq!(
            coverage(0x0000_0000_0000_0001, 1, 1),
            Coverage::Pixels {
                enabled: 0b0001,
                partial: false
            }
        );
        assert_eq!(
            coverage(0x0000_0000_0001_0000, 1, 1),
            Coverage::Pixels {
                enabled: 0b0010,
                partial: false
            }
        );
        assert_eq!(
            coverage(0x0001_0000_0001_0000, 1, 1),
            Coverage::Pixels {
                enabled: 0b1010,
                partial: false
            }
        );
        assert_eq!(
            coverage(0, 1, 1),
            Coverage::Pixels {
                enabled: 0,
                partial: false
            }
        );
    }

    #[test]
    fn a_pixel_with_some_of_its_samples_is_partial() {
        // Four samples: pixel 0 has two, pixel 3 all four.
        assert_eq!(
            coverage(0x000f_0000_0000_0003, 4, 0xf),
            Coverage::Pixels {
                enabled: 0b1001,
                partial: true
            }
        );
        // All four pixels with all samples but the pipeline masks one out:
        // the mask differs, nothing is partial.
        assert_eq!(
            coverage(0x000f_000f_000f_000f, 4, 0x7),
            Coverage::Pixels {
                enabled: 0b1111,
                partial: false
            }
        );
        // Sixteen samples or more use the whole field.
        assert_eq!(
            coverage(0xffff_ffff_ffff_7fff, 16, 0xffff),
            Coverage::Pixels {
                enabled: 0b1111,
                partial: true
            }
        );
        assert_eq!(
            coverage(0xffff_ffff_ffff_ffff, 32, 0xffff),
            Coverage::Unchanged
        );
    }
}
