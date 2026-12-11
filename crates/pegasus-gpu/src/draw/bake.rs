//! Pixel programs whose draws run once and are never drawn again: a pipeline
//! with one of them waits for its host pipeline rather than dropping the draw
//! (`crate::pipeline::make`, `lasting`), since what they would have drawn is
//! lost for good.

/// The programs, by the first 16 hex digits of their hash, as the frame
/// listings print it.
pub(crate) const BAKED_PIXEL_HASHES: [&str; 12] = [
    // The title's decoration bake (`PS_BakeDecorations_*`): characters' skin
    // drawn into a 256x256 corner of 2048x2048 targets while they load, with
    // no texture named in a table.
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    // Its blends of decorations into a character (`PS_DecorationBlend_*`,
    // #335).
    "fcee612943c008e0",
    "d126bcae5d5d8d26",
    // Look-up tables integrated once (environment lighting, area lights,
    // hair; #335). Dropped, they stay zero: black skin, dark interiors.
    "a467d848ace5810d",
    "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0",
    "1b86ffadd1d70850",
    "8919e24c5ce2816a",
    "2a0d503ba0532798",
];
