//! Pure in-memory parsers, decoders, and surface addressers for Xbox Series
//! binary title formats.
//!
//! No module in this crate performs filesystem or OS I/O:
//! - [`bcpack`]: Xbox BCPack GPU texture bitstream decompressor.
//! - [`gfx`]: Scaleform GFx / SWF container parser and `DefineShape3` encoder.
//! - [`texture`]: GFX10.3 tiled surface layout computation and detile/tile transfers.
//! - [`xma`]: XMA2 audio packet demuxer and WMA Pro frame decoder.

/// Xbox BCPack GPU texture decompression.
pub mod bcpack;
mod bcpack_archive;
/// Scaleform GFx container codec and vector shape builder.
pub mod gfx;
/// GFX10.3 / RDNA2 tiled surface layout calculator and CPU detiler.
pub mod texture;
/// XMA2 audio packet framing and WMA Pro frame decoder.
pub mod xma;
