//! Content-addressed offline conversion cache for local PegasusVI title assets.
//!
//! Converters implement [`Converter`] as pure, deterministic byte-to-byte
//! transformations. [`Cache`] stores their outputs outside any source checkout,
//! addressed by a [`CacheKey`] derived from the converter identifier, format
//! version, and raw input payload.

/// Deterministic byte-buffer transformation backed by [`Cache`].
pub trait Converter: Send + Sync {
    /// Converts raw input bytes into the cached host-side artifact bytes.
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>>;

    /// Stable logical name included in the derived [`CacheKey`].
    fn id(&self) -> &'static str;

    /// Format revision bumped whenever output semantics change for identical input.
    fn version(&self) -> u32;
}

mod cache;

pub use self::cache::{Cache, CacheKey};
