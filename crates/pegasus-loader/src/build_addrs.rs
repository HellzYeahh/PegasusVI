//! Verified per-build static offsets for supported Xbox Series title binaries.
//!
//! Every address lookup validates the original image BLAKE3 digest before
//! returning a runtime pointer.

/// Leading 16 hex characters of the verified Series X 1.0.2.1 title digest.
const SERIES_X_1_0_2_1_PREFIX: &str = "b99f876b74d4a77f";

/// RVA of the title's watchdog heartbeat timestamp updated by main-loop ticks.
const WATCHDOG_HEARTBEAT_RVA: usize = 0x71b6338;

/// Returns the mapped address of the watchdog heartbeat counter for a verified
/// title build, or `None` if `image_hash` does not match a known build.
pub fn watchdog_heartbeat(image_base: usize, image_hash: &blake3::Hash) -> Option<usize> {
    let hex_digest = image_hash.to_hex();
    if hex_digest.as_str().starts_with(SERIES_X_1_0_2_1_PREFIX) {
        Some(image_base + WATCHDOG_HEARTBEAT_RVA)
    } else {
        None
    }
}
