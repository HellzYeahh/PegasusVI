//! What submissions leave for others to read: the time and bytes counted
//! for the frame-rate line, and the device-removed data of a failed one.

use std::sync::atomic::AtomicU64;

use super::{Host, HostList, removal};

/// Microseconds spent in submissions since the last frame-rate line:
/// `[0]` preparing them on the CPU (title memory copies, texture
/// detiling), `[1]` waiting for the card.
pub(super) static SUBMISSION_US: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the last frame-rate line, after submissions: `[0]` microseconds
/// spent comparing shader-written ranges and putting them back into title
/// memory, `[1]` the bytes that differed.
pub(super) static COPY_BACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Host {
    /// The device-removed data on the lists of a failed submission
    /// ([`removal::removal_data`]).
    pub(super) fn removal_data(&self, failed: &[&HostList]) -> String {
        removal::removal_data(&self.device, failed)
    }
}
