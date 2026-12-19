//! What the host's DXGI adapter says: its vendor and name, NVIDIA's driver
//! version, and the system's accounting of video memory for this process.
//! Every question goes to the adapter afresh, except the two answers that
//! cannot change during a run (the Blackwell check and the driver version),
//! which are asked once.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

use super::{Host, names_a_blackwell_card, on_wine};

const NVIDIA: u32 = 0x10de;
const AMD: u32 = 0x1002;

/// How far the card's budget must move between two looks to be said at once.
const BUDGET_STEP: u64 = 256 << 20;

/// An adapter description's name: the UTF-16 text up to its first NUL.
pub(super) fn description_text(text: &[u16]) -> String {
    let end = text
        .iter()
        .position(|&unit| unit == 0)
        .unwrap_or(text.len());
    String::from_utf16_lossy(&text[..end])
}

/// NVIDIA's driver version as its control panel writes it without the dot
/// (`61664` for 616.64), from the user-mode driver version DXGI reports:
/// the last digit of its third part, then its fourth part.
fn nvidia_version(umd: u64) -> u32 {
    let [_, _, third, fourth] = [48, 32, 16, 0].map(|shift| (umd >> shift) & 0xffff);
    (third % 10) as u32 * 10_000 + fourth as u32
}

/// Whether the card's budget moved far enough since the last look (`was`,
/// 0 before the first one) to be said.
fn budget_moved(was: u64, now: u64) -> bool {
    was != 0 && was.abs_diff(now) >= BUDGET_STEP
}

/// The four numbers the system keeps for one memory segment group.
fn group_numbers(info: &DXGI_QUERY_VIDEO_MEMORY_INFO) -> [u64; 4] {
    [
        info.Budget,
        info.CurrentUsage,
        info.AvailableForReservation,
        info.CurrentReservation,
    ]
}

impl Host {
    /// The adapter's description, when there is an adapter that gives one.
    fn adapter_desc1(&self) -> Option<DXGI_ADAPTER_DESC1> {
        let adapter = self.adapter.as_ref()?;
        // SAFETY: a plain query of a live adapter.
        unsafe { adapter.GetDesc1() }.ok()
    }

    /// The system's numbers for the card's own memory and for the PC's
    /// memory shared with it, as this process is accounted. The shared
    /// group is not asked when the card's own could not be.
    fn memory_info(&self) -> Option<[DXGI_QUERY_VIDEO_MEMORY_INFO; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut groups = [DXGI_QUERY_VIDEO_MEMORY_INFO::default(); 2];
        let [card, shared] = &mut groups;
        // SAFETY: both fill a structure of ours.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, card)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, shared)
                .ok()?;
        }
        if pegasus_core::sim::sim_vram_bytes().is_some() {
            let real_dedicated = self
                .adapter_desc1()
                .map_or(card.Budget, |desc| desc.DedicatedVideoMemory as u64);
            card.Budget = pegasus_core::sim::clamp_vram_budget(card.Budget, real_dedicated);
            card.AvailableForReservation = card.AvailableForReservation.min(card.Budget);
        }
        Some(groups)
    }

    /// Whether the host runs natively on Windows on an NVIDIA Blackwell card;
    /// it scopes the `ptxas` out-of-memory workaround (`#249`) away from Ada
    /// and Ampere (`#1201`).
    pub(crate) fn on_blackwell(&self) -> bool {
        static ANSWER: OnceLock<bool> = OnceLock::new();
        *ANSWER.get_or_init(|| {
            !on_wine()
                && self.adapter_desc1().is_some_and(|desc| {
                    desc.VendorId == NVIDIA
                        && names_a_blackwell_card(&description_text(&desc.Description))
                })
        })
    }

    /// The NVIDIA driver's version ([`nvidia_version`]), natively on Windows
    /// only; DXGI gives it through `CheckInterfaceSupport`.
    pub(crate) fn nv_driver(&self) -> Option<u32> {
        static ANSWER: OnceLock<Option<u32>> = OnceLock::new();
        *ANSWER.get_or_init(|| {
            if on_wine() {
                return None;
            }
            let vendor = self.adapter_desc1()?.VendorId;
            let adapter = self.adapter.as_ref().filter(|_| vendor == NVIDIA)?;
            // SAFETY: asks for the user-mode driver version behind IDXGIDevice.
            let umd = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok()?;
            Some(nvidia_version(umd as u64))
        })
    }

    /// In bytes: the budget and use of the card's own memory, then of the
    /// PC's memory shared with the card (where what does not fit is moved).
    /// A budget that moved by [`BUDGET_STEP`] or more since the last call is
    /// logged here, with the use at that last call: the budget dropped from
    /// 11,242 MB to about 10,300 MB at the first world frame in seven runs,
    /// and the memory line, seconds later, was the first to show it. The
    /// layer reserves nothing and makes its swap chain once, at the start.
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let [card, shared] = self.memory_info()?;
        static SEEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
        let looked = [card.Budget, card.CurrentUsage, shared.CurrentUsage];
        let [was_budget, was_card, was_shared] =
            std::array::from_fn(|i| SEEN[i].swap(looked[i], Ordering::Relaxed));
        if budget_moved(was_budget, card.Budget) {
            tracing::debug!(
                "card memory: the system moved its budget from {} MB to {} MB (frame {}); {} MB of the card's and \
                 {} MB of the shared PC memory were in use at the look before",
                was_budget >> 20,
                card.Budget >> 20,
                crate::frame::frame_index(),
                was_card >> 20,
                was_shared >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([
            card.Budget,
            card.CurrentUsage,
            shared.Budget,
            shared.CurrentUsage,
        ])
    }

    /// The adapter's dedicated video memory in bytes, its physical size, or
    /// 0 where it cannot be asked. Unlike [`Self::video_memory`]'s budget it
    /// does not move with other processes or `--card-budget`.
    pub(crate) fn card_memory_bytes(&self) -> u64 {
        self.adapter_desc1().map_or(0, |desc| {
            pegasus_core::sim::clamp_vram_dedicated(desc.DedicatedVideoMemory as u64)
        })
    }

    /// Whether the host adapter is AMD's.
    pub(crate) fn is_amd(&self) -> bool {
        self.adapter_desc1()
            .is_some_and(|desc| desc.VendorId == AMD)
    }

    /// Whether the host adapter is NVIDIA's.
    pub(crate) fn is_nvidia(&self) -> bool {
        self.adapter_desc1()
            .is_some_and(|desc| desc.VendorId == NVIDIA)
    }

    /// The adapter's name and its dedicated video memory in bytes.
    pub(crate) fn adapter_desc(&self) -> Option<(String, u64)> {
        let desc = self.adapter_desc1()?;
        Some((
            description_text(&desc.Description),
            pegasus_core::sim::clamp_vram_dedicated(desc.DedicatedVideoMemory as u64),
        ))
    }

    /// For the card's own memory and then the PC's memory shared with it, in
    /// bytes: the budget, the use, what could still be reserved and what is
    /// reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        Some(self.memory_info()?.each_ref().map(group_numbers))
    }

    /// Logs [`Self::video_memory_groups`], saying `when`.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([card, shared]) = self.video_memory_groups() else {
            return;
        };
        let [cb, cu, cf, cr] = card.map(|bytes| bytes >> 20);
        let [sb, su, sf, sr] = shared.map(|bytes| bytes >> 20);
        tracing::debug!(
            "video memory as the system counts it, {when}: the card's own has a budget of {cb} MB with {cu} MB in \
             use, {cf} MB still reservable and {cr} MB reserved; the PC's memory shared with the card has a budget \
             of {sb} MB with {su} MB in use, {sf} MB still reservable and {sr} MB reserved"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{budget_moved, description_text, nvidia_version};

    #[test]
    fn driver_version_is_the_last_five_digits() {
        // 32.0.16.1664 is driver 616.64; 32.0.15.6094 is 560.94.
        let pack = |parts: [u64; 4]| parts.iter().fold(0u64, |v, &p| (v << 16) | p);
        assert_eq!(nvidia_version(pack([32, 0, 16, 1664])), 61664);
        assert_eq!(nvidia_version(pack([32, 0, 15, 6094])), 56094);
        assert_eq!(nvidia_version(pack([31, 0, 15, 5222])), 55222);
        assert_eq!(nvidia_version(0), 0);
    }

    #[test]
    fn budget_moves_are_said_from_the_second_look_on() {
        let mb = |n: u64| n << 20;
        assert!(!budget_moved(0, mb(10_000)));
        assert!(!budget_moved(mb(11_242), mb(11_242 - 255)));
        assert!(budget_moved(mb(11_242), mb(11_242 - 256)));
        assert!(budget_moved(mb(10_000), mb(10_256)));
        assert!(!budget_moved(mb(10_000), mb(10_000)));
    }

    #[test]
    fn description_stops_at_the_first_nul() {
        let mut text = [0u16; 128];
        for (unit, c) in text
            .iter_mut()
            .zip("NVIDIA GeForce RTX 5090".encode_utf16())
        {
            *unit = c;
        }
        assert_eq!(description_text(&text), "NVIDIA GeForce RTX 5090");
        let full: Vec<u16> = "ab".encode_utf16().collect();
        assert_eq!(description_text(&full), "ab");
        assert_eq!(description_text(&[]), "");
    }
}
