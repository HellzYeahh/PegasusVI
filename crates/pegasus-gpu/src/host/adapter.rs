//! What the host's DXGI adapter says: its vendor and name, NVIDIA's driver
//! version, and the system's accounting of video memory for this process.
//! Every question goes to the adapter afresh, except the two answers that
//! cannot change during a run (the Blackwell check and the driver version),
//! which are asked once.

use std::ffi::OsStr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

use super::{Host, names_a_blackwell_card, on_wine};

const NVIDIA: u32 = 0x10de;
const AMD: u32 = 0x1002;
const INTEL: u32 = 0x8086;

/// Coarse hardware architecture family derived from DXGI `VendorId`, PCI `DeviceId`,
/// and (only when `DeviceId` is unrecognized) adapter description tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuFamily {
    Nvidia,
    AmdRdna2,
    AmdRdna3,
    AmdRdna4,
    AmdOther,
    Intel,
    Other,
}

impl GpuFamily {
    /// Stable human-readable tag used in boot diagnostics.
    #[inline]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia",
            Self::AmdRdna2 => "amd-rdna2",
            Self::AmdRdna3 => "amd-rdna3",
            Self::AmdRdna4 => "amd-rdna4",
            Self::AmdOther => "amd-other",
            Self::Intel => "intel",
            Self::Other => "other",
        }
    }
}

/// Latched once at host device creation by [`init_gpu_family`].
static DETECTED_GPU_FAMILY: OnceLock<GpuFamily> = OnceLock::new();
/// Latched once at host device creation by [`init_gpu_family`].
static RDNA2_RT_SAFE_ACTIVE: OnceLock<bool> = OnceLock::new();
/// Latched once at host device creation by [`init_gpu_family`].
static INTEL_RT_SAFE_ACTIVE: OnceLock<bool> = OnceLock::new();

const BOOL_SWITCH_TOKENS: [&str; 8] = ["0", "off", "false", "no", "1", "on", "true", "yes"];

/// True if `haystack` (already ASCII-lowercased) contains a standalone token `needle`
/// bounded by start/end or non-ASCII-alphanumeric bytes.
fn contains_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    if nlen == 0 || bytes.len() < nlen {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let end = pos + nlen;
        let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// True if `haystack` (already ASCII-lowercased) contains `<prefix><gen_digit><3 ASCII digits>`
/// on token boundaries (for example `"rx 6900"`, `"w6800"`, `"rx 7900"`, `"rx 9070"`).
fn contains_series_model(haystack: &str, prefix: &str, gen_digit: u8) -> bool {
    let bytes = haystack.as_bytes();
    let plen = prefix.len();
    let total = plen + 4;
    if bytes.len() < total {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(prefix) {
        let pos = start + rel;
        let digits_at = pos + plen;
        if digits_at + 4 <= bytes.len() {
            let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
            let d = &bytes[digits_at..digits_at + 4];
            let model_ok = d[0] == gen_digit
                && d[1].is_ascii_digit()
                && d[2].is_ascii_digit()
                && d[3].is_ascii_digit();
            let after = digits_at + 4;
            let right_ok = after == bytes.len() || !bytes[after].is_ascii_digit();
            if left_ok && model_ok && right_ok {
                return true;
            }
        }
        start = pos + 1;
    }
    false
}

/// Classifies an AMD adapter strictly from its description text when its PCI `DeviceId`
/// is not present in the verified table. Never classifies RDNA 3 (`7xxx`) or RDNA 4 (`9xxx`)
/// strings as RDNA 2.
fn classify_amd_description_fallback(description: &str) -> GpuFamily {
    let lower = description.to_ascii_lowercase();
    // Explicitly exclude RDNA 4 and RDNA 3 names first.
    if contains_series_model(&lower, "rx ", b'9')
        || contains_series_model(&lower, "w", b'9')
        || contains_token(&lower, "9070")
        || contains_token(&lower, "9060")
    {
        return GpuFamily::AmdRdna4;
    }
    if contains_series_model(&lower, "rx ", b'7')
        || contains_series_model(&lower, "w", b'7')
        || contains_token(&lower, "780m")
        || contains_token(&lower, "760m")
        || contains_token(&lower, "740m")
        || contains_token(&lower, "880m")
        || contains_token(&lower, "890m")
    {
        return GpuFamily::AmdRdna3;
    }
    if contains_series_model(&lower, "rx ", b'6')
        || contains_series_model(&lower, "w", b'6')
        || contains_token(&lower, "680m")
        || contains_token(&lower, "660m")
        || contains_token(&lower, "610m")
    {
        return GpuFamily::AmdRdna2;
    }
    GpuFamily::AmdOther
}

/// Classifies the host GPU family from DXGI `VendorId`, PCI `DeviceId`, and adapter description.
///
/// PCI `DeviceId` ranges always take precedence over adapter description strings so spoofed or
/// custom OEM strings never misclassify RDNA 3 (`0x7440..=0x749F`) or RDNA 4 (`0x7550..=0x759F`)
/// GPUs as RDNA 2.
pub(crate) fn classify_gpu_family(vendor_id: u32, device_id: u32, description: &str) -> GpuFamily {
    match vendor_id {
        NVIDIA => GpuFamily::Nvidia,
        INTEL => GpuFamily::Intel,
        AMD => match device_id {
            // AMD RDNA 4 (Navi 44 / Navi 48: RX 9060 / 9070 / 9070 XT) — strictly excluded from RDNA 2.
            0x7550..=0x759F => GpuFamily::AmdRdna4,
            // AMD RDNA 3 / 3.5 (Navi 31 / 32 / 33 + Phoenix / Hawk Point / Strix APUs) — strictly excluded.
            0x7440..=0x749F | 0x15BF | 0x15C8 | 0x150E | 0x1586 | 0x1114 | 0x1900 => {
                GpuFamily::AmdRdna3
            }
            // AMD RDNA 2 discrete + APU PCI DeviceIds:
            // - Navi 21 (RX 6800 / 6800 XT / 6900 XT / 6950 XT / W6800): 0x73A0..=0x73BF
            // - Navi 22 (RX 6700 / 6700 XT / 6750 XT / 6800M / W6600):   0x73C0..=0x73DF
            // - Navi 23 (RX 6600 / 6600 XT / 6650 XT / 6600M):           0x73E0..=0x73FF
            // - Navi 24 (RX 6400 / 6500 XT / 6500M / W6400):             0x7420..=0x743F
            // - Van Gogh / Steam Deck: 0x163F, 0x1435
            // - Rembrandt:             0x164D, 0x1681
            // - Mendocino:             0x1506
            // - Raphael:               0x164E
            0x73A0..=0x73BF
            | 0x73C0..=0x73DF
            | 0x73E0..=0x73FF
            | 0x7420..=0x743F
            | 0x163F
            | 0x1435
            | 0x164D
            | 0x1681
            | 0x1506
            | 0x164E => GpuFamily::AmdRdna2,
            // Known pre-RDNA2 Navi 1x (RDNA 1) IDs never fall through to string heuristics.
            0x7310..=0x736F => GpuFamily::AmdOther,
            _ => classify_amd_description_fallback(description),
        },
        _ => GpuFamily::Other,
    }
}

/// Resolves whether AMD RDNA 2 RT errata protection should be active given an optional
/// `PEGASUS_RDNA2_RT_SAFE` override and the classified [`GpuFamily`].
///
/// Defaults to `true` strictly on [`GpuFamily::AmdRdna2`] and `false` on every other GPU.
pub(crate) fn resolve_rdna2_rt_safe(raw_env: Option<&OsStr>, family: GpuFamily) -> bool {
    match pegasus_core::switch::word_in("PEGASUS_RDNA2_RT_SAFE", raw_env, &BOOL_SWITCH_TOKENS) {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => family == GpuFamily::AmdRdna2,
    }
}

/// Resolves whether Intel Arc RT build errata protection should be active given an optional
/// `PEGASUS_INTEL_RT_SAFE` override and the classified [`GpuFamily`].
///
/// Defaults to `true` strictly on [`GpuFamily::Intel`] and `false` on NVIDIA, AMD, and Other.
pub(crate) fn resolve_intel_rt_safe(raw_env: Option<&OsStr>, family: GpuFamily) -> bool {
    match pegasus_core::switch::word_in("PEGASUS_INTEL_RT_SAFE", raw_env, &BOOL_SWITCH_TOKENS) {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => family == GpuFamily::Intel,
    }
}

/// Latches the detected [`GpuFamily`], `rdna2_rt_safe`, and `intel_rt_safe` state once during
/// host device boot and emits a structured boot log line.
pub(super) fn init_gpu_family(desc: Option<&DXGI_ADAPTER_DESC1>) {
    let (vendor_id, device_id, name, family) = match desc {
        Some(d) => {
            let name = description_text(&d.Description);
            let family = classify_gpu_family(d.VendorId, d.DeviceId, &name);
            (d.VendorId, d.DeviceId, name, family)
        }
        None => (0, 0, String::from("<unknown>"), GpuFamily::Other),
    };
    let family = *DETECTED_GPU_FAMILY.get_or_init(|| family);
    let rdna2_rt_safe = *RDNA2_RT_SAFE_ACTIVE.get_or_init(|| {
        resolve_rdna2_rt_safe(
            pegasus_core::env::var_os("PEGASUS_RDNA2_RT_SAFE").as_deref(),
            family,
        )
    });
    let intel_rt_safe = *INTEL_RT_SAFE_ACTIVE.get_or_init(|| {
        resolve_intel_rt_safe(
            pegasus_core::env::var_os("PEGASUS_INTEL_RT_SAFE").as_deref(),
            family,
        )
    });
    let is_amd_rdna2 = family == GpuFamily::AmdRdna2;
    let is_radv = on_wine() && vendor_id == AMD;
    pegasus_shader::emit::set_host_amd_rdna2(is_amd_rdna2);
    pegasus_shader::emit::set_host_radv(is_radv);
    tracing::info!(
        gpu_family = family.label(),
        vendor_id = format_args!("{vendor_id:#06x}"),
        device_id = format_args!("{device_id:#06x}"),
        adapter = %name,
        rdna2_rt_safe,
        intel_rt_safe,
        amd_rdna2_shader_safe = is_amd_rdna2,
        host_radv = is_radv,
        "host adapter: GPU family detected"
    );
}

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
    #[allow(dead_code)]
    pub(crate) fn is_amd(&self) -> bool {
        self.adapter_desc1()
            .is_some_and(|desc| desc.VendorId == AMD)
    }

    /// The classified hardware architecture family of the host adapter.
    pub(crate) fn gpu_family(&self) -> GpuFamily {
        *DETECTED_GPU_FAMILY.get_or_init(|| {
            self.adapter_desc1().map_or(GpuFamily::Other, |desc| {
                classify_gpu_family(
                    desc.VendorId,
                    desc.DeviceId,
                    &description_text(&desc.Description),
                )
            })
        })
    }

    /// Whether the host adapter is specifically an AMD RDNA 2 GPU (`RX 6000` / `W6000` / RDNA 2 APU).
    #[allow(dead_code)]
    pub(crate) fn is_amd_rdna2(&self) -> bool {
        self.gpu_family() == GpuFamily::AmdRdna2
    }

    /// Whether AMD RDNA 2 DXR 1.1 RT build errata protections are active.
    ///
    /// Strictly `true` by default on [`GpuFamily::AmdRdna2`] and `false` on NVIDIA, Intel,
    /// AMD RDNA 3, and AMD RDNA 4 (overridable via `PEGASUS_RDNA2_RT_SAFE=0|1`).
    #[inline]
    pub(crate) fn rdna2_rt_safe_enabled() -> bool {
        if let Some(&active) = RDNA2_RT_SAFE_ACTIVE.get() {
            return active;
        }
        if let Some(host) = crate::host::host_if_made() {
            let family = host.gpu_family();
            return *RDNA2_RT_SAFE_ACTIVE.get_or_init(|| {
                resolve_rdna2_rt_safe(
                    pegasus_core::env::var_os("PEGASUS_RDNA2_RT_SAFE").as_deref(),
                    family,
                )
            });
        }
        // Pure unit tests without a live D3D12 host: evaluate dynamically without latching.
        resolve_rdna2_rt_safe(
            pegasus_core::env::var_os("PEGASUS_RDNA2_RT_SAFE").as_deref(),
            GpuFamily::Other,
        )
    }

    /// Whether Intel Arc DXR 1.1 RT build errata protections are active.
    ///
    /// Strictly `true` by default on [`GpuFamily::Intel`] and `false` on NVIDIA and AMD
    /// (overridable via `PEGASUS_INTEL_RT_SAFE=0|1`).
    #[inline]
    pub(crate) fn intel_rt_safe_enabled() -> bool {
        if let Some(&active) = INTEL_RT_SAFE_ACTIVE.get() {
            return active;
        }
        if let Some(host) = crate::host::host_if_made() {
            let family = host.gpu_family();
            return *INTEL_RT_SAFE_ACTIVE.get_or_init(|| {
                resolve_intel_rt_safe(
                    pegasus_core::env::var_os("PEGASUS_INTEL_RT_SAFE").as_deref(),
                    family,
                )
            });
        }
        // Pure unit tests without a live D3D12 host: evaluate dynamically without latching.
        resolve_intel_rt_safe(
            pegasus_core::env::var_os("PEGASUS_INTEL_RT_SAFE").as_deref(),
            GpuFamily::Other,
        )
    }

    /// Unified conservative DXR 1.1 RT build safety predicate (`rdna2_rt_safe || intel_rt_safe`).
    ///
    /// Strictly `false` by default on NVIDIA and AMD RDNA 3/4 (zero overhead).
    #[inline]
    pub(crate) fn rt_safe_enabled() -> bool {
        Self::rdna2_rt_safe_enabled() || Self::intel_rt_safe_enabled()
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
    use std::ffi::OsStr;

    use super::{
        AMD, GpuFamily, INTEL, NVIDIA, budget_moved, classify_gpu_family, description_text,
        nvidia_version, resolve_intel_rt_safe, resolve_rdna2_rt_safe,
    };

    #[test]
    fn gpu_family_classifies_exact_rdna2_pci_ids_and_excludes_rdna3_rdna4_nvidia_intel() {
        // Exact RDNA 2 discrete & APU PCI DeviceIds -> AmdRdna2 + rdna2_rt_safe == true.
        let rdna2_cases = [
            (0x73DF, "AMD Radeon RX 6700 XT"),
            (0x73BF, "AMD Radeon RX 6800 XT"),
            (0x73BF, "AMD Radeon RX 6900 XT"),
            (0x73AF, "AMD Radeon RX 6900 XT LC"),
            (0x73FF, "AMD Radeon RX 6600"),
            (0x743F, "AMD Radeon RX 6500 XT"),
            (0x163F, "AMD Custom GPU 0405 (Steam Deck)"),
            (0x1435, "AMD Van Gogh"),
            (0x164D, "AMD Radeon 680M (Rembrandt)"),
            (0x1681, "AMD Radeon 660M (Rembrandt)"),
            (0x1506, "AMD Radeon 610M (Mendocino)"),
            (0x164E, "AMD Radeon Graphics (Raphael)"),
        ];
        for (device_id, desc) in rdna2_cases {
            let family = classify_gpu_family(AMD, device_id, desc);
            assert_eq!(
                family,
                GpuFamily::AmdRdna2,
                "expected AmdRdna2 for {device_id:#x} ({desc})"
            );
            assert!(
                resolve_rdna2_rt_safe(None, family),
                "expected rdna2_rt_safe default true for {desc}"
            );
        }

        // AMD RDNA 3 -> strictly excluded (rdna2_rt_safe == false!).
        let rx7900xt = classify_gpu_family(AMD, 0x744C, "AMD Radeon RX 7900 XT");
        assert_eq!(rx7900xt, GpuFamily::AmdRdna3);
        assert!(!resolve_rdna2_rt_safe(None, rx7900xt));
        assert_eq!(
            classify_gpu_family(AMD, 0x747E, "AMD Radeon RX 7800 XT"),
            GpuFamily::AmdRdna3
        );
        assert_eq!(
            classify_gpu_family(AMD, 0x7480, "AMD Radeon RX 7600"),
            GpuFamily::AmdRdna3
        );

        // AMD RDNA 4 -> strictly excluded (rdna2_rt_safe == false!).
        let rx9070xt = classify_gpu_family(AMD, 0x7550, "AMD Radeon RX 9070 XT");
        assert_eq!(rx9070xt, GpuFamily::AmdRdna4);
        assert!(!resolve_rdna2_rt_safe(None, rx9070xt));
        assert_eq!(
            classify_gpu_family(AMD, 0x7590, "AMD Radeon RX 9060 XT"),
            GpuFamily::AmdRdna4
        );

        // NVIDIA RTX 5090 -> Nvidia + rdna2_rt_safe == false!
        let rtx5090 = classify_gpu_family(NVIDIA, 0x2B85, "NVIDIA GeForce RTX 5090");
        assert_eq!(rtx5090, GpuFamily::Nvidia);
        assert!(!resolve_rdna2_rt_safe(None, rtx5090));

        // Intel Arc B580 -> Intel + rdna2_rt_safe == false!
        let arc_b580 = classify_gpu_family(INTEL, 0xE20B, "Intel(R) Arc(TM) B580 Graphics");
        assert_eq!(arc_b580, GpuFamily::Intel);
        assert!(!resolve_rdna2_rt_safe(None, arc_b580));

        // PCI table wins over description strings even if an OEM string mentions 6xxx.
        assert_eq!(
            classify_gpu_family(AMD, 0x744C, "Spoofed RX 6900 XT"),
            GpuFamily::AmdRdna3
        );
        assert_eq!(
            classify_gpu_family(AMD, 0x7550, "Spoofed RX 6800 XT"),
            GpuFamily::AmdRdna4
        );
    }

    #[test]
    fn amd_description_fallback_matches_only_unknown_device_ids_and_never_7xxx_or_9xxx() {
        let unknown_dev = 0x9999;
        assert_eq!(
            classify_gpu_family(AMD, unknown_dev, "AMD Radeon RX 6900 XT"),
            GpuFamily::AmdRdna2
        );
        assert_eq!(
            classify_gpu_family(AMD, unknown_dev, "AMD Radeon PRO W6800"),
            GpuFamily::AmdRdna2
        );
        assert_eq!(
            classify_gpu_family(AMD, unknown_dev, "AMD Radeon 680M Graphics"),
            GpuFamily::AmdRdna2
        );
        assert_eq!(
            classify_gpu_family(AMD, unknown_dev, "AMD Radeon 660M"),
            GpuFamily::AmdRdna2
        );
        // Never match 7xxx / 9xxx / RDNA 3 APUs / RDNA 1 as RDNA 2.
        assert_eq!(
            classify_gpu_family(AMD, unknown_dev, "AMD Radeon RX 7900 XTX"),
            GpuFamily::AmdRdna3
        );
        assert_eq!(
            classify_gpu_family(AMD, unknown_dev, "AMD Radeon RX 9070 XT"),
            GpuFamily::AmdRdna4
        );
        assert_eq!(
            classify_gpu_family(AMD, unknown_dev, "AMD Radeon 780M Graphics"),
            GpuFamily::AmdRdna3
        );
        assert_eq!(
            classify_gpu_family(AMD, unknown_dev, "AMD Radeon RX 5700 XT"),
            GpuFamily::AmdOther
        );
    }

    #[test]
    fn rdna2_rt_safe_env_override_respects_explicit_zero_and_one() {
        // Explicit 0 disables even on RDNA 2.
        assert!(!resolve_rdna2_rt_safe(
            Some(OsStr::new("0")),
            GpuFamily::AmdRdna2
        ));
        assert!(!resolve_rdna2_rt_safe(
            Some(OsStr::new("off")),
            GpuFamily::AmdRdna2
        ));
        // Explicit 1 enables even on non-RDNA 2 (for offline/QA verification).
        assert!(resolve_rdna2_rt_safe(
            Some(OsStr::new("1")),
            GpuFamily::Nvidia
        ));
        assert!(resolve_rdna2_rt_safe(
            Some(OsStr::new("true")),
            GpuFamily::AmdRdna3
        ));
        // Unset or unknown falls back strictly to `family == AmdRdna2`.
        assert!(resolve_rdna2_rt_safe(None, GpuFamily::AmdRdna2));
        assert!(!resolve_rdna2_rt_safe(None, GpuFamily::AmdRdna3));
        assert!(!resolve_rdna2_rt_safe(None, GpuFamily::AmdRdna4));
        assert!(!resolve_rdna2_rt_safe(None, GpuFamily::Nvidia));
        assert!(!resolve_rdna2_rt_safe(None, GpuFamily::Intel));
    }

    #[test]
    fn intel_rt_safe_defaults_strictly_to_intel_arc_and_respects_overrides() {
        // Intel Arc Battlemage (B580: 0xE20B) and Alchemist (A770: 0x56A0) -> intel_rt_safe == true, rdna2_rt_safe == false.
        for (device_id, name) in [
            (0xE20B, "Intel(R) Arc(TM) B580 Graphics"),
            (0xE20C, "Intel(R) Arc(TM) B570 Graphics"),
            (0x56A0, "Intel(R) Arc(TM) A770 Graphics"),
            (0x56A1, "Intel(R) Arc(TM) A750 Graphics"),
        ] {
            let fam = classify_gpu_family(INTEL, device_id, name);
            assert_eq!(fam, GpuFamily::Intel, "expected Intel for {name}");
            assert!(resolve_intel_rt_safe(None, fam));
            assert!(!resolve_rdna2_rt_safe(None, fam));
        }

        // NVIDIA and AMD RDNA 3/4 have BOTH rdna2_rt_safe and intel_rt_safe strictly false (zero overhead).
        for fam in [
            GpuFamily::Nvidia,
            GpuFamily::AmdRdna3,
            GpuFamily::AmdRdna4,
            GpuFamily::AmdOther,
            GpuFamily::Other,
        ] {
            assert!(!resolve_intel_rt_safe(None, fam));
            assert!(!resolve_rdna2_rt_safe(None, fam));
        }
        // AMD RDNA 2 has rdna2_rt_safe == true and intel_rt_safe == false.
        assert!(!resolve_intel_rt_safe(None, GpuFamily::AmdRdna2));

        // Explicit env overrides work both ways.
        assert!(!resolve_intel_rt_safe(
            Some(OsStr::new("0")),
            GpuFamily::Intel
        ));
        assert!(!resolve_intel_rt_safe(
            Some(OsStr::new("off")),
            GpuFamily::Intel
        ));
        assert!(resolve_intel_rt_safe(
            Some(OsStr::new("1")),
            GpuFamily::Nvidia
        ));
        assert!(resolve_intel_rt_safe(
            Some(OsStr::new("true")),
            GpuFamily::AmdRdna4
        ));
    }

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
